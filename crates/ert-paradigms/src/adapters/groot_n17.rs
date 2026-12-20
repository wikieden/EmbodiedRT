//! P0 (2nd) Adapter: NVIDIA `GR00T N1.7` (`nvidia/GR00T-N1.7-3B`, ~3B).
//! Architecture: Frozen Cosmos-Reason2 / Qwen-VL backbone (10 Hz System 2, 2048-dim) +
//! 32-layer DiT Action Head (50 Hz System 1, hidden=1536, 32 heads x 48 head_dim, interleaved
//! even-layer Cross-Attention to frozen VLM tokens + odd-layer Self-Attention, FFN 6144) +
//! 32 embodiment-specific projectors (`action_dim = 132`, `action_horizon = 40`).

use ert_kernels::PreprocessConfig;

use crate::adapter::{KvMode, ModelAdapter, ModelManifest, ParadigmKind};

pub struct GrootN17Adapter {
    manifest: ModelManifest,
}

impl GrootN17Adapter {
    /// Canonical `nvidia/GR00T-N1.7-3B` manifest (verified from real `config.json`).
    pub fn base_3b() -> Self {
        Self {
            manifest: ModelManifest {
                id: "nvidia/GR00T-N1.7-3B",
                paradigm: ParadigmKind::FlowActionExpert,
                num_cameras: 2,
                tactile_channels: 0,
                vlm_hidden: 2048,
                expert_hidden: 1536,
                expert_layers: 32,
                num_heads: 32,
                num_kv_heads: 32,
                action_horizon: 40,
                action_dim: 132,
                ode_steps: 4,
                vlm_hz: 10,
                control_hz: 50,
                state_relative_actions: true,
                kv_mode: KvMode::Frozen,
                preproc: PreprocessConfig::imagenet(480, 640, 256, 256),
            },
        }
    }
}

impl ModelAdapter for GrootN17Adapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

/// Real 32-layer `nvidia/GR00T-N1.7-3B` DiT Flow Matching Action Head loaded from dual-shard safetensors.
/// Optimizations:
/// 1. Pre-projects all 16 even-layer cross-attention K/V (`[prefix_len, 2048] -> [prefix_len, 1536]`)
///    ONCE outside the 4-step ODE loop (`freeze_vlm_tokens`);
/// 2. Native BF16 Tensor Core `CudaBlasLT::linear_bf16` for all 32 DiT layers + embodiment projectors;
/// 3. Zero-spill `head_dim = 48` warp SDPA + FP32 LayerNorm / GELU / residuals / ODE Euler state;
/// 4. Entire 32-layer x 4-step ODE loop captured into ONE single `CudaGraph`.
#[cfg(feature = "cuda-nvrtc")]
pub mod cuda_dit {
    use cudarc::driver::CudaSlice;
    use ert_kernels::CudaKernelContext;
    use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey};

    use crate::weights::{LinearWeight, ShardedSafetensors};

    enum AttnProjWeights {
        Cross {
            q_w: LinearWeight,
            q_b: CudaSlice<half::bf16>,
            k_w: CudaSlice<half::bf16>,
            k_b: CudaSlice<half::bf16>,
            v_w: CudaSlice<half::bf16>,
            v_b: CudaSlice<half::bf16>,
        },
        SelfFused {
            qkv_w: LinearWeight, // [3*1536, 1536]
            qkv_b: CudaSlice<half::bf16>, // [3*1536]
        },
    }

    struct DitBlockWeights {
        attn: AttnProjWeights,
        o_w: LinearWeight,
        o_b: CudaSlice<half::bf16>,
        ff1_w: LinearWeight,
        ff1_b: CudaSlice<half::bf16>,
        ff2_w: LinearWeight,
        ff2_b: CudaSlice<half::bf16>,
    }

    pub struct GrootN17DitCuda {
        pub horizon: usize,
        pub action_dim: usize,
        pub hidden: usize,
        pub ffn_dim: usize,
        pub num_heads: usize,
        pub head_dim: usize,
        pub vlm_dim: usize,
        pub prefix_len: usize,
        // Embodiment-specific encoder/decoder + output projection
        enc_w1: CudaSlice<half::bf16>,
        enc_b1: CudaSlice<half::bf16>,
        proj_out_w: CudaSlice<half::bf16>,
        proj_out_b: CudaSlice<half::bf16>,
        dec_w1: CudaSlice<half::bf16>,
        dec_b1: CudaSlice<half::bf16>,
        dec_w2: CudaSlice<half::bf16>,
        dec_b2: CudaSlice<half::bf16>,
        // 32 DiT layers
        blocks: Vec<DitBlockWeights>,
        // 16 pre-projected frozen VLM cross-attention K/V slots (`[32, prefix_len, 48]` BF16 HSD for Tensor-Core BMM).
        frozen_k_bf16: Vec<CudaSlice<half::bf16>>,
        frozen_v_bf16: Vec<CudaSlice<half::bf16>>,
        // Pre-allocated hot-loop scratch (zero runtime cudaMalloc)
        x_act: CudaSlice<f32>,
        x_act_bf16: CudaSlice<half::bf16>,
        h_bf16: CudaSlice<half::bf16>,
        h_f32: CudaSlice<f32>,
        norm_bf16: CudaSlice<half::bf16>,
        q_bf16: CudaSlice<half::bf16>,
        qkv_bf16: CudaSlice<half::bf16>,
        cross_kv_tmp_bf16: CudaSlice<half::bf16>,
        q_hsd_bf16: CudaSlice<half::bf16>,
        k_hsd_bf16: CudaSlice<half::bf16>,
        v_hsd_bf16: CudaSlice<half::bf16>,
        scores_bf16: CudaSlice<half::bf16>,
        probs_bf16: CudaSlice<half::bf16>,
        attn_hsd_bf16: CudaSlice<half::bf16>,
        attn_shd_bf16: CudaSlice<half::bf16>,
        attn_out_bf16: CudaSlice<half::bf16>,
        ff1_bf16: CudaSlice<half::bf16>,
        ff_act_bf16: CudaSlice<half::bf16>,
        ff2_bf16: CudaSlice<half::bf16>,
        out_1024_bf16: CudaSlice<half::bf16>,
        dec1_bf16: CudaSlice<half::bf16>,
        dec1_act_bf16: CudaSlice<half::bf16>,
        vel_bf16: CudaSlice<half::bf16>,
        vel_f32: CudaSlice<f32>,
        use_fp8: bool,
        fp8_scratch: CudaSlice<u8>,
        fp8_scale_norm: CudaSlice<f32>,
        fp8_scale_act: CudaSlice<f32>,
        graph_pool: CudaGraphPool,
    }

    impl GrootN17DitCuda {
        pub fn from_sharded_dir(
            archive: &ShardedSafetensors,
            rt: &CudaRuntime,
            embodiment_id: usize,
            horizon: usize,
            prefix_len: usize,
        ) -> Result<Self, String> {
            Self::from_sharded_dir_with_precision(archive, rt, embodiment_id, horizon, prefix_len, false)
        }

        pub fn from_sharded_dir_with_precision(
            archive: &ShardedSafetensors,
            rt: &CudaRuntime,
            embodiment_id: usize,
            horizon: usize,
            prefix_len: usize,
            use_fp8: bool,
        ) -> Result<Self, String> {
            let (action_dim, hidden, ffn_dim, num_heads, head_dim, vlm_dim) =
                (132usize, 1536usize, 6144usize, 32usize, 48usize, 2048usize);

            let up_b = |n: &str| archive.upload_bf16(n, rt).map(|(_, d)| d).map_err(|e| e.to_string());
            let up_lin = |names: &[&str]| -> Result<LinearWeight, String> {
                if use_fp8 {
                    archive
                        .upload_concat_fp8_e4m3(names, rt)
                        .map(LinearWeight::Fp8)
                        .map_err(|e| e.to_string())
                } else {
                    archive
                        .upload_concat_bf16(names, rt)
                        .map(LinearWeight::Bf16)
                        .map_err(|e| e.to_string())
                }
            };
            let enc_w1 = archive
                .upload_embodiment_linear_bf16("action_head.action_encoder.W1.W", embodiment_id, rt)
                .map_err(|e| e.to_string())?;
            let enc_b1 = archive
                .upload_embodiment_bias_bf16("action_head.action_encoder.W1.b", embodiment_id, rt)
                .map_err(|e| e.to_string())?;
            let proj_out_w = up_b("action_head.model.proj_out_2.weight")?;
            let proj_out_b = up_b("action_head.model.proj_out_2.bias")?;
            let dec_w1 = archive
                .upload_embodiment_linear_bf16("action_head.action_decoder.layer1.W", embodiment_id, rt)
                .map_err(|e| e.to_string())?;
            let dec_b1 = archive
                .upload_embodiment_bias_bf16("action_head.action_decoder.layer1.b", embodiment_id, rt)
                .map_err(|e| e.to_string())?;
            let dec_w2 = archive
                .upload_embodiment_linear_bf16("action_head.action_decoder.layer2.W", embodiment_id, rt)
                .map_err(|e| e.to_string())?;
            let dec_b2 = archive
                .upload_embodiment_bias_bf16("action_head.action_decoder.layer2.b", embodiment_id, rt)
                .map_err(|e| e.to_string())?;

            let mut blocks = Vec::with_capacity(32);
            for l in 0..32 {
                let p = format!("action_head.model.transformer_blocks.{l}");
                let attn = if l % 2 == 0 {
                    let qn = format!("{p}.attn1.to_q.weight");
                    AttnProjWeights::Cross {
                        q_w: up_lin(&[&qn])?,
                        q_b: up_b(&format!("{p}.attn1.to_q.bias"))?,
                        k_w: up_b(&format!("{p}.attn1.to_k.weight"))?,
                        k_b: up_b(&format!("{p}.attn1.to_k.bias"))?,
                        v_w: up_b(&format!("{p}.attn1.to_v.weight"))?,
                        v_b: up_b(&format!("{p}.attn1.to_v.bias"))?,
                    }
                } else {
                    let (qw, kw, vw) = (
                        format!("{p}.attn1.to_q.weight"),
                        format!("{p}.attn1.to_k.weight"),
                        format!("{p}.attn1.to_v.weight"),
                    );
                    let (qb, kb, vb) = (
                        format!("{p}.attn1.to_q.bias"),
                        format!("{p}.attn1.to_k.bias"),
                        format!("{p}.attn1.to_v.bias"),
                    );
                    AttnProjWeights::SelfFused {
                        qkv_w: up_lin(&[&qw, &kw, &vw])?,
                        qkv_b: archive.upload_concat_bf16(&[&qb, &kb, &vb], rt).map_err(|e| e.to_string())?,
                    }
                };
                let (on, f1n, f2n) = (
                    format!("{p}.attn1.to_out.0.weight"),
                    format!("{p}.ff.net.0.proj.weight"),
                    format!("{p}.ff.net.2.weight"),
                );
                blocks.push(DitBlockWeights {
                    attn,
                    o_w: up_lin(&[&on])?,
                    o_b: up_b(&format!("{p}.attn1.to_out.0.bias"))?,
                    ff1_w: up_lin(&[&f1n])?,
                    ff1_b: up_b(&format!("{p}.ff.net.0.proj.bias"))?,
                    ff2_w: up_lin(&[&f2n])?,
                    ff2_b: up_b(&format!("{p}.ff.net.2.bias"))?,
                });
            }

            let s = rt.stream();
            let af = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
            let ab = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| e.to_string());

            let mut frozen_k_bf16 = Vec::with_capacity(16);
            let mut frozen_v_bf16 = Vec::with_capacity(16);
            for _ in 0..16 {
                frozen_k_bf16.push(ab(prefix_len * hidden)?);
                frozen_v_bf16.push(ab(prefix_len * hidden)?);
            }

            Ok(Self {
                horizon,
                action_dim,
                hidden,
                ffn_dim,
                num_heads,
                head_dim,
                vlm_dim,
                prefix_len,
                enc_w1,
                enc_b1,
                proj_out_w,
                proj_out_b,
                dec_w1,
                dec_b1,
                dec_w2,
                dec_b2,
                blocks,
                frozen_k_bf16,
                frozen_v_bf16,
                x_act: af(horizon * action_dim)?,
                x_act_bf16: ab(horizon * action_dim)?,
                h_bf16: ab(horizon * hidden)?,
                h_f32: af(horizon * hidden)?,
                norm_bf16: ab(horizon * hidden)?,
                q_bf16: ab(horizon * hidden)?,
                qkv_bf16: ab(horizon * 3 * hidden)?,
                cross_kv_tmp_bf16: ab(prefix_len * hidden)?,
                q_hsd_bf16: ab(horizon * hidden)?,
                k_hsd_bf16: ab(horizon * hidden)?,
                v_hsd_bf16: ab(horizon * hidden)?,
                scores_bf16: ab(num_heads * horizon * prefix_len.max(horizon))?,
                probs_bf16: ab(num_heads * horizon * prefix_len.max(horizon))?,
                attn_hsd_bf16: ab(horizon * hidden)?,
                attn_shd_bf16: ab(horizon * hidden)?,
                attn_out_bf16: ab(horizon * hidden)?,
                ff1_bf16: ab(horizon * ffn_dim)?,
                ff_act_bf16: ab(horizon * ffn_dim)?,
                ff2_bf16: ab(horizon * hidden)?,
                out_1024_bf16: ab(horizon * 1024)?,
                dec1_bf16: ab(horizon * 1024)?,
                dec1_act_bf16: ab(horizon * 1024)?,
                vel_bf16: ab(horizon * action_dim)?,
                vel_f32: af(horizon * action_dim)?,
                use_fp8,
                fp8_scratch: s.alloc_zeros::<u8>(horizon * ffn_dim).map_err(|e| e.to_string())?,
                fp8_scale_norm: s.clone_htod(&[16.0_f32 / 448.0]).map_err(|e| e.to_string())?,
                fp8_scale_act: s.clone_htod(&[64.0_f32 / 448.0]).map_err(|e| e.to_string())?,
                graph_pool: CudaGraphPool::new(),
            })
        }

        /// Pre-projects all 16 even-layer cross-attention K/V from frozen VLM tokens (`[prefix_len, 2048]`)
        /// ONCE outside the 4-step ODE loop (saves 96 large GEMMs per action chunk).
        pub fn freeze_vlm_tokens(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            vlm_tokens_bf16: &CudaSlice<half::bf16>,
        ) -> Result<(), String> {
            let (pl, d, nh, hd, vd) = (self.prefix_len, self.hidden, self.num_heads, self.head_dim, self.vlm_dim);
            let mut ci = 0usize;
            for blk in &self.blocks {
                if let AttnProjWeights::Cross { k_w, k_b, v_w, v_b, .. } = &blk.attn {
                    rt.linear_bf16(vlm_tokens_bf16, k_w, Some(k_b), &mut self.cross_kv_tmp_bf16, pl, vd, d)
                        .map_err(|e| e.to_string())?;
                    kernels.transpose_shd_to_hsd_bf16_cuda(&self.cross_kv_tmp_bf16, &mut self.frozen_k_bf16[ci], pl, nh, hd, d, 0)?;
                    rt.linear_bf16(vlm_tokens_bf16, v_w, Some(v_b), &mut self.cross_kv_tmp_bf16, pl, vd, d)
                        .map_err(|e| e.to_string())?;
                    kernels.transpose_shd_to_hsd_bf16_cuda(&self.cross_kv_tmp_bf16, &mut self.frozen_v_bf16[ci], pl, nh, hd, d, 0)?;
                    ci += 1;
                }
            }
            Ok(())
        }

        fn record_ode_steps(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            ode_steps: usize,
        ) -> Result<(), ert_tensor::TensorError> {
            let (h, ad, d, ffn, nh, hd, pl) = (
                self.horizon,
                self.action_dim,
                self.hidden,
                self.ffn_dim,
                self.num_heads,
                self.head_dim,
                self.prefix_len,
            );
            let dt = 1.0_f32 / (ode_steps as f32);
            let map_k = ert_tensor::TensorError::CudaDriver;

            for _ in 0..ode_steps {
                kernels
                    .f32_to_bf16_cuda(&self.x_act, &mut self.x_act_bf16, h * ad)
                    .map_err(map_k)?;
                rt.linear_bf16(&self.x_act_bf16, &self.enc_w1, Some(&self.enc_b1), &mut self.h_bf16, h, ad, d)?;
                kernels.bf16_to_f32_cuda(&self.h_bf16, &mut self.h_f32, h * d).map_err(map_k)?;

                let mut ci = 0usize;
                for blk in &self.blocks {
                    if self.use_fp8 {
                        kernels
                            .layernorm_no_affine_f32_to_fp8_cuda(&self.h_f32, &mut self.fp8_scratch, h, d, 1e-6, 28.0)
                            .map_err(map_k)?;
                    } else {
                        kernels
                            .layernorm_no_affine_f32_to_bf16_cuda(&self.h_f32, &mut self.norm_bf16, h, d, 1e-6)
                            .map_err(map_k)?;
                    }

                    let attn_scale = 1.0_f32 / (hd as f32).sqrt();
                    match &blk.attn {
                        AttnProjWeights::Cross { q_w, q_b, .. } => {
                            match q_w {
                                LinearWeight::Bf16(w) => rt.linear_bf16(&self.norm_bf16, w, Some(q_b), &mut self.q_bf16, h, d, d)?,
                                LinearWeight::Fp8(w) => rt.linear_fp8_e4m3(
                                    &self.fp8_scratch,
                                    &self.fp8_scale_norm,
                                    &w.data,
                                    &w.scale,
                                    Some(q_b),
                                    &mut self.q_bf16,
                                    h,
                                    d,
                                    d,
                                )?,
                            }
                            kernels.transpose_shd_to_hsd_bf16_cuda(&self.q_bf16, &mut self.q_hsd_bf16, h, nh, hd, d, 0).map_err(map_k)?;
                            rt.bmm_bf16(
                                &self.q_hsd_bf16,
                                &self.frozen_k_bf16[ci],
                                &mut self.scores_bf16,
                                nh,
                                h,
                                hd,
                                pl,
                                true,
                                (h * hd) as i64,
                                (pl * hd) as i64,
                                (h * pl) as i64,
                            )?;
                            kernels.softmax_causal_scaled_bf16_cuda(&self.scores_bf16, &mut self.probs_bf16, nh, h, pl, attn_scale, false).map_err(map_k)?;
                            rt.bmm_bf16(
                                &self.probs_bf16,
                                &self.frozen_v_bf16[ci],
                                &mut self.attn_hsd_bf16,
                                nh,
                                h,
                                pl,
                                hd,
                                false,
                                (h * pl) as i64,
                                (pl * hd) as i64,
                                (h * hd) as i64,
                            )?;
                            ci += 1;
                        }
                        AttnProjWeights::SelfFused { qkv_w, qkv_b } => {
                            match qkv_w {
                                LinearWeight::Bf16(w) => rt.linear_bf16(&self.norm_bf16, w, Some(qkv_b), &mut self.qkv_bf16, h, d, 3 * d)?,
                                LinearWeight::Fp8(w) => rt.linear_fp8_e4m3(
                                    &self.fp8_scratch,
                                    &self.fp8_scale_norm,
                                    &w.data,
                                    &w.scale,
                                    Some(qkv_b),
                                    &mut self.qkv_bf16,
                                    h,
                                    d,
                                    3 * d,
                                )?,
                            }
                            kernels.transpose_shd_to_hsd_bf16_cuda(&self.qkv_bf16, &mut self.q_hsd_bf16, h, nh, hd, 3 * d, 0).map_err(map_k)?;
                            kernels.transpose_shd_to_hsd_bf16_cuda(&self.qkv_bf16, &mut self.k_hsd_bf16, h, nh, hd, 3 * d, d).map_err(map_k)?;
                            kernels.transpose_shd_to_hsd_bf16_cuda(&self.qkv_bf16, &mut self.v_hsd_bf16, h, nh, hd, 3 * d, 2 * d).map_err(map_k)?;
                            rt.bmm_bf16(
                                &self.q_hsd_bf16,
                                &self.k_hsd_bf16,
                                &mut self.scores_bf16,
                                nh,
                                h,
                                hd,
                                h,
                                true,
                                (h * hd) as i64,
                                (h * hd) as i64,
                                (h * h) as i64,
                            )?;
                            kernels.softmax_causal_scaled_bf16_cuda(&self.scores_bf16, &mut self.probs_bf16, nh, h, h, attn_scale, false).map_err(map_k)?;
                            rt.bmm_bf16(
                                &self.probs_bf16,
                                &self.v_hsd_bf16,
                                &mut self.attn_hsd_bf16,
                                nh,
                                h,
                                h,
                                hd,
                                false,
                                (h * h) as i64,
                                (h * hd) as i64,
                                (h * hd) as i64,
                            )?;
                        }
                    }

                    match &blk.o_w {
                        LinearWeight::Bf16(w) => {
                            kernels.transpose_hsd_to_shd_bf16_cuda(&self.attn_hsd_bf16, &mut self.attn_shd_bf16, h, nh, hd).map_err(map_k)?;
                            rt.linear_bf16(&self.attn_shd_bf16, w, Some(&blk.o_b), &mut self.attn_out_bf16, h, d, d)?;
                        }
                        LinearWeight::Fp8(w) => {
                            kernels
                                .transpose_hsd_bf16_to_shd_fp8_cuda(&self.attn_hsd_bf16, &mut self.fp8_scratch, h, nh, hd, 28.0)
                                .map_err(map_k)?;
                            rt.linear_fp8_e4m3(
                                &self.fp8_scratch,
                                &self.fp8_scale_norm,
                                &w.data,
                                &w.scale,
                                Some(&blk.o_b),
                                &mut self.attn_out_bf16,
                                h,
                                d,
                                d,
                            )?;
                        }
                    }
                    kernels
                        .add_bf16_to_f32_inplace_cuda(&mut self.h_f32, &self.attn_out_bf16, h * d)
                        .map_err(map_k)?;

                    // FFN: LayerNorm(->FP8) -> Linear(1536->6144) -> GELU(->FP8) -> Linear(6144->1536) + residual
                    match (&blk.ff1_w, &blk.ff2_w) {
                        (LinearWeight::Fp8(w1), LinearWeight::Fp8(w2)) => {
                            kernels
                                .layernorm_no_affine_f32_to_fp8_cuda(&self.h_f32, &mut self.fp8_scratch, h, d, 1e-6, 28.0)
                                .map_err(map_k)?;
                            rt.linear_fp8_e4m3(
                                &self.fp8_scratch,
                                &self.fp8_scale_norm,
                                &w1.data,
                                &w1.scale,
                                Some(&blk.ff1_b),
                                &mut self.ff1_bf16,
                                h,
                                d,
                                ffn,
                            )?;
                            kernels
                                .gelu_bf16_to_fp8_cuda(&self.ff1_bf16, &mut self.fp8_scratch, h * ffn, 7.0)
                                .map_err(map_k)?;
                            rt.linear_fp8_e4m3(
                                &self.fp8_scratch,
                                &self.fp8_scale_act,
                                &w2.data,
                                &w2.scale,
                                Some(&blk.ff2_b),
                                &mut self.ff2_bf16,
                                h,
                                ffn,
                                d,
                            )?;
                        }
                        (LinearWeight::Bf16(w1), LinearWeight::Bf16(w2)) => {
                            kernels
                                .layernorm_no_affine_f32_to_bf16_cuda(&self.h_f32, &mut self.norm_bf16, h, d, 1e-6)
                                .map_err(map_k)?;
                            rt.linear_bf16(&self.norm_bf16, w1, Some(&blk.ff1_b), &mut self.ff1_bf16, h, d, ffn)?;
                            kernels
                                .gelu_bf16_fp32acc_cuda(&self.ff1_bf16, &mut self.ff_act_bf16, h * ffn)
                                .map_err(map_k)?;
                            rt.linear_bf16(&self.ff_act_bf16, w2, Some(&blk.ff2_b), &mut self.ff2_bf16, h, ffn, d)?;
                        }
                        _ => unreachable!(),
                    }
                    kernels
                        .add_bf16_to_f32_inplace_cuda(&mut self.h_f32, &self.ff2_bf16, h * d)
                        .map_err(map_k)?;
                }

                // Output projection (1536 -> 1024) + embodiment decoder (1024 -> 1024 -> 132) + FP32 Euler step
                kernels
                    .layernorm_no_affine_f32_to_bf16_cuda(&self.h_f32, &mut self.norm_bf16, h, d, 1e-6)
                    .map_err(map_k)?;
                rt.linear_bf16(
                    &self.norm_bf16,
                    &self.proj_out_w,
                    Some(&self.proj_out_b),
                    &mut self.out_1024_bf16,
                    h,
                    d,
                    1024,
                )?;
                rt.linear_bf16(
                    &self.out_1024_bf16,
                    &self.dec_w1,
                    Some(&self.dec_b1),
                    &mut self.dec1_bf16,
                    h,
                    1024,
                    1024,
                )?;
                kernels
                    .gelu_bf16_fp32acc_cuda(&self.dec1_bf16, &mut self.dec1_act_bf16, h * 1024)
                    .map_err(map_k)?;
                rt.linear_bf16(
                    &self.dec1_act_bf16,
                    &self.dec_w2,
                    Some(&self.dec_b2),
                    &mut self.vel_bf16,
                    h,
                    1024,
                    ad,
                )?;
                kernels
                    .bf16_to_f32_cuda(&self.vel_bf16, &mut self.vel_f32, h * ad)
                    .map_err(map_k)?;
                kernels
                    .add_inplace_fp32_cuda(&mut self.x_act, &self.vel_f32, dt, h * ad)
                    .map_err(map_k)?;
            }
            Ok(())
        }

        pub fn capture_ode_graph(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            ode_steps: usize,
        ) -> Result<GraphBucketKey, String> {
            let key = GraphBucketKey {
                prefix_bucket: self.prefix_len,
                action_horizon: self.horizon,
                ode_steps,
            };
            self.record_ode_steps(rt, kernels, ode_steps)
                .map_err(|e| e.to_string())?;
            rt.synchronize().map_err(|e| e.to_string())?;

            let mut pool = std::mem::take(&mut self.graph_pool);
            let res = pool.capture(key, rt.stream(), |_s| self.record_ode_steps(rt, kernels, ode_steps));
            self.graph_pool = pool;
            res.map_err(|e| e.to_string())?;
            Ok(key)
        }

        pub fn replay_ode_graph(
            &mut self,
            rt: &CudaRuntime,
            key: &GraphBucketKey,
            init_noise: &[f32],
        ) -> Result<Vec<f32>, String> {
            assert_eq!(init_noise.len(), self.horizon * self.action_dim);
            rt.stream()
                .memcpy_htod(init_noise, &mut self.x_act)
                .map_err(|e| e.to_string())?;
            self.graph_pool.launch(key).map_err(|e| e.to_string())?;
            rt.synchronize().map_err(|e| e.to_string())?;
            rt.stream().clone_dtoh(&self.x_act).map_err(|e| e.to_string())
        }
    }
}
