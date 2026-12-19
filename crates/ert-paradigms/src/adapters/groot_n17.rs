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

    use crate::weights::ShardedSafetensors;

    struct DitBlockWeights {
        is_cross_attn: bool,
        q_w: CudaSlice<half::bf16>,
        q_b: CudaSlice<half::bf16>,
        k_w: CudaSlice<half::bf16>,
        k_b: CudaSlice<half::bf16>,
        v_w: CudaSlice<half::bf16>,
        v_b: CudaSlice<half::bf16>,
        o_w: CudaSlice<half::bf16>,
        o_b: CudaSlice<half::bf16>,
        ff1_w: CudaSlice<half::bf16>,
        ff1_b: CudaSlice<half::bf16>,
        ff2_w: CudaSlice<half::bf16>,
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
        // 16 pre-projected frozen VLM cross-attention K/V slots (`[32, prefix_len, 48]`)
        frozen_k_hsd: Vec<CudaSlice<f32>>,
        frozen_v_hsd: Vec<CudaSlice<f32>>,
        // Pre-allocated hot-loop scratch (zero runtime cudaMalloc)
        x_act: CudaSlice<f32>,
        x_act_bf16: CudaSlice<half::bf16>,
        h_bf16: CudaSlice<half::bf16>,
        h_f32: CudaSlice<f32>,
        norm_bf16: CudaSlice<half::bf16>,
        q_bf16: CudaSlice<half::bf16>,
        k_bf16: CudaSlice<half::bf16>,
        v_bf16: CudaSlice<half::bf16>,
        q_shd: CudaSlice<f32>,
        k_shd: CudaSlice<f32>,
        v_shd: CudaSlice<f32>,
        q_hsd: CudaSlice<f32>,
        k_hsd: CudaSlice<f32>,
        v_hsd: CudaSlice<f32>,
        cross_kv_bf16: CudaSlice<half::bf16>,
        cross_kv_f32: CudaSlice<f32>,
        attn_hsd: CudaSlice<f32>,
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
            let (action_dim, hidden, ffn_dim, num_heads, head_dim, vlm_dim) =
                (132usize, 1536usize, 6144usize, 32usize, 48usize, 2048usize);

            let up_b = |n: &str| archive.upload_bf16(n, rt).map(|(_, d)| d).map_err(|e| e.to_string());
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
                blocks.push(DitBlockWeights {
                    is_cross_attn: l % 2 == 0,
                    q_w: up_b(&format!("{p}.attn1.to_q.weight"))?,
                    q_b: up_b(&format!("{p}.attn1.to_q.bias"))?,
                    k_w: up_b(&format!("{p}.attn1.to_k.weight"))?,
                    k_b: up_b(&format!("{p}.attn1.to_k.bias"))?,
                    v_w: up_b(&format!("{p}.attn1.to_v.weight"))?,
                    v_b: up_b(&format!("{p}.attn1.to_v.bias"))?,
                    o_w: up_b(&format!("{p}.attn1.to_out.0.weight"))?,
                    o_b: up_b(&format!("{p}.attn1.to_out.0.bias"))?,
                    ff1_w: up_b(&format!("{p}.ff.net.0.proj.weight"))?,
                    ff1_b: up_b(&format!("{p}.ff.net.0.proj.bias"))?,
                    ff2_w: up_b(&format!("{p}.ff.net.2.weight"))?,
                    ff2_b: up_b(&format!("{p}.ff.net.2.bias"))?,
                });
            }

            let s = rt.stream();
            let af = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
            let ab = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| e.to_string());

            let mut frozen_k_hsd = Vec::with_capacity(16);
            let mut frozen_v_hsd = Vec::with_capacity(16);
            for _ in 0..16 {
                frozen_k_hsd.push(af(prefix_len * hidden)?);
                frozen_v_hsd.push(af(prefix_len * hidden)?);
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
                frozen_k_hsd,
                frozen_v_hsd,
                x_act: af(horizon * action_dim)?,
                x_act_bf16: ab(horizon * action_dim)?,
                h_bf16: ab(horizon * hidden)?,
                h_f32: af(horizon * hidden)?,
                norm_bf16: ab(horizon * hidden)?,
                q_bf16: ab(horizon * hidden)?,
                k_bf16: ab(horizon * hidden)?,
                v_bf16: ab(horizon * hidden)?,
                q_shd: af(horizon * hidden)?,
                k_shd: af(horizon * hidden)?,
                v_shd: af(horizon * hidden)?,
                q_hsd: af(horizon * hidden)?,
                k_hsd: af(horizon * hidden)?,
                v_hsd: af(horizon * hidden)?,
                cross_kv_bf16: ab(prefix_len * hidden)?,
                cross_kv_f32: af(prefix_len * hidden)?,
                attn_hsd: af(horizon * hidden)?,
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
                if !blk.is_cross_attn {
                    continue;
                }
                rt.linear_bf16(vlm_tokens_bf16, &blk.k_w, Some(&blk.k_b), &mut self.cross_kv_bf16, pl, vd, d)
                    .map_err(|e| e.to_string())?;
                kernels.bf16_to_f32_cuda(&self.cross_kv_bf16, &mut self.cross_kv_f32, pl * d)?;
                kernels.transpose_shd_to_hsd_cuda(&self.cross_kv_f32, &mut self.frozen_k_hsd[ci], pl, nh, hd)?;

                rt.linear_bf16(vlm_tokens_bf16, &blk.v_w, Some(&blk.v_b), &mut self.cross_kv_bf16, pl, vd, d)
                    .map_err(|e| e.to_string())?;
                kernels.bf16_to_f32_cuda(&self.cross_kv_bf16, &mut self.cross_kv_f32, pl * d)?;
                kernels.transpose_shd_to_hsd_cuda(&self.cross_kv_f32, &mut self.frozen_v_hsd[ci], pl, nh, hd)?;
                ci += 1;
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
                    kernels
                        .layernorm_no_affine_f32_to_bf16_cuda(&self.h_f32, &mut self.norm_bf16, h, d, 1e-6)
                        .map_err(map_k)?;
                    rt.linear_bf16(&self.norm_bf16, &blk.q_w, Some(&blk.q_b), &mut self.q_bf16, h, d, d)?;
                    kernels.bf16_to_f32_cuda(&self.q_bf16, &mut self.q_shd, h * d).map_err(map_k)?;
                    kernels
                        .transpose_shd_to_hsd_cuda(&self.q_shd, &mut self.q_hsd, h, nh, hd)
                        .map_err(map_k)?;

                    if blk.is_cross_attn {
                        kernels
                            .sdpa_fp32_cuda(
                                &self.q_hsd,
                                &self.frozen_k_hsd[ci],
                                &self.frozen_v_hsd[ci],
                                &mut self.attn_hsd,
                                nh,
                                nh,
                                h,
                                pl,
                                hd,
                                pl,
                                false,
                            )
                            .map_err(map_k)?;
                        ci += 1;
                    } else {
                        rt.linear_bf16(&self.norm_bf16, &blk.k_w, Some(&blk.k_b), &mut self.k_bf16, h, d, d)?;
                        rt.linear_bf16(&self.norm_bf16, &blk.v_w, Some(&blk.v_b), &mut self.v_bf16, h, d, d)?;
                        kernels.bf16_to_f32_cuda(&self.k_bf16, &mut self.k_shd, h * d).map_err(map_k)?;
                        kernels.bf16_to_f32_cuda(&self.v_bf16, &mut self.v_shd, h * d).map_err(map_k)?;
                        kernels
                            .transpose_shd_to_hsd_cuda(&self.k_shd, &mut self.k_hsd, h, nh, hd)
                            .map_err(map_k)?;
                        kernels
                            .transpose_shd_to_hsd_cuda(&self.v_shd, &mut self.v_hsd, h, nh, hd)
                            .map_err(map_k)?;
                        kernels
                            .sdpa_fp32_cuda(
                                &self.q_hsd,
                                &self.k_hsd,
                                &self.v_hsd,
                                &mut self.attn_hsd,
                                nh,
                                nh,
                                h,
                                h,
                                hd,
                                h,
                                false,
                            )
                            .map_err(map_k)?;
                    }

                    kernels
                        .transpose_hsd_f32_to_shd_bf16_cuda(&self.attn_hsd, &mut self.attn_shd_bf16, h, nh, hd)
                        .map_err(map_k)?;
                    rt.linear_bf16(
                        &self.attn_shd_bf16,
                        &blk.o_w,
                        Some(&blk.o_b),
                        &mut self.attn_out_bf16,
                        h,
                        d,
                        d,
                    )?;
                    kernels
                        .add_bf16_to_f32_inplace_cuda(&mut self.h_f32, &self.attn_out_bf16, h * d)
                        .map_err(map_k)?;

                    // FFN: LayerNorm -> Linear(1536->6144) -> GELU -> Linear(6144->1536) + residual
                    kernels
                        .layernorm_no_affine_f32_to_bf16_cuda(&self.h_f32, &mut self.norm_bf16, h, d, 1e-6)
                        .map_err(map_k)?;
                    rt.linear_bf16(&self.norm_bf16, &blk.ff1_w, Some(&blk.ff1_b), &mut self.ff1_bf16, h, d, ffn)?;
                    kernels
                        .gelu_bf16_fp32acc_cuda(&self.ff1_bf16, &mut self.ff_act_bf16, h * ffn)
                        .map_err(map_k)?;
                    rt.linear_bf16(&self.ff_act_bf16, &blk.ff2_w, Some(&blk.ff2_b), &mut self.ff2_bf16, h, ffn, d)?;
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
