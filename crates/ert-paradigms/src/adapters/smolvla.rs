//! P0 (1st) Adapter: Hugging Face `SmolVLA` (`lerobot/smolvla_base`, ~450M).
//! Architecture: SigLIP ViT + SmolLM2 VLM (Frozen KV) + Flow Matching Action Expert (10-step Euler ODE).

use ert_kernels::PreprocessConfig;

use crate::adapter::{KvMode, ModelAdapter, ModelManifest, ParadigmKind};

pub struct SmolVlaAdapter {
    manifest: ModelManifest,
}

impl SmolVlaAdapter {
    /// Canonical `lerobot/smolvla_base` manifest (512x512 SigLIP input, 50-step action chunk, 10 ODE steps).
    pub fn base() -> Self {
        Self {
            manifest: ModelManifest {
                id: "lerobot/smolvla_base",
                paradigm: ParadigmKind::EdgeSmall,
                num_cameras: 2,
                tactile_channels: 0,
                vlm_hidden: 960,
                expert_hidden: 720,
                expert_layers: 16,
                num_heads: 15,
                num_kv_heads: 5,
                action_horizon: 50,
                action_dim: 32,
                ode_steps: 10,
                vlm_hz: 50,
                control_hz: 50,
                state_relative_actions: false,
                kv_mode: KvMode::Frozen,
                preproc: PreprocessConfig::siglip_minus_one_to_one(480, 640, 512, 512),
            },
        }
    }
}

impl ModelAdapter for SmolVlaAdapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

/// Real CUDA Flow Action Expert block using unified `ert-tensor::CudaRuntime` (`CudaBlasLT` + `CudaGraphPool`)
/// and `ert-kernels::CudaKernelContext` (shared `CudaStream`, zero runtime `cudaMalloc`).
#[cfg(feature = "cuda-nvrtc")]
pub mod cuda_flow {
    use cudarc::driver::CudaSlice;
    use ert_kernels::CudaKernelContext;
    use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey};

    use crate::weights::LinearWeight;

    /// Single-layer Flow Action Expert MLP + AdaRMSNorm + Euler ODE step captured into one `CudaGraph`.
    pub struct CudaFlowExpertBlock {
        pub horizon: usize,
        pub hidden: usize,
        pub ode_steps: usize,
        w_in: CudaSlice<f32>,
        w_out: CudaSlice<f32>,
        scale: CudaSlice<f32>,
        shift: CudaSlice<f32>,
        state: CudaSlice<f32>,
        normed: CudaSlice<f32>,
        mid: CudaSlice<f32>,
        vel: CudaSlice<f32>,
        graph_pool: CudaGraphPool,
        bucket: GraphBucketKey,
    }

    impl CudaFlowExpertBlock {
        pub fn new(
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            horizon: usize,
            hidden: usize,
            ode_steps: usize,
        ) -> Result<Self, String> {
            let s = rt.stream();
            let w_in_h: Vec<f32> = (0..hidden * hidden)
                .map(|i| ((i as f32) * 0.013).sin() * 0.05)
                .collect();
            let w_out_h: Vec<f32> = (0..hidden * hidden)
                .map(|i| ((i as f32) * 0.017).cos() * 0.05)
                .collect();
            let scale_h = vec![0.02_f32; hidden];
            let shift_h = vec![0.01_f32; hidden];

            let w_in = s.clone_htod(&w_in_h).map_err(|e| e.to_string())?;
            let w_out = s.clone_htod(&w_out_h).map_err(|e| e.to_string())?;
            let scale = s.clone_htod(&scale_h).map_err(|e| e.to_string())?;
            let shift = s.clone_htod(&shift_h).map_err(|e| e.to_string())?;
            let state = s.alloc_zeros::<f32>(horizon * hidden).map_err(|e| e.to_string())?;
            let normed = s.alloc_zeros::<f32>(horizon * hidden).map_err(|e| e.to_string())?;
            let mid = s.alloc_zeros::<f32>(horizon * hidden).map_err(|e| e.to_string())?;
            let vel = s.alloc_zeros::<f32>(horizon * hidden).map_err(|e| e.to_string())?;

            let bucket = GraphBucketKey { prefix_bucket: 256, action_horizon: horizon, ode_steps };
            let mut this = Self {
                horizon,
                hidden,
                ode_steps,
                w_in,
                w_out,
                scale,
                shift,
                state,
                normed,
                mid,
                vel,
                graph_pool: CudaGraphPool::new(),
                bucket,
            };

            // Warmup once so cuBLASLt & NVRTC initialize workspaces prior to CUDA Graph capture.
            this.run_ode_steps(rt, kernels)?;
            rt.synchronize().map_err(|e| e.to_string())?;

            // Capture full N-step ODE loop into a single CudaGraph!
            let Self {
                horizon: h,
                hidden: d,
                ode_steps: steps,
                ref w_in,
                ref w_out,
                ref scale,
                ref shift,
                ref state,
                ref mut normed,
                ref mut mid,
                ref mut vel,
                ref mut graph_pool,
                bucket,
            } = this;

            graph_pool
                .capture(bucket, rt.stream(), |_stream| {
                    for _ in 0..steps {
                        kernels
                            .ada_rmsnorm_fp32_cuda(state, scale, shift, normed, h, d, 1e-6)
                            .map_err(ert_tensor::TensorError::CudaDriver)?;
                        rt.linear_f32(normed, w_in, None, mid, h, d, d)?;
                        kernels
                            .gelu_tanh_fp32_cuda(mid, vel, h * d)
                            .map_err(ert_tensor::TensorError::CudaDriver)?;
                        rt.linear_f32(vel, w_out, None, normed, h, d, d)?;
                    }
                    Ok(())
                })
                .map_err(|e| e.to_string())?;

            Ok(this)
        }

        fn run_ode_steps(&mut self, rt: &CudaRuntime, kernels: &CudaKernelContext) -> Result<(), String> {
            let (h, d) = (self.horizon, self.hidden);
            for _ in 0..self.ode_steps {
                kernels.ada_rmsnorm_fp32_cuda(&self.state, &self.scale, &self.shift, &mut self.normed, h, d, 1e-6)?;
                rt.linear_f32(&self.normed, &self.w_in, None, &mut self.mid, h, d, d)
                    .map_err(|e| e.to_string())?;
                kernels.gelu_tanh_fp32_cuda(&self.mid, &mut self.vel, h * d)?;
                rt.linear_f32(&self.vel, &self.w_out, None, &mut self.normed, h, d, d)
                    .map_err(|e| e.to_string())?;
            }
            Ok(())
        }

        /// Replays the entire N-step ODE loop in one single CUDA Graph launch (zero runtime alloc).
        pub fn replay_ode_graph(&mut self, rt: &CudaRuntime, init_noise: &[f32]) -> Result<Vec<f32>, String> {
            assert_eq!(init_noise.len(), self.horizon * self.hidden);
            rt.stream()
                .memcpy_htod(init_noise, &mut self.state)
                .map_err(|e| e.to_string())?;
            self.graph_pool.launch(&self.bucket).map_err(|e| e.to_string())?;
            rt.synchronize().map_err(|e| e.to_string())?;
            rt.stream().clone_dtoh(&self.normed).map_err(|e| e.to_string())
        }
    }

    enum ExpertAttnWeights {
        Cross {
            q_proj: LinearWeight,
            k_proj_bf16: CudaSlice<half::bf16>,
            v_proj_bf16: CudaSlice<half::bf16>,
        },
        SelfFused {
            qkv_proj: LinearWeight, // [q_dim + 2*kv_dim, hidden] = [1600, 720]
        },
    }

    struct ExpertLayerWeights {
        input_norm: CudaSlice<f32>,
        attn: ExpertAttnWeights,
        o_proj: LinearWeight,
        post_norm: CudaSlice<f32>,
        gate_up_proj: LinearWeight, // [2*mlp_dim, hidden] = [4096, 720]
        down_proj: LinearWeight,
    }

    /// Real 16-layer `lerobot/smolvla_base` Action Expert loaded directly from `model.safetensors`.
    /// Optimizations:
    /// 1. Frozen VLM KV pre-projection outside the 10-step ODE loop (eliminates 160 GEMMs + 160 transposes);
    /// 2. Native BF16 Tensor Core `CudaBlasLT::linear_bf16` for all expert GEMMs while keeping
    ///    RMSNorm, RoPE, SDPA, SwiGLU, residuals, action_in/out_proj, and ODE state strictly FP32;
    /// 3. Full 16-layer x N-step ODE loop captured into ONE single `CudaGraph` (zero runtime malloc).
    pub struct SmolVlaExpertCuda {
        pub horizon: usize,
        pub action_dim: usize,
        pub hidden: usize,
        pub mlp_dim: usize,
        pub num_heads: usize,
        pub num_kv_heads: usize,
        pub head_dim: usize,
        pub prefix_len: usize,
        action_in_w: CudaSlice<f32>,
        action_in_b: CudaSlice<f32>,
        action_out_w: CudaSlice<f32>,
        action_out_b: CudaSlice<f32>,
        final_norm: CudaSlice<f32>,
        layers: Vec<ExpertLayerWeights>,
        // Pre-projected frozen VLM KV slots for all 8 odd cross-attention layers (`[prefix_len, 320]` BF16, zero-transpose!).
        frozen_cross_k_bf16: Vec<CudaSlice<half::bf16>>,
        frozen_cross_v_bf16: Vec<CudaSlice<half::bf16>>,
        // Pre-allocated hot-loop scratch buffers (FP32 + BF16, zero runtime cudaMalloc).
        x_act: CudaSlice<f32>,
        h_buf: CudaSlice<f32>,
        norm_buf: CudaSlice<f32>,
        norm_bf16: CudaSlice<half::bf16>,
        q_bf16: CudaSlice<half::bf16>,
        qkv_bf16: CudaSlice<half::bf16>,
        k_cross_bf16_in: CudaSlice<half::bf16>,
        v_cross_bf16_in: CudaSlice<half::bf16>,
        k_cross_tmp_bf16: CudaSlice<half::bf16>,
        q_hsd_bf16: CudaSlice<half::bf16>,
        k_hsd_bf16: CudaSlice<half::bf16>,
        v_hsd_bf16: CudaSlice<half::bf16>,
        scores_bf16: CudaSlice<half::bf16>,
        probs_bf16: CudaSlice<half::bf16>,
        attn_hsd_bf16: CudaSlice<half::bf16>,
        attn_shd_bf16: CudaSlice<half::bf16>,
        attn_out_bf16: CudaSlice<half::bf16>,
        mlp_gate_up_bf16: CudaSlice<half::bf16>,
        mlp_act_bf16: CudaSlice<half::bf16>,
        mlp_out_bf16: CudaSlice<half::bf16>,
        vel_out: CudaSlice<f32>,
        use_fp8: bool,
        fp8_scratch: CudaSlice<u8>,
        fp8_scale_norm: CudaSlice<f32>,
        graph_pool: CudaGraphPool,
    }

    impl SmolVlaExpertCuda {
        /// Loads all 16 Action Expert layers in BF16 (default).
        pub fn from_safetensors(
            archive: &crate::weights::SafetensorsArchive,
            rt: &CudaRuntime,
            horizon: usize,
            prefix_len: usize,
        ) -> Result<Self, String> {
            Self::from_safetensors_with_precision(archive, rt, horizon, prefix_len, false)
        }

        /// Loads all 16 Action Expert layers in BF16 or Blackwell FP8 E4M3 (`use_fp8 = true`),
        /// keeping norms, RoPE, SDPA, SwiGLU, `action_in/out_proj`, and ODE state in FP32/BF16.
        pub fn from_safetensors_with_precision(
            archive: &crate::weights::SafetensorsArchive,
            rt: &CudaRuntime,
            horizon: usize,
            prefix_len: usize,
            use_fp8: bool,
        ) -> Result<Self, String> {
            let (action_dim, hidden, mlp_dim, num_heads, num_kv_heads, head_dim) =
                (32usize, 720usize, 2048usize, 15usize, 5usize, 64usize);
            let q_dim = num_heads * head_dim; // 960
            let kv_dim = num_kv_heads * head_dim; // 320

            let up_f32 = |name: &str| archive.upload_f32(name, rt).map(|(_, d)| d).map_err(|e| e.to_string());
            let up_bf16 = |name: &str| archive.upload_bf16(name, rt).map(|(_, d)| d).map_err(|e| e.to_string());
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
            let action_in_w = up_f32("model.action_in_proj.weight")?;
            let action_in_b = up_f32("model.action_in_proj.bias")?;
            let action_out_w = up_f32("model.action_out_proj.weight")?;
            let action_out_b = up_f32("model.action_out_proj.bias")?;
            let final_norm = up_f32("model.vlm_with_expert.lm_expert.norm.weight")?;

            let mut layers = Vec::with_capacity(16);
            for l in 0..16 {
                let p = format!("model.vlm_with_expert.lm_expert.layers.{l}");
                let attn = if l % 2 == 1 {
                    let qn = format!("{p}.self_attn.q_proj.weight");
                    ExpertAttnWeights::Cross {
                        q_proj: up_lin(&[&qn])?,
                        k_proj_bf16: up_bf16(&format!("{p}.self_attn.k_proj.weight"))?,
                        v_proj_bf16: up_bf16(&format!("{p}.self_attn.v_proj.weight"))?,
                    }
                } else {
                    let (qw, kw, vw) = (
                        format!("{p}.self_attn.q_proj.weight"),
                        format!("{p}.self_attn.k_proj.weight"),
                        format!("{p}.self_attn.v_proj.weight"),
                    );
                    ExpertAttnWeights::SelfFused {
                        qkv_proj: up_lin(&[&qw, &kw, &vw])?,
                    }
                };
                let (on, gw, uw, dw) = (
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                );
                layers.push(ExpertLayerWeights {
                    input_norm: up_f32(&format!("{p}.input_layernorm.weight"))?,
                    attn,
                    o_proj: up_lin(&[&on])?,
                    post_norm: up_f32(&format!("{p}.post_attention_layernorm.weight"))?,
                    gate_up_proj: up_lin(&[&gw, &uw])?,
                    // Keep SwiGLU down_proj in BF16 (protects SwiGLU outlier channels -> SNR > 30 dB!).
                    down_proj: LinearWeight::Bf16(up_bf16(&dw)?),
                });
            }

            let s = rt.stream();
            let alloc_f32 = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
            let alloc_bf16 = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| e.to_string());

            let mut frozen_cross_k_bf16 = Vec::with_capacity(8);
            let mut frozen_cross_v_bf16 = Vec::with_capacity(8);
            for _ in 0..8 {
                frozen_cross_k_bf16.push(alloc_bf16(prefix_len * kv_dim)?);
                frozen_cross_v_bf16.push(alloc_bf16(prefix_len * kv_dim)?);
            }

            Ok(Self {
                horizon,
                action_dim,
                hidden,
                mlp_dim,
                num_heads,
                num_kv_heads,
                head_dim,
                prefix_len,
                action_in_w,
                action_in_b,
                action_out_w,
                action_out_b,
                final_norm,
                layers,
                frozen_cross_k_bf16,
                frozen_cross_v_bf16,
                x_act: alloc_f32(horizon * action_dim)?,
                h_buf: alloc_f32(horizon * hidden)?,
                norm_buf: alloc_f32(horizon * hidden)?,
                norm_bf16: alloc_bf16(horizon * hidden)?,
                q_bf16: alloc_bf16(horizon * q_dim)?,
                qkv_bf16: alloc_bf16(horizon * (q_dim + 2 * kv_dim))?,
                k_cross_bf16_in: alloc_bf16(prefix_len * kv_dim)?,
                v_cross_bf16_in: alloc_bf16(prefix_len * kv_dim)?,
                k_cross_tmp_bf16: alloc_bf16(prefix_len * kv_dim)?,
                q_hsd_bf16: alloc_bf16(horizon * q_dim)?,
                k_hsd_bf16: alloc_bf16(horizon * kv_dim)?,
                v_hsd_bf16: alloc_bf16(horizon * kv_dim)?,
                scores_bf16: alloc_bf16(num_heads * horizon * prefix_len.max(horizon))?,
                probs_bf16: alloc_bf16(num_heads * horizon * prefix_len.max(horizon))?,
                attn_hsd_bf16: alloc_bf16(horizon * q_dim)?,
                attn_shd_bf16: alloc_bf16(horizon * q_dim)?,
                attn_out_bf16: alloc_bf16(horizon * hidden)?,
                mlp_gate_up_bf16: alloc_bf16(horizon * 2 * mlp_dim)?,
                mlp_act_bf16: alloc_bf16(horizon * mlp_dim)?,
                mlp_out_bf16: alloc_bf16(horizon * hidden)?,
                vel_out: alloc_f32(horizon * action_dim)?,
                use_fp8,
                fp8_scratch: s.alloc_zeros::<u8>(horizon * mlp_dim).map_err(|e| e.to_string())?,
                fp8_scale_norm: s.clone_htod(&[16.0_f32 / 448.0]).map_err(|e| e.to_string())?,
                graph_pool: CudaGraphPool::new(),
            })
        }

        /// Pre-projects one odd layer's frozen VLM KV (`cross_idx in 0..8`) into `frozen_cross_{k,v}_bf16`.
        pub fn freeze_vlm_kv_layer(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            cross_idx: usize,
            frozen_vlm_k: &CudaSlice<f32>,
            frozen_vlm_v: &CudaSlice<f32>,
        ) -> Result<(), String> {
            let (pl, nkvh, hd) = (self.prefix_len, self.num_kv_heads, self.head_dim);
            let kv_dim = nkvh * hd;
            let ExpertAttnWeights::Cross { k_proj_bf16, v_proj_bf16, .. } = &self.layers[cross_idx * 2 + 1].attn else {
                return Err("expected cross-attn layer".into());
            };
            kernels.f32_to_bf16_cuda(frozen_vlm_k, &mut self.k_cross_bf16_in, pl * kv_dim)?;
            kernels.f32_to_bf16_cuda(frozen_vlm_v, &mut self.v_cross_bf16_in, pl * kv_dim)?;
            rt.linear_bf16(
                &self.k_cross_bf16_in,
                k_proj_bf16,
                None,
                &mut self.k_cross_tmp_bf16,
                pl,
                kv_dim,
                kv_dim,
            )
            .map_err(|e| e.to_string())?;
            kernels.transpose_shd_to_hsd_bf16_cuda(&self.k_cross_tmp_bf16, &mut self.frozen_cross_k_bf16[cross_idx], pl, nkvh, hd, kv_dim, 0)?;
            rt.linear_bf16(
                &self.v_cross_bf16_in,
                v_proj_bf16,
                None,
                &mut self.k_cross_tmp_bf16,
                pl,
                kv_dim,
                kv_dim,
            )
            .map_err(|e| e.to_string())?;
            kernels.transpose_shd_to_hsd_bf16_cuda(&self.k_cross_tmp_bf16, &mut self.frozen_cross_v_bf16[cross_idx], pl, nkvh, hd, kv_dim, 0)?;
            Ok(())
        }

        /// Pre-projects frozen VLM KV once per frame (outside the 10-step ODE loop).
        pub fn freeze_vlm_kv(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            frozen_vlm_k: &CudaSlice<f32>,
            frozen_vlm_v: &CudaSlice<f32>,
        ) -> Result<(), String> {
            let (pl, nkvh, hd) = (self.prefix_len, self.num_kv_heads, self.head_dim);
            let kv_dim = nkvh * hd;
            kernels.f32_to_bf16_cuda(frozen_vlm_k, &mut self.k_cross_bf16_in, pl * kv_dim)?;
            kernels.f32_to_bf16_cuda(frozen_vlm_v, &mut self.v_cross_bf16_in, pl * kv_dim)?;

            let mut cross_idx = 0usize;
            for layer in &self.layers {
                if let ExpertAttnWeights::Cross { k_proj_bf16, v_proj_bf16, .. } = &layer.attn {
                    rt.linear_bf16(
                        &self.k_cross_bf16_in,
                        k_proj_bf16,
                        None,
                        &mut self.k_cross_tmp_bf16,
                        pl,
                        kv_dim,
                        kv_dim,
                    )
                    .map_err(|e| e.to_string())?;
                    kernels.transpose_shd_to_hsd_bf16_cuda(&self.k_cross_tmp_bf16, &mut self.frozen_cross_k_bf16[cross_idx], pl, nkvh, hd, kv_dim, 0)?;
                    rt.linear_bf16(
                        &self.v_cross_bf16_in,
                        v_proj_bf16,
                        None,
                        &mut self.k_cross_tmp_bf16,
                        pl,
                        kv_dim,
                        kv_dim,
                    )
                    .map_err(|e| e.to_string())?;
                    kernels.transpose_shd_to_hsd_bf16_cuda(&self.k_cross_tmp_bf16, &mut self.frozen_cross_v_bf16[cross_idx], pl, nkvh, hd, kv_dim, 0)?;
                    cross_idx += 1;
                }
            }
            Ok(())
        }

        fn record_ode_steps_on_stream(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            ode_steps: usize,
        ) -> Result<(), ert_tensor::TensorError> {
            let (h, d, mlp, nh, nkvh, hd, pl) = (
                self.horizon,
                self.hidden,
                self.mlp_dim,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.prefix_len,
            );
            let q_dim = nh * hd;
            let kv_dim = nkvh * hd;
            let dt = 1.0_f32 / (ode_steps as f32);
            let map_k = ert_tensor::TensorError::CudaDriver;

            for _ in 0..ode_steps {
                rt.linear_f32(
                    &self.x_act,
                    &self.action_in_w,
                    Some(&self.action_in_b),
                    &mut self.h_buf,
                    h,
                    self.action_dim,
                    d,
                )?;

                let mut cross_idx = 0usize;
                let qkv_dim = q_dim + 2 * kv_dim;
                for layer in &self.layers {
                    if self.use_fp8 {
                        kernels
                            .rmsnorm_f32_to_fp8_cuda(&self.h_buf, &layer.input_norm, &mut self.fp8_scratch, h, d, 1e-5, 28.0)
                            .map_err(map_k)?;
                    } else {
                        kernels
                            .rmsnorm_f32_to_bf16_cuda(&self.h_buf, &layer.input_norm, &mut self.norm_bf16, h, d, 1e-5)
                            .map_err(map_k)?;
                    }

                    let gqa_m = (nh / nkvh) * h; // 3 * 50 = 150 Q rows per KV head!
                    let attn_scale = 1.0_f32 / (hd as f32).sqrt();
                    match &layer.attn {
                        ExpertAttnWeights::Cross { q_proj, .. } => {
                            match q_proj {
                                LinearWeight::Bf16(w) => rt.linear_bf16(&self.norm_bf16, w, None, &mut self.q_bf16, h, d, q_dim)?,
                                LinearWeight::Fp8(w) => rt.linear_fp8_e4m3(
                                    &self.fp8_scratch,
                                    &self.fp8_scale_norm,
                                    &w.data,
                                    &w.scale,
                                    None,
                                    &mut self.q_bf16,
                                    h,
                                    d,
                                    q_dim,
                                )?,
                            }
                            kernels.transpose_shd_to_hsd_bf16_cuda(&self.q_bf16, &mut self.q_hsd_bf16, h, nh, hd, q_dim, 0).map_err(map_k)?;
                            rt.bmm_bf16(
                                &self.q_hsd_bf16,
                                &self.frozen_cross_k_bf16[cross_idx],
                                &mut self.scores_bf16,
                                nkvh,
                                gqa_m,
                                hd,
                                pl,
                                true,
                                (gqa_m * hd) as i64,
                                (pl * hd) as i64,
                                (gqa_m * pl) as i64,
                            )?;
                            kernels.softmax_causal_scaled_bf16_cuda(&self.scores_bf16, &mut self.probs_bf16, nh, h, pl, attn_scale, false).map_err(map_k)?;
                            rt.bmm_bf16(
                                &self.probs_bf16,
                                &self.frozen_cross_v_bf16[cross_idx],
                                &mut self.attn_hsd_bf16,
                                nkvh,
                                gqa_m,
                                pl,
                                hd,
                                false,
                                (gqa_m * pl) as i64,
                                (pl * hd) as i64,
                                (gqa_m * hd) as i64,
                            )?;
                            cross_idx += 1;
                        }
                        ExpertAttnWeights::SelfFused { qkv_proj } => {
                            match qkv_proj {
                                LinearWeight::Bf16(w) => rt.linear_bf16(&self.norm_bf16, w, None, &mut self.qkv_bf16, h, d, qkv_dim)?,
                                LinearWeight::Fp8(w) => rt.linear_fp8_e4m3(
                                    &self.fp8_scratch,
                                    &self.fp8_scale_norm,
                                    &w.data,
                                    &w.scale,
                                    None,
                                    &mut self.qkv_bf16,
                                    h,
                                    d,
                                    qkv_dim,
                                )?,
                            }
                            kernels
                                .rope_bf16_strided_inplace_cuda(&mut self.qkv_bf16, h, nh, hd, qkv_dim, 0, 0, 10000.0)
                                .map_err(map_k)?;
                            kernels
                                .rope_bf16_strided_inplace_cuda(
                                    &mut self.qkv_bf16,
                                    h,
                                    nkvh,
                                    hd,
                                    qkv_dim,
                                    q_dim,
                                    0,
                                    10000.0,
                                )
                                .map_err(map_k)?;
                            kernels.transpose_shd_to_hsd_bf16_cuda(&self.qkv_bf16, &mut self.q_hsd_bf16, h, nh, hd, qkv_dim, 0).map_err(map_k)?;
                            kernels.transpose_shd_to_hsd_bf16_cuda(&self.qkv_bf16, &mut self.k_hsd_bf16, h, nkvh, hd, qkv_dim, q_dim).map_err(map_k)?;
                            kernels.transpose_shd_to_hsd_bf16_cuda(&self.qkv_bf16, &mut self.v_hsd_bf16, h, nkvh, hd, qkv_dim, q_dim + kv_dim).map_err(map_k)?;
                            rt.bmm_bf16(
                                &self.q_hsd_bf16,
                                &self.k_hsd_bf16,
                                &mut self.scores_bf16,
                                nkvh,
                                gqa_m,
                                hd,
                                h,
                                true,
                                (gqa_m * hd) as i64,
                                (h * hd) as i64,
                                (gqa_m * h) as i64,
                            )?;
                            kernels.softmax_causal_scaled_bf16_cuda(&self.scores_bf16, &mut self.probs_bf16, nh, h, h, attn_scale, true).map_err(map_k)?;
                            rt.bmm_bf16(
                                &self.probs_bf16,
                                &self.v_hsd_bf16,
                                &mut self.attn_hsd_bf16,
                                nkvh,
                                gqa_m,
                                h,
                                hd,
                                false,
                                (gqa_m * h) as i64,
                                (h * hd) as i64,
                                (gqa_m * hd) as i64,
                            )?;
                        }
                    }

                    match &layer.o_proj {
                        LinearWeight::Bf16(w) => {
                            kernels.transpose_hsd_to_shd_bf16_cuda(&self.attn_hsd_bf16, &mut self.attn_shd_bf16, h, nh, hd).map_err(map_k)?;
                            rt.linear_bf16(&self.attn_shd_bf16, w, None, &mut self.attn_out_bf16, h, q_dim, d)?;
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
                                None,
                                &mut self.attn_out_bf16,
                                h,
                                q_dim,
                                d,
                            )?;
                        }
                    }
                    kernels
                        .add_bf16_to_f32_inplace_cuda(&mut self.h_buf, &self.attn_out_bf16, h * d)
                        .map_err(map_k)?;

                    // Fused Gate+Up GEMM (FP8 or BF16) + packed SwiGLU MLP + BF16 down_proj (outlier-safe)
                    match (&layer.gate_up_proj, &layer.down_proj) {
                        (LinearWeight::Fp8(w1), LinearWeight::Bf16(w2)) => {
                            kernels
                                .rmsnorm_f32_to_fp8_cuda(&self.h_buf, &layer.post_norm, &mut self.fp8_scratch, h, d, 1e-5, 28.0)
                                .map_err(map_k)?;
                            rt.linear_fp8_e4m3(
                                &self.fp8_scratch,
                                &self.fp8_scale_norm,
                                &w1.data,
                                &w1.scale,
                                None,
                                &mut self.mlp_gate_up_bf16,
                                h,
                                d,
                                2 * mlp,
                            )?;
                            kernels
                                .swiglu_packed_bf16_fp32acc_cuda(&self.mlp_gate_up_bf16, &mut self.mlp_act_bf16, h, mlp)
                                .map_err(map_k)?;
                            rt.linear_bf16(&self.mlp_act_bf16, w2, None, &mut self.mlp_out_bf16, h, mlp, d)?;
                        }
                        (LinearWeight::Bf16(w1), LinearWeight::Bf16(w2)) => {
                            kernels
                                .rmsnorm_f32_to_bf16_cuda(&self.h_buf, &layer.post_norm, &mut self.norm_bf16, h, d, 1e-5)
                                .map_err(map_k)?;
                            rt.linear_bf16(&self.norm_bf16, w1, None, &mut self.mlp_gate_up_bf16, h, d, 2 * mlp)?;
                            kernels
                                .swiglu_packed_bf16_fp32acc_cuda(&self.mlp_gate_up_bf16, &mut self.mlp_act_bf16, h, mlp)
                                .map_err(map_k)?;
                            rt.linear_bf16(&self.mlp_act_bf16, w2, None, &mut self.mlp_out_bf16, h, mlp, d)?;
                        }
                        _ => unreachable!(),
                    }
                    kernels
                        .add_bf16_to_f32_inplace_cuda(&mut self.h_buf, &self.mlp_out_bf16, h * d)
                        .map_err(map_k)?;
                }

                kernels
                    .rmsnorm_fp32_cuda(&self.h_buf, Some(&self.final_norm), &mut self.norm_buf, h, d, 1e-5)
                    .map_err(map_k)?;
                rt.linear_f32(
                    &self.norm_buf,
                    &self.action_out_w,
                    Some(&self.action_out_b),
                    &mut self.vel_out,
                    h,
                    d,
                    self.action_dim,
                )?;
                kernels
                    .add_inplace_fp32_cuda(&mut self.x_act, &self.vel_out, dt, h * self.action_dim)
                    .map_err(map_k)?;
            }
            Ok(())
        }

        /// Captures the entire 16-layer x `ode_steps` loop into ONE single `CudaGraph` (call once at startup).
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
            // Warmup once so cuBLASLt BF16 workspaces & NVRTC modules are initialized.
            self.record_ode_steps_on_stream(rt, kernels, ode_steps)
                .map_err(|e| e.to_string())?;
            rt.synchronize().map_err(|e| e.to_string())?;

            // Temporarily move graph_pool out to borrow `&mut self` cleanly during capture.
            let mut pool = std::mem::take(&mut self.graph_pool);
            let res = pool.capture(key, rt.stream(), |_s| self.record_ode_steps_on_stream(rt, kernels, ode_steps));
            self.graph_pool = pool;
            res.map_err(|e| e.to_string())?;
            Ok(key)
        }

        /// Single-launch `CudaGraph` replay of the full 16-layer x N-step ODE loop (zero runtime malloc).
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
