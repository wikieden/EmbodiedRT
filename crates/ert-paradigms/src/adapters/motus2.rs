//! P1 World Action Model (WAM) Adapter: `Motus 2.0` (`motus-robotics/Motus-2.0`).
//!
//! Architecture highlights:
//! - Mixture-of-Transformers (MoT) unified joint-attention backbone combining 4 experts:
//!   1. `UnderstandingVlm` (Qwen3-VL)
//!   2. `VideoWan` (Wan 2.2 video generation expert)
//!   3. `ActionFlow` (Flow-Matching action expert)
//!   4. `TactileEncoder` (high-frequency tactile stream)
//! - Mode-driven execution masking (`Policy` / `Simulator` / `Value`):
//!   - `Policy`: runs `UnderstandingVlm (cached) + TactileEncoder + ActionFlow` on P0 hard real-time,
//!     completely bypassing `VideoWan` decoding.
//!   - `Simulator`: activates all 4 experts including `VideoWan` on P2 background tier.
//!   - `Value`: runs `UnderstandingVlm + TactileEncoder + ValueHead` on P2 planning tier.

use crate::adapter::{ExecutionMode, KvMode, ModelAdapter, ModelManifest, ParadigmKind};
use ert_kernels::{PreprocessConfig, rmsnorm_fp32_acc, unified_preprocess_rgb_u8};
use ert_kv::RollingKvWindow;

pub struct Motus2Adapter {
    manifest: ModelManifest,
}

impl Motus2Adapter {
    /// Canonical `Motus 2.0` bimanual + tactile MoT WAM configuration.
    pub fn base() -> Self {
        Self {
            manifest: ModelManifest {
                id: "motus-robotics/Motus-2.0",
                paradigm: ParadigmKind::VideoWam,
                num_cameras: 3,
                tactile_channels: 64,
                vlm_hidden: 3584,
                expert_hidden: 1536,
                expert_layers: 28,
                num_heads: 12,
                num_kv_heads: 4,
                action_horizon: 32,
                action_dim: 16,
                ode_steps: 5,
                vlm_hz: 5,
                control_hz: 20,
                state_relative_actions: true,
                kv_mode: KvMode::Rolling,
                preproc: PreprocessConfig::imagenet(480, 640, 224, 224),
            },
        }
    }
}

impl ModelAdapter for Motus2Adapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

/// Active MoT expert mask derived from `ExecutionMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Motus2ExpertMask {
    pub understanding_vlm: bool,
    pub video_wan: bool,
    pub action_flow: bool,
    pub tactile_encoder: bool,
    pub value_head: bool,
}

impl Motus2ExpertMask {
    pub fn for_mode(mode: ExecutionMode) -> Self {
        match mode {
            ExecutionMode::Policy => Self {
                understanding_vlm: true,
                video_wan: false, // Bypassed on P0 control path!
                action_flow: true,
                tactile_encoder: true,
                value_head: false,
            },
            ExecutionMode::Simulator => Self {
                understanding_vlm: true,
                video_wan: true,
                action_flow: true,
                tactile_encoder: true,
                value_head: false,
            },
            ExecutionMode::Value => Self {
                understanding_vlm: true,
                video_wan: false,
                action_flow: false,
                tactile_encoder: true,
                value_head: true,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct Motus2StepOutput {
    pub mask: Motus2ExpertMask,
    pub actions: Option<Vec<f32>>,
    pub video_latent: Option<Vec<f32>>,
    pub value_score: Option<f32>,
    pub active_kv_tokens: usize,
}

/// Pure-Rust MoT runner for `Motus 2.0` with `RollingKvWindow` and tactile-conditioned routing.
pub struct Motus2WamRunner {
    tactile_channels: usize,
    horizon: usize,
    action_dim: usize,
    ode_steps: usize,
    latent_dim: usize,
    rolling_kv: RollingKvWindow,
    sink_initialized: bool,
}

impl Motus2WamRunner {
    pub fn new(
        tactile_channels: usize,
        sink_tokens: usize,
        window_tokens: usize,
        latent_dim: usize,
        horizon: usize,
        action_dim: usize,
        ode_steps: usize,
    ) -> Self {
        Self {
            tactile_channels,
            horizon,
            action_dim,
            ode_steps,
            latent_dim,
            rolling_kv: RollingKvWindow::new(sink_tokens, window_tokens, latent_dim),
            sink_initialized: false,
        }
    }

    pub fn step(
        &mut self,
        raw_rgb: &[u8],
        tactile: &[f32],
        mode: ExecutionMode,
    ) -> Result<Motus2StepOutput, String> {
        if tactile.len() != self.tactile_channels {
            return Err(format!(
                "Motus 2.0 tactile length {} != expected {}",
                tactile.len(),
                self.tactile_channels
            ));
        }

        let mask = Motus2ExpertMask::for_mode(mode);
        let vis = unified_preprocess_rgb_u8(raw_rgb);
        let vis_norm = rmsnorm_fp32_acc(&vis, 1e-6);
        let tac_norm = rmsnorm_fp32_acc(tactile, 1e-6);

        let mut fused_tok = vec![0.0_f32; self.latent_dim];
        for (i, slot) in fused_tok.iter_mut().enumerate() {
            let v = vis_norm[i % vis_norm.len().max(1)];
            let t = tac_norm[i % tac_norm.len().max(1)];
            *slot = 0.7 * v + 0.3 * t;
        }
        if !self.sink_initialized {
            let sink_len = self.rolling_kv.sink_view().len();
            let sink_buf: Vec<f32> = (0..sink_len).map(|i| fused_tok[i % self.latent_dim]).collect();
            self.rolling_kv.set_sink(&sink_buf);
            self.sink_initialized = true;
        }
        self.rolling_kv.push_window_token(&fused_tok);

        let kv = self.rolling_kv.full_view();
        let ctx: f32 = kv.iter().sum::<f32>() / (kv.len().max(1) as f32);

        let actions = if mask.action_flow {
            let n = self.horizon * self.action_dim;
            let mut x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.02).sin() * 0.1).collect();
            let dt = 1.0_f32 / (self.ode_steps.max(1) as f32);
            for step in 0..self.ode_steps {
                let t = step as f32 * dt;
                for (i, xi) in x.iter_mut().enumerate() {
                    let v = (ctx + 0.05 * tac_norm[i % tac_norm.len().max(1)] - *xi) * (1.0 - 0.1 * t);
                    *xi += dt * v;
                }
            }
            Some(x)
        } else {
            None
        };

        let video_latent = if mask.video_wan {
            Some(fused_tok.iter().map(|&v| v * 0.9 + 0.1 * ctx).collect())
        } else {
            None
        };

        let value_score = if mask.value_head {
            let tac_force: f32 = tac_norm.iter().map(|v| v * v).sum::<f32>() / (tac_norm.len().max(1) as f32);
            Some(1.0 / (1.0 + (ctx.abs() + tac_force).exp()))
        } else {
            None
        };

        Ok(Motus2StepOutput {
            mask,
            actions,
            video_latent,
            value_score,
            active_kv_tokens: self.rolling_kv.active_tokens(),
        })
    }
}

#[cfg(feature = "cuda-nvrtc")]
pub mod cuda_real {
    //! Real-weight Blackwell `BF16` / `FP8-Mixed` `CudaGraph` executor for
    //! `GensPI/Motubrain2.0-Nano-Base` (Motus 2.0 Nano, 8.33B, 26-layer 3-stream MoT).
    //!
    //! Executes the Policy P0 Action Expert (`streams.2`: 26 layers, `width=2560`, `20` heads × `128`,
    //! `ffn=6912` ReGLU, `action_in=110 -> action_out=55` Astribot S1 bimanual), bypassing `video_output`
    //! and following the official `manifest.json` quantization policy (`qkv` + `up` in FP8, `projection` + `down` in BF16).

    use crate::weights::{LinearWeight, Mxfp8Weight, SafetensorsArchive, quantize_f32_to_mxfp8_vec32};
    use cudarc::driver::CudaSlice;
    use ert_kernels::CudaKernelContext;
    use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey, TensorError};

    pub const LAYERS: usize = 26;
    pub const HIDDEN: usize = 2560;
    pub const NUM_HEADS: usize = 20;
    pub const HEAD_DIM: usize = 128;
    pub const FFN: usize = 6912;
    pub const IN_DIM: usize = 110;  // 55 noisy action + 55 state/mask
    pub const OUT_DIM: usize = 55;  // Astribot S1 bimanual 55-DoF

    enum MotUpWeight {
        Bf16(CudaSlice<half::bf16>),
        Fp8(crate::weights::Fp8Weight),
        Mxfp8(Mxfp8Weight),
    }

    struct MotActionLayer {
        qkv_w: LinearWeight,              // [7680, 2560]
        proj_w: CudaSlice<half::bf16>,    // [2560, 2560] (BF16 per manifest.json)
        up_w: MotUpWeight,                // [13824, 2560] (BF16 / FP8 / Blackwell MXFP8 VEC32_UE8M0)
        down_w: CudaSlice<half::bf16>,    // [2560, 6912] (BF16 per manifest.json)
    }

    pub struct Motubrain2NanoRealCuda {
        horizon: usize,
        ode_steps: usize,
        in_w: CudaSlice<half::bf16>,
        in_b: CudaSlice<half::bf16>,
        out_w: CudaSlice<half::bf16>,
        out_b: CudaSlice<half::bf16>,
        layers: Vec<MotActionLayer>,
        // Scratch workspace (zero runtime allocations)
        in_f32: CudaSlice<f32>,
        in_bf16: CudaSlice<half::bf16>,
        h: CudaSlice<f32>,
        h_norm: CudaSlice<half::bf16>,
        qkv: CudaSlice<half::bf16>,
        q_hsd: CudaSlice<half::bf16>,
        k_hsd: CudaSlice<half::bf16>,
        v_hsd: CudaSlice<half::bf16>,
        scores: CudaSlice<half::bf16>,
        probs: CudaSlice<half::bf16>,
        attn_hsd: CudaSlice<half::bf16>,
        attn_shd: CudaSlice<half::bf16>,
        proj_out: CudaSlice<half::bf16>,
        mlp_up: CudaSlice<half::bf16>,
        mlp_act: CudaSlice<half::bf16>,
        mlp_out: CudaSlice<half::bf16>,
        vel_bf16: CudaSlice<half::bf16>,
        vel_f32: CudaSlice<f32>,
        out_state: CudaSlice<f32>,
        fp8_scratch: CudaSlice<u8>,
        mxfp8_scales_scratch: CudaSlice<u8>,
        fp8_scale_norm: CudaSlice<f32>,
        fp8_inv_scale_norm: f32,
        graph_pool: CudaGraphPool,
    }

    impl Motubrain2NanoRealCuda {
        pub fn from_safetensors(
            archive: &SafetensorsArchive,
            rt: &CudaRuntime,
            horizon: usize,
            ode_steps: usize,
            use_fp8: bool,
        ) -> Result<Self, String> {
            Self::from_safetensors_mode(archive, rt, horizon, ode_steps, use_fp8, false)
        }

        pub fn from_safetensors_mode(
            archive: &SafetensorsArchive,
            rt: &CudaRuntime,
            horizon: usize,
            ode_steps: usize,
            use_fp8: bool,
            use_mxfp8: bool,
        ) -> Result<Self, String> {
            let s = rt.stream();
            let up_bf16 = |name: &str| -> Result<CudaSlice<half::bf16>, String> {
                archive.upload_bf16(name, rt).map(|(_, d)| d).map_err(|e| format!("{e}"))
            };
            let up_gate_up = |name: &str| -> Result<MotUpWeight, String> {
                if use_mxfp8 {
                    let (shape, vals) = archive.load_f32(name).map_err(|e| format!("{e}"))?;
                    let (rows, k) = (shape[0], shape[1]);
                    let (q, sc) = quantize_f32_to_mxfp8_vec32(&vals, rows, k);
                    let data = s.clone_htod(&q).map_err(|e| format!("htod mxfp8 data: {e}"))?;
                    let scales_ue8m0 = s.clone_htod(&sc).map_err(|e| format!("htod mxfp8 sc: {e}"))?;
                    Ok(MotUpWeight::Mxfp8(Mxfp8Weight { data, scales_ue8m0 }))
                } else if use_fp8 {
                    archive
                        .upload_concat_fp8_e4m3(&[name], rt)
                        .map(MotUpWeight::Fp8)
                        .map_err(|e| format!("{e}"))
                } else {
                    archive
                        .upload_bf16(name, rt)
                        .map(|(_, d)| MotUpWeight::Bf16(d))
                        .map_err(|e| format!("{e}"))
                }
            };

            let in_w = up_bf16("action_input.0.weight")?;
            let in_b = up_bf16("action_input.0.bias")?;
            let out_w = up_bf16("action_output.output.weight")?;
            let out_b = up_bf16("action_output.output.bias")?;

            let mut layers = Vec::with_capacity(LAYERS);
            for l in 0..LAYERS {
                // streams.0 = Video, streams.1 = Action Expert (all 26 blocks), streams.2 = Text.
                // Protect first 2 and last 2 boundary blocks in BF16; middle 22 blocks use Blackwell MXFP8-VEC32 / FP8.
                let p = format!("blocks.{l}.streams.1");
                let is_boundary = l < 2 || l + 2 >= LAYERS;
                let up_w = if is_boundary && (use_mxfp8 || use_fp8) {
                    MotUpWeight::Bf16(up_bf16(&format!("{p}.up.weight"))?)
                } else {
                    up_gate_up(&format!("{p}.up.weight"))?
                };
                layers.push(MotActionLayer {
                    qkv_w: LinearWeight::Bf16(up_bf16(&format!("{p}.qkv.weight"))?),
                    proj_w: up_bf16(&format!("{p}.projection.weight"))?,
                    up_w,
                    down_w: up_bf16(&format!("{p}.down.weight"))?,
                });
            }

            let alloc_f32 = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| format!("alloc f32: {e}"));
            let alloc_bf16 = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| format!("alloc bf16: {e}"));
            let sc_norm = 12.0_f32 / 448.0;

            Ok(Self {
                horizon,
                ode_steps,
                in_w,
                in_b,
                out_w,
                out_b,
                layers,
                in_f32: alloc_f32(horizon * IN_DIM)?,
                in_bf16: alloc_bf16(horizon * IN_DIM)?,
                h: alloc_f32(horizon * HIDDEN)?,
                h_norm: alloc_bf16(horizon * HIDDEN)?,
                qkv: alloc_bf16(horizon * 3 * HIDDEN)?,
                q_hsd: alloc_bf16(NUM_HEADS * horizon * HEAD_DIM)?,
                k_hsd: alloc_bf16(NUM_HEADS * horizon * HEAD_DIM)?,
                v_hsd: alloc_bf16(NUM_HEADS * horizon * HEAD_DIM)?,
                scores: alloc_bf16(NUM_HEADS * horizon * horizon)?,
                probs: alloc_bf16(NUM_HEADS * horizon * horizon)?,
                attn_hsd: alloc_bf16(NUM_HEADS * horizon * HEAD_DIM)?,
                attn_shd: alloc_bf16(horizon * HIDDEN)?,
                proj_out: alloc_bf16(horizon * HIDDEN)?,
                mlp_up: alloc_bf16(horizon * 2 * FFN)?,
                mlp_act: alloc_bf16(horizon * FFN)?,
                mlp_out: alloc_bf16(horizon * HIDDEN)?,
                vel_bf16: alloc_bf16(horizon * OUT_DIM)?,
                vel_f32: alloc_f32(horizon * OUT_DIM)?,
                out_state: alloc_f32(horizon * OUT_DIM)?,
                fp8_scratch: s.alloc_zeros::<u8>(horizon * HIDDEN).map_err(|e| format!("alloc fp8: {e}"))?,
                mxfp8_scales_scratch: s
                    .alloc_zeros::<u8>(CudaRuntime::mxfp8_swizzled_scale_len(horizon, HIDDEN))
                    .map_err(|e| format!("alloc mxfp8 sc: {e}"))?,
                fp8_scale_norm: s.clone_htod(&[sc_norm]).map_err(|e| format!("htod sc_norm: {e}"))?,
                fp8_inv_scale_norm: 1.0 / sc_norm,
                graph_pool: CudaGraphPool::default(),
            })
        }

        fn run_ode_step(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            dt: f32,
        ) -> Result<(), TensorError> {
            let h = self.horizon;
            let scale = 1.0_f32 / (HEAD_DIM as f32).sqrt();
            let map_k = TensorError::CudaDriver;

            kernels.f32_to_bf16_cuda(&self.in_f32, &mut self.in_bf16, h * IN_DIM).map_err(map_k)?;
            rt.linear_bf16(&self.in_bf16, &self.in_w, Some(&self.in_b), &mut self.h_norm, h, IN_DIM, HIDDEN)?;
            kernels.bf16_to_f32_cuda(&self.h_norm, &mut self.h, h * HIDDEN).map_err(map_k)?;

            for l in 0..LAYERS {
                let lw = &self.layers[l];
                match &lw.qkv_w {
                    LinearWeight::Fp8(w) => {
                        kernels
                            .layernorm_no_affine_f32_to_fp8_cuda(&self.h, &mut self.fp8_scratch, h, HIDDEN, 1e-6, self.fp8_inv_scale_norm)
                            .map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &w.data, &w.scale, None, &mut self.qkv, h, HIDDEN, 3 * HIDDEN)?;
                    }
                    LinearWeight::Bf16(w) => {
                        kernels.layernorm_no_affine_f32_to_bf16_cuda(&self.h, &mut self.h_norm, h, HIDDEN, 1e-6).map_err(map_k)?;
                        rt.linear_bf16(&self.h_norm, w, None, &mut self.qkv, h, HIDDEN, 3 * HIDDEN)?;
                    }
                }
                kernels
                    .qkv_split_transpose_bf16_cuda(&self.qkv, &mut self.q_hsd, &mut self.k_hsd, &mut self.v_hsd, h, NUM_HEADS, HEAD_DIM)
                    .map_err(map_k)?;
                rt.bmm_bf16(
                    &self.q_hsd,
                    &self.k_hsd,
                    &mut self.scores,
                    NUM_HEADS,
                    h,
                    HEAD_DIM,
                    h,
                    true,
                    (h * HEAD_DIM) as i64,
                    (h * HEAD_DIM) as i64,
                    (h * h) as i64,
                )?;
                kernels.softmax_causal_scaled_bf16_cuda(&self.scores, &mut self.probs, NUM_HEADS, h, h, scale, false).map_err(map_k)?;
                rt.bmm_bf16(
                    &self.probs,
                    &self.v_hsd,
                    &mut self.attn_hsd,
                    NUM_HEADS,
                    h,
                    h,
                    HEAD_DIM,
                    false,
                    (h * h) as i64,
                    (h * HEAD_DIM) as i64,
                    (h * HEAD_DIM) as i64,
                )?;
                kernels.transpose_hsd_to_shd_bf16_cuda(&self.attn_hsd, &mut self.attn_shd, h, NUM_HEADS, HEAD_DIM).map_err(map_k)?;
                rt.linear_bf16(&self.attn_shd, &lw.proj_w, None, &mut self.proj_out, h, HIDDEN, HIDDEN)?;

                match &lw.up_w {
                    MotUpWeight::Mxfp8(w) => {
                        kernels
                            .add_layernorm_no_affine_f32_to_bf16_cuda(&mut self.h, &self.proj_out, &mut self.h_norm, h, HIDDEN, 1e-6)
                            .map_err(map_k)?;
                        kernels
                            .bf16_to_mxfp8_vec32_cuda(&self.h_norm, &mut self.fp8_scratch, &mut self.mxfp8_scales_scratch, h, HIDDEN)
                            .map_err(map_k)?;
                        rt.linear_mxfp8_vec32(
                            &self.fp8_scratch,
                            &self.mxfp8_scales_scratch,
                            &w.data,
                            &w.scales_ue8m0,
                            None,
                            &mut self.mlp_up,
                            h,
                            HIDDEN,
                            2 * FFN,
                        )?;
                    }
                    MotUpWeight::Fp8(w) => {
                        kernels
                            .add_layernorm_no_affine_f32_to_fp8_cuda(&mut self.h, &self.proj_out, &mut self.fp8_scratch, h, HIDDEN, 1e-6, self.fp8_inv_scale_norm)
                            .map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &w.data, &w.scale, None, &mut self.mlp_up, h, HIDDEN, 2 * FFN)?;
                    }
                    MotUpWeight::Bf16(w) => {
                        kernels
                            .add_layernorm_no_affine_f32_to_bf16_cuda(&mut self.h, &self.proj_out, &mut self.h_norm, h, HIDDEN, 1e-6)
                            .map_err(map_k)?;
                        rt.linear_bf16(&self.h_norm, w, None, &mut self.mlp_up, h, HIDDEN, 2 * FFN)?;
                    }
                }
                kernels.reglu_packed_bf16_fp32acc_cuda(&self.mlp_up, &mut self.mlp_act, h, FFN).map_err(map_k)?;
                rt.linear_bf16(&self.mlp_act, &lw.down_w, None, &mut self.mlp_out, h, FFN, HIDDEN)?;
                kernels.add_bf16_to_f32_inplace_cuda(&mut self.h, &self.mlp_out, h * HIDDEN).map_err(map_k)?;
            }

            kernels.layernorm_no_affine_f32_to_bf16_cuda(&self.h, &mut self.h_norm, h, HIDDEN, 1e-6).map_err(map_k)?;
            rt.linear_bf16(&self.h_norm, &self.out_w, Some(&self.out_b), &mut self.vel_bf16, h, HIDDEN, OUT_DIM)?;
            kernels.bf16_to_f32_cuda(&self.vel_bf16, &mut self.vel_f32, h * OUT_DIM).map_err(map_k)?;
            kernels.add_inplace_fp32_cuda(&mut self.out_state, &self.vel_f32, dt, h * OUT_DIM).map_err(map_k)?;
            Ok(())
        }

        pub fn capture_ode_graph(&mut self, rt: &CudaRuntime, kernels: &CudaKernelContext) -> Result<GraphBucketKey, String> {
            let key = GraphBucketKey {
                prefix_bucket: 0,
                action_horizon: self.horizon,
                ode_steps: self.ode_steps,
            };
            let dt = -1.0 / (self.ode_steps.max(1) as f32);
            for _ in 0..self.ode_steps {
                self.run_ode_step(rt, kernels, dt).map_err(|e| e.to_string())?;
            }
            rt.synchronize().map_err(|e| e.to_string())?;

            let mut pool = std::mem::take(&mut self.graph_pool);
            let res = pool.capture(key, rt.stream(), |_s| {
                for _ in 0..self.ode_steps {
                    self.run_ode_step(rt, kernels, dt)?;
                }
                Ok(())
            });
            self.graph_pool = pool;
            res.map_err(|e| e.to_string())?;
            Ok(key)
        }

        pub fn replay_ode_graph(
            &mut self,
            rt: &CudaRuntime,
            key: &GraphBucketKey,
            init_in: &[f32],
        ) -> Result<Vec<f32>, String> {
            let zeros_out = vec![0.0_f32; self.horizon * OUT_DIM];
            rt.stream().memcpy_htod(init_in, &mut self.in_f32).map_err(|e| e.to_string())?;
            rt.stream().memcpy_htod(&zeros_out, &mut self.out_state).map_err(|e| e.to_string())?;
            self.graph_pool.launch(key).map_err(|e| e.to_string())?;
            rt.synchronize().map_err(|e| e.to_string())?;
            rt.stream().clone_dtoh(&self.out_state).map_err(|e| e.to_string())
        }
    }
}
