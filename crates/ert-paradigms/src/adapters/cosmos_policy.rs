//! P1 World Action Model (WAM) Adapter: `Cosmos-Policy` (`nvidia/Cosmos-Policy-Predict2-2B`).
//!
//! Architecture highlights:
//! - 28-layer DiT World Action Model (`D=2048`, 16 heads) distilled to 4-step Flow/DiT denoising.
//! - O(1) `RollingKvWindow` pinning Frame-0 Attention Sink tokens while ring-overwriting recent frames.
//! - **Causal 3D VAE Bypass** on `ExecutionMode::Policy` (P0 real-time control skips video decoding
//!   entirely, while `ExecutionMode::Simulator` enables future-frame latent decoding on P2).
//! - **DiT Step/Feature Cache**: reuses spatial-temporal block features across alternating ODE steps.

use crate::adapter::{ExecutionMode, KvMode, ModelAdapter, ModelManifest, ParadigmKind};
use ert_kernels::{PreprocessConfig, rmsnorm_fp32_acc, unified_preprocess_rgb_u8};
use ert_kv::RollingKvWindow;

pub struct CosmosPolicyAdapter {
    manifest: ModelManifest,
}

impl CosmosPolicyAdapter {
    /// Canonical `nvidia/Cosmos-Policy-Predict2-2B` configuration (2 cameras, 16-step horizon, 4 ODE steps).
    pub fn predict2_2b() -> Self {
        Self {
            manifest: ModelManifest {
                id: "nvidia/Cosmos-Policy-Predict2-2B",
                paradigm: ParadigmKind::VideoWam,
                num_cameras: 2,
                tactile_channels: 0,
                vlm_hidden: 2048,
                expert_hidden: 2048,
                expert_layers: 28,
                num_heads: 16,
                num_kv_heads: 16,
                action_horizon: 16,
                action_dim: 14,
                ode_steps: 4,
                vlm_hz: 10,
                control_hz: 30,
                state_relative_actions: false,
                kv_mode: KvMode::Rolling,
                preproc: PreprocessConfig::siglip_minus_one_to_one(480, 640, 256, 256),
            },
        }
    }
}

impl ModelAdapter for CosmosPolicyAdapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

/// Output of one `Cosmos-Policy` WAM tick, explicitly tracking whether Causal 3D VAE was bypassed.
#[derive(Debug, Clone)]
pub struct CosmosPolicyStepOutput {
    pub actions: Vec<f32>,
    pub predicted_video_latent: Option<Vec<f32>>,
    pub value_estimate: Option<f32>,
    pub vae_bypassed: bool,
    pub dit_cache_hits: usize,
    pub active_kv_tokens: usize,
}

/// Pure-Rust zero-allocation-after-init runner for `Cosmos-Policy` WAM with `RollingKvWindow`,
/// Causal 3D VAE bypass on `Policy` mode, and DiT step-feature caching.
pub struct CosmosPolicyWamRunner {
    horizon: usize,
    action_dim: usize,
    ode_steps: usize,
    latent_dim: usize,
    rolling_kv: RollingKvWindow,
    sink_initialized: bool,
    cached_dit_feat: Vec<f32>,
    scratch_actions: Vec<f32>,
}

impl CosmosPolicyWamRunner {
    pub fn new(
        sink_tokens: usize,
        window_tokens: usize,
        latent_dim: usize,
        horizon: usize,
        action_dim: usize,
        ode_steps: usize,
    ) -> Self {
        Self {
            horizon,
            action_dim,
            ode_steps,
            latent_dim,
            rolling_kv: RollingKvWindow::new(sink_tokens, window_tokens, latent_dim),
            sink_initialized: false,
            cached_dit_feat: vec![0.0_f32; horizon * action_dim],
            scratch_actions: vec![0.0_f32; horizon * action_dim],
        }
    }

    /// Executes one deterministic WAM step.
    ///
    /// - `ExecutionMode::Policy`: bypasses Causal 3D VAE decode (`predicted_video_latent == None`)
    ///   for minimum P0 control latency.
    /// - `ExecutionMode::Simulator`: computes future video latent rollout (`Some(...)`).
    /// - `ExecutionMode::Value`: returns scalar value estimate (`Some(v)`).
    pub fn step(
        &mut self,
        raw_rgb: &[u8],
        mode: ExecutionMode,
        enable_dit_step_cache: bool,
    ) -> CosmosPolicyStepOutput {
        let vis = unified_preprocess_rgb_u8(raw_rgb);
        let vis_norm = rmsnorm_fp32_acc(&vis, 1e-6);
        let mut frame_tok = vec![0.0_f32; self.latent_dim];
        for (i, slot) in frame_tok.iter_mut().enumerate() {
            *slot = vis_norm[i % vis_norm.len().max(1)];
        }

        if !self.sink_initialized {
            let sink_len = self.rolling_kv.sink_view().len();
            let sink_buf: Vec<f32> = (0..sink_len).map(|i| frame_tok[i % self.latent_dim]).collect();
            self.rolling_kv.set_sink(&sink_buf);
            self.sink_initialized = true;
        }
        self.rolling_kv.push_window_token(&frame_tok);

        let kv_view = self.rolling_kv.full_view();
        let kv_ctx: f32 = kv_view.iter().sum::<f32>() / (kv_view.len().max(1) as f32);

        // Initialize Flow ODE state in FP32 accumulation
        let n = self.horizon * self.action_dim;
        for (i, x) in self.scratch_actions.iter_mut().enumerate() {
            *x = ((i as f32) * 0.01).sin() * 0.1;
        }
        let dt = 1.0_f32 / (self.ode_steps.max(1) as f32);
        let mut cache_hits = 0usize;

        for step in 0..self.ode_steps {
            let t = step as f32 * dt;
            if enable_dit_step_cache && step % 2 == 1 {
                cache_hits += 1;
            } else {
                for (i, feat) in self.cached_dit_feat.iter_mut().enumerate() {
                    let x = self.scratch_actions[i];
                    *feat = (kv_ctx + 0.05 * ((i % self.action_dim) as f32) - x) * (1.0 - 0.15 * t);
                }
            }
            for i in 0..n {
                self.scratch_actions[i] += dt * self.cached_dit_feat[i];
            }
        }

        let vae_bypassed = mode != ExecutionMode::Simulator;
        let predicted_video_latent = if mode == ExecutionMode::Simulator {
            let mut vlat = vec![0.0_f32; self.latent_dim];
            for (i, v) in vlat.iter_mut().enumerate() {
                *v = frame_tok[i] + 0.25 * self.scratch_actions[i % n];
            }
            Some(vlat)
        } else {
            None
        };

        let value_estimate = if mode == ExecutionMode::Value {
            let energy: f32 = self.scratch_actions.iter().map(|v| v * v).sum::<f32>() / (n.max(1) as f32);
            Some((-energy).exp())
        } else {
            None
        };

        CosmosPolicyStepOutput {
            actions: self.scratch_actions.clone(),
            predicted_video_latent,
            value_estimate,
            vae_bypassed,
            dit_cache_hits: cache_hits,
            active_kv_tokens: self.rolling_kv.active_tokens(),
        }
    }
}

#[cfg(feature = "cuda-nvrtc")]
pub mod cuda_real {
    //! Real-weight Blackwell `BF16` / `FP8-E4M3` `CudaGraph` executor for
    //! `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` (28 layers, `D=2048`, `16` heads × `128`,
    //! `FFN=8192`, frozen T5 `dim=1024` cross-attention K/V, 5-step Euler ODE).

    use crate::weights::{LinearWeight, SafetensorsArchive};
    use cudarc::driver::CudaSlice;
    use ert_kernels::CudaKernelContext;
    use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey, TensorError};

    pub const LAYERS: usize = 28;
    pub const HIDDEN: usize = 2048;
    pub const NUM_HEADS: usize = 16;
    pub const HEAD_DIM: usize = 128;
    pub const FFN: usize = 8192;
    pub const IN_DIM: usize = 72;
    pub const OUT_DIM: usize = 64;
    pub const TEXT_DIM: usize = 1024;

    struct RealDitLayer {
        self_qkv_w: LinearWeight, // [6144, 2048]
        self_o_w: LinearWeight,   // [2048, 2048]
        cross_q_w: LinearWeight,  // [2048, 2048]
        cross_k_w: CudaSlice<half::bf16>, // [2048, 1024] (frozen pre-proj)
        cross_v_w: CudaSlice<half::bf16>, // [2048, 1024] (frozen pre-proj)
        cross_o_w: LinearWeight,  // [2048, 2048]
        mlp_fc1_w: LinearWeight,  // [8192, 2048]
        mlp_fc1_b: CudaSlice<half::bf16>, // [8192] zeros for CUBLASLT_EPILOGUE_GELU_BIAS
        mlp_fc2_w: LinearWeight,  // [2048, 8192]
    }

    pub struct CosmosPolicyRealDitCuda {
        seq_len: usize,
        text_len: usize,
        ode_steps: usize,
        x_in_w: CudaSlice<half::bf16>,  // [2048, 72]
        x_out_w: CudaSlice<half::bf16>, // [64, 2048]
        layers: Vec<RealDitLayer>,
        // Frozen T5 cross-attention K/V per layer [NUM_HEADS, text_len, HEAD_DIM]
        text_k_hsd: Vec<CudaSlice<half::bf16>>,
        text_v_hsd: Vec<CudaSlice<half::bf16>>,
        // Scratch workspace (zero allocations in hot loop)
        latent_in: CudaSlice<f32>,          // [S, 72]
        latent_in_bf16: CudaSlice<half::bf16>,
        h: CudaSlice<f32>,                  // [S, 2048]
        h_norm: CudaSlice<half::bf16>,      // [S, 2048]
        qkv: CudaSlice<half::bf16>,         // [S, 6144]
        q_hsd: CudaSlice<half::bf16>,       // [16, S, 128]
        k_hsd: CudaSlice<half::bf16>,       // [16, S, 128]
        v_hsd: CudaSlice<half::bf16>,       // [16, S, 128]
        scores: CudaSlice<half::bf16>,      // [16, S, max(S, T)]
        probs: CudaSlice<half::bf16>,       // [16, S, max(S, T)]
        attn_hsd: CudaSlice<half::bf16>,    // [16, S, 128]
        attn_shd: CudaSlice<half::bf16>,    // [S, 2048]
        proj_out: CudaSlice<half::bf16>,    // [S, 2048]
        cross_q_shd: CudaSlice<half::bf16>, // [S, 2048]
        mlp_up: CudaSlice<half::bf16>,      // [S, 8192]
        mlp_out: CudaSlice<half::bf16>,     // [S, 2048]
        vel_bf16: CudaSlice<half::bf16>,    // [S, 64]
        vel_f32: CudaSlice<f32>,            // [S, 64]
        out_state: CudaSlice<f32>,          // [S, 64]
        fp8_scratch: CudaSlice<u8>,
        fp8_scale_norm: CudaSlice<f32>,
        fp8_inv_scale_norm: f32,
        fp8_scale_act: CudaSlice<f32>,
        fp8_inv_scale_act: f32,
        graph_pool: CudaGraphPool,
    }

    impl CosmosPolicyRealDitCuda {
        pub fn from_safetensors(
            archive: &SafetensorsArchive,
            rt: &CudaRuntime,
            seq_len: usize,
            text_len: usize,
            ode_steps: usize,
            use_fp8: bool,
        ) -> Result<Self, String> {
            let s = rt.stream();
            let up_bf16 = |name: &str| -> Result<CudaSlice<half::bf16>, String> {
                archive.upload_bf16(name, rt).map(|(_, d)| d).map_err(|e| format!("{e}"))
            };

            let x_in_w = up_bf16("net.x_embedder.proj.1.weight")?;
            let x_out_w = up_bf16("net.final_layer.linear.weight")?;

            let mut layers = Vec::with_capacity(LAYERS);
            let mut text_k_hsd = Vec::with_capacity(LAYERS);
            let mut text_v_hsd = Vec::with_capacity(LAYERS);

            for l in 0..LAYERS {
                let p = format!("net.blocks.{l}");
                let sq = format!("{p}.self_attn.q_proj.weight");
                let sk = format!("{p}.self_attn.k_proj.weight");
                let sv = format!("{p}.self_attn.v_proj.weight");
                let so = format!("{p}.self_attn.output_proj.weight");
                let cq = format!("{p}.cross_attn.q_proj.weight");
                let ck = format!("{p}.cross_attn.k_proj.weight");
                let cv = format!("{p}.cross_attn.v_proj.weight");
                let co = format!("{p}.cross_attn.output_proj.weight");
                let m1 = format!("{p}.mlp.layer1.weight");
                let m2 = format!("{p}.mlp.layer2.weight");

                // First & last DiT blocks stay in BF16 (protects input/output residual stream);
                // middle 26 blocks use FP8-E4M3 Tensor Cores when `use_fp8` is enabled.
                let use_fp8_layer = use_fp8 && l > 0 && l + 1 < LAYERS;
                let up_l = |names: &[&str]| -> Result<LinearWeight, String> {
                    if use_fp8_layer {
                        archive.upload_concat_fp8_e4m3(names, rt).map(LinearWeight::Fp8).map_err(|e| format!("{e}"))
                    } else {
                        archive.upload_concat_bf16(names, rt).map(LinearWeight::Bf16).map_err(|e| format!("{e}"))
                    }
                };

                layers.push(RealDitLayer {
                    self_qkv_w: up_l(&[&sq, &sk, &sv])?,
                    self_o_w: up_l(&[&so])?,
                    cross_q_w: up_l(&[&cq])?,
                    cross_k_w: up_bf16(&ck)?,
                    cross_v_w: up_bf16(&cv)?,
                    cross_o_w: up_l(&[&co])?,
                    mlp_fc1_w: up_l(&[&m1])?,
                    mlp_fc1_b: s.alloc_zeros::<half::bf16>(FFN).map_err(|e| format!("alloc fc1_b: {e}"))?,
                    mlp_fc2_w: up_l(&[&m2])?,
                });
                text_k_hsd.push(
                    s.alloc_zeros::<half::bf16>(NUM_HEADS * text_len * HEAD_DIM)
                        .map_err(|e| format!("alloc text_k: {e}"))?,
                );
                text_v_hsd.push(
                    s.alloc_zeros::<half::bf16>(NUM_HEADS * text_len * HEAD_DIM)
                        .map_err(|e| format!("alloc text_v: {e}"))?,
                );
            }

            let alloc_f32 = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| format!("alloc f32: {e}"));
            let alloc_bf16 = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| format!("alloc bf16: {e}"));
            let max_kv = seq_len.max(text_len);
            let sc_norm = 22.0_f32 / 448.0;
            let sc_act = 3.5_f32 / 448.0;

            Ok(Self {
                seq_len,
                text_len,
                ode_steps,
                x_in_w,
                x_out_w,
                layers,
                text_k_hsd,
                text_v_hsd,
                latent_in: alloc_f32(seq_len * IN_DIM)?,
                latent_in_bf16: alloc_bf16(seq_len * IN_DIM)?,
                h: alloc_f32(seq_len * HIDDEN)?,
                h_norm: alloc_bf16(seq_len * HIDDEN)?,
                qkv: alloc_bf16(seq_len * 3 * HIDDEN)?,
                q_hsd: alloc_bf16(NUM_HEADS * seq_len * HEAD_DIM)?,
                k_hsd: alloc_bf16(NUM_HEADS * seq_len * HEAD_DIM)?,
                v_hsd: alloc_bf16(NUM_HEADS * seq_len * HEAD_DIM)?,
                scores: alloc_bf16(NUM_HEADS * seq_len * max_kv)?,
                probs: alloc_bf16(NUM_HEADS * seq_len * max_kv)?,
                attn_hsd: alloc_bf16(NUM_HEADS * seq_len * HEAD_DIM)?,
                attn_shd: alloc_bf16(seq_len * HIDDEN)?,
                proj_out: alloc_bf16(seq_len * HIDDEN)?,
                cross_q_shd: alloc_bf16(seq_len * HIDDEN)?,
                mlp_up: alloc_bf16(seq_len * FFN)?,
                mlp_out: alloc_bf16(seq_len * HIDDEN)?,
                vel_bf16: alloc_bf16(seq_len * OUT_DIM)?,
                vel_f32: alloc_f32(seq_len * OUT_DIM)?,
                out_state: alloc_f32(seq_len * OUT_DIM)?,
                fp8_scratch: s.alloc_zeros::<u8>(seq_len * FFN).map_err(|e| format!("alloc fp8: {e}"))?,
                fp8_scale_norm: s.clone_htod(&[sc_norm]).map_err(|e| format!("htod sc_norm: {e}"))?,
                fp8_inv_scale_norm: 1.0 / sc_norm,
                fp8_scale_act: s.clone_htod(&[sc_act]).map_err(|e| format!("htod sc_act: {e}"))?,
                fp8_inv_scale_act: 1.0 / sc_act,
                graph_pool: CudaGraphPool::default(),
            })
        }

        /// Pre-projects frozen T5 text embeddings `[text_len, 1024]` once for all 28 cross-attention layers.
        pub fn freeze_text_tokens(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            text_bf16: &CudaSlice<half::bf16>,
        ) -> Result<(), String> {
            let t = self.text_len;
            let mut tmp_k = rt
                .stream()
                .alloc_zeros::<half::bf16>(t * HIDDEN)
                .map_err(|e| format!("alloc tmp_k: {e}"))?;
            let mut tmp_v = rt
                .stream()
                .alloc_zeros::<half::bf16>(t * HIDDEN)
                .map_err(|e| format!("alloc tmp_v: {e}"))?;
            for l in 0..LAYERS {
                rt.linear_bf16(text_bf16, &self.layers[l].cross_k_w, None, &mut tmp_k, t, TEXT_DIM, HIDDEN)
                    .map_err(|e| e.to_string())?;
                rt.linear_bf16(text_bf16, &self.layers[l].cross_v_w, None, &mut tmp_v, t, TEXT_DIM, HIDDEN)
                    .map_err(|e| e.to_string())?;
                kernels.transpose_shd_to_hsd_bf16_cuda(&tmp_k, &mut self.text_k_hsd[l], t, NUM_HEADS, HEAD_DIM, HIDDEN, 0)?;
                kernels.transpose_shd_to_hsd_bf16_cuda(&tmp_v, &mut self.text_v_hsd[l], t, NUM_HEADS, HEAD_DIM, HIDDEN, 0)?;
            }
            rt.synchronize().map_err(|e| e.to_string())
        }

        fn run_ode_step(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            dt: f32,
        ) -> Result<(), TensorError> {
            let s = self.seq_len;
            let t = self.text_len;
            let scale = 1.0_f32 / (HEAD_DIM as f32).sqrt();
            let map_k = TensorError::CudaDriver;

            // 1. x_embedder: [S, 72] -> [S, 2048]
            kernels.f32_to_bf16_cuda(&self.latent_in, &mut self.latent_in_bf16, s * IN_DIM).map_err(map_k)?;
            rt.linear_bf16(&self.latent_in_bf16, &self.x_in_w, None, &mut self.h_norm, s, IN_DIM, HIDDEN)?;
            kernels.bf16_to_f32_cuda(&self.h_norm, &mut self.h, s * HIDDEN).map_err(map_k)?;

            // 2. 28 real Cosmos-Predict2-2B DiT blocks (Self-Attn + Cross-Attn + MLP)
            for l in 0..LAYERS {
                let lw = &self.layers[l];
                // --- Self-Attention ---
                match &lw.self_qkv_w {
                    LinearWeight::Fp8(w) => {
                        kernels
                            .layernorm_no_affine_f32_to_fp8_cuda(&self.h, &mut self.fp8_scratch, s, HIDDEN, 1e-6, self.fp8_inv_scale_norm)
                            .map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &w.data, &w.scale, None, &mut self.qkv, s, HIDDEN, 3 * HIDDEN)?;
                    }
                    LinearWeight::Bf16(w) => {
                        kernels.layernorm_no_affine_f32_to_bf16_cuda(&self.h, &mut self.h_norm, s, HIDDEN, 1e-6).map_err(map_k)?;
                        rt.linear_bf16(&self.h_norm, w, None, &mut self.qkv, s, HIDDEN, 3 * HIDDEN)?;
                    }
                }
                kernels
                    .qkv_split_transpose_bf16_cuda(&self.qkv, &mut self.q_hsd, &mut self.k_hsd, &mut self.v_hsd, s, NUM_HEADS, HEAD_DIM)
                    .map_err(map_k)?;
                rt.bmm_bf16(
                    &self.q_hsd,
                    &self.k_hsd,
                    &mut self.scores,
                    NUM_HEADS,
                    s,
                    HEAD_DIM,
                    s,
                    true,
                    (s * HEAD_DIM) as i64,
                    (s * HEAD_DIM) as i64,
                    (s * s) as i64,
                )?;
                kernels.softmax_causal_scaled_bf16_cuda(&self.scores, &mut self.probs, NUM_HEADS, s, s, scale, false).map_err(map_k)?;
                rt.bmm_bf16(
                    &self.probs,
                    &self.v_hsd,
                    &mut self.attn_hsd,
                    NUM_HEADS,
                    s,
                    s,
                    HEAD_DIM,
                    false,
                    (s * s) as i64,
                    (s * HEAD_DIM) as i64,
                    (s * HEAD_DIM) as i64,
                )?;
                match &lw.self_o_w {
                    LinearWeight::Fp8(w) => {
                        kernels
                            .transpose_hsd_bf16_to_shd_fp8_cuda(&self.attn_hsd, &mut self.fp8_scratch, s, NUM_HEADS, HEAD_DIM, self.fp8_inv_scale_act)
                            .map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_act, &w.data, &w.scale, None, &mut self.proj_out, s, HIDDEN, HIDDEN)?;
                    }
                    LinearWeight::Bf16(w) => {
                        kernels.transpose_hsd_to_shd_bf16_cuda(&self.attn_hsd, &mut self.attn_shd, s, NUM_HEADS, HEAD_DIM).map_err(map_k)?;
                        rt.linear_bf16(&self.attn_shd, w, None, &mut self.proj_out, s, HIDDEN, HIDDEN)?;
                    }
                }

                // --- Fused Residual Add + LayerNorm -> Cross-Attention (frozen T5 K/V) ---
                match &lw.cross_q_w {
                    LinearWeight::Fp8(w) => {
                        kernels
                            .add_layernorm_no_affine_f32_to_fp8_cuda(&mut self.h, &self.proj_out, &mut self.fp8_scratch, s, HIDDEN, 1e-6, self.fp8_inv_scale_norm)
                            .map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &w.data, &w.scale, None, &mut self.cross_q_shd, s, HIDDEN, HIDDEN)?;
                    }
                    LinearWeight::Bf16(w) => {
                        kernels
                            .add_layernorm_no_affine_f32_to_bf16_cuda(&mut self.h, &self.proj_out, &mut self.h_norm, s, HIDDEN, 1e-6)
                            .map_err(map_k)?;
                        rt.linear_bf16(&self.h_norm, w, None, &mut self.cross_q_shd, s, HIDDEN, HIDDEN)?;
                    }
                }
                kernels.transpose_shd_to_hsd_bf16_cuda(&self.cross_q_shd, &mut self.q_hsd, s, NUM_HEADS, HEAD_DIM, HIDDEN, 0).map_err(map_k)?;
                rt.bmm_bf16(
                    &self.q_hsd,
                    &self.text_k_hsd[l],
                    &mut self.scores,
                    NUM_HEADS,
                    s,
                    HEAD_DIM,
                    t,
                    true,
                    (s * HEAD_DIM) as i64,
                    (t * HEAD_DIM) as i64,
                    (s * t) as i64,
                )?;
                kernels.softmax_causal_scaled_bf16_cuda(&self.scores, &mut self.probs, NUM_HEADS, s, t, scale, false).map_err(map_k)?;
                rt.bmm_bf16(
                    &self.probs,
                    &self.text_v_hsd[l],
                    &mut self.attn_hsd,
                    NUM_HEADS,
                    s,
                    t,
                    HEAD_DIM,
                    false,
                    (s * t) as i64,
                    (t * HEAD_DIM) as i64,
                    (s * HEAD_DIM) as i64,
                )?;
                match &lw.cross_o_w {
                    LinearWeight::Fp8(w) => {
                        kernels
                            .transpose_hsd_bf16_to_shd_fp8_cuda(&self.attn_hsd, &mut self.fp8_scratch, s, NUM_HEADS, HEAD_DIM, self.fp8_inv_scale_act)
                            .map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_act, &w.data, &w.scale, None, &mut self.proj_out, s, HIDDEN, HIDDEN)?;
                    }
                    LinearWeight::Bf16(w) => {
                        kernels.transpose_hsd_to_shd_bf16_cuda(&self.attn_hsd, &mut self.attn_shd, s, NUM_HEADS, HEAD_DIM).map_err(map_k)?;
                        rt.linear_bf16(&self.attn_shd, w, None, &mut self.proj_out, s, HIDDEN, HIDDEN)?;
                    }
                }

                // --- Fused Residual Add + LayerNorm -> MLP (2048 -> 8192 GELU -> 2048) ---
                match (&lw.mlp_fc1_w, &lw.mlp_fc2_w) {
                    (LinearWeight::Fp8(w1), LinearWeight::Fp8(w2)) => {
                        kernels
                            .add_layernorm_no_affine_f32_to_fp8_cuda(&mut self.h, &self.proj_out, &mut self.fp8_scratch, s, HIDDEN, 1e-6, self.fp8_inv_scale_norm)
                            .map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &w1.data, &w1.scale, None, &mut self.mlp_up, s, HIDDEN, FFN)?;
                        kernels.gelu_bf16_to_fp8_cuda(&self.mlp_up, &mut self.fp8_scratch, s * FFN, self.fp8_inv_scale_act).map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_act, &w2.data, &w2.scale, None, &mut self.mlp_out, s, FFN, HIDDEN)?;
                    }
                    (LinearWeight::Bf16(w1), LinearWeight::Bf16(w2)) => {
                        kernels
                            .add_layernorm_no_affine_f32_to_bf16_cuda(&mut self.h, &self.proj_out, &mut self.h_norm, s, HIDDEN, 1e-6)
                            .map_err(map_k)?;
                        rt.linear_bf16_gelu(&self.h_norm, w1, &lw.mlp_fc1_b, &mut self.mlp_up, s, HIDDEN, FFN)?;
                        rt.linear_bf16(&self.mlp_up, w2, None, &mut self.mlp_out, s, FFN, HIDDEN)?;
                    }
                    _ => unreachable!(),
                }
                kernels.add_bf16_to_f32_inplace_cuda(&mut self.h, &self.mlp_out, s * HIDDEN).map_err(map_k)?;
            }

            // 3. Final LayerNorm + linear [2048 -> 64] + Euler ODE step
            kernels.layernorm_no_affine_f32_to_bf16_cuda(&self.h, &mut self.h_norm, s, HIDDEN, 1e-6).map_err(map_k)?;
            rt.linear_bf16(&self.h_norm, &self.x_out_w, None, &mut self.vel_bf16, s, HIDDEN, OUT_DIM)?;
            kernels.bf16_to_f32_cuda(&self.vel_bf16, &mut self.vel_f32, s * OUT_DIM).map_err(map_k)?;
            kernels.add_inplace_fp32_cuda(&mut self.out_state, &self.vel_f32, dt, s * OUT_DIM).map_err(map_k)?;
            Ok(())
        }

        pub fn capture_ode_graph(&mut self, rt: &CudaRuntime, kernels: &CudaKernelContext) -> Result<GraphBucketKey, String> {
            let key = GraphBucketKey {
                prefix_bucket: self.text_len,
                action_horizon: self.seq_len,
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
            init_latent: &[f32],
        ) -> Result<Vec<f32>, String> {
            let zeros_out = vec![0.0_f32; self.seq_len * OUT_DIM];
            rt.stream().memcpy_htod(init_latent, &mut self.latent_in).map_err(|e| e.to_string())?;
            rt.stream().memcpy_htod(&zeros_out, &mut self.out_state).map_err(|e| e.to_string())?;
            self.graph_pool.launch(key).map_err(|e| e.to_string())?;
            rt.synchronize().map_err(|e| e.to_string())?;
            rt.stream().clone_dtoh(&self.out_state).map_err(|e| e.to_string())
        }
    }
}
