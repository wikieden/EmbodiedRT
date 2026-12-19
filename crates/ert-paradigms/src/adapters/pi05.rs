//! P0 (3rd) Adapter: Physical Intelligence `pi0.5` (`openpi` / `lerobot/pi0_base`, ~3B).
//! Architecture: PaliGemma VLM (SigLIP + Gemma 2B, subtask reasoning) +
//! 0.3B Joint-Attention Flow Action Expert (`FrozenKvWorkspace` + 10-step Euler ODE + RTC).

use ert_kernels::PreprocessConfig;

use crate::adapter::{KvMode, ModelAdapter, ModelManifest, ParadigmKind};

pub struct Pi05Adapter {
    manifest: ModelManifest,
}

impl Pi05Adapter {
    /// Canonical `pi0.5` / `openpi` manifest.
    pub fn base_3b() -> Self {
        Self {
            manifest: ModelManifest {
                id: "openpi/pi0.5-base",
                paradigm: ParadigmKind::FlowActionExpert,
                num_cameras: 3,
                tactile_channels: 0,
                vlm_hidden: 2048,
                expert_hidden: 1024,
                expert_layers: 18,
                num_heads: 8,
                num_kv_heads: 1,
                action_horizon: 50,
                action_dim: 32,
                ode_steps: 10,
                vlm_hz: 20,
                control_hz: 50,
                state_relative_actions: false,
                kv_mode: KvMode::Frozen,
                preproc: PreprocessConfig::siglip_minus_one_to_one(480, 640, 224, 224),
            },
        }
    }
}

impl ModelAdapter for Pi05Adapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

/// Real `lerobot/pi05_base` 18-layer Gemma-300M Joint-Attention Flow Action Expert on CUDA
/// (`CudaBlasLT` BF16 Tensor Cores + pre-folded AdaRMSNorm + `sdpa_flash_d256` + single `CudaGraph`).
#[cfg(feature = "cuda-nvrtc")]
pub mod cuda_expert {
    use cudarc::driver::CudaSlice;
    use ert_kernels::CudaKernelContext;
    use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey, TensorError};

    use crate::weights::{LinearWeight, SafetensorsArchive};

    pub const LAYERS: usize = 18;
    pub const HIDDEN: usize = 1024;
    pub const NUM_HEADS: usize = 8;
    pub const NUM_KV_HEADS: usize = 1;
    pub const HEAD_DIM: usize = 256;
    pub const Q_DIM: usize = NUM_HEADS * HEAD_DIM; // 2048
    pub const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 256
    pub const FFN: usize = 4096;
    pub const ACTION_DIM: usize = 32;
    pub const ROPE_THETA: f32 = 10_000.0;
    pub const RMS_EPS: f32 = 1e-6;

    fn linear_cpu_f32(x: &[f32], w: &[f32], b: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; out_dim];
        for o in 0..out_dim {
            let mut acc = b[o];
            let row = &w[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
        out
    }

    fn silu_vec(v: &mut [f32]) {
        for x in v.iter_mut() {
            *x = *x / (1.0 + (-*x).exp());
        }
    }

    /// Sinusoidal time embedding matching `openpi` / `lerobot` `create_sinusoidal_pos_embedding`.
    fn time_sinusoidal_emb(t: f32, dim: usize, min_period: f32, max_period: f32) -> Vec<f32> {
        let half = dim / 2;
        let mut out = vec![0.0f32; dim];
        for i in 0..half {
            let frac = (i as f32) / ((half - 1) as f32);
            let period = min_period * (max_period / min_period).powf(frac);
            let angle = t * (2.0 * std::f32::consts::PI / period);
            out[i] = angle.sin();
            out[half + i] = angle.cos();
        }
        out
    }

    pub const QKV_DIM: usize = Q_DIM + 2 * KV_DIM; // 2560

    struct ExpertLayerWeights {
        qkv_w: LinearWeight,     // [2560, 1024] fused [q; k; v]
        o_w: LinearWeight,       // [1024, 2048]
        gate_up_w: LinearWeight, // [8192, 1024] fused [gate; up]
        down_w: LinearWeight,    // [1024, 4096]
    }

    struct StepModulations {
        in_mods: Vec<CudaSlice<f32>>,   // 18 x [3072]
        post_mods: Vec<CudaSlice<f32>>, // 18 x [3072]
        final_mod: CudaSlice<f32>,      // [3072]
    }

    /// Pre-allocated GPU workspace & weights for `lerobot/pi05_base` 18-layer Action Expert.
    pub struct Pi05ExpertCuda {
        pub horizon: usize,
        pub prefix_len: usize,
        pub ode_steps: usize,
        action_in_w: CudaSlice<half::bf16>,  // [1024, 32]
        action_in_b: CudaSlice<half::bf16>,  // [1024]
        action_out_w: CudaSlice<half::bf16>, // [32, 1024]
        action_out_b: CudaSlice<half::bf16>, // [32]
        layers: Vec<ExpertLayerWeights>,
        step_mods: Vec<StepModulations>,
        // Frozen VLM prefix + expert suffix joint KV buffers per layer:
        // k_joint_bf16: [prefix_len + horizon, 256]
        // v_joint_t_bf16: [256, prefix_len + horizon] (transposed for direct Tensor-Core P @ V)
        k_joint_bf16: Vec<CudaSlice<half::bf16>>,
        v_joint_t_bf16: Vec<CudaSlice<half::bf16>>,
        // Scratch buffers (zero allocation during ODE)
        actions: CudaSlice<f32>,             // [H, 32]
        actions_bf16: CudaSlice<half::bf16>, // [H, 32]
        x: CudaSlice<f32>,                   // [H, 1024]
        x_norm_bf16: CudaSlice<half::bf16>,  // [H, 1024]
        qkv_bf16: CudaSlice<half::bf16>,     // [H, 2560] fused QKV
        q_bf16: CudaSlice<half::bf16>,       // [H, 2048] == [H*8, 256]
        v_pref_bf16: CudaSlice<half::bf16>,  // [prefix_len, 256] temp for loading frozen V
        scores_bf16: CudaSlice<half::bf16>,  // [H*8, prefix_len + H]
        probs_bf16: CudaSlice<half::bf16>,   // [H*8, prefix_len + H]
        attn_bf16: CudaSlice<half::bf16>,    // [H*8, 256] == [H, 2048]
        o_bf16: CudaSlice<half::bf16>,       // [H, 1024]
        mlp_gate_up: CudaSlice<half::bf16>,  // [H, 8192] fused Gate+Up
        mlp_act: CudaSlice<half::bf16>,      // [H, 4096]
        mlp_out: CudaSlice<half::bf16>,      // [H, 1024]
        vel_bf16: CudaSlice<half::bf16>,     // [H, 32]
        vel_f32: CudaSlice<f32>,             // [H, 32]
        use_fp8: bool,
        fp8_scratch: CudaSlice<u8>,          // [H * FFN]
        fp8_scale_norm: CudaSlice<f32>,      // [1]
        graph_pool: CudaGraphPool,
    }

    impl Pi05ExpertCuda {
        /// Loads all 18 real `gemma_expert` layers in BF16 (default).
        pub fn from_safetensors(
            archive: &SafetensorsArchive,
            rt: &CudaRuntime,
            horizon: usize,
            prefix_len: usize,
            ode_steps: usize,
        ) -> Result<Self, String> {
            Self::from_safetensors_with_precision(archive, rt, horizon, prefix_len, ode_steps, false)
        }

        /// Loads all 18 real `gemma_expert` layers in BF16 or Blackwell FP8 E4M3 (`use_fp8 = true`),
        /// keeping `action_in/out_proj`, `AdaRMSNorm`, `RoPE`, `Softmax`, and `GeGLU` in FP32/BF16.
        pub fn from_safetensors_with_precision(
            archive: &SafetensorsArchive,
            rt: &CudaRuntime,
            horizon: usize,
            prefix_len: usize,
            ode_steps: usize,
            use_fp8: bool,
        ) -> Result<Self, String> {
            let stream = rt.stream();
            let up_bf16 = |name: &str| -> Result<CudaSlice<half::bf16>, String> {
                archive.upload_bf16(name, rt).map(|(_, d)| d).map_err(|e| format!("{e}"))
            };
            let up_lin = |names: &[&str]| -> Result<LinearWeight, String> {
                if use_fp8 {
                    archive
                        .upload_concat_fp8_e4m3(names, rt)
                        .map(LinearWeight::Fp8)
                        .map_err(|e| format!("{e}"))
                } else {
                    archive
                        .upload_concat_bf16(names, rt)
                        .map(LinearWeight::Bf16)
                        .map_err(|e| format!("{e}"))
                }
            };
            let load_vec = |name: &str| -> Result<Vec<f32>, String> {
                archive.load_f32(name).map(|(_, v)| v).map_err(|e| format!("{e}"))
            };
            let action_in_w = up_bf16("action_in_proj.weight")?;
            let action_in_b = up_bf16("action_in_proj.bias")?;
            let action_out_w = up_bf16("action_out_proj.weight")?;
            let action_out_b = up_bf16("action_out_proj.bias")?;

            // Load time_mlp on CPU to constant-fold adarms_cond[step] for each fixed ODE step.
            let t_in_w = load_vec("time_mlp_in.weight")?;
            let t_in_b = load_vec("time_mlp_in.bias")?;
            let t_out_w = load_vec("time_mlp_out.weight")?;
            let t_out_b = load_vec("time_mlp_out.bias")?;

            let mut step_conds = Vec::with_capacity(ode_steps);
            for s in 0..ode_steps {
                let t = 1.0 - (s as f32) / (ode_steps as f32);
                let sin_e = time_sinusoidal_emb(t, HIDDEN, 4e-3, 4.0);
                let mut h = linear_cpu_f32(&sin_e, &t_in_w, &t_in_b, HIDDEN, HIDDEN);
                silu_vec(&mut h);
                let mut cond = linear_cpu_f32(&h, &t_out_w, &t_out_b, HIDDEN, HIDDEN);
                silu_vec(&mut cond);
                step_conds.push(cond);
            }

            let mut layers = Vec::with_capacity(LAYERS);
            let mut in_norm_wb = Vec::with_capacity(LAYERS);
            let mut post_norm_wb = Vec::with_capacity(LAYERS);

            for l in 0..LAYERS {
                let p = format!("paligemma_with_expert.gemma_expert.model.layers.{l}");
                let qk = format!("{p}.self_attn.q_proj.weight");
                let kk = format!("{p}.self_attn.k_proj.weight");
                let vk = format!("{p}.self_attn.v_proj.weight");
                let ok = format!("{p}.self_attn.o_proj.weight");
                let gk = format!("{p}.mlp.gate_proj.weight");
                let uk = format!("{p}.mlp.up_proj.weight");
                let dk = format!("{p}.mlp.down_proj.weight");
                layers.push(ExpertLayerWeights {
                    qkv_w: up_lin(&[&qk, &kk, &vk])?,
                    o_w: up_lin(&[&ok])?,
                    gate_up_w: up_lin(&[&gk, &uk])?,
                    // Keep GeGLU down_proj in BF16 (protects Gemma outlier channels across 180 layers!).
                    down_w: LinearWeight::Bf16(up_bf16(&dk)?),
                });
                in_norm_wb.push((
                    load_vec(&format!("{p}.input_layernorm.dense.weight"))?,
                    load_vec(&format!("{p}.input_layernorm.dense.bias"))?,
                ));
                post_norm_wb.push((
                    load_vec(&format!("{p}.post_attention_layernorm.dense.weight"))?,
                    load_vec(&format!("{p}.post_attention_layernorm.dense.bias"))?,
                ));
            }

            let final_norm_w = load_vec("paligemma_with_expert.gemma_expert.model.norm.dense.weight")?;
            let final_norm_b = load_vec("paligemma_with_expert.gemma_expert.model.norm.dense.bias")?;

            let mut step_mods = Vec::with_capacity(ode_steps);
            for cond in &step_conds {
                let mut in_mods = Vec::with_capacity(LAYERS);
                let mut post_mods = Vec::with_capacity(LAYERS);
                for l in 0..LAYERS {
                    let im = linear_cpu_f32(cond, &in_norm_wb[l].0, &in_norm_wb[l].1, 3 * HIDDEN, HIDDEN);
                    let pm = linear_cpu_f32(cond, &post_norm_wb[l].0, &post_norm_wb[l].1, 3 * HIDDEN, HIDDEN);
                    in_mods.push(stream.clone_htod(&im).map_err(|e| format!("htod in_mod: {e}"))?);
                    post_mods.push(stream.clone_htod(&pm).map_err(|e| format!("htod post_mod: {e}"))?);
                }
                let fm = linear_cpu_f32(cond, &final_norm_w, &final_norm_b, 3 * HIDDEN, HIDDEN);
                let final_mod = stream.clone_htod(&fm).map_err(|e| format!("htod final_mod: {e}"))?;
                step_mods.push(StepModulations { in_mods, post_mods, final_mod });
            }

            let total_k = (prefix_len + horizon) * KV_DIM;
            let mut k_joint_bf16 = Vec::with_capacity(LAYERS);
            let mut v_joint_t_bf16 = Vec::with_capacity(LAYERS);
            for _ in 0..LAYERS {
                k_joint_bf16.push(stream.alloc_zeros::<half::bf16>(total_k).map_err(|e| format!("alloc k_joint: {e}"))?);
                v_joint_t_bf16.push(stream.alloc_zeros::<half::bf16>(total_k).map_err(|e| format!("alloc v_joint_t: {e}"))?);
            }

            let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n).map_err(|e| format!("alloc f32({n}): {e}"));
            let alloc_bf16 = |n: usize| stream.alloc_zeros::<half::bf16>(n).map_err(|e| format!("alloc bf16({n}): {e}"));

            Ok(Self {
                horizon,
                prefix_len,
                ode_steps,
                action_in_w,
                action_in_b,
                action_out_w,
                action_out_b,
                layers,
                step_mods,
                k_joint_bf16,
                v_joint_t_bf16,
                actions: alloc_f32(horizon * ACTION_DIM)?,
                actions_bf16: alloc_bf16(horizon * ACTION_DIM)?,
                x: alloc_f32(horizon * HIDDEN)?,
                x_norm_bf16: alloc_bf16(horizon * HIDDEN)?,
                qkv_bf16: alloc_bf16(horizon * QKV_DIM)?,
                q_bf16: alloc_bf16(horizon * Q_DIM)?,
                v_pref_bf16: alloc_bf16(prefix_len * KV_DIM)?,
                scores_bf16: alloc_bf16(horizon * NUM_HEADS * (prefix_len + horizon))?,
                probs_bf16: alloc_bf16(horizon * NUM_HEADS * (prefix_len + horizon))?,
                attn_bf16: alloc_bf16(horizon * Q_DIM)?,
                o_bf16: alloc_bf16(horizon * HIDDEN)?,
                mlp_gate_up: alloc_bf16(horizon * 2 * FFN)?,
                mlp_act: alloc_bf16(horizon * FFN)?,
                mlp_out: alloc_bf16(horizon * HIDDEN)?,
                vel_bf16: alloc_bf16(horizon * ACTION_DIM)?,
                vel_f32: alloc_f32(horizon * ACTION_DIM)?,
                use_fp8,
                fp8_scratch: stream.alloc_zeros::<u8>(horizon * FFN).map_err(|e| format!("alloc fp8: {e}"))?,
                fp8_scale_norm: stream.clone_htod(&[64.0_f32 / 448.0]).map_err(|e| format!("htod sc: {e}"))?,
                graph_pool: CudaGraphPool::new(),
            })
        }

        /// Loads pre-computed frozen PaliGemma VLM KV prefix (`[prefix_len, 256]` per layer)
        /// into the prefix region of `k_joint_bf16` and `v_joint_t_bf16`.
        pub fn load_frozen_vlm_kv(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            prefix_k_layers: &[CudaSlice<f32>],
            prefix_v_layers: &[CudaSlice<f32>],
        ) -> Result<(), String> {
            assert_eq!(prefix_k_layers.len(), LAYERS);
            assert_eq!(prefix_v_layers.len(), LAYERS);
            let n = self.prefix_len * KV_DIM;
            let seq_k = self.prefix_len + self.horizon;
            for l in 0..LAYERS {
                kernels.f32_to_bf16_offset_cuda(&prefix_k_layers[l], &mut self.k_joint_bf16[l], 0, n)?;
                kernels.f32_to_bf16_cuda(&prefix_v_layers[l], &mut self.v_pref_bf16, n)?;
                kernels.transpose_write_bf16_cols_cuda(
                    &self.v_pref_bf16,
                    &mut self.v_joint_t_bf16[l],
                    self.prefix_len,
                    KV_DIM,
                    seq_k,
                    0,
                )?;
            }
            rt.synchronize().map_err(|e| e.to_string())
        }

        /// Executes one Euler Flow-Matching ODE step (`step_idx in 0..ode_steps`) across all 18 layers.
        fn run_ode_step(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            step_idx: usize,
            dt: f32,
        ) -> Result<(), TensorError> {
            let h = self.horizon;
            let seq_k = self.prefix_len + h;
            let map_k = TensorError::CudaDriver;

            // 1. action_in_proj: [H, 32] -> [H, 1024]
            kernels.f32_to_bf16_cuda(&self.actions, &mut self.actions_bf16, h * ACTION_DIM).map_err(map_k)?;
            rt.linear_bf16(
                &self.actions_bf16,
                &self.action_in_w,
                Some(&self.action_in_b),
                &mut self.x_norm_bf16,
                h,
                ACTION_DIM,
                HIDDEN,
            )?;
            kernels.bf16_to_f32_cuda(&self.x_norm_bf16, &mut self.x, h * HIDDEN).map_err(map_k)?;

            // 2. 18-layer Gemma-300M Joint-Attention Transformer with AdaRMSNorm + Fused QKV/GateUp
            for l in 0..LAYERS {
                let lw = &self.layers[l];
                let in_mod = &self.step_mods[step_idx].in_mods[l];
                let post_mod = &self.step_mods[step_idx].post_mods[l];

                if self.use_fp8 {
                    kernels.adarms_norm_f32_to_fp8_cuda(&self.x, in_mod, &mut self.fp8_scratch, h, HIDDEN, RMS_EPS, 7.0).map_err(map_k)?;
                    let LinearWeight::Fp8(w) = &lw.qkv_w else { unreachable!() };
                    rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &w.data, &w.scale, None, &mut self.qkv_bf16, h, HIDDEN, QKV_DIM)?;
                } else {
                    kernels.adarms_norm_f32_to_bf16_cuda(&self.x, in_mod, &mut self.x_norm_bf16, h, HIDDEN, RMS_EPS).map_err(map_k)?;
                    let LinearWeight::Bf16(w) = &lw.qkv_w else { unreachable!() };
                    rt.linear_bf16(&self.x_norm_bf16, w, None, &mut self.qkv_bf16, h, HIDDEN, QKV_DIM)?;
                }
                kernels.qkv_split_rope_mqa_bf16_cuda(
                    &self.qkv_bf16,
                    &mut self.q_bf16,
                    &mut self.k_joint_bf16[l],
                    &mut self.v_joint_t_bf16[l],
                    h,
                    NUM_HEADS,
                    HEAD_DIM,
                    self.prefix_len,
                    ROPE_THETA,
                ).map_err(map_k)?;

                let m_q = h * NUM_HEADS;
                rt.linear_bf16(&self.q_bf16, &self.k_joint_bf16[l], None, &mut self.scores_bf16, m_q, HEAD_DIM, seq_k)?;
                kernels.softmax_scaled_bf16_fp32acc_cuda(
                    &self.scores_bf16,
                    &mut self.probs_bf16,
                    m_q,
                    seq_k,
                    1.0 / (HEAD_DIM as f32).sqrt(),
                ).map_err(map_k)?;
                rt.linear_bf16(&self.probs_bf16, &self.v_joint_t_bf16[l], None, &mut self.attn_bf16, m_q, seq_k, HEAD_DIM)?;
                match &lw.o_w {
                    LinearWeight::Bf16(w) => rt.linear_bf16(&self.attn_bf16, w, None, &mut self.o_bf16, h, Q_DIM, HIDDEN)?,
                    LinearWeight::Fp8(w) => {
                        kernels.bf16_to_fp8_static_cuda(&self.attn_bf16, &mut self.fp8_scratch, h * Q_DIM, 7.0).map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &w.data, &w.scale, None, &mut self.o_bf16, h, Q_DIM, HIDDEN)?;
                    }
                }
                kernels.gated_add_bf16_to_f32_inplace_cuda(&mut self.x, &self.o_bf16, in_mod, h, HIDDEN).map_err(map_k)?;

                // 1 fused Gate+Up GEMM (FP8 or BF16) + packed GeGLU + BF16 down_proj (outlier-safe)!
                match (&lw.gate_up_w, &lw.down_w) {
                    (LinearWeight::Fp8(w1), LinearWeight::Bf16(w2)) => {
                        kernels.adarms_norm_f32_to_fp8_cuda(&self.x, post_mod, &mut self.fp8_scratch, h, HIDDEN, RMS_EPS, 7.0).map_err(map_k)?;
                        rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &w1.data, &w1.scale, None, &mut self.mlp_gate_up, h, HIDDEN, 2 * FFN)?;
                        kernels.geglu_packed_bf16_fp32acc_cuda(&self.mlp_gate_up, &mut self.mlp_act, h, FFN).map_err(map_k)?;
                        rt.linear_bf16(&self.mlp_act, w2, None, &mut self.mlp_out, h, FFN, HIDDEN)?;
                    }
                    (LinearWeight::Bf16(w1), LinearWeight::Bf16(w2)) => {
                        kernels.adarms_norm_f32_to_bf16_cuda(&self.x, post_mod, &mut self.x_norm_bf16, h, HIDDEN, RMS_EPS).map_err(map_k)?;
                        rt.linear_bf16(&self.x_norm_bf16, w1, None, &mut self.mlp_gate_up, h, HIDDEN, 2 * FFN)?;
                        kernels.geglu_packed_bf16_fp32acc_cuda(&self.mlp_gate_up, &mut self.mlp_act, h, FFN).map_err(map_k)?;
                        rt.linear_bf16(&self.mlp_act, w2, None, &mut self.mlp_out, h, FFN, HIDDEN)?;
                    }
                    _ => unreachable!(),
                }
                kernels.gated_add_bf16_to_f32_inplace_cuda(&mut self.x, &self.mlp_out, post_mod, h, HIDDEN).map_err(map_k)?;
            }

            // 3. Final AdaRMSNorm + action_out_proj + Euler integration
            kernels.adarms_norm_f32_to_bf16_cuda(
                &self.x,
                &self.step_mods[step_idx].final_mod,
                &mut self.x_norm_bf16,
                h,
                HIDDEN,
                RMS_EPS,
            ).map_err(map_k)?;
            rt.linear_bf16(
                &self.x_norm_bf16,
                &self.action_out_w,
                Some(&self.action_out_b),
                &mut self.vel_bf16,
                h,
                HIDDEN,
                ACTION_DIM,
            )?;
            kernels.bf16_to_f32_cuda(&self.vel_bf16, &mut self.vel_f32, h * ACTION_DIM).map_err(map_k)?;
            kernels.add_inplace_fp32_cuda(&mut self.actions, &self.vel_f32, dt, h * ACTION_DIM).map_err(map_k)?;
            Ok(())
        }

        /// Captures the entire `ode_steps` x 18-layer Flow ODE into ONE `CudaGraph`.
        pub fn capture_ode_graph(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
        ) -> Result<GraphBucketKey, String> {
            let key = GraphBucketKey {
                prefix_bucket: self.prefix_len,
                action_horizon: self.horizon,
                ode_steps: self.ode_steps,
            };
            let dt = -1.0f32 / (self.ode_steps as f32);
            // Warmup once outside capture so cublasLt heuristics are initialized.
            for s in 0..self.ode_steps {
                self.run_ode_step(rt, kernels, s, dt).map_err(|e| e.to_string())?;
            }
            rt.synchronize().map_err(|e| e.to_string())?;

            let mut pool = std::mem::take(&mut self.graph_pool);
            let res = pool.capture(key, rt.stream(), |_s| {
                for s in 0..self.ode_steps {
                    self.run_ode_step(rt, kernels, s, dt)?;
                }
                Ok(())
            });
            self.graph_pool = pool;
            res.map_err(|e| e.to_string())?;
            Ok(key)
        }

        /// Zero-allocation hot-loop replay: H2D noise -> single `CudaGraph` launch -> D2H actions.
        pub fn replay_ode_graph(
            &mut self,
            rt: &CudaRuntime,
            graph_key: &GraphBucketKey,
            init_noise: &[f32],
        ) -> Result<Vec<f32>, String> {
            assert_eq!(init_noise.len(), self.horizon * ACTION_DIM);
            rt.stream()
                .memcpy_htod(init_noise, &mut self.actions)
                .map_err(|e| format!("htod init_noise: {e}"))?;
            self.graph_pool.launch(graph_key).map_err(|e| e.to_string())?;
            rt.synchronize().map_err(|e| e.to_string())?;
            rt.stream()
                .clone_dtoh(&self.actions)
                .map_err(|e| format!("dtoh actions: {e}"))
        }
    }
}
