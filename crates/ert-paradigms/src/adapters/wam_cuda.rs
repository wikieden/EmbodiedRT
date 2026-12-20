//! Shared Blackwell `BF16` / `FP8-E4M3` `CudaGraph` executor for P1 World Action Models (WAMs):
//! - `Cosmos-Policy` (`28L, D=2048, FFN=8192, H=16, D_act=14, ode=4`, VAE bypass + optional DiT step cache)
//! - `Motus 2.0` (`28L, D=1536, FFN=6144, H=32, D_act=16, ode=5, tactile=64`, Policy mode bypassing Wan 2.2)
//! - `GR00T 2` Day-1 (`32L, D=2048, FFN=8192, H=40, D_act=44, ode=4, tactile=128`, bimanual DiT)

use crate::weights::{Fp8Weight, LinearWeight};
use cudarc::driver::CudaSlice;
use ert_kernels::CudaKernelContext;
use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey, TensorError};

#[derive(Debug, Clone, Copy)]
pub struct WamDitCudaConfig {
    pub name: &'static str,
    pub layers: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub horizon: usize,
    pub action_dim: usize,
    pub tactile_channels: usize,
    pub ode_steps: usize,
    pub use_fp8: bool,
    pub dit_step_cache: bool,
}

impl WamDitCudaConfig {
    pub fn cosmos_policy(use_fp8: bool, dit_step_cache: bool) -> Self {
        Self {
            name: "Cosmos-Policy-Predict2-2B (28L, VAE Bypass)",
            layers: 28,
            hidden: 2048,
            ffn: 8192,
            horizon: 16,
            action_dim: 14,
            tactile_channels: 0,
            ode_steps: 4,
            use_fp8,
            dit_step_cache,
        }
    }

    pub fn motus2_policy(use_fp8: bool) -> Self {
        Self {
            name: "Motus-2.0 (28L MoT Policy+Tactile, Wan Bypass)",
            layers: 28,
            hidden: 1536,
            ffn: 6144,
            horizon: 32,
            action_dim: 16,
            tactile_channels: 64,
            ode_steps: 5,
            use_fp8,
            dit_step_cache: false,
        }
    }

    pub fn groot2_day1(use_fp8: bool) -> Self {
        Self {
            name: "GR00T-2 Day-1 (32L Bimanual+Tactile DiT)",
            layers: 32,
            hidden: 2048,
            ffn: 8192,
            horizon: 40,
            action_dim: 44,
            tactile_channels: 128,
            ode_steps: 4,
            use_fp8,
            dit_step_cache: false,
        }
    }
}

struct WamDitLayer {
    qkv_w: LinearWeight,
    o_w: LinearWeight,
    fc1_w: LinearWeight,
    fc1_b: CudaSlice<half::bf16>,
    fc2_w: LinearWeight,
}

fn synth_weights_f32(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i.wrapping_mul(31) % 199) as f32 - 99.0) * 1.5e-4 * seed)
        .collect()
}

fn upload_synth_linear(
    rt: &CudaRuntime,
    n: usize,
    seed: f32,
    use_fp8: bool,
) -> Result<LinearWeight, String> {
    let vals = synth_weights_f32(n, seed);
    let s = rt.stream();
    if use_fp8 {
        let amax = vals.iter().fold(0.0_f32, |m, &v| m.max(v.abs())).max(1e-6);
        let scale = amax / 448.0;
        let inv = 1.0 / scale;
        let fp8: Vec<u8> = vals.iter().map(|&v| f32_to_fp8_e4m3(v * inv)).collect();
        let data = s.clone_htod(&fp8).map_err(|e| format!("htod fp8 w: {e}"))?;
        let d_scale = s.clone_htod(&[scale]).map_err(|e| format!("htod fp8 sc: {e}"))?;
        Ok(LinearWeight::Fp8(Fp8Weight { data, scale: d_scale }))
    } else {
        let bf16: Vec<half::bf16> = vals.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let data = s.clone_htod(&bf16).map_err(|e| format!("htod bf16 w: {e}"))?;
        Ok(LinearWeight::Bf16(data))
    }
}

/// Host IEEE FP8 E4M3 round-to-nearest-even (matching `cuda_nvrtc.rs` & `weights.rs`).
fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs().min(448.0);
    if ax < 1.953125e-3 {
        let sub = (ax * 512.0).round() as u8;
        return sign | sub.min(7);
    }
    let bits = ax.to_bits();
    let exp_f32 = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant_f32 = bits & 0x7F_FFFF;
    let mut exp = exp_f32 + 7;
    let mut m3 = (mant_f32 + (1 << 19)) >> 20;
    if m3 >= 8 {
        m3 = 0;
        exp += 1;
    }
    if exp <= 0 {
        return sign;
    }
    if exp > 15 || (exp == 15 && m3 >= 7) {
        return sign | 0x7E;
    }
    sign | (((exp as u8) << 3) | (m3 as u8 & 7))
}

pub struct WamDitCudaEngine {
    pub cfg: WamDitCudaConfig,
    layers: Vec<WamDitLayer>,
    in_w: CudaSlice<half::bf16>,
    out_w: CudaSlice<half::bf16>,
    tac_w: Option<CudaSlice<half::bf16>>,
    tac_in: Option<CudaSlice<half::bf16>>,
    tac_emb: Option<CudaSlice<half::bf16>>,
    actions: CudaSlice<f32>,
    actions_bf16: CudaSlice<half::bf16>,
    h: CudaSlice<f32>,
    h_norm: CudaSlice<half::bf16>,
    qkv: CudaSlice<half::bf16>,
    o_out: CudaSlice<half::bf16>,
    mlp_up: CudaSlice<half::bf16>,
    mlp_out: CudaSlice<half::bf16>,
    vel_bf16: CudaSlice<half::bf16>,
    vel_f32: CudaSlice<f32>,
    fp8_scratch: CudaSlice<u8>,
    fp8_scale_norm: CudaSlice<f32>,
    fp8_inv_scale_norm: f32,
    fp8_scale_act: CudaSlice<f32>,
    fp8_inv_scale_act: f32,
    graph_pool: CudaGraphPool,
}

impl WamDitCudaEngine {
    pub fn new_synthetic(rt: &CudaRuntime, cfg: WamDitCudaConfig) -> Result<Self, String> {
        let s = rt.stream();
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let sc = 1.0 + 0.01 * (l as f32);
            layers.push(WamDitLayer {
                qkv_w: upload_synth_linear(rt, cfg.hidden * cfg.hidden, sc, cfg.use_fp8)?,
                o_w: upload_synth_linear(rt, cfg.hidden * cfg.hidden, sc * 0.9, cfg.use_fp8)?,
                fc1_w: upload_synth_linear(rt, cfg.ffn * cfg.hidden, sc * 1.1, cfg.use_fp8)?,
                fc1_b: s.alloc_zeros::<half::bf16>(cfg.ffn).map_err(|e| format!("alloc fc1_b: {e}"))?,
                fc2_w: upload_synth_linear(rt, cfg.hidden * cfg.ffn, sc * 0.8, cfg.use_fp8)?,
            });
        }
        let up_bf16 = |n: usize, seed: f32| -> Result<CudaSlice<half::bf16>, String> {
            let v: Vec<half::bf16> = synth_weights_f32(n, seed)
                .into_iter()
                .map(half::bf16::from_f32)
                .collect();
            s.clone_htod(&v).map_err(|e| format!("htod bf16: {e}"))
        };
        let (tac_w, tac_in, tac_emb) = if cfg.tactile_channels > 0 {
            let tw = up_bf16(cfg.hidden * cfg.tactile_channels, 1.0)?;
            let ti = s
                .clone_htod(&vec![half::bf16::from_f32(0.1); cfg.horizon * cfg.tactile_channels])
                .map_err(|e| format!("htod tac_in: {e}"))?;
            let te = s
                .alloc_zeros::<half::bf16>(cfg.horizon * cfg.hidden)
                .map_err(|e| format!("alloc tac_emb: {e}"))?;
            (Some(tw), Some(ti), Some(te))
        } else {
            (None, None, None)
        };

        let alloc_f32 = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| format!("alloc f32: {e}"));
        let alloc_bf16 = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| format!("alloc bf16: {e}"));
        let scratch_elems = (cfg.horizon * cfg.ffn).max(cfg.horizon * cfg.hidden);

        // LayerNorm output has unit variance (~amax <= 6.0); GELU output ~amax <= 2.0
        let sc_norm = 6.0_f32 / 448.0;
        let sc_act = 2.0_f32 / 448.0;

        Ok(Self {
            cfg,
            layers,
            in_w: up_bf16(cfg.hidden * cfg.action_dim, 1.0)?,
            out_w: up_bf16(cfg.action_dim * cfg.hidden, 1.0)?,
            tac_w,
            tac_in,
            tac_emb,
            actions: alloc_f32(cfg.horizon * cfg.action_dim)?,
            actions_bf16: alloc_bf16(cfg.horizon * cfg.action_dim)?,
            h: alloc_f32(cfg.horizon * cfg.hidden)?,
            h_norm: alloc_bf16(cfg.horizon * cfg.hidden)?,
            qkv: alloc_bf16(cfg.horizon * cfg.hidden)?,
            o_out: alloc_bf16(cfg.horizon * cfg.hidden)?,
            mlp_up: alloc_bf16(cfg.horizon * cfg.ffn)?,
            mlp_out: alloc_bf16(cfg.horizon * cfg.hidden)?,
            vel_bf16: alloc_bf16(cfg.horizon * cfg.action_dim)?,
            vel_f32: alloc_f32(cfg.horizon * cfg.action_dim)?,
            fp8_scratch: s.alloc_zeros::<u8>(scratch_elems).map_err(|e| format!("alloc fp8: {e}"))?,
            fp8_scale_norm: s.clone_htod(&[sc_norm]).map_err(|e| format!("htod sc_norm: {e}"))?,
            fp8_inv_scale_norm: 1.0 / sc_norm,
            fp8_scale_act: s.clone_htod(&[sc_act]).map_err(|e| format!("htod sc_act: {e}"))?,
            fp8_inv_scale_act: 1.0 / sc_act,
            graph_pool: CudaGraphPool::default(),
        })
    }

    fn run_ode_step(
        &mut self,
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
        step_idx: usize,
        dt: f32,
    ) -> Result<(), TensorError> {
        let m = self.cfg.horizon;
        let d = self.cfg.hidden;
        let ffn = self.cfg.ffn;
        let ad = self.cfg.action_dim;
        let map_k = TensorError::CudaDriver;

        // DiT step-feature cache (Cosmos-Policy): reuse cached velocity on odd ODE steps!
        if self.cfg.dit_step_cache && step_idx % 2 == 1 {
            kernels.add_inplace_fp32_cuda(&mut self.actions, &self.vel_f32, dt, m * ad).map_err(map_k)?;
            return Ok(());
        }

        kernels.f32_to_bf16_cuda(&self.actions, &mut self.actions_bf16, m * ad).map_err(map_k)?;
        rt.linear_bf16(&self.actions_bf16, &self.in_w, None, &mut self.h_norm, m, ad, d)?;
        kernels.bf16_to_f32_cuda(&self.h_norm, &mut self.h, m * d).map_err(map_k)?;

        // Optional tactile conditioning fusion (Motus 2.0 64ch / GR00T 2 128ch)
        if let (Some(tw), Some(ti), Some(te)) = (&self.tac_w, &self.tac_in, &mut self.tac_emb) {
            rt.linear_bf16(ti, tw, None, te, m, self.cfg.tactile_channels, d)?;
            kernels.add_bf16_to_f32_inplace_cuda(&mut self.h, te, m * d).map_err(map_k)?;
        }

        for l in 0..self.cfg.layers {
            let lw = &self.layers[l];
            if self.cfg.use_fp8 {
                let (LinearWeight::Fp8(wq), LinearWeight::Fp8(wo), LinearWeight::Fp8(w1), LinearWeight::Fp8(w2)) =
                    (&lw.qkv_w, &lw.o_w, &lw.fc1_w, &lw.fc2_w)
                else {
                    unreachable!()
                };
                kernels
                    .layernorm_no_affine_f32_to_fp8_cuda(&self.h, &mut self.fp8_scratch, m, d, 1e-6, self.fp8_inv_scale_norm)
                    .map_err(map_k)?;
                rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &wq.data, &wq.scale, None, &mut self.qkv, m, d, d)?;
                kernels
                    .bf16_to_fp8_static_cuda(&self.qkv, &mut self.fp8_scratch, m * d, self.fp8_inv_scale_act)
                    .map_err(map_k)?;
                rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_act, &wo.data, &wo.scale, None, &mut self.o_out, m, d, d)?;
                kernels
                    .add_layernorm_no_affine_f32_to_fp8_cuda(
                        &mut self.h,
                        &self.o_out,
                        &mut self.fp8_scratch,
                        m,
                        d,
                        1e-6,
                        self.fp8_inv_scale_norm,
                    )
                    .map_err(map_k)?;
                rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_norm, &w1.data, &w1.scale, None, &mut self.mlp_up, m, d, ffn)?;
                kernels
                    .gelu_bf16_to_fp8_cuda(&self.mlp_up, &mut self.fp8_scratch, m * ffn, self.fp8_inv_scale_act)
                    .map_err(map_k)?;
                rt.linear_fp8_e4m3(&self.fp8_scratch, &self.fp8_scale_act, &w2.data, &w2.scale, None, &mut self.mlp_out, m, ffn, d)?;
                kernels.add_bf16_to_f32_inplace_cuda(&mut self.h, &self.mlp_out, m * d).map_err(map_k)?;
            } else {
                let (LinearWeight::Bf16(wq), LinearWeight::Bf16(wo), LinearWeight::Bf16(w1), LinearWeight::Bf16(w2)) =
                    (&lw.qkv_w, &lw.o_w, &lw.fc1_w, &lw.fc2_w)
                else {
                    unreachable!()
                };
                kernels.layernorm_no_affine_f32_to_bf16_cuda(&self.h, &mut self.h_norm, m, d, 1e-6).map_err(map_k)?;
                rt.linear_bf16(&self.h_norm, wq, None, &mut self.qkv, m, d, d)?;
                rt.linear_bf16(&self.qkv, wo, None, &mut self.o_out, m, d, d)?;
                kernels
                    .add_layernorm_no_affine_f32_to_bf16_cuda(&mut self.h, &self.o_out, &mut self.h_norm, m, d, 1e-6)
                    .map_err(map_k)?;
                rt.linear_bf16_gelu(&self.h_norm, w1, &lw.fc1_b, &mut self.mlp_up, m, d, ffn)?;
                rt.linear_bf16(&self.mlp_up, w2, None, &mut self.mlp_out, m, ffn, d)?;
                kernels.add_bf16_to_f32_inplace_cuda(&mut self.h, &self.mlp_out, m * d).map_err(map_k)?;
            }
        }

        kernels.layernorm_no_affine_f32_to_bf16_cuda(&self.h, &mut self.h_norm, m, d, 1e-6).map_err(map_k)?;
        rt.linear_bf16(&self.h_norm, &self.out_w, None, &mut self.vel_bf16, m, d, ad)?;
        kernels.bf16_to_f32_cuda(&self.vel_bf16, &mut self.vel_f32, m * ad).map_err(map_k)?;
        kernels.add_inplace_fp32_cuda(&mut self.actions, &self.vel_f32, dt, m * ad).map_err(map_k)?;
        Ok(())
    }

    pub fn capture_ode_graph(&mut self, rt: &CudaRuntime, kernels: &CudaKernelContext) -> Result<GraphBucketKey, String> {
        let key = GraphBucketKey {
            prefix_bucket: 256,
            action_horizon: self.cfg.horizon,
            ode_steps: self.cfg.ode_steps,
        };
        let dt = 1.0 / (self.cfg.ode_steps.max(1) as f32);
        for s in 0..self.cfg.ode_steps {
            self.run_ode_step(rt, kernels, s, dt).map_err(|e| e.to_string())?;
        }
        rt.synchronize().map_err(|e| e.to_string())?;

        let mut pool = std::mem::take(&mut self.graph_pool);
        let res = pool.capture(key, rt.stream(), |_s| {
            for s in 0..self.cfg.ode_steps {
                self.run_ode_step(rt, kernels, s, dt)?;
            }
            Ok(())
        });
        self.graph_pool = pool;
        res.map_err(|e| e.to_string())?;
        Ok(key)
    }

    pub fn replay_ode_graph(&mut self, rt: &CudaRuntime, key: &GraphBucketKey, init_noise: &[f32]) -> Result<Vec<f32>, String> {
        rt.stream().memcpy_htod(init_noise, &mut self.actions).map_err(|e| e.to_string())?;
        self.graph_pool.launch(key).map_err(|e| e.to_string())?;
        rt.synchronize().map_err(|e| e.to_string())?;
        rt.stream().clone_dtoh(&self.actions).map_err(|e| e.to_string())
    }
}
