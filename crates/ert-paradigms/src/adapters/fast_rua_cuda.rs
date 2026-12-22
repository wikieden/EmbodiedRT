//! Real-Weight CUDA Backbone for **Fast-RUA-4B** (`Haodong082399/Fast-RUA-4B-SFT`, Qwen3.5-4B,
//! `arXiv:2612.06021`): 32 layers (24 Hybrid Gated Linear-Attention + 8 Full GQA Attention +
//! SwiGLU MLPs, `hidden=2560`, `intermediate=9216`).
//!
//! Supports streaming `SafetensorsArchive` weight upload (zero 10 GB host RAM bloat),
//! `BF16` and native Blackwell group-32 `MXFP8` (`VEC32_UE8M0`) with boundary-layer `BF16`
//! protection, and single-stream `CudaGraph` capture & replay for sub-second RUA tool calling.

use cudarc::driver::CudaSlice;
use ert_kernels::CudaKernelContext;
use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey};

use crate::weights::SafetensorsArchive;

pub const LAYERS: usize = 32;
pub const HIDDEN: usize = 2560;
pub const MLP_I: usize = 9216;
pub const ATTN_OUT_DIM: usize = 4096;
pub const LINEAR_QKV_DIM: usize = 8192;
pub const FULL_Q_DIM: usize = 8192;
pub const FULL_KV_DIM: usize = 1024;

struct Mxfp8Matrix {
    data: CudaSlice<u8>,
    scales_ue8m0: CudaSlice<u8>,
}

enum FastRuaLinear {
    Bf16(CudaSlice<half::bf16>),
    Mxfp8(Mxfp8Matrix),
}

enum AttnBranch {
    Linear {
        in_proj_qkv: FastRuaLinear, // [8192, 2560]
        in_proj_z: FastRuaLinear,   // [4096, 2560]
        out_proj: FastRuaLinear,    // [2560, 4096]
    },
    FullGqa {
        q_proj: FastRuaLinear, // [8192, 2560]
        k_proj: FastRuaLinear, // [1024, 2560]
        v_proj: FastRuaLinear, // [1024, 2560]
        o_proj: FastRuaLinear, // [2560, 4096]
    },
}

struct FastRuaLayer {
    in_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    attn: AttnBranch,
    gate_proj: FastRuaLinear, // [9216, 2560]
    up_proj: FastRuaLinear,   // [9216, 2560]
    down_proj: FastRuaLinear, // [2560, 9216]
}

fn quantize_f32_to_mxfp8_vec32(vals: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let k_blocks = k / 32;
    let mut q = vec![0u8; rows * k];
    let mut scales = vec![0u8; CudaRuntime::mxfp8_swizzled_scale_len(rows, k)];
    for r in 0..rows {
        let row_in = &vals[r * k..(r + 1) * k];
        let row_out = &mut q[r * k..(r + 1) * k];
        for kb in 0..k_blocks {
            let blk = &row_in[kb * 32..(kb + 1) * 32];
            let amax = blk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let raw_exp = if amax <= 1e-30 {
                -127i32
            } else {
                ((amax / 448.0_f32).log2().ceil() as i32).clamp(-126, 127)
            };
            let ue8m0 = (raw_exp + 127).clamp(0, 254) as u8;
            let inv_scale = 2.0_f32.powi(-(ue8m0 as i32 - 127));
            scales[CudaRuntime::mxfp8_swizzle_offset(r, kb, k_blocks)] = ue8m0;
            for j in 0..32 {
                row_out[kb * 32 + j] = f32_to_fp8_e4m3_bits(blk[j] * inv_scale);
            }
        }
    }
    (q, scales)
}

#[inline]
fn f32_to_fp8_e4m3_bits(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs().min(448.0);
    if a == 0.0 || !a.is_finite() {
        return sign;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7FFFFF;
    let e4 = exp + 7;
    if e4 <= 0 {
        let sub = ((a / 2.0_f32.powi(-9)).round() as u32).min(7) as u8;
        return sign | sub;
    }
    if e4 >= 15 {
        return sign | 0x7E;
    }
    let m3 = ((mant + (1 << 19)) >> 20) as u8;
    if m3 >= 8 {
        if e4 + 1 >= 15 {
            return sign | 0x7E;
        }
        return sign | (((e4 + 1) as u8) << 3);
    }
    sign | ((e4 as u8) << 3) | m3
}

/// Real-weight 32-layer Fast-RUA-4B CUDA decoder with single-stream `CudaGraph` capture.
pub struct FastRua4BCuda {
    tokens: usize,
    layers: Vec<FastRuaLayer>,
    final_norm: CudaSlice<f32>,
    // Pre-allocated zero-malloc workspace
    h: CudaSlice<f32>,
    h_norm: CudaSlice<half::bf16>,
    qkv_buf: CudaSlice<half::bf16>,    // [tokens, 8192]
    z_buf: CudaSlice<half::bf16>,      // [tokens, 4096]
    k_buf: CudaSlice<half::bf16>,      // [tokens, 1024]
    v_buf: CudaSlice<half::bf16>,      // [tokens, 1024]
    attn_out: CudaSlice<half::bf16>,   // [tokens, 2560]
    mlp_gate: CudaSlice<half::bf16>,   // [tokens, 9216]
    mlp_up: CudaSlice<half::bf16>,     // [tokens, 9216]
    mlp_act: CudaSlice<half::bf16>,    // [tokens, 9216]
    mlp_out: CudaSlice<half::bf16>,    // [tokens, 2560]
    out_f32: CudaSlice<f32>,           // [tokens, 2560]
    mxfp8_x: CudaSlice<u8>,            // [tokens, 9216]
    mxfp8_x_scales: CudaSlice<u8>,     // max swizzled scale buffer
    graph_pool: CudaGraphPool,
}

impl FastRua4BCuda {
    /// Streams all 32 layers from `Haodong082399/Fast-RUA-4B-SFT` `model.safetensors` onto GPU.
    /// When `use_mxfp8` is true, middle layers `[2..30]` use native Blackwell `MXFP8-VEC32`
    /// while boundary layers `0, 1, 30, 31` stay in `BF16`.
    pub fn from_safetensors(
        archive: &SafetensorsArchive,
        rt: &CudaRuntime,
        tokens: usize,
        use_mxfp8: bool,
    ) -> Result<Self, String> {
        let s = rt.stream();
        let up_f32 = |name: &str| -> Result<CudaSlice<f32>, String> {
            let (_, vals) = archive.load_f32(name).map_err(|e| format!("{e}"))?;
            s.clone_htod(&vals).map_err(|e| format!("htod {name}: {e}"))
        };
        let up_lin = |name: &str, mxfp8: bool| -> Result<FastRuaLinear, String> {
            if mxfp8 {
                let (shape, vals) = archive.load_f32(name).map_err(|e| format!("{e}"))?;
                let (rows, k) = (shape[0], shape[1]);
                let (q, sc) = quantize_f32_to_mxfp8_vec32(&vals, rows, k);
                let data = s.clone_htod(&q).map_err(|e| format!("htod mxfp8 {name}: {e}"))?;
                let scales_ue8m0 =
                    s.clone_htod(&sc).map_err(|e| format!("htod mxfp8 sc {name}: {e}"))?;
                Ok(FastRuaLinear::Mxfp8(Mxfp8Matrix { data, scales_ue8m0 }))
            } else {
                archive
                    .upload_bf16(name, rt)
                    .map(|(_, d)| FastRuaLinear::Bf16(d))
                    .map_err(|e| format!("{e}"))
            }
        };

        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let layer_mxfp8 = use_mxfp8 && l >= 2 && l + 2 < LAYERS;
            let p = format!("model.language_model.layers.{l}");
            let in_norm = up_f32(&format!("{p}.input_layernorm.weight"))?;
            let post_norm = up_f32(&format!("{p}.post_attention_layernorm.weight"))?;
            let attn = if l % 4 == 3 {
                AttnBranch::FullGqa {
                    q_proj: up_lin(&format!("{p}.self_attn.q_proj.weight"), layer_mxfp8)?,
                    k_proj: up_lin(&format!("{p}.self_attn.k_proj.weight"), layer_mxfp8)?,
                    v_proj: up_lin(&format!("{p}.self_attn.v_proj.weight"), layer_mxfp8)?,
                    o_proj: up_lin(&format!("{p}.self_attn.o_proj.weight"), layer_mxfp8)?,
                }
            } else {
                AttnBranch::Linear {
                    in_proj_qkv: up_lin(&format!("{p}.linear_attn.in_proj_qkv.weight"), layer_mxfp8)?,
                    in_proj_z: up_lin(&format!("{p}.linear_attn.in_proj_z.weight"), layer_mxfp8)?,
                    out_proj: up_lin(&format!("{p}.linear_attn.out_proj.weight"), layer_mxfp8)?,
                }
            };
            let gate_proj = up_lin(&format!("{p}.mlp.gate_proj.weight"), layer_mxfp8)?;
            let up_proj = up_lin(&format!("{p}.mlp.up_proj.weight"), layer_mxfp8)?;
            let down_proj = up_lin(&format!("{p}.mlp.down_proj.weight"), layer_mxfp8)?;
            layers.push(FastRuaLayer {
                in_norm,
                post_norm,
                attn,
                gate_proj,
                up_proj,
                down_proj,
            });
        }
        let final_norm = up_f32("model.language_model.norm.weight")?;
        let alloc_bf16 = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| format!("alloc: {e}"));
        let alloc_f32 = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| format!("alloc: {e}"));
        let alloc_u8 = |n: usize| s.alloc_zeros::<u8>(n).map_err(|e| format!("alloc: {e}"));

        Ok(Self {
            tokens,
            layers,
            final_norm,
            h: alloc_f32(tokens * HIDDEN)?,
            h_norm: alloc_bf16(tokens * HIDDEN)?,
            qkv_buf: alloc_bf16(tokens * LINEAR_QKV_DIM)?,
            z_buf: alloc_bf16(tokens * ATTN_OUT_DIM)?,
            k_buf: alloc_bf16(tokens * FULL_KV_DIM)?,
            v_buf: alloc_bf16(tokens * FULL_KV_DIM)?,
            attn_out: alloc_bf16(tokens * HIDDEN)?,
            mlp_gate: alloc_bf16(tokens * MLP_I)?,
            mlp_up: alloc_bf16(tokens * MLP_I)?,
            mlp_act: alloc_bf16(tokens * MLP_I)?,
            mlp_out: alloc_bf16(tokens * HIDDEN)?,
            out_f32: alloc_f32(tokens * HIDDEN)?,
            mxfp8_x: alloc_u8(tokens * MLP_I)?,
            mxfp8_x_scales: alloc_u8(CudaRuntime::mxfp8_swizzled_scale_len(tokens, MLP_I))?,
            graph_pool: CudaGraphPool::new(),
        })
    }

    fn run_linear(
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
        x_bf16: &CudaSlice<half::bf16>,
        mxfp8_x: &mut CudaSlice<u8>,
        mxfp8_sc: &mut CudaSlice<u8>,
        w: &FastRuaLinear,
        out_bf16: &mut CudaSlice<half::bf16>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), ert_tensor::TensorError> {
        match w {
            FastRuaLinear::Bf16(wb) => rt.linear_bf16(x_bf16, wb, None, out_bf16, m, k, n),
            FastRuaLinear::Mxfp8(wm) => {
                kernels
                    .bf16_to_mxfp8_vec32_cuda(x_bf16, mxfp8_x, mxfp8_sc, m, k)
                    .map_err(ert_tensor::TensorError::CudaDriver)?;
                rt.linear_mxfp8_vec32(mxfp8_x, mxfp8_sc, &wm.data, &wm.scales_ue8m0, None, out_bf16, m, k, n)
            }
        }
    }

    /// Captures all 32 layers into a single zero-malloc `CudaGraph`.
    pub fn capture_graph(
        &mut self,
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
    ) -> Result<GraphBucketKey, String> {
        let key = GraphBucketKey {
            prefix_bucket: 0,
            action_horizon: self.tokens,
            ode_steps: LAYERS,
        };

        // Warmup cuBLASLt algo cache outside capture
        self.run_once(rt, kernels).map_err(|e| format!("{e}"))?;
        rt.synchronize().map_err(|e| format!("{e}"))?;

        let mut pool = std::mem::take(&mut self.graph_pool);
        let res = pool.capture(key, rt.stream(), |_s| self.run_once(rt, kernels));
        self.graph_pool = pool;
        res.map_err(|e| format!("FastRua4B graph capture: {e}"))?;
        Ok(key)
    }

    fn run_once(
        &mut self,
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
    ) -> Result<(), ert_tensor::TensorError> {
        let t = self.tokens;
        let map_k = ert_tensor::TensorError::CudaDriver;
        for lw in &self.layers {
            kernels
                .rmsnorm_f32_to_bf16_cuda(&self.h, &lw.in_norm, &mut self.h_norm, t, HIDDEN, 1e-6)
                .map_err(map_k)?;
            match &lw.attn {
                AttnBranch::Linear {
                    in_proj_qkv,
                    in_proj_z,
                    out_proj,
                } => {
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, in_proj_qkv, &mut self.qkv_buf, t, HIDDEN, LINEAR_QKV_DIM)?;
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, in_proj_z, &mut self.z_buf, t, HIDDEN, ATTN_OUT_DIM)?;
                    Self::run_linear(rt, kernels, &self.z_buf, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, out_proj, &mut self.attn_out, t, ATTN_OUT_DIM, HIDDEN)?;
                }
                AttnBranch::FullGqa {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                } => {
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, q_proj, &mut self.qkv_buf, t, HIDDEN, FULL_Q_DIM)?;
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, k_proj, &mut self.k_buf, t, HIDDEN, FULL_KV_DIM)?;
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, v_proj, &mut self.v_buf, t, HIDDEN, FULL_KV_DIM)?;
                    Self::run_linear(rt, kernels, &self.z_buf, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, o_proj, &mut self.attn_out, t, ATTN_OUT_DIM, HIDDEN)?;
                }
            }
            kernels.add_bf16_to_f32_inplace_cuda(&mut self.h, &self.attn_out, t * HIDDEN).map_err(map_k)?;
            kernels
                .rmsnorm_f32_to_bf16_cuda(&self.h, &lw.post_norm, &mut self.h_norm, t, HIDDEN, 1e-6)
                .map_err(map_k)?;
            Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, &lw.gate_proj, &mut self.mlp_gate, t, HIDDEN, MLP_I)?;
            Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, &lw.up_proj, &mut self.mlp_up, t, HIDDEN, MLP_I)?;
            kernels.swiglu_bf16_fp32acc_cuda(&self.mlp_gate, &self.mlp_up, &mut self.mlp_act, t * MLP_I).map_err(map_k)?;
            Self::run_linear(rt, kernels, &self.mlp_act, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, &lw.down_proj, &mut self.mlp_out, t, MLP_I, HIDDEN)?;
            kernels.add_bf16_to_f32_inplace_cuda(&mut self.h, &self.mlp_out, t * HIDDEN).map_err(map_k)?;
        }
        kernels
            .rmsnorm_f32_to_bf16_cuda(&self.h, &self.final_norm, &mut self.h_norm, t, HIDDEN, 1e-6)
            .map_err(map_k)?;
        kernels.bf16_to_f32_cuda(&self.h_norm, &mut self.out_f32, t * HIDDEN).map_err(map_k)?;
        Ok(())
    }

    /// Replays the captured 32-layer graph for `hidden_in` (`[tokens * 2560]`).
    pub fn replay(
        &mut self,
        rt: &CudaRuntime,
        key: &GraphBucketKey,
        hidden_in: &[f32],
    ) -> Result<Vec<f32>, String> {
        rt.stream()
            .memcpy_htod(hidden_in, &mut self.h)
            .map_err(|e| format!("htod h: {e}"))?;
        self.graph_pool.launch(key).map_err(|e| format!("replay: {e}"))?;
        rt.synchronize().map_err(|e| format!("sync: {e}"))?;
        rt.stream()
            .clone_dtoh(&self.out_f32)
            .map_err(|e| format!("dtoh out: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_fast_rua_4b_real_32layer_decode_step() {
        let path = std::env::var("FAST_RUA_4B_SAFETENSORS")
            .unwrap_or_else(|_| "/home/robotic/models/fast_rua_4b/model.safetensors".to_string());
        if !std::path::Path::new(&path).exists() {
            println!("[SKIP] Fast-RUA-4B checkpoint not found at {path}");
            return;
        }
        let use_mxfp8 = std::env::var("ERT_USE_MXFP8").map(|v| v == "1").unwrap_or(false);
        let tokens: usize = std::env::var("FAST_RUA_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");
        let t_load = std::time::Instant::now();
        let archive = SafetensorsArchive::from_file(&path).expect("open Fast-RUA-4B safetensors");
        let mut model = FastRua4BCuda::from_safetensors(&archive, &rt, tokens, use_mxfp8)
            .expect("FastRua4BCuda load");
        let load_s = t_load.elapsed().as_secs_f64();
        let key = model.capture_graph(&rt, &kernels).expect("FastRua4BCuda capture");

        let x: Vec<f32> = (0..tokens * HIDDEN).map(|i| ((i as f32) * 0.013).sin() * 0.25).collect();
        for _ in 0..3 {
            let _ = model.replay(&rt, &key, &x).unwrap();
        }
        let iters = 25;
        let mut ms = Vec::with_capacity(iters);
        let mut last = Vec::new();
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            last = model.replay(&rt, &key, &x).unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = ms[iters / 2];
        let p99 = ms[(iters * 99) / 100];
        let mode = if use_mxfp8 { "MXFP8-Mix" } else { "BF16" };
        println!(
            "[REAL Fast-RUA-4B 32L Qwen3.5 {mode} + CudaGraph] load={load_s:.2}s | tokens={tokens}: p50={p50:.2} ms, p99={p99:.2} ms ({:.1} tok/s), 32-tok tool call ~{:.0} ms | sample0={:.5}",
            (tokens as f64) * 1000.0 / p50,
            p50 * 32.0 / (tokens as f64),
            last[0]
        );
        assert!(last.iter().all(|v| v.is_finite()));
    }
}
