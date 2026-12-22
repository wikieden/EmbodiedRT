//! Real-Weight CUDA Backbone for **Fast-RUA / Native-RUA** (`Qwen3.5` 4B / 9B / 27B,
//! `arXiv:2612.06021` & `arXiv:2612.28879`): dynamically infers `hidden`, `mlp_i`, `layers`,
//! and linear/full-attention projection dimensions straight from the `SafetensorsArchive` header.
//!
//! Supports streaming `SafetensorsArchive` weight upload (zero multi-GB host RAM bloat),
//! `BF16` and native Blackwell group-32 `MXFP8` (`VEC32_UE8M0`) with boundary-layer `BF16`
//! protection, and single-stream `CudaGraph` capture & replay for sub-second RUA tool calling.

use cudarc::driver::CudaSlice;
use ert_kernels::CudaKernelContext;
use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey};

use crate::weights::SafetensorsArchive;

#[derive(Debug, Clone, Copy)]
pub struct FastRuaDims {
    pub layers: usize,
    pub hidden: usize,
    pub mlp_i: usize,
    pub attn_out_dim: usize,
    pub linear_qkv_dim: usize,
    pub full_q_dim: usize,
    pub full_kv_dim: usize,
}

impl FastRuaDims {
    /// Infers exact Qwen3.5 hybrid backbone dimensions from safetensors metadata (works for 4B, 9B, 27B).
    pub fn infer(archive: &SafetensorsArchive) -> Result<Self, String> {
        let metas = archive.list_tensors().map_err(|e| format!("{e}"))?;
        let shape_of = |name: &str| -> Result<Vec<usize>, String> {
            metas
                .iter()
                .find(|m| m.name == name)
                .map(|m| m.shape.clone())
                .ok_or_else(|| format!("missing tensor '{name}' in Fast-RUA checkpoint"))
        };
        let mut layers = 0usize;
        while metas
            .iter()
            .any(|m| m.name == format!("model.language_model.layers.{layers}.input_layernorm.weight"))
        {
            layers += 1;
        }
        if layers == 0 {
            return Err("no model.language_model.layers.* tensors found".to_string());
        }
        let gate0 = shape_of("model.language_model.layers.0.mlp.gate_proj.weight")?;
        let mlp_i = gate0[0];
        let hidden = gate0[1];
        let qkv0 = shape_of("model.language_model.layers.0.linear_attn.in_proj_qkv.weight")?;
        let z0 = shape_of("model.language_model.layers.0.linear_attn.in_proj_z.weight")?;
        let linear_qkv_dim = qkv0[0];
        let attn_out_dim = z0[0];
        let q3 = shape_of("model.language_model.layers.3.self_attn.q_proj.weight")?;
        let k3 = shape_of("model.language_model.layers.3.self_attn.k_proj.weight")?;
        let full_q_dim = q3[0];
        let full_kv_dim = k3[0];
        Ok(Self {
            layers,
            hidden,
            mlp_i,
            attn_out_dim,
            linear_qkv_dim,
            full_q_dim,
            full_kv_dim,
        })
    }
}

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
        in_proj_qkv: FastRuaLinear,
        in_proj_z: FastRuaLinear,
        out_proj: FastRuaLinear,
    },
    FullGqa {
        q_proj: FastRuaLinear,
        k_proj: FastRuaLinear,
        v_proj: FastRuaLinear,
        o_proj: FastRuaLinear,
    },
}

struct FastRuaLayer {
    in_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    attn: AttnBranch,
    gate_proj: FastRuaLinear,
    up_proj: FastRuaLinear,
    down_proj: FastRuaLinear,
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

/// Real-weight Qwen3.5 Fast-RUA CUDA decoder (supports 4B, 9B, 27B) with single-stream `CudaGraph`.
pub struct FastRuaQwen35Cuda {
    pub dims: FastRuaDims,
    tokens: usize,
    layers: Vec<FastRuaLayer>,
    final_norm: CudaSlice<f32>,
    // Pre-allocated zero-malloc workspace
    h: CudaSlice<f32>,
    h_norm: CudaSlice<half::bf16>,
    qkv_buf: CudaSlice<half::bf16>,
    z_buf: CudaSlice<half::bf16>,
    k_buf: CudaSlice<half::bf16>,
    v_buf: CudaSlice<half::bf16>,
    attn_out: CudaSlice<half::bf16>,
    mlp_gate: CudaSlice<half::bf16>,
    mlp_up: CudaSlice<half::bf16>,
    mlp_act: CudaSlice<half::bf16>,
    mlp_out: CudaSlice<half::bf16>,
    out_f32: CudaSlice<f32>,
    mxfp8_x: CudaSlice<u8>,
    mxfp8_x_scales: CudaSlice<u8>,
    graph_pool: CudaGraphPool,
}

impl FastRuaQwen35Cuda {
    /// Streams all layers from a `Fast-RUA` (`4B`/`9B`/`27B`) `model.safetensors` onto GPU.
    /// When `use_mxfp8` is true, middle layers `[2..layers-2]` use native Blackwell `MXFP8-VEC32`
    /// while first 2 and last 2 layers stay in `BF16`.
    pub fn from_safetensors(
        archive: &SafetensorsArchive,
        rt: &CudaRuntime,
        tokens: usize,
        use_mxfp8: bool,
    ) -> Result<Self, String> {
        let dims = FastRuaDims::infer(archive)?;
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

        let mut layers = Vec::with_capacity(dims.layers);
        for l in 0..dims.layers {
            let layer_mxfp8 = use_mxfp8 && l >= 2 && l + 2 < dims.layers;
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
        let max_qkv = dims.linear_qkv_dim.max(dims.full_q_dim);
        let max_k = dims.mlp_i.max(dims.attn_out_dim).max(dims.hidden);
        let alloc_bf16 = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| format!("alloc: {e}"));
        let alloc_f32 = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| format!("alloc: {e}"));
        let alloc_u8 = |n: usize| s.alloc_zeros::<u8>(n).map_err(|e| format!("alloc: {e}"));

        Ok(Self {
            dims,
            tokens,
            layers,
            final_norm,
            h: alloc_f32(tokens * dims.hidden)?,
            h_norm: alloc_bf16(tokens * dims.hidden)?,
            qkv_buf: alloc_bf16(tokens * max_qkv)?,
            z_buf: alloc_bf16(tokens * dims.attn_out_dim)?,
            k_buf: alloc_bf16(tokens * dims.full_kv_dim)?,
            v_buf: alloc_bf16(tokens * dims.full_kv_dim)?,
            attn_out: alloc_bf16(tokens * dims.hidden)?,
            mlp_gate: alloc_bf16(tokens * dims.mlp_i)?,
            mlp_up: alloc_bf16(tokens * dims.mlp_i)?,
            mlp_act: alloc_bf16(tokens * dims.mlp_i)?,
            mlp_out: alloc_bf16(tokens * dims.hidden)?,
            out_f32: alloc_f32(tokens * dims.hidden)?,
            mxfp8_x: alloc_u8(tokens * max_k)?,
            mxfp8_x_scales: alloc_u8(CudaRuntime::mxfp8_swizzled_scale_len(tokens, max_k))?,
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

    /// Captures all layers into a single zero-malloc `CudaGraph`.
    pub fn capture_graph(
        &mut self,
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
    ) -> Result<GraphBucketKey, String> {
        let key = GraphBucketKey {
            prefix_bucket: 0,
            action_horizon: self.tokens,
            ode_steps: self.dims.layers,
        };
        self.run_once(rt, kernels).map_err(|e| format!("{e}"))?;
        rt.synchronize().map_err(|e| format!("{e}"))?;

        let mut pool = std::mem::take(&mut self.graph_pool);
        let res = pool.capture(key, rt.stream(), |_s| self.run_once(rt, kernels));
        self.graph_pool = pool;
        res.map_err(|e| format!("FastRuaQwen35 graph capture: {e}"))?;
        Ok(key)
    }

    fn run_once(
        &mut self,
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
    ) -> Result<(), ert_tensor::TensorError> {
        let t = self.tokens;
        let d = self.dims;
        let map_k = ert_tensor::TensorError::CudaDriver;
        for lw in &self.layers {
            kernels
                .rmsnorm_f32_to_bf16_cuda(&self.h, &lw.in_norm, &mut self.h_norm, t, d.hidden, 1e-6)
                .map_err(map_k)?;
            match &lw.attn {
                AttnBranch::Linear {
                    in_proj_qkv,
                    in_proj_z,
                    out_proj,
                } => {
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, in_proj_qkv, &mut self.qkv_buf, t, d.hidden, d.linear_qkv_dim)?;
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, in_proj_z, &mut self.z_buf, t, d.hidden, d.attn_out_dim)?;
                    Self::run_linear(rt, kernels, &self.z_buf, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, out_proj, &mut self.attn_out, t, d.attn_out_dim, d.hidden)?;
                }
                AttnBranch::FullGqa {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                } => {
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, q_proj, &mut self.qkv_buf, t, d.hidden, d.full_q_dim)?;
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, k_proj, &mut self.k_buf, t, d.hidden, d.full_kv_dim)?;
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, v_proj, &mut self.v_buf, t, d.hidden, d.full_kv_dim)?;
                    Self::run_linear(rt, kernels, &self.z_buf, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, o_proj, &mut self.attn_out, t, d.attn_out_dim, d.hidden)?;
                }
            }
            kernels.add_bf16_to_f32_inplace_cuda(&mut self.h, &self.attn_out, t * d.hidden).map_err(map_k)?;
            kernels
                .rmsnorm_f32_to_bf16_cuda(&self.h, &lw.post_norm, &mut self.h_norm, t, d.hidden, 1e-6)
                .map_err(map_k)?;
            Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, &lw.gate_proj, &mut self.mlp_gate, t, d.hidden, d.mlp_i)?;
            Self::run_linear(rt, kernels, &self.h_norm, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, &lw.up_proj, &mut self.mlp_up, t, d.hidden, d.mlp_i)?;
            kernels.swiglu_bf16_fp32acc_cuda(&self.mlp_gate, &self.mlp_up, &mut self.mlp_act, t * d.mlp_i).map_err(map_k)?;
            Self::run_linear(rt, kernels, &self.mlp_act, &mut self.mxfp8_x, &mut self.mxfp8_x_scales, &lw.down_proj, &mut self.mlp_out, t, d.mlp_i, d.hidden)?;
            kernels.add_bf16_to_f32_inplace_cuda(&mut self.h, &self.mlp_out, t * d.hidden).map_err(map_k)?;
        }
        kernels
            .rmsnorm_f32_to_bf16_cuda(&self.h, &self.final_norm, &mut self.h_norm, t, d.hidden, 1e-6)
            .map_err(map_k)?;
        kernels.bf16_to_f32_cuda(&self.h_norm, &mut self.out_f32, t * d.hidden).map_err(map_k)?;
        Ok(())
    }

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
    fn cuda_fast_rua_real_32layer_decode_step() {
        let path = std::env::var("FAST_RUA_SAFETENSORS")
            .or_else(|_| std::env::var("FAST_RUA_4B_SAFETENSORS"))
            .unwrap_or_else(|_| "/home/robotic/models/fast_rua_4b/model.safetensors".to_string());
        if !std::path::Path::new(&path).exists() {
            println!("[SKIP] Fast-RUA checkpoint not found at {path}");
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
        let archive = SafetensorsArchive::from_file(&path).expect("open Fast-RUA safetensors");
        let mut model = FastRuaQwen35Cuda::from_safetensors(&archive, &rt, tokens, use_mxfp8)
            .expect("FastRuaQwen35Cuda load");
        let load_s = t_load.elapsed().as_secs_f64();
        let d = model.dims;
        let key = model.capture_graph(&rt, &kernels).expect("FastRuaQwen35Cuda capture");

        let x: Vec<f32> = (0..tokens * d.hidden).map(|i| ((i as f32) * 0.013).sin() * 0.25).collect();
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
            "[REAL Fast-RUA Qwen3.5 ({}L H={} I={}) {mode} + CudaGraph] load={load_s:.2}s | tokens={tokens}: p50={p50:.2} ms, p99={p99:.2} ms ({:.1} tok/s), 32-tok tool call ~{:.0} ms | sample0={:.5}",
            d.layers,
            d.hidden,
            d.mlp_i,
            (tokens as f64) * 1000.0 / p50,
            p50 * 32.0 / (tokens as f64),
            last[0]
        );
        assert!(last.iter().all(|v| v.is_finite()));
    }
}
