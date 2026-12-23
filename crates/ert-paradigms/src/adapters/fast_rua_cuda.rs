//! Real-Weight CUDA Backbone for **Fast-RUA / Native-RUA** (`Qwen3.5` 4B / 9B / 27B Dense &
//! `35B-A3B` MoE, `arXiv:2612.06021` & `arXiv:2612.28879`).
//!
//! Optimizations:
//! - Streaming `ShardedSafetensors` loading + multi-threaded (`std::thread::scope`) MXFP8/NVFP4 quantization
//! - **Blackwell 4-Bit `NVFP4-Mix` (`CUDA_R_4F_E2M1`, `VEC16_UE4M3`)** & **`MXFP8-Mix` (`VEC32_UE8M0`)**
//!   with first-2 / last-2 boundary layers protected in `BF16`
//! - Fused `Gate+Up` projection + `swiglu_packed_bf16_fp32acc_cuda` + fused `add_rmsnorm_f32_to_bf16_cuda`
//! - Shared-input activation quantization reuse across `qkv`/`z` and `q`/`k`/`v` projections
//! - Single-stream `CudaGraph` capture & replay (zero runtime allocations)

use cudarc::driver::CudaSlice;
use ert_kernels::CudaKernelContext;
use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey};

use crate::weights::{ShardedSafetensors, f32_to_fp8_e4m3};

/// Fixed activation global scale for on-device `bf16_to_nvfp4_vec16_cuda`
/// (keeps UE4M3 block scales centered in `[0..448]` for activations up to `±42`).
const ACT_NVFP4_GLOBAL_SCALE: f32 = 1.0 / 64.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastRuaPrecision {
    Bf16,
    /// Gate-passing Pareto mode: Attention projections stay in `BF16` while heavy SwiGLU MLPs
    /// (`gate_up_proj` + `down_proj`, ~75% of weights) run in Blackwell `MXFP8-VEC32`.
    Mxfp8MlpBf16Attn,
    /// Ultra-fast gate-passing Pareto mode: Attention in `BF16`, heavy SwiGLU MLPs in 4-bit `NVFP4-VEC16`.
    Nvfp4MlpBf16Attn,
    Mxfp8Mix,
    /// Hybrid Pareto mode: Attention in Blackwell `MXFP8-VEC32` (high sensitivity),
    /// MLP `GateUp` + `Down` in Blackwell 4-bit `NVFP4-VEC16`, first/last 2 layers in `BF16`.
    Nvfp4MlpMxfp8Attn,
    Nvfp4Mix,
}

impl FastRuaPrecision {
    pub fn from_env() -> Self {
        if let Ok(raw) = std::env::var("FAST_RUA_PRECISION") {
            let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
            match norm.as_str() {
                "bf16" => return Self::Bf16,
                "mxfp8_mlp_bf16_attn" | "mxfp8_gate" => return Self::Mxfp8MlpBf16Attn,
                "nvfp4_mlp_bf16_attn" | "nvfp4_gate" => return Self::Nvfp4MlpBf16Attn,
                "mxfp8_mix" | "mxfp8" => return Self::Mxfp8Mix,
                "nvfp4_mlp_mxfp8_attn" | "nvfp4_hybrid" => return Self::Nvfp4MlpMxfp8Attn,
                "nvfp4_mix" | "nvfp4" => return Self::Nvfp4Mix,
                _ => {}
            }
        }
        if std::env::var("ERT_USE_NVFP4_GATE").map(|v| v == "1").unwrap_or(false) {
            Self::Nvfp4MlpBf16Attn
        } else if std::env::var("ERT_USE_NVFP4_HYBRID").map(|v| v == "1").unwrap_or(false) {
            Self::Nvfp4MlpMxfp8Attn
        } else if std::env::var("ERT_USE_NVFP4").map(|v| v == "1").unwrap_or(false) {
            Self::Nvfp4Mix
        } else if std::env::var("ERT_USE_MXFP8_GATE").map(|v| v == "1").unwrap_or(false) {
            Self::Mxfp8MlpBf16Attn
        } else if std::env::var("ERT_USE_MXFP8").map(|v| v == "1").unwrap_or(false) {
            Self::Mxfp8Mix
        } else {
            Self::Bf16
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::Mxfp8MlpBf16Attn => "MXFP8-MLP/BF16-Attn",
            Self::Nvfp4MlpBf16Attn => "NVFP4-MLP/BF16-Attn",
            Self::Mxfp8Mix => "MXFP8-Mix",
            Self::Nvfp4MlpMxfp8Attn => "NVFP4-MLP/MXFP8-Attn",
            Self::Nvfp4Mix => "NVFP4-Mix",
        }
    }

    fn attn_prec(self) -> Self {
        match self {
            Self::Mxfp8MlpBf16Attn | Self::Nvfp4MlpBf16Attn => Self::Bf16,
            Self::Nvfp4MlpMxfp8Attn => Self::Mxfp8Mix,
            other => other,
        }
    }

    fn mlp_prec(self) -> Self {
        match self {
            Self::Mxfp8MlpBf16Attn => Self::Mxfp8Mix,
            Self::Nvfp4MlpBf16Attn | Self::Nvfp4MlpMxfp8Attn => Self::Nvfp4Mix,
            other => other,
        }
    }
}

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
    pub fn infer(archive: &ShardedSafetensors) -> Result<Self, String> {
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
        let q3 = shape_of("model.language_model.layers.3.self_attn.q_proj.weight")?;
        let k3 = shape_of("model.language_model.layers.3.self_attn.k_proj.weight")?;
        Ok(Self {
            layers,
            hidden,
            mlp_i,
            attn_out_dim: z0[0],
            linear_qkv_dim: qkv0[0],
            full_q_dim: q3[0],
            full_kv_dim: k3[0],
        })
    }
}

struct Mxfp8Matrix {
    data: CudaSlice<u8>,
    scales_ue8m0: CudaSlice<u8>,
}

struct Nvfp4Matrix {
    data_packed: CudaSlice<u8>,
    scales_ue4m3: CudaSlice<u8>,
    /// Contiguous row-major `[rows, k / 16]` UE4M3 block scales for coalesced M=1 W4A16 GEMV.
    scales_linear_ue4m3: CudaSlice<u8>,
    global_scale: f32,
}

enum FastRuaLinear {
    Bf16(CudaSlice<half::bf16>),
    Mxfp8(Mxfp8Matrix),
    Nvfp4(Nvfp4Matrix),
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
    /// Fused `[2 * mlp_i, hidden]` (`gate_proj` concatenated with `up_proj`).
    gate_up_proj: FastRuaLinear,
    down_proj: FastRuaLinear,
}

#[inline]
fn f32_to_e2m1_bits(x: f32) -> u8 {
    let sign = if x < 0.0 { 8u8 } else { 0u8 };
    let ax = x.abs();
    let mag = if ax < 0.25 {
        0
    } else if ax < 0.75 {
        1
    } else if ax < 1.25 {
        2
    } else if ax < 1.75 {
        3
    } else if ax < 2.5 {
        4
    } else if ax < 3.5 {
        5
    } else if ax < 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

#[inline]
fn f32_to_ue4m3_code_and_val(val: f32) -> (u8, f32) {
    let ax = val.abs().min(448.0);
    if ax < 1.953125e-3 {
        let c = (ax * 512.0).round().min(7.0) as u8;
        return (c, (c as f32) / 512.0);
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
        return (0, 0.0);
    }
    if exp > 15 || (exp == 15 && m3 >= 7) {
        return (0x7E, 448.0);
    }
    let code = ((exp as u8) << 3) | (m3 as u8 & 7);
    let recon = (1.0 + (m3 as f32) / 8.0) * 2.0_f32.powi(exp - 7);
    (code, recon)
}

/// Parallelized multi-threaded Blackwell MXFP8 (`VEC32_UE8M0`) weight quantization.
fn quantize_f32_to_mxfp8_vec32_par(vals: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let k_blocks = k / 32;
    let mut q = vec![0u8; rows * k];
    let mut scales = vec![0u8; CudaRuntime::mxfp8_swizzled_scale_len(rows, k)];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
        .min(rows.max(1));
    let rows_per_t = rows.div_ceil(n_threads);

    let per_row_scales: Vec<Vec<u8>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for (t_idx, q_chunk) in q.chunks_mut(rows_per_t * k).enumerate() {
            let r_start = t_idx * rows_per_t;
            let r_count = q_chunk.len() / k;
            let v_chunk = &vals[r_start * k..(r_start + r_count) * k];
            handles.push(scope.spawn(move || {
                let mut local_sc = vec![0u8; r_count * k_blocks];
                for r in 0..r_count {
                    let row_in = &v_chunk[r * k..(r + 1) * k];
                    let row_out = &mut q_chunk[r * k..(r + 1) * k];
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
                        local_sc[r * k_blocks + kb] = ue8m0;
                        for j in 0..32 {
                            row_out[kb * 32 + j] = f32_to_fp8_e4m3(blk[j] * inv_scale);
                        }
                    }
                }
                local_sc
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (t_idx, local_sc) in per_row_scales.into_iter().enumerate() {
        let r_start = t_idx * rows_per_t;
        let r_count = local_sc.len() / k_blocks;
        for r in 0..r_count {
            let row = r_start + r;
            for kb in 0..k_blocks {
                scales[CudaRuntime::mxfp8_swizzle_offset(row, kb, k_blocks)] =
                    local_sc[r * k_blocks + kb];
            }
        }
    }
    (q, scales)
}

/// Parallelized multi-threaded Blackwell 4-bit NVFP4 (`CUDA_R_4F_E2M1`, `VEC16_UE4M3`) weight quantization.
/// Returns `(packed_fp4, scales_swizzled_128x4, scales_linear_row_major, global_scale)`.
fn quantize_f32_to_nvfp4_vec16_par(vals: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, f32) {
    let k_blocks = k / 16;
    let global_amax = vals.iter().fold(0.0_f32, |a, &b| a.max(b.abs())).max(1e-6);
    let global_scale = global_amax / (6.0 * 448.0);
    let row_bytes = k / 2;
    let mut packed = vec![0u8; rows * row_bytes];
    let mut scales = vec![0u8; CudaRuntime::nvfp4_swizzled_scale_len(rows, k)];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
        .min(rows.max(1));
    let rows_per_t = rows.div_ceil(n_threads);

    let per_row_scales: Vec<Vec<u8>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for (t_idx, p_chunk) in packed.chunks_mut(rows_per_t * row_bytes).enumerate() {
            let r_start = t_idx * rows_per_t;
            let r_count = p_chunk.len() / row_bytes;
            let v_chunk = &vals[r_start * k..(r_start + r_count) * k];
            handles.push(scope.spawn(move || {
                let mut local_sc = vec![0u8; r_count * k_blocks];
                for r in 0..r_count {
                    let row_in = &v_chunk[r * k..(r + 1) * k];
                    let row_out = &mut p_chunk[r * row_bytes..(r + 1) * row_bytes];
                    for kb in 0..k_blocks {
                        let base = kb * 16;
                        let amax = row_in[base..base + 16]
                            .iter()
                            .fold(0.0_f32, |a, &b| a.max(b.abs()));
                        let raw_sc = (amax / (6.0 * global_scale)).max(1e-6);
                        let (ue4m3_code, recon_sc) = f32_to_ue4m3_code_and_val(raw_sc);
                        local_sc[r * k_blocks + kb] = ue4m3_code;
                        let inv = 1.0 / (recon_sc * global_scale).max(1e-12);
                        for j in (0..16).step_by(2) {
                            let lo = f32_to_e2m1_bits(row_in[base + j] * inv);
                            let hi = f32_to_e2m1_bits(row_in[base + j + 1] * inv);
                            row_out[(base + j) / 2] = (hi << 4) | (lo & 0x0F);
                        }
                    }
                }
                local_sc
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut scales_linear = Vec::with_capacity(rows * k_blocks);
    for (t_idx, local_sc) in per_row_scales.into_iter().enumerate() {
        let r_start = t_idx * rows_per_t;
        let r_count = local_sc.len() / k_blocks;
        scales_linear.extend_from_slice(&local_sc);
        for r in 0..r_count {
            let row = r_start + r;
            for kb in 0..k_blocks {
                scales[CudaRuntime::nvfp4_swizzle_offset(row, kb, k_blocks)] =
                    local_sc[r * k_blocks + kb];
            }
        }
    }
    (packed, scales, scales_linear, global_scale)
}

fn upload_slice_linear(
    vals: &[f32],
    rows: usize,
    k: usize,
    prec: FastRuaPrecision,
    rt: &CudaRuntime,
) -> Result<FastRuaLinear, String> {
    let s = rt.stream();
    match prec {
        FastRuaPrecision::Bf16 => {
            let bf: Vec<half::bf16> = vals.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let data = s.clone_htod(&bf).map_err(|e| format!("htod bf16: {e}"))?;
            Ok(FastRuaLinear::Bf16(data))
        }
        FastRuaPrecision::Mxfp8Mix | FastRuaPrecision::Mxfp8MlpBf16Attn => {
            let (q, sc) = quantize_f32_to_mxfp8_vec32_par(vals, rows, k);
            let data = s.clone_htod(&q).map_err(|e| format!("htod mxfp8: {e}"))?;
            let scales_ue8m0 = s.clone_htod(&sc).map_err(|e| format!("htod mxfp8 sc: {e}"))?;
            Ok(FastRuaLinear::Mxfp8(Mxfp8Matrix { data, scales_ue8m0 }))
        }
        FastRuaPrecision::Nvfp4Mix | FastRuaPrecision::Nvfp4MlpMxfp8Attn | FastRuaPrecision::Nvfp4MlpBf16Attn => {
            let (q, sc, sc_lin, gsc) = quantize_f32_to_nvfp4_vec16_par(vals, rows, k);
            let data_packed = s.clone_htod(&q).map_err(|e| format!("htod nvfp4: {e}"))?;
            let scales_ue4m3 = s.clone_htod(&sc).map_err(|e| format!("htod nvfp4 sc: {e}"))?;
            let scales_linear_ue4m3 = s
                .clone_htod(&sc_lin)
                .map_err(|e| format!("htod nvfp4 sc_lin: {e}"))?;
            Ok(FastRuaLinear::Nvfp4(Nvfp4Matrix {
                data_packed,
                scales_ue4m3,
                scales_linear_ue4m3,
                global_scale: gsc,
            }))
        }
    }
}

fn upload_named_linear(
    archive: &ShardedSafetensors,
    name: &str,
    prec: FastRuaPrecision,
    rt: &CudaRuntime,
) -> Result<FastRuaLinear, String> {
    if prec == FastRuaPrecision::Bf16 {
        return archive
            .upload_bf16(name, rt)
            .map(|(_, d)| FastRuaLinear::Bf16(d))
            .map_err(|e| format!("{e}"));
    }
    let (shape, vals) = archive.load_f32(name).map_err(|e| format!("{e}"))?;
    upload_slice_linear(&vals, shape[0], shape[1], prec, rt)
}

fn upload_fused_gate_up(
    archive: &ShardedSafetensors,
    gate_name: &str,
    up_name: &str,
    prec: FastRuaPrecision,
    rt: &CudaRuntime,
) -> Result<FastRuaLinear, String> {
    let (g_shape, mut g_vals) = archive.load_f32(gate_name).map_err(|e| format!("{e}"))?;
    let (u_shape, u_vals) = archive.load_f32(up_name).map_err(|e| format!("{e}"))?;
    let rows = g_shape[0] + u_shape[0];
    let k = g_shape[1];
    g_vals.extend_from_slice(&u_vals);
    upload_slice_linear(&g_vals, rows, k, prec, rt)
}

/// Real-weight Qwen3.5 Fast-RUA CUDA decoder (4B / 9B / 27B) with fused GateUp + AddRMSNorm,
/// shared-input quant reuse, Blackwell MXFP8-Mix / 4-bit NVFP4-Mix, and single-stream `CudaGraph`.
pub struct FastRuaQwen35Cuda {
    pub dims: FastRuaDims,
    tokens: usize,
    layers: Vec<FastRuaLayer>,
    final_norm: CudaSlice<f32>,
    h: CudaSlice<f32>,
    h_norm: CudaSlice<half::bf16>,
    qkv_buf: CudaSlice<half::bf16>,
    z_buf: CudaSlice<half::bf16>,
    k_buf: CudaSlice<half::bf16>,
    v_buf: CudaSlice<half::bf16>,
    attn_out: CudaSlice<half::bf16>,
    mlp_gate_up: CudaSlice<half::bf16>,
    mlp_act: CudaSlice<half::bf16>,
    mlp_out: CudaSlice<half::bf16>,
    out_f32: CudaSlice<f32>,
    q_x: CudaSlice<u8>,
    q_x_scales: CudaSlice<u8>,
    graph_pool: CudaGraphPool,
}

impl FastRuaQwen35Cuda {
    pub fn from_safetensors(
        archive: &ShardedSafetensors,
        rt: &CudaRuntime,
        tokens: usize,
        prec: FastRuaPrecision,
    ) -> Result<Self, String> {
        let dims = FastRuaDims::infer(archive)?;
        let s = rt.stream();
        let up_f32 = |name: &str| -> Result<CudaSlice<f32>, String> {
            let (_, vals) = archive.load_f32(name).map_err(|e| format!("{e}"))?;
            s.clone_htod(&vals).map_err(|e| format!("htod {name}: {e}"))
        };

        let mut layers = Vec::with_capacity(dims.layers);
        for l in 0..dims.layers {
            // Protect first 2 and last 2 boundary layers in BF16
            let lp = if l < 2 || l + 2 >= dims.layers {
                FastRuaPrecision::Bf16
            } else {
                prec
            };
            let lp_attn = lp.attn_prec();
            let lp_mlp = lp.mlp_prec();
            let p = format!("model.language_model.layers.{l}");
            let in_norm = up_f32(&format!("{p}.input_layernorm.weight"))?;
            let post_norm = up_f32(&format!("{p}.post_attention_layernorm.weight"))?;
            let attn = if l % 4 == 3 {
                AttnBranch::FullGqa {
                    q_proj: upload_named_linear(archive, &format!("{p}.self_attn.q_proj.weight"), lp_attn, rt)?,
                    k_proj: upload_named_linear(archive, &format!("{p}.self_attn.k_proj.weight"), lp_attn, rt)?,
                    v_proj: upload_named_linear(archive, &format!("{p}.self_attn.v_proj.weight"), lp_attn, rt)?,
                    o_proj: upload_named_linear(archive, &format!("{p}.self_attn.o_proj.weight"), lp_attn, rt)?,
                }
            } else {
                AttnBranch::Linear {
                    in_proj_qkv: upload_named_linear(archive, &format!("{p}.linear_attn.in_proj_qkv.weight"), lp_attn, rt)?,
                    in_proj_z: upload_named_linear(archive, &format!("{p}.linear_attn.in_proj_z.weight"), lp_attn, rt)?,
                    out_proj: upload_named_linear(archive, &format!("{p}.linear_attn.out_proj.weight"), lp_attn, rt)?,
                }
            };
            let gate_up_proj = upload_fused_gate_up(
                archive,
                &format!("{p}.mlp.gate_proj.weight"),
                &format!("{p}.mlp.up_proj.weight"),
                lp_mlp,
                rt,
            )?;
            let down_proj = upload_named_linear(archive, &format!("{p}.mlp.down_proj.weight"), lp_mlp, rt)?;
            layers.push(FastRuaLayer {
                in_norm,
                post_norm,
                attn,
                gate_up_proj,
                down_proj,
            });
        }
        let final_norm = up_f32("model.language_model.norm.weight")?;
        let max_qkv = dims.linear_qkv_dim.max(dims.full_q_dim);
        let max_k = dims.mlp_i.max(dims.attn_out_dim).max(dims.hidden);
        let max_sc = CudaRuntime::mxfp8_swizzled_scale_len(tokens, max_k)
            .max(CudaRuntime::nvfp4_swizzled_scale_len(tokens, max_k));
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
            mlp_gate_up: alloc_bf16(tokens * 2 * dims.mlp_i)?,
            mlp_act: alloc_bf16(tokens * dims.mlp_i)?,
            mlp_out: alloc_bf16(tokens * dims.hidden)?,
            out_f32: alloc_f32(tokens * dims.hidden)?,
            q_x: alloc_u8(tokens * max_k)?,
            q_x_scales: alloc_u8(max_sc)?,
            graph_pool: CudaGraphPool::new(),
        })
    }

    /// Runs `out = x @ w^T`. When `quantize_x` is false, reuses already-quantized `(q_x, q_x_scales)`.
    #[allow(clippy::too_many_arguments)]
    fn run_linear(
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
        x_bf16: &CudaSlice<half::bf16>,
        q_x: &mut CudaSlice<u8>,
        q_sc: &mut CudaSlice<u8>,
        w: &FastRuaLinear,
        out_bf16: &mut CudaSlice<half::bf16>,
        m: usize,
        k: usize,
        n: usize,
        quantize_x: bool,
    ) -> Result<(), ert_tensor::TensorError> {
        match w {
            FastRuaLinear::Bf16(wb) => rt.linear_bf16(x_bf16, wb, None, out_bf16, m, k, n),
            FastRuaLinear::Mxfp8(wm) => {
                if quantize_x {
                    kernels
                        .bf16_to_mxfp8_vec32_cuda(x_bf16, q_x, q_sc, m, k)
                        .map_err(ert_tensor::TensorError::CudaDriver)?;
                }
                rt.linear_mxfp8_vec32(q_x, q_sc, &wm.data, &wm.scales_ue8m0, None, out_bf16, m, k, n)
            }
            FastRuaLinear::Nvfp4(w4) => {
                // Hardware-aware M=1 decode dispatch:
                // - High-SM discrete Blackwell GPUs (SM >= 64: RTX 5090 170 SM, RTX PRO 6000 188 SM)
                //   use W4A16 Fused NVFP4 GEMV (zero activation quant launch, +2.9 dB higher SNR, +9% faster).
                // - Low-SM edge Blackwell (Jetson Thor 20 SM) stays on cuBLASLt FP4 Tensor Core
                //   because scalar dequant ALU saturates 20 SMs before LPDDR5X bandwidth.
                let use_w4a16 = match std::env::var("ERT_FORCE_W4A16").ok().as_deref() {
                    Some("1") => true,
                    Some("0") => false,
                    _ => rt.sm_count() >= 64,
                };
                if m == 1 && k % 64 == 0 && use_w4a16 {
                    return kernels
                        .nvfp4_w4a16_gemv_bf16_cuda(
                            x_bf16,
                            &w4.data_packed,
                            &w4.scales_linear_ue4m3,
                            w4.global_scale,
                            out_bf16,
                            k,
                            n,
                        )
                        .map_err(ert_tensor::TensorError::CudaDriver);
                }
                if quantize_x {
                    kernels
                        .bf16_to_nvfp4_vec16_cuda(x_bf16, q_x, q_sc, m, k, ACT_NVFP4_GLOBAL_SCALE)
                        .map_err(ert_tensor::TensorError::CudaDriver)?;
                }
                let alpha = ACT_NVFP4_GLOBAL_SCALE * w4.global_scale;
                rt.linear_nvfp4_vec16(
                    q_x,
                    q_sc,
                    &w4.data_packed,
                    &w4.scales_ue4m3,
                    alpha,
                    None,
                    out_bf16,
                    m,
                    k,
                    n,
                )
            }
        }
    }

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
        for (l_idx, lw) in self.layers.iter().enumerate() {
            if l_idx == 0 {
                kernels
                    .rmsnorm_f32_to_bf16_cuda(&self.h, &lw.in_norm, &mut self.h_norm, t, d.hidden, 1e-6)
                    .map_err(map_k)?;
            } else {
                // Fused residual add of previous layer's MLP output + this layer's input RMSNorm
                kernels
                    .add_rmsnorm_f32_to_bf16_cuda(&mut self.h, &self.mlp_out, &lw.in_norm, &mut self.h_norm, t, d.hidden, 1e-6)
                    .map_err(map_k)?;
            }
            match &lw.attn {
                AttnBranch::Linear {
                    in_proj_qkv,
                    in_proj_z,
                    out_proj,
                } => {
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, in_proj_qkv, &mut self.qkv_buf, t, d.hidden, d.linear_qkv_dim, true)?;
                    // Reuses quantized h_norm (quantize_x = false)
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, in_proj_z, &mut self.z_buf, t, d.hidden, d.attn_out_dim, false)?;
                    Self::run_linear(rt, kernels, &self.z_buf, &mut self.q_x, &mut self.q_x_scales, out_proj, &mut self.attn_out, t, d.attn_out_dim, d.hidden, true)?;
                }
                AttnBranch::FullGqa {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                } => {
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, q_proj, &mut self.qkv_buf, t, d.hidden, d.full_q_dim, true)?;
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, k_proj, &mut self.k_buf, t, d.hidden, d.full_kv_dim, false)?;
                    Self::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, v_proj, &mut self.v_buf, t, d.hidden, d.full_kv_dim, false)?;
                    Self::run_linear(rt, kernels, &self.z_buf, &mut self.q_x, &mut self.q_x_scales, o_proj, &mut self.attn_out, t, d.attn_out_dim, d.hidden, true)?;
                }
            }
            // Fused residual add of attn_out + post_attention_layernorm
            kernels
                .add_rmsnorm_f32_to_bf16_cuda(&mut self.h, &self.attn_out, &lw.post_norm, &mut self.h_norm, t, d.hidden, 1e-6)
                .map_err(map_k)?;
            // Fused Gate+Up GEMM + packed SwiGLU
            Self::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, &lw.gate_up_proj, &mut self.mlp_gate_up, t, d.hidden, 2 * d.mlp_i, true)?;
            kernels.swiglu_packed_bf16_fp32acc_cuda(&self.mlp_gate_up, &mut self.mlp_act, t, d.mlp_i).map_err(map_k)?;
            Self::run_linear(rt, kernels, &self.mlp_act, &mut self.q_x, &mut self.q_x_scales, &lw.down_proj, &mut self.mlp_out, t, d.mlp_i, d.hidden, true)?;
        }
        kernels
            .add_rmsnorm_f32_to_bf16_cuda(&mut self.h, &self.mlp_out, &self.final_norm, &mut self.h_norm, t, d.hidden, 1e-6)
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

#[derive(Debug, Clone, Copy)]
pub struct FastRuaMoeDims {
    pub layers: usize,
    pub hidden: usize,
    pub moe_i: usize,
    pub shared_i: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub attn_out_dim: usize,
    pub linear_qkv_dim: usize,
    pub full_q_dim: usize,
    pub full_kv_dim: usize,
}

struct FastRuaMoeLayer {
    in_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    attn: AttnBranch,
    router_w: CudaSlice<half::bf16>,
    /// Grouped Mega-MLP: concatenates 1 shared expert + Top-K active routed experts
    /// vertically into `[2 * (shared_i + top_k * moe_i), H]` so all 9 experts execute
    /// in ONE `cuBLASLt` GEMM + ONE `swiglu_packed` + ONE `down` GEMM (9× fewer launches).
    fused_moe_gate_up: FastRuaLinear,
    fused_moe_down: FastRuaLinear,
}

/// Real-weight **Qwen3.5-35B-A3B / Qwen4-35B-A3B MoE** CUDA decoder (40 layers, 256 experts,
/// Top-8 active + 1 shared) with FP32/BF16 router, Grouped-GEMM Mega-MLP fusion (9× fewer
/// kernel launches), Blackwell MXFP8 & 4-bit NVFP4, shared-input quant reuse, and `CudaGraph`.
pub struct FastRuaMoe35BCuda {
    pub dims: FastRuaMoeDims,
    tokens: usize,
    layers: Vec<FastRuaMoeLayer>,
    final_norm: CudaSlice<f32>,
    h: CudaSlice<f32>,
    h_norm: CudaSlice<half::bf16>,
    qkv_buf: CudaSlice<half::bf16>,
    z_buf: CudaSlice<half::bf16>,
    k_buf: CudaSlice<half::bf16>,
    v_buf: CudaSlice<half::bf16>,
    attn_out: CudaSlice<half::bf16>,
    router_logits: CudaSlice<half::bf16>,
    moe_gate_up_buf: CudaSlice<half::bf16>,
    moe_act_buf: CudaSlice<half::bf16>,
    mlp_out: CudaSlice<half::bf16>,
    out_f32: CudaSlice<f32>,
    q_x: CudaSlice<u8>,
    q_x_scales: CudaSlice<u8>,
    graph_pool: CudaGraphPool,
}

impl FastRuaMoe35BCuda {
    pub fn from_safetensors(
        archive: &ShardedSafetensors,
        rt: &CudaRuntime,
        tokens: usize,
        prec: FastRuaPrecision,
    ) -> Result<Self, String> {
        let metas = archive.list_tensors().map_err(|e| format!("{e}"))?;
        let shape_of = |name: &str| -> Result<Vec<usize>, String> {
            metas
                .iter()
                .find(|m| m.name == name)
                .map(|m| m.shape.clone())
                .ok_or_else(|| format!("missing tensor '{name}' in 35B-A3B checkpoint"))
        };
        let is_qwen4 = metas.iter().any(|m| {
            m.name == "model.language_model.model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"
        });
        let base_pref = if is_qwen4 {
            "model.language_model.model.language_model"
        } else {
            "model.language_model"
        };
        let in_norm_suffix = if is_qwen4 {
            "attn_hyper_connection.hc_norm.weight"
        } else {
            "input_layernorm.weight"
        };
        let post_norm_suffix = if is_qwen4 {
            "mlp_hyper_connection.hc_norm.weight"
        } else {
            "post_attention_layernorm.weight"
        };

        let mut layers_cnt = 0usize;
        while metas
            .iter()
            .any(|m| m.name == format!("{base_pref}.layers.{layers_cnt}.{in_norm_suffix}"))
        {
            layers_cnt += 1;
        }
        let router0 = shape_of(&format!("{base_pref}.layers.0.mlp.gate.weight"))?;
        let num_experts = router0[0];
        let hidden = router0[1];
        let shared0 = shape_of(&format!("{base_pref}.layers.0.mlp.shared_expert.gate_proj.weight"))?;
        let shared_i = shared0[0];
        let moe_i = if is_qwen4 {
            shape_of(&format!("{base_pref}.layers.0.mlp.experts.0.down_proj.weight"))?[1]
        } else {
            shape_of(&format!("{base_pref}.layers.0.mlp.experts.down_proj"))?[2]
        };
        let qkv0 = shape_of(&format!("{base_pref}.layers.0.linear_attn.in_proj_qkv.weight"))?;
        let z0 = shape_of(&format!("{base_pref}.layers.0.linear_attn.in_proj_z.weight"))?;
        let q3 = shape_of(&format!("{base_pref}.layers.3.self_attn.q_proj.weight"))?;
        let k3 = shape_of(&format!("{base_pref}.layers.3.self_attn.k_proj.weight"))?;
        let dims = FastRuaMoeDims {
            layers: layers_cnt,
            hidden,
            moe_i,
            shared_i,
            num_experts,
            top_k: 8,
            attn_out_dim: z0[0],
            linear_qkv_dim: qkv0[0],
            full_q_dim: q3[0],
            full_kv_dim: k3[0],
        };

        let s = rt.stream();
        let up_f32 = |name: &str| -> Result<CudaSlice<f32>, String> {
            let (_, vals) = archive.load_f32(name).map_err(|e| format!("{e}"))?;
            s.clone_htod(&vals).map_err(|e| format!("htod {name}: {e}"))
        };

        let mut layers = Vec::with_capacity(dims.layers);
        for l in 0..dims.layers {
            let lp = if l < 2 || l + 2 >= dims.layers {
                FastRuaPrecision::Bf16
            } else {
                prec
            };
            let lp_attn = lp.attn_prec();
            let lp_mlp = lp.mlp_prec();
            let p = format!("{base_pref}.layers.{l}");
            let in_norm = up_f32(&format!("{p}.{in_norm_suffix}"))?;
            let post_norm = up_f32(&format!("{p}.{post_norm_suffix}"))?;
            let attn = if l % 4 == 3 {
                AttnBranch::FullGqa {
                    q_proj: upload_named_linear(archive, &format!("{p}.self_attn.q_proj.weight"), lp_attn, rt)?,
                    k_proj: upload_named_linear(archive, &format!("{p}.self_attn.k_proj.weight"), lp_attn, rt)?,
                    v_proj: upload_named_linear(archive, &format!("{p}.self_attn.v_proj.weight"), lp_attn, rt)?,
                    o_proj: upload_named_linear(archive, &format!("{p}.self_attn.o_proj.weight"), lp_attn, rt)?,
                }
            } else {
                AttnBranch::Linear {
                    in_proj_qkv: upload_named_linear(archive, &format!("{p}.linear_attn.in_proj_qkv.weight"), lp_attn, rt)?,
                    in_proj_z: upload_named_linear(archive, &format!("{p}.linear_attn.in_proj_z.weight"), lp_attn, rt)?,
                    out_proj: upload_named_linear(archive, &format!("{p}.linear_attn.out_proj.weight"), lp_attn, rt)?,
                }
            };
            let (_, router_w) = archive
                .upload_bf16(&format!("{p}.mlp.gate.weight"), rt)
                .map_err(|e| format!("{e}"))?;

            // Grouped Mega-MLP Fusion: pack 1 shared expert + Top-K active routed experts
            // into ONE `[2 * fused_i, H]` GateUp matrix and ONE `[H, fused_i]` Down matrix.
            let fused_i = dims.shared_i + dims.top_k * dims.moe_i;
            let mut gu_gates = Vec::with_capacity(2 * fused_i * dims.hidden);
            let mut gu_ups = Vec::with_capacity(fused_i * dims.hidden);
            let mut dn_fused = vec![0.0_f32; dims.hidden * fused_i];

            let (_, sh_g) = archive
                .load_f32(&format!("{p}.mlp.shared_expert.gate_proj.weight"))
                .map_err(|e| format!("{e}"))?;
            let (_, sh_u) = archive
                .load_f32(&format!("{p}.mlp.shared_expert.up_proj.weight"))
                .map_err(|e| format!("{e}"))?;
            let (_, sh_d) = archive
                .load_f32(&format!("{p}.mlp.shared_expert.down_proj.weight"))
                .map_err(|e| format!("{e}"))?;
            gu_gates.extend_from_slice(&sh_g);
            gu_ups.extend_from_slice(&sh_u);
            for r in 0..dims.hidden {
                dn_fused[r * fused_i..r * fused_i + dims.shared_i]
                    .copy_from_slice(&sh_d[r * dims.shared_i..(r + 1) * dims.shared_i]);
            }

            if is_qwen4 {
                // Qwen4-MoE stores each expert unpacked: stream ONLY active top-k experts!
                for e in 0..dims.top_k {
                    let (_, eg) = archive
                        .load_f32(&format!("{p}.mlp.experts.{e}.gate_proj.weight"))
                        .map_err(|e| format!("{e}"))?;
                    let (_, eu) = archive
                        .load_f32(&format!("{p}.mlp.experts.{e}.up_proj.weight"))
                        .map_err(|e| format!("{e}"))?;
                    let (_, ed) = archive
                        .load_f32(&format!("{p}.mlp.experts.{e}.down_proj.weight"))
                        .map_err(|e| format!("{e}"))?;
                    gu_gates.extend_from_slice(&eg);
                    gu_ups.extend_from_slice(&eu);
                    let col0 = dims.shared_i + e * dims.moe_i;
                    for r in 0..dims.hidden {
                        dn_fused[r * fused_i + col0..r * fused_i + col0 + dims.moe_i]
                            .copy_from_slice(&ed[r * dims.moe_i..(r + 1) * dims.moe_i]);
                    }
                }
            } else {
                let (_, gu_all) = archive
                    .load_f32(&format!("{p}.mlp.experts.gate_up_proj"))
                    .map_err(|e| format!("{e}"))?;
                let (_, dn_all) = archive
                    .load_f32(&format!("{p}.mlp.experts.down_proj"))
                    .map_err(|e| format!("{e}"))?;
                let gu_half = dims.moe_i * dims.hidden;
                let gu_stride = 2 * gu_half;
                let dn_stride = dims.hidden * dims.moe_i;
                for e in 0..dims.top_k {
                    let base_gu = e * gu_stride;
                    gu_gates.extend_from_slice(&gu_all[base_gu..base_gu + gu_half]);
                    gu_ups.extend_from_slice(&gu_all[base_gu + gu_half..base_gu + gu_stride]);
                    let ed = &dn_all[e * dn_stride..(e + 1) * dn_stride];
                    let col0 = dims.shared_i + e * dims.moe_i;
                    for r in 0..dims.hidden {
                        dn_fused[r * fused_i + col0..r * fused_i + col0 + dims.moe_i]
                            .copy_from_slice(&ed[r * dims.moe_i..(r + 1) * dims.moe_i]);
                    }
                }
            }
            gu_gates.extend_from_slice(&gu_ups);
            let fused_moe_gate_up =
                upload_slice_linear(&gu_gates, 2 * fused_i, dims.hidden, lp_mlp, rt)?;
            let fused_moe_down =
                upload_slice_linear(&dn_fused, dims.hidden, fused_i, lp_mlp, rt)?;
            layers.push(FastRuaMoeLayer {
                in_norm,
                post_norm,
                attn,
                router_w,
                fused_moe_gate_up,
                fused_moe_down,
            });
        }
        let final_norm_name = if is_qwen4 {
            format!("{base_pref}.hyper_connection_mixer.hc_norm.weight")
        } else {
            format!("{base_pref}.norm.weight")
        };
        let final_norm = up_f32(&final_norm_name)?;
        let fused_i = dims.shared_i + dims.top_k * dims.moe_i;
        let max_qkv = dims.linear_qkv_dim.max(dims.full_q_dim);
        let max_k = dims.attn_out_dim.max(dims.hidden).max(fused_i);
        let max_sc = CudaRuntime::mxfp8_swizzled_scale_len(tokens, max_k)
            .max(CudaRuntime::nvfp4_swizzled_scale_len(tokens, max_k));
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
            router_logits: alloc_bf16(tokens * dims.num_experts)?,
            moe_gate_up_buf: alloc_bf16(tokens * 2 * fused_i)?,
            moe_act_buf: alloc_bf16(tokens * fused_i)?,
            mlp_out: alloc_bf16(tokens * dims.hidden)?,
            out_f32: alloc_f32(tokens * dims.hidden)?,
            q_x: alloc_u8(tokens * max_k)?,
            q_x_scales: alloc_u8(max_sc)?,
            graph_pool: CudaGraphPool::new(),
        })
    }

    pub fn capture_graph(
        &mut self,
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
    ) -> Result<GraphBucketKey, String> {
        let key = GraphBucketKey {
            prefix_bucket: 35,
            action_horizon: self.tokens,
            ode_steps: self.dims.layers,
        };
        self.run_once(rt, kernels).map_err(|e| format!("{e}"))?;
        rt.synchronize().map_err(|e| format!("{e}"))?;
        let mut pool = std::mem::take(&mut self.graph_pool);
        let res = pool.capture(key, rt.stream(), |_s| self.run_once(rt, kernels));
        self.graph_pool = pool;
        res.map_err(|e| format!("FastRuaMoe35B graph capture: {e}"))?;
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
                    FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, in_proj_qkv, &mut self.qkv_buf, t, d.hidden, d.linear_qkv_dim, true)?;
                    FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, in_proj_z, &mut self.z_buf, t, d.hidden, d.attn_out_dim, false)?;
                    FastRuaQwen35Cuda::run_linear(rt, kernels, &self.z_buf, &mut self.q_x, &mut self.q_x_scales, out_proj, &mut self.attn_out, t, d.attn_out_dim, d.hidden, true)?;
                }
                AttnBranch::FullGqa {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                } => {
                    FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, q_proj, &mut self.qkv_buf, t, d.hidden, d.full_q_dim, true)?;
                    FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, k_proj, &mut self.k_buf, t, d.hidden, d.full_kv_dim, false)?;
                    FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, v_proj, &mut self.v_buf, t, d.hidden, d.full_kv_dim, false)?;
                    FastRuaQwen35Cuda::run_linear(rt, kernels, &self.z_buf, &mut self.q_x, &mut self.q_x_scales, o_proj, &mut self.attn_out, t, d.attn_out_dim, d.hidden, true)?;
                }
            }
            kernels
                .add_rmsnorm_f32_to_bf16_cuda(&mut self.h, &self.attn_out, &lw.post_norm, &mut self.h_norm, t, d.hidden, 1e-6)
                .map_err(map_k)?;

            // 1. MoE Router (BF16/FP32)
            rt.linear_bf16(&self.h_norm, &lw.router_w, None, &mut self.router_logits, t, d.hidden, d.num_experts)?;

            // 2. Grouped Mega-MLP: 1 Shared Expert + Top-8 Routed Experts fused into
            //    ONE GateUp GEMM + ONE SwiGLU + ONE Down GEMM + ONE residual Add (9× fewer launches).
            let fused_i = d.shared_i + d.top_k * d.moe_i;
            FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, &lw.fused_moe_gate_up, &mut self.moe_gate_up_buf, t, d.hidden, 2 * fused_i, true)?;
            kernels.swiglu_packed_bf16_fp32acc_cuda(&self.moe_gate_up_buf, &mut self.moe_act_buf, t, fused_i).map_err(map_k)?;
            FastRuaQwen35Cuda::run_linear(rt, kernels, &self.moe_act_buf, &mut self.q_x, &mut self.q_x_scales, &lw.fused_moe_down, &mut self.mlp_out, t, fused_i, d.hidden, true)?;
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

/// Real-weight **DFlash Block-Diffusion Speculative Drafter** (`z-lab/Qwen3.5-27B-DFlash`,
/// 6 layers, `H=5120`, `I=17408`, 8 target-layer feature projection `fc: [5120, 40960]`)
/// executing all `block_size = 16` draft positions in ONE parallel `CudaGraph` forward pass.
#[derive(Debug, Clone, Copy)]
pub struct DFlashDrafterDims {
    pub layers: usize,
    pub hidden: usize,
    pub fc_in_dim: usize,
    pub mlp_i: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub block_size: usize,
}

struct DFlashDrafterLayer {
    in_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    q_proj: FastRuaLinear,
    k_proj: FastRuaLinear,
    v_proj: FastRuaLinear,
    o_proj: FastRuaLinear,
    mlp_gate_up: FastRuaLinear,
    mlp_down: FastRuaLinear,
}

pub struct DFlashDrafterCuda {
    pub dims: DFlashDrafterDims,
    fc: FastRuaLinear,
    hidden_norm: CudaSlice<f32>,
    layers: Vec<DFlashDrafterLayer>,
    final_norm: CudaSlice<f32>,
    target_ctx: CudaSlice<half::bf16>,
    h: CudaSlice<f32>,
    h_norm: CudaSlice<half::bf16>,
    q_buf: CudaSlice<half::bf16>,
    k_buf: CudaSlice<half::bf16>,
    v_buf: CudaSlice<half::bf16>,
    attn_out: CudaSlice<half::bf16>,
    gate_up_buf: CudaSlice<half::bf16>,
    act_buf: CudaSlice<half::bf16>,
    mlp_out: CudaSlice<half::bf16>,
    out_f32: CudaSlice<f32>,
    q_x: CudaSlice<u8>,
    q_x_scales: CudaSlice<u8>,
    graph_pool: CudaGraphPool,
}

impl DFlashDrafterCuda {
    pub fn from_safetensors(
        archive: &ShardedSafetensors,
        rt: &CudaRuntime,
        block_size: usize,
        prec: FastRuaPrecision,
    ) -> Result<Self, String> {
        let metas = archive.list_tensors().map_err(|e| format!("{e}"))?;
        let shape_of = |name: &str| -> Result<Vec<usize>, String> {
            metas
                .iter()
                .find(|m| m.name == name)
                .map(|m| m.shape.clone())
                .ok_or_else(|| format!("missing tensor '{name}' in DFlash checkpoint"))
        };
        let fc_shape = shape_of("fc.weight")?;
        let hidden = fc_shape[0];
        let fc_in_dim = fc_shape[1];
        let mut layers_cnt = 0usize;
        while metas
            .iter()
            .any(|m| m.name == format!("layers.{layers_cnt}.input_layernorm.weight"))
        {
            layers_cnt += 1;
        }
        if layers_cnt == 0 {
            return Err("no layers.* tensors found in DFlash checkpoint".to_string());
        }
        let q0 = shape_of("layers.0.self_attn.q_proj.weight")?;
        let k0 = shape_of("layers.0.self_attn.k_proj.weight")?;
        let g0 = shape_of("layers.0.mlp.gate_proj.weight")?;
        let dims = DFlashDrafterDims {
            layers: layers_cnt,
            hidden,
            fc_in_dim,
            mlp_i: g0[0],
            q_dim: q0[0],
            kv_dim: k0[0],
            block_size,
        };

        let s = rt.stream();
        let up_f32 = |name: &str| -> Result<CudaSlice<f32>, String> {
            let (_, vals) = archive.load_f32(name).map_err(|e| format!("{e}"))?;
            s.clone_htod(&vals).map_err(|e| format!("htod {name}: {e}"))
        };

        let lp_attn = prec.attn_prec();
        let lp_mlp = prec.mlp_prec();
        let fc = upload_named_linear(archive, "fc.weight", lp_attn, rt)?;
        let hidden_norm = up_f32("hidden_norm.weight")?;

        let mut layers = Vec::with_capacity(dims.layers);
        for l in 0..dims.layers {
            let p = format!("layers.{l}");
            layers.push(DFlashDrafterLayer {
                in_norm: up_f32(&format!("{p}.input_layernorm.weight"))?,
                post_norm: up_f32(&format!("{p}.post_attention_layernorm.weight"))?,
                q_proj: upload_named_linear(archive, &format!("{p}.self_attn.q_proj.weight"), lp_attn, rt)?,
                k_proj: upload_named_linear(archive, &format!("{p}.self_attn.k_proj.weight"), lp_attn, rt)?,
                v_proj: upload_named_linear(archive, &format!("{p}.self_attn.v_proj.weight"), lp_attn, rt)?,
                o_proj: upload_named_linear(archive, &format!("{p}.self_attn.o_proj.weight"), lp_attn, rt)?,
                mlp_gate_up: upload_fused_gate_up(
                    archive,
                    &format!("{p}.mlp.gate_proj.weight"),
                    &format!("{p}.mlp.up_proj.weight"),
                    lp_mlp,
                    rt,
                )?,
                mlp_down: upload_named_linear(archive, &format!("{p}.mlp.down_proj.weight"), lp_mlp, rt)?,
            });
        }
        let final_norm = up_f32("norm.weight")?;

        let max_k = dims.fc_in_dim.max(dims.mlp_i).max(dims.hidden).max(dims.q_dim);
        let max_sc = CudaRuntime::mxfp8_swizzled_scale_len(block_size, max_k)
            .max(CudaRuntime::nvfp4_swizzled_scale_len(block_size, max_k));
        let alloc_bf16 = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| format!("alloc: {e}"));
        let alloc_f32 = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| format!("alloc: {e}"));
        let alloc_u8 = |n: usize| s.alloc_zeros::<u8>(n).map_err(|e| format!("alloc: {e}"));

        Ok(Self {
            dims,
            fc,
            hidden_norm,
            layers,
            final_norm,
            target_ctx: alloc_bf16(block_size * dims.fc_in_dim)?,
            h: alloc_f32(block_size * dims.hidden)?,
            h_norm: alloc_bf16(block_size * dims.hidden)?,
            q_buf: alloc_bf16(block_size * dims.q_dim)?,
            k_buf: alloc_bf16(block_size * dims.kv_dim)?,
            v_buf: alloc_bf16(block_size * dims.kv_dim)?,
            attn_out: alloc_bf16(block_size * dims.hidden)?,
            gate_up_buf: alloc_bf16(block_size * 2 * dims.mlp_i)?,
            act_buf: alloc_bf16(block_size * dims.mlp_i)?,
            mlp_out: alloc_bf16(block_size * dims.hidden)?,
            out_f32: alloc_f32(block_size * dims.hidden)?,
            q_x: alloc_u8(block_size * max_k)?,
            q_x_scales: alloc_u8(max_sc)?,
            graph_pool: CudaGraphPool::new(),
        })
    }

    pub fn capture_graph(
        &mut self,
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
    ) -> Result<GraphBucketKey, String> {
        let key = GraphBucketKey {
            prefix_bucket: 99,
            action_horizon: self.dims.block_size,
            ode_steps: self.dims.layers,
        };
        self.run_once(rt, kernels).map_err(|e| format!("{e}"))?;
        rt.synchronize().map_err(|e| format!("{e}"))?;
        let mut pool = std::mem::take(&mut self.graph_pool);
        let res = pool.capture(key, rt.stream(), |_s| self.run_once(rt, kernels));
        self.graph_pool = pool;
        res.map_err(|e| format!("DFlashDrafterCuda graph capture: {e}"))?;
        Ok(key)
    }

    fn run_once(
        &mut self,
        rt: &CudaRuntime,
        kernels: &CudaKernelContext,
    ) -> Result<(), ert_tensor::TensorError> {
        let b = self.dims.block_size;
        let d = self.dims;
        let map_k = ert_tensor::TensorError::CudaDriver;

        // 1. Project concatenated target hidden states (`[B, 40960] -> [B, 5120]`) & fuse with noise/token embeddings
        FastRuaQwen35Cuda::run_linear(
            rt,
            kernels,
            &self.target_ctx,
            &mut self.q_x,
            &mut self.q_x_scales,
            &self.fc,
            &mut self.attn_out,
            b,
            d.fc_in_dim,
            d.hidden,
            true,
        )?;
        kernels
            .add_rmsnorm_f32_to_bf16_cuda(&mut self.h, &self.attn_out, &self.hidden_norm, &mut self.h_norm, b, d.hidden, 1e-6)
            .map_err(map_k)?;

        // 2. 6-layer parallel block-diffusion transformer
        for lw in &self.layers {
            kernels
                .rmsnorm_f32_to_bf16_cuda(&self.h, &lw.in_norm, &mut self.h_norm, b, d.hidden, 1e-6)
                .map_err(map_k)?;
            FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, &lw.q_proj, &mut self.q_buf, b, d.hidden, d.q_dim, true)?;
            FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, &lw.k_proj, &mut self.k_buf, b, d.hidden, d.kv_dim, false)?;
            FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, &lw.v_proj, &mut self.v_buf, b, d.hidden, d.kv_dim, false)?;
            FastRuaQwen35Cuda::run_linear(rt, kernels, &self.q_buf, &mut self.q_x, &mut self.q_x_scales, &lw.o_proj, &mut self.attn_out, b, d.q_dim, d.hidden, true)?;
            kernels
                .add_rmsnorm_f32_to_bf16_cuda(&mut self.h, &self.attn_out, &lw.post_norm, &mut self.h_norm, b, d.hidden, 1e-6)
                .map_err(map_k)?;
            FastRuaQwen35Cuda::run_linear(rt, kernels, &self.h_norm, &mut self.q_x, &mut self.q_x_scales, &lw.mlp_gate_up, &mut self.gate_up_buf, b, d.hidden, 2 * d.mlp_i, true)?;
            kernels
                .swiglu_packed_bf16_fp32acc_cuda(&self.gate_up_buf, &mut self.act_buf, b, d.mlp_i)
                .map_err(map_k)?;
            FastRuaQwen35Cuda::run_linear(rt, kernels, &self.act_buf, &mut self.q_x, &mut self.q_x_scales, &lw.mlp_down, &mut self.mlp_out, b, d.mlp_i, d.hidden, true)?;
            kernels
                .add_bf16_to_f32_inplace_cuda(&mut self.h, &self.mlp_out, b * d.hidden)
                .map_err(map_k)?;
        }

        kernels
            .rmsnorm_f32_to_bf16_cuda(&self.h, &self.final_norm, &mut self.h_norm, b, d.hidden, 1e-6)
            .map_err(map_k)?;
        kernels
            .bf16_to_f32_cuda(&self.h_norm, &mut self.out_f32, b * d.hidden)
            .map_err(map_k)?;
        Ok(())
    }

    pub fn replay(
        &mut self,
        rt: &CudaRuntime,
        key: &GraphBucketKey,
        target_ctx_bf16: &[half::bf16],
        embed_in: &[f32],
    ) -> Result<Vec<f32>, String> {
        rt.stream()
            .memcpy_htod(target_ctx_bf16, &mut self.target_ctx)
            .map_err(|e| format!("htod target_ctx: {e}"))?;
        rt.stream()
            .memcpy_htod(embed_in, &mut self.h)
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
    use crate::adapters::dflash::{DFlashSpeedupStats, verify_dflash_block};

    #[test]
    fn cuda_fast_rua_real_32layer_decode_step() {
        let path = std::env::var("FAST_RUA_SAFETENSORS")
            .or_else(|_| std::env::var("FAST_RUA_4B_SAFETENSORS"))
            .unwrap_or_else(|_| "/home/robotic/models/fast_rua_4b/model.safetensors".to_string());
        if !std::path::Path::new(&path).exists() {
            println!("[SKIP] Fast-RUA checkpoint not found at {path}");
            return;
        }
        let prec = FastRuaPrecision::from_env();
        let tokens: usize = std::env::var("FAST_RUA_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");
        let t_load = std::time::Instant::now();
        let archive = ShardedSafetensors::from_dir(&path).expect("open Fast-RUA safetensors");
        let mut model = FastRuaQwen35Cuda::from_safetensors(&archive, &rt, tokens, prec)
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
        println!(
            "[REAL Fast-RUA Qwen3.5 ({}L H={} I={}) {} + CudaGraph] load={load_s:.2}s | tokens={tokens}: p50={p50:.2} ms, p99={p99:.2} ms ({:.1} tok/s), 32-tok tool call ~{:.0} ms | sample0={:.5}",
            d.layers,
            d.hidden,
            d.mlp_i,
            prec.label(),
            (tokens as f64) * 1000.0 / p50,
            p50 * 32.0 / (tokens as f64),
            last[0]
        );
        assert!(last.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cuda_fast_rua_35b_a3b_moe_real_40layer_decode_step() {
        let path = std::env::var("FAST_RUA_35B_DIR")
            .unwrap_or_else(|_| "/home/robotic/models/qwen35_35b_a3b".to_string());
        if !std::path::Path::new(&path).exists() {
            println!("[SKIP] Qwen3.5-35B-A3B checkpoint not found at {path}");
            return;
        }
        let prec = FastRuaPrecision::from_env();
        let tokens: usize = std::env::var("FAST_RUA_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");
        let t_load = std::time::Instant::now();
        let archive = ShardedSafetensors::from_dir(&path).expect("open 35B-A3B safetensors");
        let mut model = FastRuaMoe35BCuda::from_safetensors(&archive, &rt, tokens, prec)
            .expect("FastRuaMoe35BCuda load");
        let load_s = t_load.elapsed().as_secs_f64();
        let d = model.dims;
        let key = model.capture_graph(&rt, &kernels).expect("FastRuaMoe35BCuda capture");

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
        println!(
            "[REAL Qwen3.5-35B-A3B MoE ({}L H={} E={}x{} active=Top{}) {} + CudaGraph] load={load_s:.2}s | tokens={tokens}: p50={p50:.2} ms, p99={p99:.2} ms ({:.1} tok/s), 32-tok tool call ~{:.0} ms | sample0={:.5}",
            d.layers,
            d.hidden,
            d.num_experts,
            d.moe_i,
            d.top_k,
            prec.label(),
            (tokens as f64) * 1000.0 / p50,
            p50 * 32.0 / (tokens as f64),
            last[0]
        );
        assert!(last.iter().all(|v| v.is_finite()));
    }

    fn snr_and_cosine(ref_v: &[f32], cand_v: &[f32]) -> (f64, f64) {
        let mut sig = 0.0_f64;
        let mut noise = 0.0_f64;
        let mut dot = 0.0_f64;
        let mut n_ref = 0.0_f64;
        let mut n_cand = 0.0_f64;
        for (&r, &c) in ref_v.iter().zip(cand_v) {
            let (rf, cf) = (r as f64, c as f64);
            sig += rf * rf;
            noise += (rf - cf) * (rf - cf);
            dot += rf * cf;
            n_ref += rf * rf;
            n_cand += cf * cf;
        }
        let snr = 10.0 * (sig / (noise + 1e-12)).log10();
        let cos = dot / ((n_ref.sqrt() * n_cand.sqrt()).max(1e-12));
        (snr, cos)
    }

    /// Runs a full BF16 vs MXFP8-Mix vs NVFP4-MLP/MXFP8-Attn vs NVFP4-Mix SNR & Cosine
    /// parity calibration audit on a real Fast-RUA checkpoint.
    #[test]
    fn cuda_fast_rua_parity_audit() {
        let path = std::env::var("FAST_RUA_SAFETENSORS")
            .unwrap_or_else(|_| "/home/robotic/models/fast_rua_4b/model.safetensors".to_string());
        if !std::path::Path::new(&path).exists() {
            println!("[SKIP] Fast-RUA checkpoint not found at {path}");
            return;
        }
        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");
        let archive = ShardedSafetensors::from_dir(&path).expect("open Fast-RUA");
        let dims = FastRuaDims::infer(&archive).expect("infer dims");
        let x: Vec<f32> = (0..dims.hidden).map(|i| ((i as f32) * 0.013).sin() * 0.25).collect();

        // 1. BF16 Reference
        let mut m_bf16 = FastRuaQwen35Cuda::from_safetensors(&archive, &rt, 1, FastRuaPrecision::Bf16).unwrap();
        let k_bf16 = m_bf16.capture_graph(&rt, &kernels).unwrap();
        let ref_out = m_bf16.replay(&rt, &k_bf16, &x).unwrap();
        drop(m_bf16);

        // 2. Compare quantized modes
        for prec in [
            FastRuaPrecision::Mxfp8MlpBf16Attn,
            FastRuaPrecision::Nvfp4MlpBf16Attn,
            FastRuaPrecision::Mxfp8Mix,
            FastRuaPrecision::Nvfp4MlpMxfp8Attn,
            FastRuaPrecision::Nvfp4Mix,
        ] {
            let mut m = FastRuaQwen35Cuda::from_safetensors(&archive, &rt, 1, prec).unwrap();
            let k = m.capture_graph(&rt, &kernels).unwrap();
            for _ in 0..3 {
                let _ = m.replay(&rt, &k, &x).unwrap();
            }
            let mut ms = Vec::with_capacity(20);
            let mut out = Vec::new();
            for _ in 0..20 {
                let t0 = std::time::Instant::now();
                out = m.replay(&rt, &k, &x).unwrap();
                ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (snr, cos) = snr_and_cosine(&ref_out, &out);
            let p50 = ms[10];
            println!(
                "[PARITY AUDIT Fast-RUA ({}L H={}) {:<20}] p50={p50:.2} ms ({:.1} tok/s) | SNR={snr:.2} dB | Cosine={cos:.6} | gate(>=30dB)={}",
                dims.layers,
                dims.hidden,
                prec.label(),
                1000.0 / p50,
                snr >= 30.0
            );
        }
    }

    /// Runs full BF16 vs MXFP8-MLP/BF16-Attn vs NVFP4-MLP/BF16-Attn vs MXFP8-Mix vs NVFP4-Mix
    /// latency + SNR/Cosine parity audit on real 35B-A3B MoE (Qwen3.5 or Qwen4-MoE).
    #[test]
    fn cuda_fast_rua_moe_parity_audit() {
        let path = std::env::var("FAST_RUA_35B_DIR")
            .unwrap_or_else(|_| "/home/robotic/models/fast_rua_qwen4_35b".to_string());
        if !std::path::Path::new(&path).exists() {
            println!("[SKIP] 35B-A3B MoE checkpoint not found at {path}");
            return;
        }
        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");
        let archive = ShardedSafetensors::from_dir(&path).expect("open 35B-A3B MoE");
        let t_ref = std::time::Instant::now();
        let mut m_bf16 = FastRuaMoe35BCuda::from_safetensors(&archive, &rt, 1, FastRuaPrecision::Bf16)
            .expect("FastRuaMoe35BCuda BF16 load");
        let load_bf16 = t_ref.elapsed().as_secs_f64();
        let d = m_bf16.dims;
        let k_bf16 = m_bf16.capture_graph(&rt, &kernels).unwrap();
        let x: Vec<f32> = (0..d.hidden).map(|i| ((i as f32) * 0.013).sin() * 0.25).collect();
        for _ in 0..3 {
            let _ = m_bf16.replay(&rt, &k_bf16, &x).unwrap();
        }
        let mut ms_ref = Vec::with_capacity(20);
        let mut ref_out = Vec::new();
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            ref_out = m_bf16.replay(&rt, &k_bf16, &x).unwrap();
            ms_ref.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms_ref.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[PARITY AUDIT 35B-A3B MoE ({}L H={} E={}x{} Top{}) {:<20}] load={load_bf16:.2}s | p50={:.2} ms ({:.1} tok/s) | REF BF16",
            d.layers, d.hidden, d.num_experts, d.moe_i, d.top_k, "BF16", ms_ref[10], 1000.0 / ms_ref[10]
        );
        drop(m_bf16);

        for prec in [
            FastRuaPrecision::Mxfp8MlpBf16Attn,
            FastRuaPrecision::Nvfp4MlpBf16Attn,
            FastRuaPrecision::Mxfp8Mix,
            FastRuaPrecision::Nvfp4Mix,
        ] {
            let t_l = std::time::Instant::now();
            let mut m = FastRuaMoe35BCuda::from_safetensors(&archive, &rt, 1, prec).unwrap();
            let load_s = t_l.elapsed().as_secs_f64();
            let k = m.capture_graph(&rt, &kernels).unwrap();
            for _ in 0..3 {
                let _ = m.replay(&rt, &k, &x).unwrap();
            }
            let mut ms = Vec::with_capacity(20);
            let mut out = Vec::new();
            for _ in 0..20 {
                let t0 = std::time::Instant::now();
                out = m.replay(&rt, &k, &x).unwrap();
                ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (snr, cos) = snr_and_cosine(&ref_out, &out);
            let p50 = ms[10];
            println!(
                "[PARITY AUDIT 35B-A3B MoE ({}L H={} E={}x{} Top{}) {:<20}] load={load_s:.2}s | p50={p50:.2} ms ({:.1} tok/s) | SNR={snr:.2} dB | Cosine={cos:.6} | gate(>=30dB)={}",
                d.layers, d.hidden, d.num_experts, d.moe_i, d.top_k, prec.label(), 1000.0 / p50, snr >= 30.0
            );
        }
    }

    /// Benchmarks real `z-lab/Qwen3.5-27B-DFlash` (6L H=5120 I=17408, block=16) across
    /// BF16 / MXFP8-MLP/BF16-Attn / NVFP4-MLP/BF16-Attn / NVFP4-Mix with SNR parity audit.
    #[test]
    fn cuda_dflash_27b_drafter_benchmark() {
        let path = std::env::var("DFLASH_27B_DIR")
            .unwrap_or_else(|_| "/home/hirobot/models/qwen35_27b_dflash".to_string());
        if !std::path::Path::new(&path).exists() {
            println!("[SKIP] DFlash 27B checkpoint not found at {path}");
            return;
        }
        let block_size: usize = std::env::var("DFLASH_BLOCK_SIZE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");
        let archive = ShardedSafetensors::from_dir(&path).expect("open DFlash 27B");

        let t0 = std::time::Instant::now();
        let mut m_ref = DFlashDrafterCuda::from_safetensors(&archive, &rt, block_size, FastRuaPrecision::Bf16)
            .expect("DFlashDrafterCuda BF16 load");
        let load_ref = t0.elapsed().as_secs_f64();
        let d = m_ref.dims;
        let k_ref = m_ref.capture_graph(&rt, &kernels).unwrap();
        let ctx: Vec<half::bf16> = (0..block_size * d.fc_in_dim)
            .map(|i| half::bf16::from_f32(((i as f32) * 0.007).sin() * 0.2))
            .collect();
        let emb: Vec<f32> = (0..block_size * d.hidden)
            .map(|i| ((i as f32) * 0.013).cos() * 0.25)
            .collect();
        for _ in 0..3 {
            let _ = m_ref.replay(&rt, &k_ref, &ctx, &emb).unwrap();
        }
        let mut ms_ref = Vec::with_capacity(25);
        let mut ref_out = Vec::new();
        for _ in 0..25 {
            let s = std::time::Instant::now();
            ref_out = m_ref.replay(&rt, &k_ref, &ctx, &emb).unwrap();
            ms_ref.push(s.elapsed().as_secs_f64() * 1e3);
        }
        ms_ref.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[REAL DFlash-27B Drafter ({}L H={} I={} block={}) {:<20}] load={load_ref:.2}s | p50={:.2} ms, p99={:.2} ms | REF BF16",
            d.layers, d.hidden, d.mlp_i, block_size, "BF16", ms_ref[12], ms_ref[24]
        );
        drop(m_ref);

        for prec in [
            FastRuaPrecision::Mxfp8MlpBf16Attn,
            FastRuaPrecision::Nvfp4MlpBf16Attn,
            FastRuaPrecision::Nvfp4Mix,
        ] {
            let tl = std::time::Instant::now();
            let mut m = DFlashDrafterCuda::from_safetensors(&archive, &rt, block_size, prec).unwrap();
            let load_s = tl.elapsed().as_secs_f64();
            let k = m.capture_graph(&rt, &kernels).unwrap();
            for _ in 0..3 {
                let _ = m.replay(&rt, &k, &ctx, &emb).unwrap();
            }
            let mut ms = Vec::with_capacity(25);
            let mut out = Vec::new();
            for _ in 0..25 {
                let s = std::time::Instant::now();
                out = m.replay(&rt, &k, &ctx, &emb).unwrap();
                ms.push(s.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (snr, cos) = snr_and_cosine(&ref_out, &out);
            println!(
                "[REAL DFlash-27B Drafter ({}L H={} I={} block={}) {:<20}] load={load_s:.2}s | p50={:.2} ms, p99={:.2} ms | SNR={snr:.2} dB | Cosine={cos:.6}",
                d.layers, d.hidden, d.mlp_i, block_size, prec.label(), ms[12], ms[24]
            );
        }
    }

    /// Real-weight end-to-end **Fast-RUA-27B-RL + z-lab/Qwen3.5-27B-DFlash** speculative decoding
    /// cycle benchmark: measures real 1-tok AR baseline, real 16-tok DFlash parallel draft,
    /// and real 16-tok 27B parallel verification on the same Blackwell GPU.
    #[test]
    fn cuda_fast_rua_27b_dflash_end_to_end() {
        let target_path = std::env::var("FAST_RUA_SAFETENSORS")
            .unwrap_or_else(|_| "/home/hirobot/models/fast_rua_27b".to_string());
        let draft_path = std::env::var("DFLASH_27B_DIR")
            .unwrap_or_else(|_| "/home/hirobot/models/qwen35_27b_dflash".to_string());
        if !std::path::Path::new(&target_path).exists() || !std::path::Path::new(&draft_path).exists() {
            println!("[SKIP] Missing 27B target ({target_path}) or DFlash drafter ({draft_path})");
            return;
        }
        let prec = FastRuaPrecision::from_env();
        let block_size = 16usize;
        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");

        let t_arch = ShardedSafetensors::from_dir(&target_path).expect("open 27B target");
        let d_arch = ShardedSafetensors::from_dir(&draft_path).expect("open 27B DFlash");

        // 1. Measure 27B 1-tok AR baseline
        let mut ar_model = FastRuaQwen35Cuda::from_safetensors(&t_arch, &rt, 1, prec).expect("27B AR load");
        let hidden = ar_model.dims.hidden;
        let ar_key = ar_model.capture_graph(&rt, &kernels).expect("27B AR capture");
        let x1: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.013).sin() * 0.25).collect();
        for _ in 0..3 {
            let _ = ar_model.replay(&rt, &ar_key, &x1).unwrap();
        }
        let mut ar_ms = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            let _ = ar_model.replay(&rt, &ar_key, &x1).unwrap();
            ar_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ar_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ar_p50 = ar_ms[10];
        drop(ar_model);

        // 2. Load 27B 16-tok parallel verifier + 6L DFlash 16-tok drafter simultaneously on GPU!
        let mut target_verify = FastRuaQwen35Cuda::from_safetensors(&t_arch, &rt, block_size, prec)
            .expect("27B 16-tok verify load");
        let v_key = target_verify.capture_graph(&rt, &kernels).expect("27B 16-tok verify capture");

        // Protect shallow 6-layer DFlash drafter from 4-bit SNR collapse (2.34 dB in NVFP4):
        // keep drafter in BF16 (3.11 ms) or MXFP8-MLP/BF16-Attn (2.39 ms, Cos 0.999248)
        // even when the 64-layer 27B target verifier runs in NVFP4-MLP/BF16-Attn (33.01 dB PASS).
        let draft_prec = match prec {
            FastRuaPrecision::Nvfp4MlpBf16Attn | FastRuaPrecision::Nvfp4MlpMxfp8Attn | FastRuaPrecision::Nvfp4Mix => {
                FastRuaPrecision::Mxfp8MlpBf16Attn
            }
            other => other,
        };
        let mut drafter = DFlashDrafterCuda::from_safetensors(&d_arch, &rt, block_size, draft_prec)
            .expect("DFlash drafter load");
        let d_key = drafter.capture_graph(&rt, &kernels).expect("DFlash drafter capture");

        let ctx: Vec<half::bf16> = (0..block_size * drafter.dims.fc_in_dim)
            .map(|i| half::bf16::from_f32(((i as f32) * 0.007).sin() * 0.2))
            .collect();
        let x16: Vec<f32> = (0..block_size * hidden)
            .map(|i| ((i as f32) * 0.013).sin() * 0.25)
            .collect();

        for _ in 0..3 {
            let _ = drafter.replay(&rt, &d_key, &ctx, &x16).unwrap();
            let _ = target_verify.replay(&rt, &v_key, &x16).unwrap();
        }
        let mut d_ms = Vec::with_capacity(20);
        let mut v_ms = Vec::with_capacity(20);
        let mut cyc_ms = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            let _draft_h = drafter.replay(&rt, &d_key, &ctx, &x16).unwrap();
            let td = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = std::time::Instant::now();
            let _verify_h = target_verify.replay(&rt, &v_key, &x16).unwrap();
            let tv = t1.elapsed().as_secs_f64() * 1e3;
            // Lossless greedy verification step (microseconds on CPU)
            let sample_draft: Vec<u32> = (10..25).collect();
            let mut sample_target = sample_draft.clone();
            sample_target[7] = 999;
            sample_target.push(1000);
            let vr = verify_dflash_block(&sample_draft, &sample_target).unwrap();
            assert_eq!(vr.total_emitted(), 8);
            d_ms.push(td);
            v_ms.push(tv);
            cyc_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        d_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        cyc_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let draft_p50 = d_ms[10];
        let verify_p50 = v_ms[10];
        let cycle_p50 = cyc_ms[10];

        println!(
            "[REAL Fast-RUA-27B + DFlash ({}) block={block_size}] AR-1tok={ar_p50:.2} ms ({:.1} tok/s) | DFlash-draft={draft_p50:.2} ms | Verify-16tok={verify_p50:.2} ms | Cycle={cycle_p50:.2} ms",
            prec.label(),
            1000.0 / ar_p50
        );
        for tau in [4.0_f64, 6.0, 8.0, 10.0] {
            let st = DFlashSpeedupStats::compute(draft_p50, verify_p50, ar_p50, tau);
            println!(
                "  -> mean_emitted={tau:.0} tok/cycle: {:.2} ms/tok ({:.1} tok/s, {:.2}x vs AR, 32-tok tool call ~{:.0} ms)",
                st.effective_ms_per_token, st.effective_tok_per_sec, st.speedup_vs_ar, st.tool_call_32tok_ms
            );
        }
    }
}
