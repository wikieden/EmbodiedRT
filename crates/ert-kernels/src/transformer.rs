//! Pure-Rust zero-allocation CPU reference kernels for Transformer & Flow Action Expert layers:
//! RoPE (FP32), online Softmax (FP32), GQA Prefix/Causal/Cross SDPA, AdaRMSNorm, SwiGLU, and GELU-tanh.

/// In-place half-split RoPE (Gemma / SmolLM / Qwen / Llama layout) with FP32 trig.
/// `x` shape: `[seq_len, num_heads, head_dim]` (row-major).
pub fn rope_fp32_inplace(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    theta_base: f32,
) {
    assert!(head_dim > 0 && head_dim % 2 == 0);
    assert_eq!(x.len(), seq_len * num_heads * head_dim);
    let half = head_dim / 2;

    for s in 0..seq_len {
        let pos = (pos_offset + s) as f64;
        for h in 0..num_heads {
            let base = (s * num_heads + h) * head_dim;
            for i in 0..half {
                let exp = -(2.0 * i as f64) / (head_dim as f64);
                let angle = pos * (theta_base as f64).powf(exp);
                let (sin_v, cos_v) = (angle.sin() as f32, angle.cos() as f32);
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                x[base + i] = x0 * cos_v - x1 * sin_v;
                x[base + half + i] = x1 * cos_v + x0 * sin_v;
            }
        }
    }
}

/// Zero-allocation row-wise FP32 Softmax over `[rows, cols]`.
pub fn softmax_fp32_into(x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    assert!(cols > 0);
    assert_eq!(x.len(), rows * cols);
    assert_eq!(out.len(), rows * cols);

    for r in 0..rows {
        let base = r * cols;
        let row_in = &x[base..base + cols];
        let row_out = &mut out[base..base + cols];
        let max_v = row_in.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f64;
        for c in 0..cols {
            let e = (row_in[c] - max_v).exp();
            row_out[c] = e;
            sum += e as f64;
        }
        let inv = (1.0 / sum) as f32;
        for v in row_out.iter_mut() {
            *v *= inv;
        }
    }
}

/// Zero-allocation AdaRMSNorm: `out = rmsnorm(x, eps) * (1.0 + scale) + shift` (FP32/FP64 acc).
/// `scale` and `shift` have shape `[hidden]` (timestep-conditioned modulation for Flow/DiT).
pub fn ada_rmsnorm_fp32_into(
    x: &[f32],
    scale: &[f32],
    shift: &[f32],
    rows: usize,
    hidden: usize,
    eps: f32,
    out: &mut [f32],
) {
    assert!(hidden > 0);
    assert_eq!(x.len(), rows * hidden);
    assert_eq!(out.len(), rows * hidden);
    assert_eq!(scale.len(), hidden);
    assert_eq!(shift.len(), hidden);

    for r in 0..rows {
        let base = r * hidden;
        let row_in = &x[base..base + hidden];
        let row_out = &mut out[base..base + hidden];
        let mean_sq: f64 = row_in.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (hidden as f64);
        let inv_rms = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
        for c in 0..hidden {
            row_out[c] = (row_in[c] * inv_rms) * (1.0 + scale[c]) + shift[c];
        }
    }
}

/// Zero-allocation fused SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_fp32_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    assert_eq!(gate.len(), out.len());
    for i in 0..gate.len() {
        let g = gate[i];
        let silu = g / (1.0 + (-g).exp());
        out[i] = silu * up[i];
    }
}

/// Zero-allocation GELU (tanh approximation, used by SigLIP ViT).
pub fn gelu_tanh_fp32_into(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    const SQRT_2_OVER_PI: f32 = 0.7978845608_f32;
    for i in 0..x.len() {
        let v = x[i];
        let inner = SQRT_2_OVER_PI * (v + 0.044715_f32 * v * v * v);
        out[i] = 0.5_f32 * v * (1.0_f32 + inner.tanh());
    }
}

/// Zero-allocation GQA Scaled Dot-Product Attention supporting:
/// - Cross-attention (`is_causal = false`, e.g. GR00T N1.7 DiT attending to frozen VLM tokens)
/// - Prefix-bidirectional + causal mask (`is_causal = true`, tokens `< prefix_len` mutually attend)
///
/// Layout: `q: [num_heads, seq_q, head_dim]`, `k/v: [num_kv_heads, seq_k, head_dim]`,
/// `out: [num_heads, seq_q, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_fp32_into(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    prefix_len: usize,
    is_causal: bool,
    out: &mut [f32],
) {
    assert!(num_heads > 0 && num_kv_heads > 0 && num_heads % num_kv_heads == 0);
    assert_eq!(q.len(), num_heads * seq_q * head_dim);
    assert_eq!(k.len(), num_kv_heads * seq_k * head_dim);
    assert_eq!(v.len(), num_kv_heads * seq_k * head_dim);
    assert_eq!(out.len(), num_heads * seq_q * head_dim);

    let group_size = num_heads / num_kv_heads;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let q_offset = seq_k.saturating_sub(seq_q);

    for h in 0..num_heads {
        let kvh = h / group_size;
        for qi in 0..seq_q {
            let q_pos = q_offset + qi;
            let q_base = (h * seq_q + qi) * head_dim;
            let o_base = q_base;

            // Online softmax over key positions in FP32/FP64.
            let mut max_score = f32::NEG_INFINITY;
            let mut sum_exp = 0.0_f64;
            for d in 0..head_dim {
                out[o_base + d] = 0.0;
            }

            for ki in 0..seq_k {
                if is_causal && ki >= prefix_len && ki > q_pos {
                    continue;
                }
                let k_base = (kvh * seq_k + ki) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += (q[q_base + d] as f64) * (k[k_base + d] as f64);
                }
                let score = (dot as f32) * scale;
                if score > max_score {
                    let rescale = if max_score.is_finite() {
                        (max_score - score).exp()
                    } else {
                        0.0
                    };
                    sum_exp = sum_exp * (rescale as f64) + 1.0;
                    for d in 0..head_dim {
                        out[o_base + d] = out[o_base + d] * rescale + v[k_base + d];
                    }
                    max_score = score;
                } else {
                    let w = (score - max_score).exp();
                    sum_exp += w as f64;
                    for d in 0..head_dim {
                        out[o_base + d] += w * v[k_base + d];
                    }
                }
            }

            let inv_sum = if sum_exp > 0.0 { (1.0 / sum_exp) as f32 } else { 0.0 };
            for d in 0..head_dim {
                out[o_base + d] *= inv_sum;
            }
        }
    }
}
