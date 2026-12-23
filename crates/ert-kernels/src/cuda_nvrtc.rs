//! Tier-1 NVIDIA / Jetson Thor CUDA kernels via `cudarc 0.19.10` + NVRTC.
//! Zero LLVM, zero CMake, shares `CudaContext` & `CudaStream` with `ert-tensor` for `CudaGraph` capture.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

use crate::preproc::PreprocessConfig;

const NORM_BLOCK: u32 = 256;
const PREPROC_BLOCK: u32 = 256;

const CUDA_KERNEL_SRC: &str = r#"
extern "C" __global__ void preprocess_rgb_u8_chw_kernel(
    const unsigned char* __restrict__ raw_hwc,
    float* __restrict__ out_chw,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    float mean_r,
    float mean_g,
    float mean_b,
    float std_r,
    float std_g,
    float std_b
) {
    int total = out_h * out_w;
    int stride = gridDim.x * blockDim.x;
    float scale_y = (float)in_h / (float)out_h;
    float scale_x = (float)in_w / (float)out_w;
    float max_y = (float)(in_h - 1);
    float max_x = (float)(in_w - 1);
    int last_y = in_h - 1;
    int last_x = in_w - 1;

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int oy = idx / out_w;
        int ox = idx % out_w;

        float raw_sy = ((float)oy + 0.5f) * scale_y - 0.5f;
        float src_y = fminf(fmaxf(raw_sy, 0.0f), max_y);
        float y0_f = floorf(src_y);
        int y0 = (int)y0_f;
        int y1 = (y0 + 1 < last_y) ? (y0 + 1) : last_y;
        float wy = src_y - y0_f;

        float raw_sx = ((float)ox + 0.5f) * scale_x - 0.5f;
        float src_x = fminf(fmaxf(raw_sx, 0.0f), max_x);
        float x0_f = floorf(src_x);
        int x0 = (int)x0_f;
        int x1 = (x0 + 1 < last_x) ? (x0 + 1) : last_x;
        float wx = src_x - x0_f;

        int i00 = (y0 * in_w + x0) * 3;
        int i01 = (y0 * in_w + x1) * 3;
        int i10 = (y1 * in_w + x0) * 3;
        int i11 = (y1 * in_w + x1) * 3;

        float w00 = (1.0f - wy) * (1.0f - wx);
        float w01 = (1.0f - wy) * wx;
        float w10 = wy * (1.0f - wx);
        float w11 = wy * wx;

        float r = w00 * (float)raw_hwc[i00]
                + w01 * (float)raw_hwc[i01]
                + w10 * (float)raw_hwc[i10]
                + w11 * (float)raw_hwc[i11];
        float g = w00 * (float)raw_hwc[i00 + 1]
                + w01 * (float)raw_hwc[i01 + 1]
                + w10 * (float)raw_hwc[i10 + 1]
                + w11 * (float)raw_hwc[i11 + 1];
        float b = w00 * (float)raw_hwc[i00 + 2]
                + w01 * (float)raw_hwc[i01 + 2]
                + w10 * (float)raw_hwc[i10 + 2]
                + w11 * (float)raw_hwc[i11 + 2];

        out_chw[idx] = (r / 255.0f - mean_r) / std_r;
        out_chw[total + idx] = (g / 255.0f - mean_g) / std_g;
        out_chw[2 * total + idx] = (b / 255.0f - mean_b) / std_b;
    }
}

__device__ __forceinline__ float block_reduce_sum_fp32(float val, float* smem) {
    int tid = threadIdx.x;
    // Warp-level tree reduction in FP32.
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();

    // First warp reduces partial warp sums (blockDim.x == 256 -> 8 warps).
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    return smem[0];
}

extern "C" __global__ void rmsnorm_fp32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int hidden,
    float eps,
    int has_gamma
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;

    float local_sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = x[base + col];
        local_sq += v * v;
    }
    float sum_sq = block_reduce_sum_fp32(local_sq, smem);
    float inv_rms = rsqrtf(sum_sq / (float)hidden + eps);

    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float y = x[base + col] * inv_rms;
        if (has_gamma != 0) {
            y *= gamma[col];
        }
        out[base + col] = y;
    }
}

extern "C" __global__ void layernorm_fp32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int hidden,
    float eps,
    int has_gamma,
    int has_beta
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;

    // Pass 1: FP32 mean.
    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        local_sum += x[base + col];
    }
    float mean = block_reduce_sum_fp32(local_sum, smem) / (float)hidden;

    // Pass 2: FP32 centered variance (avoids catastrophic cancellation).
    float local_var = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float d = x[base + col] - mean;
        local_var += d * d;
    }
    float var = block_reduce_sum_fp32(local_var, smem) / (float)hidden;
    float inv_std = rsqrtf(var + eps);

    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float y = (x[base + col] - mean) * inv_std;
        if (has_gamma != 0) {
            y *= gamma[col];
        }
        if (has_beta != 0) {
            y += beta[col];
        }
        out[base + col] = y;
    }
}

extern "C" __global__ void ada_rmsnorm_fp32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    float* __restrict__ out,
    int hidden,
    float eps
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;

    float local_sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = x[base + col];
        local_sq += v * v;
    }
    float sum_sq = block_reduce_sum_fp32(local_sq, smem);
    float inv_rms = rsqrtf(sum_sq / (float)hidden + eps);

    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        out[base + col] = (x[base + col] * inv_rms) * (1.0f + scale[col]) + shift[col];
    }
}

extern "C" __global__ void rope_fp32_inplace_kernel(
    float* __restrict__ x,
    int seq_len,
    int num_heads,
    int head_dim,
    int pos_offset,
    float theta_base
) {
    int half = head_dim >> 1;
    int total = seq_len * num_heads * half;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int i = idx % half;
        int tmp = idx / half;
        int h = tmp % num_heads;
        int s = tmp / num_heads;
        int base = (s * num_heads + h) * head_dim;

        float exponent = -2.0f * (float)i / (float)head_dim;
        float angle = (float)(pos_offset + s) * powf(theta_base, exponent);
        float sin_v, cos_v;
        sincosf(angle, &sin_v, &cos_v);

        float x0 = x[base + i];
        float x1 = x[base + half + i];
        x[base + i] = x0 * cos_v - x1 * sin_v;
        x[base + half + i] = x1 * cos_v + x0 * sin_v;
    }
}

__device__ __forceinline__ float block_reduce_max_fp32(float val, float* smem) {
    int tid = threadIdx.x;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < (blockDim.x >> 5)) ? smem[lane] : -3.402823466e38f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            m = fmaxf(m, __shfl_down_sync(0xffffffff, m, offset));
        }
        if (lane == 0) {
            smem[0] = m;
        }
    }
    __syncthreads();
    return smem[0];
}

extern "C" __global__ void softmax_fp32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int cols
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * cols;

    float local_max = -3.402823466e38f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        local_max = fmaxf(local_max, x[base + col]);
    }
    float row_max = block_reduce_max_fp32(local_max, smem);

    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float e = expf(x[base + col] - row_max);
        out[base + col] = e;
        local_sum += e;
    }
    float row_sum = block_reduce_sum_fp32(local_sum, smem);
    float inv_sum = 1.0f / row_sum;

    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        out[base + col] *= inv_sum;
    }
}

extern "C" __global__ void swiglu_fp32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        float g = gate[idx];
        float silu = g / (1.0f + expf(-g));
        out[idx] = silu * up[idx];
    }
}

extern "C" __global__ void gelu_tanh_fp32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    const float k = 0.7978845608f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        float v = x[idx];
        float inner = k * (v + 0.044715f * v * v * v);
        out[idx] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

// Shared-memory K/V tiled FlashAttention for head_dim == 64:
// 8 warps/block (256 threads) = 8 queries/block share 16 KB sK[32][64] + sV[32][64] tiles.
// Cuts global K/V traffic by 8x on 1024x1024 SigLIP ViT while keeping Q/acc in pure scalar registers.
extern "C" __global__ void sdpa_flash_d64_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int seq_q,
    int seq_k,
    int prefix_len,
    int is_causal
) {
    __shared__ float sK[32][64];
    __shared__ float sV[32][64];

    int h = blockIdx.y;
    int q_block_start = blockIdx.x * 8;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int qi = q_block_start + warp_id;
    bool valid_q = (qi < seq_q);

    int group_size = num_heads / num_kv_heads;
    int kvh = h / group_size;
    int q_offset = (seq_k > seq_q) ? (seq_k - seq_q) : 0;
    int q_pos = q_offset + qi;
    int k_limit = seq_k;
    if (is_causal != 0) {
        int lim = (q_pos + 1 > prefix_len) ? (q_pos + 1) : prefix_len;
        if (lim < k_limit) k_limit = lim;
    }
    int block_k_limit = seq_k;
    if (is_causal != 0) {
        int max_q_pos = q_offset + q_block_start + 7;
        int lim = (max_q_pos + 1 > prefix_len) ? (max_q_pos + 1) : prefix_len;
        if (lim < block_k_limit) block_k_limit = lim;
    }

    int q_base = (h * seq_q + qi) * 64;
    float q0 = valid_q ? __ldg(&q[q_base + lane]) : 0.0f;
    float q1 = valid_q ? __ldg(&q[q_base + lane + 32]) : 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float max_score = -3.402823466e38f;
    float sum_exp = 0.0f;
    const float scale = 0.125f; // 1.0f / sqrtf(64.0f)

    for (int k_start = 0; k_start < block_k_limit; k_start += 32) {
        int tile_len = block_k_limit - k_start;
        if (tile_len > 32) tile_len = 32;

        // Cooperatively load 32 x 64 = 2048 floats of K and V (8 floats/thread, coalesced).
        for (int idx = tid; idx < tile_len * 64; idx += 256) {
            int row = idx >> 6;
            int col = idx & 63;
            int g_off = (kvh * seq_k + k_start + row) * 64 + col;
            sK[row][col] = __ldg(&k[g_off]);
            sV[row][col] = __ldg(&v[g_off]);
        }
        __syncthreads();

        if (valid_q) {
            int local_lim = k_limit - k_start;
            if (local_lim > tile_len) local_lim = tile_len;
            for (int j = 0; j < local_lim; ++j) {
                float dot = q0 * sK[j][lane] + q1 * sK[j][lane + 32];
                dot += __shfl_xor_sync(0xffffffff, dot, 16);
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float score = dot * scale;

                float v0 = sV[j][lane];
                float v1 = sV[j][lane + 32];
                if (score > max_score) {
                    float rescale = (max_score > -1e30f) ? __expf(max_score - score) : 0.0f;
                    sum_exp = sum_exp * rescale + 1.0f;
                    a0 = a0 * rescale + v0;
                    a1 = a1 * rescale + v1;
                    max_score = score;
                } else {
                    float w = __expf(score - max_score);
                    sum_exp += w;
                    a0 += w * v0;
                    a1 += w * v1;
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        out[q_base + lane] = a0 * inv_sum;
        out[q_base + lane + 32] = a1 * inv_sum;
    }
}

// Shared-memory K/V tiled FlashAttention for head_dim == 48 (NVIDIA GR00T N1.7 32-head x 48-dim DiT).
// 8 warps/block (256 threads) = 8 queries/block share 12 KB sK[32][48] + sV[32][48] tiles.
extern "C" __global__ void sdpa_flash_d48_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int seq_q,
    int seq_k,
    int prefix_len,
    int is_causal
) {
    __shared__ float sK[32][48];
    __shared__ float sV[32][48];

    int h = blockIdx.y;
    int q_block_start = blockIdx.x * 8;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int qi = q_block_start + warp_id;
    bool valid_q = (qi < seq_q);
    bool has_hi = (lane < 16);

    int group_size = num_heads / num_kv_heads;
    int kvh = h / group_size;
    int q_offset = (seq_k > seq_q) ? (seq_k - seq_q) : 0;
    int q_pos = q_offset + qi;
    int k_limit = seq_k;
    if (is_causal != 0) {
        int lim = (q_pos + 1 > prefix_len) ? (q_pos + 1) : prefix_len;
        if (lim < k_limit) k_limit = lim;
    }
    int block_k_limit = seq_k;
    if (is_causal != 0) {
        int max_q_pos = q_offset + q_block_start + 7;
        int lim = (max_q_pos + 1 > prefix_len) ? (max_q_pos + 1) : prefix_len;
        if (lim < block_k_limit) block_k_limit = lim;
    }

    int q_base = (h * seq_q + qi) * 48;
    float q0 = valid_q ? __ldg(&q[q_base + lane]) : 0.0f;
    float q1 = (valid_q && has_hi) ? __ldg(&q[q_base + lane + 32]) : 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float max_score = -3.402823466e38f;
    float sum_exp = 0.0f;
    const float scale = 0.144337567f; // 1.0f / sqrtf(48.0f)

    for (int k_start = 0; k_start < block_k_limit; k_start += 32) {
        int tile_len = block_k_limit - k_start;
        if (tile_len > 32) tile_len = 32;

        for (int idx = tid; idx < tile_len * 48; idx += 256) {
            int row = idx / 48;
            int col = idx % 48;
            int g_off = (kvh * seq_k + k_start + row) * 48 + col;
            sK[row][col] = __ldg(&k[g_off]);
            sV[row][col] = __ldg(&v[g_off]);
        }
        __syncthreads();

        if (valid_q) {
            int local_lim = k_limit - k_start;
            if (local_lim > tile_len) local_lim = tile_len;
            for (int j = 0; j < local_lim; ++j) {
                float dot = q0 * sK[j][lane];
                if (has_hi) dot += q1 * sK[j][lane + 32];
                dot += __shfl_xor_sync(0xffffffff, dot, 16);
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float score = dot * scale;

                float v0 = sV[j][lane];
                float v1 = has_hi ? sV[j][lane + 32] : 0.0f;
                if (score > max_score) {
                    float rescale = (max_score > -1e30f) ? __expf(max_score - score) : 0.0f;
                    sum_exp = sum_exp * rescale + 1.0f;
                    a0 = a0 * rescale + v0;
                    if (has_hi) a1 = a1 * rescale + v1;
                    max_score = score;
                } else {
                    float w = __expf(score - max_score);
                    sum_exp += w;
                    a0 += w * v0;
                    if (has_hi) a1 += w * v1;
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        out[q_base + lane] = a0 * inv_sum;
        if (has_hi) out[q_base + lane + 32] = a1 * inv_sum;
    }
}

// One warp (blockDim.x == 32) per (head, query_pos): ZERO __syncthreads(), ZERO shared memory,
// 100% register Q/acc + warp-shuffle dot-product reduction (supports head_dim <= 256).
extern "C" __global__ void sdpa_fp32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int prefix_len,
    int is_causal
) {
    int idx = blockIdx.x;
    int total = num_heads * seq_q;
    if (idx >= total) return;

    int h = idx / seq_q;
    int qi = idx % seq_q;
    int group_size = num_heads / num_kv_heads;
    int kvh = h / group_size;
    int q_offset = (seq_k > seq_q) ? (seq_k - seq_q) : 0;
    int q_pos = q_offset + qi;

    int lane = threadIdx.x;
    int q_base = idx * head_dim;
    float scale = rsqrtf((float)head_dim);

    // Zero-spill pure-register fast path for head_dim == 48 (NVIDIA GR00T N1.7 32-head x 48-dim DiT).
    if (head_dim == 48) {
        bool has_hi = (lane < 16);
        float q0 = __ldg(&q[q_base + lane]);
        float q1 = has_hi ? __ldg(&q[q_base + lane + 32]) : 0.0f;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float max_score = -3.402823466e38f;
        float sum_exp = 0.0f;
        int k_limit = (is_causal != 0) ? ((q_pos + 1 > prefix_len ? q_pos + 1 : prefix_len)) : seq_k;
        if (k_limit > seq_k) k_limit = seq_k;

        for (int ki = 0; ki < k_limit; ++ki) {
            int k_base = (kvh * seq_k + ki) * 48;
            float dot = q0 * __ldg(&k[k_base + lane]);
            if (has_hi) dot += q1 * __ldg(&k[k_base + lane + 32]);
            dot += __shfl_xor_sync(0xffffffff, dot, 16);
            dot += __shfl_xor_sync(0xffffffff, dot, 8);
            dot += __shfl_xor_sync(0xffffffff, dot, 4);
            dot += __shfl_xor_sync(0xffffffff, dot, 2);
            dot += __shfl_xor_sync(0xffffffff, dot, 1);
            float score = dot * scale;

            float v0 = __ldg(&v[k_base + lane]);
            float v1 = has_hi ? __ldg(&v[k_base + lane + 32]) : 0.0f;
            if (score > max_score) {
                float rescale = (max_score > -1e30f) ? __expf(max_score - score) : 0.0f;
                sum_exp = sum_exp * rescale + 1.0f;
                a0 = a0 * rescale + v0;
                if (has_hi) a1 = a1 * rescale + v1;
                max_score = score;
            } else {
                float w = __expf(score - max_score);
                sum_exp += w;
                a0 += w * v0;
                if (has_hi) a1 += w * v1;
            }
        }
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        out[q_base + lane] = a0 * inv_sum;
        if (has_hi) out[q_base + lane + 32] = a1 * inv_sum;
        return;
    }

    // Zero-spill pure-register fast path for head_dim == 64 (SmolVLA / GR00T N1.7 / pi0.5).
    if (head_dim == 64) {
        float q0 = __ldg(&q[q_base + lane]);
        float q1 = __ldg(&q[q_base + lane + 32]);
        float a0 = 0.0f;
        float a1 = 0.0f;
        float max_score = -3.402823466e38f;
        float sum_exp = 0.0f;
        int k_limit = (is_causal != 0) ? ((q_pos + 1 > prefix_len ? q_pos + 1 : prefix_len)) : seq_k;
        if (k_limit > seq_k) k_limit = seq_k;

        for (int ki = 0; ki < k_limit; ++ki) {
            int k_base = (kvh * seq_k + ki) * 64;
            float dot = q0 * __ldg(&k[k_base + lane]) + q1 * __ldg(&k[k_base + lane + 32]);
            dot += __shfl_xor_sync(0xffffffff, dot, 16);
            dot += __shfl_xor_sync(0xffffffff, dot, 8);
            dot += __shfl_xor_sync(0xffffffff, dot, 4);
            dot += __shfl_xor_sync(0xffffffff, dot, 2);
            dot += __shfl_xor_sync(0xffffffff, dot, 1);
            float score = dot * scale;

            float v0 = __ldg(&v[k_base + lane]);
            float v1 = __ldg(&v[k_base + lane + 32]);
            if (score > max_score) {
                float rescale = (max_score > -1e30f) ? __expf(max_score - score) : 0.0f;
                sum_exp = sum_exp * rescale + 1.0f;
                a0 = a0 * rescale + v0;
                a1 = a1 * rescale + v1;
                max_score = score;
            } else {
                float w = __expf(score - max_score);
                sum_exp += w;
                a0 += w * v0;
                a1 += w * v1;
            }
        }
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        out[q_base + lane] = a0 * inv_sum;
        out[q_base + lane + 32] = a1 * inv_sum;
        return;
    }

    // Generic fallback for other head_dim <= 256.
    float q_reg[8];
    float acc_reg[8];
    int n_reg = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_reg] = q[q_base + d];
        acc_reg[n_reg] = 0.0f;
        n_reg++;
    }

    float max_score = -3.402823466e38f;
    float sum_exp = 0.0f;

    for (int ki = 0; ki < seq_k; ++ki) {
        if (is_causal != 0 && ki >= prefix_len && ki > q_pos) {
            continue;
        }
        int k_base = (kvh * seq_k + ki) * head_dim;
        float dot = 0.0f;
        int r = 0;
        for (int d = lane; d < head_dim; d += 32) {
            dot += q_reg[r] * k[k_base + d];
            r++;
        }
        // Full-warp butterfly reduction: every lane gets exact dot without __syncthreads()!
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        if (score > max_score) {
            float rescale = (max_score > -1e30f) ? expf(max_score - score) : 0.0f;
            sum_exp = sum_exp * rescale + 1.0f;
            int r2 = 0;
            for (int d = lane; d < head_dim; d += 32) {
                acc_reg[r2] = acc_reg[r2] * rescale + v[k_base + d];
                r2++;
            }
            max_score = score;
        } else {
            float w = expf(score - max_score);
            sum_exp += w;
            int r2 = 0;
            for (int d = lane; d < head_dim; d += 32) {
                acc_reg[r2] += w * v[k_base + d];
                r2++;
            }
        }
    }

    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    int r3 = 0;
    for (int d = lane; d < head_dim; d += 32) {
        out[q_base + d] = acc_reg[r3] * inv_sum;
        r3++;
    }
}

extern "C" __global__ void add_inplace_fp32_kernel(
    float* __restrict__ a,
    const float* __restrict__ b,
    float scale,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        a[idx] += scale * b[idx];
    }
}

extern "C" __global__ void transpose_shd_to_hsd_kernel(
    const float* __restrict__ inp,
    float* __restrict__ out,
    int seq_len,
    int num_heads,
    int head_dim
) {
    int total = seq_len * num_heads * head_dim;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int h = tmp % num_heads;
        int s = tmp / num_heads;
        out[(h * seq_len + s) * head_dim + d] = inp[idx];
    }
}

extern "C" __global__ void transpose_hsd_to_shd_kernel(
    const float* __restrict__ inp,
    float* __restrict__ out,
    int seq_len,
    int num_heads,
    int head_dim
) {
    int total = seq_len * num_heads * head_dim;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int s = tmp % seq_len;
        int h = tmp / seq_len;
        out[(s * num_heads + h) * head_dim + d] = inp[idx];
    }
}

extern "C" __global__ void f32_to_bf16_kernel(
    const float* __restrict__ inp,
    unsigned short* __restrict__ out,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        unsigned int bits = __float_as_uint(inp[idx]);
        unsigned int lsb = (bits >> 16) & 1u;
        unsigned int rounded = bits + 0x7FFFu + lsb;
        out[idx] = (unsigned short)(rounded >> 16);
    }
}

extern "C" __global__ void bf16_to_f32_kernel(
    const unsigned short* __restrict__ inp,
    float* __restrict__ out,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        unsigned int bits = ((unsigned int)inp[idx]) << 16;
        out[idx] = __uint_as_float(bits);
    }
}

__device__ __forceinline__ unsigned short f32_to_bf16_rn(float v) {
    unsigned int bits = __float_as_uint(v);
    unsigned int lsb = (bits >> 16) & 1u;
    return (unsigned short)((bits + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float bf16_to_f32_val(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

// Fused RMSNorm (FP32 accumulation) -> BF16 output (eliminates separate f32_to_bf16 pass).
extern "C" __global__ void rmsnorm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    unsigned short* __restrict__ out_bf16,
    int hidden,
    float eps
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;

    float local_sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = x[base + col];
        local_sq += v * v;
    }
    float sum_sq = block_reduce_sum_fp32(local_sq, smem);
    float inv_rms = rsqrtf(sum_sq / (float)hidden + eps);

    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float y = x[base + col] * inv_rms * gamma[col];
        out_bf16[base + col] = f32_to_bf16_rn(y);
    }
}

// Fused SwiGLU with BF16 inputs/output and FP32 internal math (eliminates 3 cast kernels).
extern "C" __global__ void swiglu_bf16_fp32acc_kernel(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned short* __restrict__ out,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        float g = bf16_to_f32_val(gate[idx]);
        float u = bf16_to_f32_val(up[idx]);
        float silu = g / (1.0f + expf(-g));
        out[idx] = f32_to_bf16_rn(silu * u);
    }
}

// Fused residual add: FP32 a[i] += bf16_to_f32(b[i]) (eliminates bf16_to_f32 after o_proj/down_proj).
extern "C" __global__ void add_bf16_to_f32_inplace_kernel(
    float* __restrict__ a,
    const unsigned short* __restrict__ b,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        a[idx] += bf16_to_f32_val(b[idx]);
    }
}

// Fused transpose [H, S, D] FP32 -> [S, H, D] BF16 for o_proj input.
extern "C" __global__ void transpose_hsd_f32_to_shd_bf16_kernel(
    const float* __restrict__ inp,
    unsigned short* __restrict__ out_bf16,
    int seq_len,
    int num_heads,
    int head_dim
) {
    int total = seq_len * num_heads * head_dim;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int s = tmp % seq_len;
        int h = tmp / seq_len;
        out_bf16[(s * num_heads + h) * head_dim + d] = f32_to_bf16_rn(inp[idx]);
    }
}

// Non-overlapping 16x16 patch extraction: CHW [3, H, W] FP32 -> [grid_h*grid_w, 3*16*16] BF16.
extern "C" __global__ void patch_im2col_16x16_f32_to_bf16_kernel(
    const float* __restrict__ chw,
    unsigned short* __restrict__ out_bf16,
    int img_h,
    int img_w
) {
    int grid_h = img_h / 16;
    int grid_w = img_w / 16;
    int patch_dim = 3 * 16 * 16;
    int total = grid_h * grid_w * patch_dim;
    int stride = gridDim.x * blockDim.x;
    int plane = img_h * img_w;

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int patch_id = idx / patch_dim;
        int inner = idx % patch_dim;
        int py = patch_id / grid_w;
        int px = patch_id % grid_w;
        int c = inner / 256;
        int rem = inner % 256;
        int ky = rem / 16;
        int kx = rem % 16;
        int iy = py * 16 + ky;
        int ix = px * 16 + kx;
        out_bf16[idx] = f32_to_bf16_rn(chw[c * plane + iy * img_w + ix]);
    }
}

// 4x4 PixelShuffle for SmolVLM2 connector: [grid_h, grid_w, hidden] FP32 -> [(grid_h/4)*(grid_w/4), 16*hidden] BF16.
extern "C" __global__ void pixel_shuffle_4x4_f32_to_bf16_kernel(
    const float* __restrict__ inp,
    unsigned short* __restrict__ out_bf16,
    int grid_h,
    int grid_w,
    int hidden
) {
    int out_h = grid_h / 4;
    int out_w = grid_w / 4;
    int out_dim = 16 * hidden;
    int total = out_h * out_w * out_dim;
    int stride = gridDim.x * blockDim.x;

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int out_tok = idx / out_dim;
        int inner = idx % out_dim;
        int oy = out_tok / out_w;
        int ox = out_tok % out_w;
        int sub = inner / hidden;
        int d = inner % hidden;
        int sy = sub / 4;
        int sx = sub % 4;
        int iy = oy * 4 + sy;
        int ix = ox * 4 + sx;
        out_bf16[idx] = f32_to_bf16_rn(inp[(iy * grid_w + ix) * hidden + d]);
    }
}

// Fused two-pass FP32 LayerNorm -> BF16 output (for SigLIP ViT).
extern "C" __global__ void layernorm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    unsigned short* __restrict__ out_bf16,
    int hidden,
    float eps
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;

    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        local_sum += x[base + col];
    }
    float mean = block_reduce_sum_fp32(local_sum, smem) / (float)hidden;

    float local_var = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float d = x[base + col] - mean;
        local_var += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum_fp32(local_var, smem) / (float)hidden + eps);

    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float y = (x[base + col] - mean) * inv_std * gamma[col] + beta[col];
        out_bf16[base + col] = f32_to_bf16_rn(y);
    }
}

// Fused two-pass FP32 LayerNorm (no affine) -> BF16 output (for DiT blocks).
extern "C" __global__ void layernorm_no_affine_f32_to_bf16_kernel(
    const float* __restrict__ x,
    unsigned short* __restrict__ out_bf16,
    int hidden,
    float eps
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;

    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        local_sum += x[base + col];
    }
    float mean = block_reduce_sum_fp32(local_sum, smem) / (float)hidden;

    float local_var = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float d = x[base + col] - mean;
        local_var += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum_fp32(local_var, smem) / (float)hidden + eps);

    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        out_bf16[base + col] = f32_to_bf16_rn((x[base + col] - mean) * inv_std);
    }
}

// Fused GELU-tanh with BF16 I/O and FP32 internal math (for SigLIP ViT MLP).
extern "C" __global__ void gelu_bf16_fp32acc_kernel(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    const float k = 0.7978845608f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        float v = bf16_to_f32_val(x[idx]);
        float inner = k * (v + 0.044715f * v * v * v);
        out[idx] = f32_to_bf16_rn(0.5f * v * (1.0f + tanhf(inner)));
    }
}

// Fused GeGLU (GELU-tanh(gate) * up) with BF16 I/O and FP32 internal math (for Gemma / pi0.5 MLP).
extern "C" __global__ void geglu_bf16_fp32acc_kernel(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned short* __restrict__ out,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    const float k = 0.7978845608f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        float g = bf16_to_f32_val(gate[idx]);
        float u = bf16_to_f32_val(up[idx]);
        float inner = k * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + tanhf(inner));
        out[idx] = f32_to_bf16_rn(gelu * u);
    }
}

// Fused packed SwiGLU on `[rows, 2 * ffn]` BF16 -> `[rows, ffn]` BF16 (from 1 fused Gate+Up GEMM).
extern "C" __global__ void swiglu_packed_bf16_fp32acc_kernel(
    const unsigned short* __restrict__ gate_up,
    unsigned short* __restrict__ out,
    int rows,
    int ffn
) {
    int total = rows * ffn;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int r = idx / ffn;
        int c = idx % ffn;
        int base = r * (2 * ffn);
        float g = bf16_to_f32_val(gate_up[base + c]);
        float u = bf16_to_f32_val(gate_up[base + ffn + c]);
        float silu = g / (1.0f + __expf(-g));
        out[idx] = f32_to_bf16_rn(silu * u);
    }
}

// Fused packed ReGLU (`ReLU(gate) * up`) on `[rows, 2 * ffn]` BF16 -> `[rows, ffn]` BF16 (for Motubrain 2.0 Nano).
extern "C" __global__ void reglu_packed_bf16_fp32acc_kernel(
    const unsigned short* __restrict__ gate_up,
    unsigned short* __restrict__ out,
    int rows,
    int ffn
) {
    int total = rows * ffn;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int r = idx / ffn;
        int c = idx % ffn;
        int base = r * (2 * ffn);
        float g = bf16_to_f32_val(gate_up[base + c]);
        float u = bf16_to_f32_val(gate_up[base + ffn + c]);
        out[idx] = f32_to_bf16_rn((g > 0.0f ? g : 0.0f) * u);
    }
}

// Fused packed GeGLU on `[rows, 2 * ffn]` BF16 -> `[rows, ffn]` BF16 (from 1 fused Gate+Up GEMM).
extern "C" __global__ void geglu_packed_bf16_fp32acc_kernel(
    const unsigned short* __restrict__ gate_up,
    unsigned short* __restrict__ out,
    int rows,
    int ffn
) {
    int total = rows * ffn;
    int stride = gridDim.x * blockDim.x;
    const float k = 0.7978845608f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int r = idx / ffn;
        int c = idx % ffn;
        int base = r * (2 * ffn);
        float g = bf16_to_f32_val(gate_up[base + c]);
        float u = bf16_to_f32_val(gate_up[base + ffn + c]);
        float inner = k * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + tanhf(inner));
        out[idx] = f32_to_bf16_rn(gelu * u);
    }
}

// In-place FP32-math RoPE directly on BF16 `[seq_len, row_stride]` starting at `col_off`.
extern "C" __global__ void rope_bf16_strided_inplace_kernel(
    unsigned short* __restrict__ x,
    int seq_len,
    int num_heads,
    int head_dim,
    int row_stride,
    int col_off,
    int pos_offset,
    float theta_base
) {
    int half = head_dim >> 1;
    int total = seq_len * num_heads * half;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int i = idx % half;
        int tmp = idx / half;
        int h = tmp % num_heads;
        int s = tmp / num_heads;
        int base = s * row_stride + col_off + h * head_dim;

        float angle = (float)(pos_offset + s) * powf(theta_base, -2.0f * (float)i / (float)head_dim);
        float sin_v, cos_v;
        sincosf(angle, &sin_v, &cos_v);

        float x0 = bf16_to_f32_val(x[base + i]);
        float x1 = bf16_to_f32_val(x[base + half + i]);
        x[base + i]        = f32_to_bf16_rn(x0 * cos_v - x1 * sin_v);
        x[base + half + i] = f32_to_bf16_rn(x1 * cos_v + x0 * sin_v);
    }
}

// Fused QKV split + FP32 RoPE(Q, K) + transposed V write for MQA (pi0.5: 8 Q heads, 1 KV head, D=256).
// Replaces 7 separate kernels with 1 single launch!
extern "C" __global__ void qkv_split_rope_mqa_bf16_kernel(
    const unsigned short* __restrict__ qkv,
    unsigned short* __restrict__ q_out,
    unsigned short* __restrict__ k_joint,
    unsigned short* __restrict__ v_joint_t,
    int seq_len,
    int num_heads,
    int head_dim,
    int prefix_len,
    float theta_base
) {
    int q_dim = num_heads * head_dim;
    int qkv_stride = q_dim + 2 * head_dim;
    int seq_k = prefix_len + seq_len;
    int half = head_dim >> 1;

    // 1. Q + K RoPE pairs: total = seq_len * (num_heads + 1) * half
    int total_pairs = seq_len * (num_heads + 1) * half;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_pairs; idx += stride) {
        int i = idx % half;
        int tmp = idx / half;
        int h = tmp % (num_heads + 1);
        int s = tmp / (num_heads + 1);

        float angle = (float)(prefix_len + s) * powf(theta_base, -2.0f * (float)i / (float)head_dim);
        float sin_v, cos_v;
        sincosf(angle, &sin_v, &cos_v);

        int src_base = s * qkv_stride + h * head_dim;
        float x0 = bf16_to_f32_val(qkv[src_base + i]);
        float x1 = bf16_to_f32_val(qkv[src_base + half + i]);
        unsigned short r0 = f32_to_bf16_rn(x0 * cos_v - x1 * sin_v);
        unsigned short r1 = f32_to_bf16_rn(x1 * cos_v + x0 * sin_v);

        if (h < num_heads) {
            int dst_base = (s * num_heads + h) * head_dim;
            q_out[dst_base + i]        = r0;
            q_out[dst_base + half + i] = r1;
        } else {
            int dst_base = (prefix_len + s) * head_dim;
            k_joint[dst_base + i]        = r0;
            k_joint[dst_base + half + i] = r1;
        }
    }

    // 2. V transposed write: src [seq_len, head_dim] -> v_joint_t [head_dim, seq_k] at col prefix_len
    int total_v = seq_len * head_dim;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_v; idx += stride) {
        int d = idx % head_dim;
        int s = idx / head_dim;
        unsigned short val = qkv[s * qkv_stride + q_dim + head_dim + d];
        v_joint_t[d * seq_k + prefix_len + s] = val;
    }
}

// Zero-transpose BF16-I/O FP32-acc 8-warp FlashAttention for head_dim == 48 (GR00T N1.7 32L DiT).
// Reads Q/K/V directly from `[seq, stride]` BF16 buffers (supports packed QKV!) and writes `[seq_q, nh*48]` BF16.
extern "C" __global__ void sdpa_flash_d48_shd_bf16_kernel(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int seq_q,
    int seq_k,
    int q_stride,
    int k_stride,
    int k_col_off,
    int v_stride,
    int v_col_off
) {
    constexpr int TILE_K = 32;
    __shared__ float sK[TILE_K][48];
    __shared__ float sV[TILE_K][48];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int h = blockIdx.y;
    int qi = blockIdx.x * 8 + warp;
    bool valid_q = (qi < seq_q);
    bool has_hi = (lane < 16);

    int group_size = num_heads / num_kv_heads;
    int kvh = h / group_size;
    int q_base = qi * q_stride + h * 48;
    const float scale = 0.144337567f;

    float q0 = valid_q ? bf16_to_f32_val(__ldg(&q[q_base + lane])) : 0.0f;
    float q1 = (valid_q && has_hi) ? bf16_to_f32_val(__ldg(&q[q_base + lane + 32])) : 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    float max_score = -3.402823466e38f;
    float sum_exp = 0.0f;

    for (int k_start = 0; k_start < seq_k; k_start += TILE_K) {
        int tile_len = seq_k - k_start;
        if (tile_len > TILE_K) tile_len = TILE_K;

        int total_tile = tile_len * 48;
        for (int i = tid; i < total_tile; i += 256) {
            int r = i / 48;
            int c = i % 48;
            int ki = k_start + r;
            sK[r][c] = bf16_to_f32_val(__ldg(&k[ki * k_stride + k_col_off + kvh * 48 + c]));
            sV[r][c] = bf16_to_f32_val(__ldg(&v[ki * v_stride + v_col_off + kvh * 48 + c]));
        }
        __syncthreads();

        if (valid_q) {
            for (int j = 0; j < tile_len; ++j) {
                float dot = q0 * sK[j][lane];
                if (has_hi) dot += q1 * sK[j][lane + 32];
                dot += __shfl_xor_sync(0xffffffff, dot, 16);
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float score = dot * scale;

                float v0 = sV[j][lane];
                float v1 = has_hi ? sV[j][lane + 32] : 0.0f;
                if (score > max_score) {
                    float rescale = (max_score > -1e30f) ? __expf(max_score - score) : 0.0f;
                    sum_exp = sum_exp * rescale + 1.0f;
                    a0 = a0 * rescale + v0;
                    if (has_hi) a1 = a1 * rescale + v1;
                    max_score = score;
                } else {
                    float w = __expf(score - max_score);
                    sum_exp += w;
                    a0 += w * v0;
                    if (has_hi) a1 += w * v1;
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        int out_base = (qi * num_heads + h) * 48;
        out[out_base + lane] = f32_to_bf16_rn(a0 * inv_sum);
        if (has_hi) out[out_base + lane + 32] = f32_to_bf16_rn(a1 * inv_sum);
    }
}

// IEEE FP8 E4M3 (1 sign, 4 exp bias 7, 3 mantissa, max=448.0; exp=15, m=0..6 are valid [256..448]).
__device__ __forceinline__ unsigned char f32_to_fp8_e4m3_rn(float val) {
    if (val > 448.0f) val = 448.0f;
    if (val < -448.0f) val = -448.0f;
    unsigned int bits = __float_as_uint(val);
    unsigned int sign = (bits >> 24) & 0x80u;
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 7;
    unsigned int mant = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -3) return (unsigned char)sign;
        unsigned int m = (0x800000u | mant) >> (1 - exp);
        unsigned int r = (m + 0x80000u) >> 20;
        return (unsigned char)(sign | (r & 0x7fu));
    }
    if (exp > 15) {
        return (unsigned char)(sign | 0x7eu);
    }
    unsigned int round_bit = (mant >> 19) & 1u;
    unsigned int m3 = (mant >> 20) + round_bit;
    if (m3 == 8u) { m3 = 0u; exp += 1; }
    if (exp > 15 || (exp == 15 && m3 >= 7u)) return (unsigned char)(sign | 0x7eu);
    return (unsigned char)(sign | ((unsigned int)exp << 3) | (m3 & 0x7u));
}

// Stage 1: Multi-CTA parallel abs-max reduction on BF16 -> `amax_buf[0]` (positive float bits are monotonic).
extern "C" __global__ void amax_bf16_kernel(
    const unsigned short* __restrict__ x,
    int* __restrict__ amax_int,
    int n
) {
    __shared__ float smem[32];
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float local_max = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < n; idx += stride) {
        float v = fabsf(bf16_to_f32_val(x[idx]));
        if (v > local_max) local_max = v;
    }
    float bmax = block_reduce_max_fp32(local_max, smem);
    if (tid == 0) {
        atomicMax(amax_int, __float_as_int(bmax));
    }
}

// Stage 2: Multi-CTA parallel BF16 -> FP8 E4M3 quantization using `amax_int[0]`, writing `out_scale[0]`
// and resetting `amax_int[0] = 0` for the next call (zero extra cudaMemset!).
extern "C" __global__ void quantize_bf16_to_fp8_e4m3_kernel(
    const unsigned short* __restrict__ x,
    const int* __restrict__ amax_int,
    unsigned char* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int n
) {
    float amax = __int_as_float(amax_int[0]);
    float scale = fmaxf(amax / 448.0f, 1e-6f);
    float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_scale[0] = scale;
    }
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        float v = bf16_to_f32_val(x[idx]) * inv_scale;
        out_fp8[idx] = f32_to_fp8_e4m3_rn(v);
    }
}

extern "C" __global__ void zero_i32_kernel(int* __restrict__ ptr) {
    ptr[0] = 0;
}

// 1-launch static-scale BF16 -> FP8 E4M3 (zero atomics, zero amax pass).
extern "C" __global__ void bf16_to_fp8_static_kernel(
    const unsigned short* __restrict__ x,
    unsigned char* __restrict__ out_fp8,
    int n,
    float inv_scale
) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        out_fp8[idx] = f32_to_fp8_e4m3_rn(bf16_to_f32_val(x[idx]) * inv_scale);
    }
}

// Fast BF16 transpose `[S, row_stride]` (starting at `col_off`) -> `[H, S, D]` BF16 for Tensor-Core BMM Attention.
extern "C" __global__ void transpose_shd_to_hsd_bf16_kernel(
    const unsigned short* __restrict__ inp,
    unsigned short* __restrict__ out,
    int seq_len,
    int num_heads,
    int head_dim,
    int row_stride,
    int col_off
) {
    int total = seq_len * num_heads * head_dim;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int h = tmp % num_heads;
        int s = tmp / num_heads;
        out[(h * seq_len + s) * head_dim + d] = inp[s * row_stride + col_off + h * head_dim + d];
    }
}

// Fast BF16 transpose `[H, S, D]` -> `[S, H, D]` BF16 (or FP8 E4M3 with static inv_scale!) for Tensor-Core BMM Attention.
extern "C" __global__ void transpose_hsd_to_shd_bf16_kernel(
    const unsigned short* __restrict__ inp,
    unsigned short* __restrict__ out,
    int seq_len,
    int num_heads,
    int head_dim
) {
    int total = seq_len * num_heads * head_dim;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int h = tmp % num_heads;
        int s = tmp / num_heads;
        out[(s * num_heads + h) * head_dim + d] = inp[(h * seq_len + s) * head_dim + d];
    }
}

// Fused transpose `[H, S, D]` BF16 -> `[S, H, D]` FP8 E4M3 directly (saves 1 launch before FP8 o_proj!).
extern "C" __global__ void transpose_hsd_bf16_to_shd_fp8_kernel(
    const unsigned short* __restrict__ inp,
    unsigned char* __restrict__ out_fp8,
    int seq_len,
    int num_heads,
    int head_dim,
    float inv_scale
) {
    int total = seq_len * num_heads * head_dim;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int h = tmp % num_heads;
        int s = tmp / num_heads;
        float v = bf16_to_f32_val(inp[(h * seq_len + s) * head_dim + d]);
        out_fp8[(s * num_heads + h) * head_dim + d] = f32_to_fp8_e4m3_rn(v * inv_scale);
    }
}

// Warp-per-row causal + scaled Softmax (8 rows per 256-thread CTA, ZERO __syncthreads(), ZERO SMEM!).
// 10x faster than block-per-row for seq_k <= 256 (SmolVLA 50/64, GR00T 40/128).
extern "C" __global__ void softmax_causal_scaled_bf16_kernel(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int total_rows,
    int seq_q,
    int seq_k,
    float scale,
    int is_causal
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= total_rows) return;

    int qi = row % seq_q;
    int lim = (is_causal != 0) ? (qi + 1) : seq_k;
    if (lim > seq_k) lim = seq_k;
    int base = row * seq_k;

    float local_max = -3.402823466e38f;
    for (int col = lane; col < lim; col += 32) {
        float v = bf16_to_f32_val(__ldg(&x[base + col])) * scale;
        local_max = fmaxf(local_max, v);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }

    float local_sum = 0.0f;
    for (int col = lane; col < lim; col += 32) {
        float v = bf16_to_f32_val(__ldg(&x[base + col])) * scale;
        local_sum += __expf(v - local_max);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, off);
    }
    float inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;

    for (int col = lane; col < seq_k; col += 32) {
        if (col < lim) {
            float v = bf16_to_f32_val(__ldg(&x[base + col])) * scale;
            out[base + col] = f32_to_bf16_rn(__expf(v - local_max) * inv_sum);
        } else {
            out[base + col] = 0;
        }
    }
}

// Fused residual add (FP32 += BF16) + RMSNorm -> BF16 in ONE pass (halves DRAM traffic for SmolVLA!).
extern "C" __global__ void add_rmsnorm_f32_to_bf16_kernel(
    float* __restrict__ h,
    const unsigned short* __restrict__ delta_bf16,
    const float* __restrict__ gamma,
    unsigned short* __restrict__ out_bf16,
    int hidden,
    float eps
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;
    float local_sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = h[base + col] + bf16_to_f32_val(delta_bf16[base + col]);
        h[base + col] = v;
        local_sq += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum_fp32(local_sq, smem) / (float)hidden + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        out_bf16[base + col] = f32_to_bf16_rn(h[base + col] * inv_rms * gamma[col]);
    }
}

// Fused residual add (FP32 += BF16) + LayerNorm(no affine) -> BF16 in ONE pass (for GR00T N1.7!).
extern "C" __global__ void add_layernorm_no_affine_f32_to_bf16_kernel(
    float* __restrict__ h,
    const unsigned short* __restrict__ delta_bf16,
    unsigned short* __restrict__ out_bf16,
    int hidden,
    float eps
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;
    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = h[base + col] + bf16_to_f32_val(delta_bf16[base + col]);
        h[base + col] = v;
        local_sum += v;
    }
    float mean = block_reduce_sum_fp32(local_sum, smem) / (float)hidden;
    float local_var = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float d = h[base + col] - mean;
        local_var += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum_fp32(local_var, smem) / (float)hidden + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        out_bf16[base + col] = f32_to_bf16_rn((h[base + col] - mean) * inv_std);
    }
}

// Fused residual add (FP32 += BF16) + RMSNorm -> FP8 E4M3 directly (eliminates 160 launches in SmolVLA FP8!).
extern "C" __global__ void add_rmsnorm_f32_to_fp8_kernel(
    float* __restrict__ h,
    const unsigned short* __restrict__ delta_bf16,
    const float* __restrict__ gamma,
    unsigned char* __restrict__ out_fp8,
    int hidden,
    float eps,
    float inv_scale
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;
    float local_sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = h[base + col] + bf16_to_f32_val(delta_bf16[base + col]);
        h[base + col] = v;
        local_sq += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum_fp32(local_sq, smem) / (float)hidden + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        out_fp8[base + col] = f32_to_fp8_e4m3_rn(h[base + col] * inv_rms * gamma[col] * inv_scale);
    }
}

// Fused residual add (FP32 += BF16) + LayerNorm(no affine) -> FP8 E4M3 directly (for GR00T N1.7 FP8!).
extern "C" __global__ void add_layernorm_no_affine_f32_to_fp8_kernel(
    float* __restrict__ h,
    const unsigned short* __restrict__ delta_bf16,
    unsigned char* __restrict__ out_fp8,
    int hidden,
    float eps,
    float inv_scale
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;
    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = h[base + col] + bf16_to_f32_val(delta_bf16[base + col]);
        h[base + col] = v;
        local_sum += v;
    }
    float mean = block_reduce_sum_fp32(local_sum, smem) / (float)hidden;
    float local_var = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float d = h[base + col] - mean;
        local_var += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum_fp32(local_var, smem) / (float)hidden + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        out_fp8[base + col] = f32_to_fp8_e4m3_rn((h[base + col] - mean) * inv_std * inv_scale);
    }
}

// Fused gated residual add (FP32 += gate * BF16) + AdaRMSNorm -> FP8 E4M3 directly (for pi0.5 FP8!).
extern "C" __global__ void gated_add_adarms_f32_to_fp8_kernel(
    float* __restrict__ h,
    const unsigned short* __restrict__ delta_bf16,
    const float* __restrict__ prev_mod_3d,
    const float* __restrict__ next_mod_3d,
    unsigned char* __restrict__ out_fp8,
    int hidden,
    float eps,
    float inv_scale
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;
    const float* prev_gate = prev_mod_3d + 2 * hidden;
    float local_sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = h[base + col] + prev_gate[col] * bf16_to_f32_val(delta_bf16[base + col]);
        h[base + col] = v;
        local_sq += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum_fp32(local_sq, smem) / (float)hidden + eps);
    const float* scale = next_mod_3d;
    const float* shift = next_mod_3d + hidden;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float normed = h[base + col] * inv_rms;
        float v = (normed * (1.0f + scale[col]) + shift[col]) * inv_scale;
        out_fp8[base + col] = f32_to_fp8_e4m3_rn(v);
    }
}

// Fused warp-per-32-element BF16 -> Blackwell MXFP8 (E4M3 + 128x4 swizzled UE8M0 scales).
// Each warp (32 lanes) processes one exact 32-element K-block with zero shared memory.
extern "C" __global__ void bf16_to_mxfp8_vec32_kernel(
    const unsigned short* __restrict__ x_bf16,
    unsigned char* __restrict__ out_fp8,
    unsigned char* __restrict__ out_scales_ue8m0,
    int rows,
    int k
) {
    int k_blocks = k >> 5;
    int total_blocks = rows * k_blocks;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= total_blocks) return;

    int row = warp_id / k_blocks;
    int kb = warp_id % k_blocks;
    int idx = row * k + (kb << 5) + lane;
    float v = bf16_to_f32_val(x_bf16[idx]);
    float amax = fabsf(v);
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, amax, offset);
        if (other > amax) amax = other;
    }

    unsigned char e_raw = 0;
    float inv_scale = 1.0f;
    if (amax > 1e-30f) {
        float req = amax * (1.0f / 448.0f);
        int exp_i = (int)ceilf(log2f(req)) + 127;
        if (exp_i < 1) exp_i = 1;
        if (exp_i > 254) exp_i = 254;
        e_raw = (unsigned char)exp_i;
        float sc = __int_as_float(exp_i << 23);
        inv_scale = 1.0f / sc;
    }
    out_fp8[idx] = f32_to_fp8_e4m3_rn(v * inv_scale);

    if (lane == 0) {
        int k_tiles = (k_blocks + 3) >> 2;
        int tile_r = row >> 7;
        int tile_k = kb >> 2;
        int r_in = row & 127;
        int k_in = kb & 3;
        int swz = ((tile_r * k_tiles + tile_k) << 9) + ((r_in & 31) << 4) + ((r_in >> 5) << 2) + k_in;
        out_scales_ue8m0[swz] = e_raw;
    }
}

__device__ __forceinline__ unsigned char f32_to_e2m1_rn(float x) {
    unsigned char sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    unsigned char mag;
    if (ax < 0.25f) mag = 0u;
    else if (ax < 0.75f) mag = 1u;
    else if (ax < 1.25f) mag = 2u;
    else if (ax < 1.75f) mag = 3u;
    else if (ax < 2.5f)  mag = 4u;
    else if (ax < 3.5f)  mag = 5u;
    else if (ax < 5.0f)  mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ float ue4m3_to_f32_val(unsigned char code) {
    int exp = (code >> 3) & 15;
    int mant = code & 7;
    if (exp == 0) return (float)mant * (1.0f / 512.0f);
    return (1.0f + (float)mant * 0.125f) * ldexpf(1.0f, exp - 7);
}

// Fused half-warp-per-16-element BF16 -> Blackwell 4-bit NVFP4 (E2M1 packed + 128x4 swizzled UE4M3 scales).
// Uses caller-supplied `global_scale` (e.g. 1/64) so block UE4M3 scales stay centered in [0..448].
extern "C" __global__ void bf16_to_nvfp4_vec16_kernel(
    const unsigned short* __restrict__ x_bf16,
    unsigned char* __restrict__ out_fp4,
    unsigned char* __restrict__ out_scales_ue4m3,
    int rows,
    int k,
    float global_scale
) {
    int k_blocks = k >> 4;
    int total_blocks = rows * k_blocks;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk_id = tid >> 4;
    int lane16 = tid & 15;
    if (blk_id >= total_blocks) return;

    int row = blk_id / k_blocks;
    int kb = blk_id % k_blocks;
    int elem_idx = row * k + (kb << 4) + lane16;
    float v = bf16_to_f32_val(x_bf16[elem_idx]);
    float amax = fabsf(v);
    for (int offset = 8; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, amax, offset, 16);
        if (other > amax) amax = other;
    }

    float raw_sc = amax / (6.0f * global_scale);
    if (raw_sc < 1e-6f) raw_sc = 1e-6f;
    unsigned char sc_code = f32_to_fp8_e4m3_rn(raw_sc) & 0x7Fu;
    float eff_sc = ue4m3_to_f32_val(sc_code) * global_scale;
    float inv_sc = (eff_sc > 1e-12f) ? (1.0f / eff_sc) : 0.0f;
    unsigned char nib = f32_to_e2m1_rn(v * inv_sc);
    unsigned char hi_nib = (unsigned char)__shfl_down_sync(0xFFFFFFFFu, (unsigned int)nib, 1, 16);
    if ((lane16 & 1) == 0) {
        out_fp4[elem_idx >> 1] = (unsigned char)((hi_nib << 4) | (nib & 0x0Fu));
    }

    if (lane16 == 0) {
        int k_tiles = (k_blocks + 3) >> 2;
        int tile_r = row >> 7;
        int tile_k = kb >> 2;
        int r_in = row & 127;
        int k_in = kb & 3;
        int swz = ((tile_r * k_tiles + tile_k) << 9) + ((r_in & 31) << 4) + ((r_in >> 5) << 2) + k_in;
        out_scales_ue4m3[swz] = sc_code;
    }
}

__device__ __forceinline__ float e2m1_nib_to_f32_fast(unsigned int nib) {
    unsigned int mag = nib & 7u;
    float v = (mag < 2u)
        ? ((float)mag * 0.5f)
        : __int_as_float((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float ue4m3_to_f32_fast(unsigned int code) {
    unsigned int e = (code >> 3) & 15u;
    unsigned int m = code & 7u;
    return (e == 0u)
        ? ((float)m * (1.0f / 512.0f))
        : __int_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float dot_nvfp4_8bytes_bf16(
    unsigned int w0,
    unsigned int w1,
    const unsigned short* __restrict__ x16
) {
    float s = 0.0f;
    // Load 16 BF16 activations (32 bytes = 2 x uint4) from L1/L2 cache
    uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(x16));
    uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(x16 + 8));
    unsigned int xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int byte_v = (w0 >> (i * 8)) & 0xFFu;
        float f_lo = e2m1_nib_to_f32_fast(byte_v & 0x0Fu);
        float f_hi = e2m1_nib_to_f32_fast((byte_v >> 4) & 0x0Fu);
        unsigned int pair = xw[i];
        s = fmaf(f_lo, bf16_to_f32_val((unsigned short)(pair & 0xFFFFu)), s);
        s = fmaf(f_hi, bf16_to_f32_val((unsigned short)(pair >> 16)), s);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int byte_v = (w1 >> (i * 8)) & 0xFFu;
        float f_lo = e2m1_nib_to_f32_fast(byte_v & 0x0Fu);
        float f_hi = e2m1_nib_to_f32_fast((byte_v >> 4) & 0x0Fu);
        unsigned int pair = xw[4 + i];
        s = fmaf(f_lo, bf16_to_f32_val((unsigned short)(pair & 0xFFFFu)), s);
        s = fmaf(f_hi, bf16_to_f32_val((unsigned short)(pair >> 16)), s);
    }
    return s;
}

// High-bandwidth W4A16 Fused NVFP4 GEMV for M=1 decode:
// Pure-register branchless E2M1 & UE4M3 decode (zero constant-cache serialization!),
// 128-bit coalesced 4-bit weight loads + 128-byte coalesced row-major UE4M3 scale loads
// against full-precision BF16 activations (zero 512B swizzle stride amplification!).
// Requires k % 64 == 0. Uses 8 warps/CTA (256 threads) for peak Blackwell occupancy.
extern "C" __global__ void nvfp4_w4a16_gemv_bf16_kernel(
    const unsigned short* __restrict__ x_bf16,
    const unsigned char* __restrict__ w_fp4,
    const unsigned char* __restrict__ w_scales_linear_ue4m3,
    float global_scale,
    unsigned short* __restrict__ out_bf16,
    int k,
    int n
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 3) + warp_id;
    if (row >= n) return;

    int k_blocks = k >> 4;
    int k_tiles = k_blocks >> 2; // k / 64
    const unsigned int* sc_row = reinterpret_cast<const unsigned int*>(
        w_scales_linear_ue4m3 + ((size_t)row * (size_t)k_blocks)
    );
    const unsigned char* w_row = w_fp4 + ((size_t)row * (size_t)(k >> 1));

    float acc = 0.0f;
    for (int kt = lane; kt < k_tiles; kt += 32) {
        unsigned int sc4 = __ldg(sc_row + kt);
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w_row + (kt << 5));
        uint4 p0 = __ldg(w_ptr);
        uint4 p1 = __ldg(w_ptr + 1);
        const unsigned short* x_ptr = x_bf16 + (kt << 6);

        float s0 = ue4m3_to_f32_fast(sc4 & 0xFFu);
        float s1 = ue4m3_to_f32_fast((sc4 >> 8) & 0xFFu);
        float s2 = ue4m3_to_f32_fast((sc4 >> 16) & 0xFFu);
        float s3 = ue4m3_to_f32_fast((sc4 >> 24) & 0xFFu);

        acc = fmaf(s0, dot_nvfp4_8bytes_bf16(p0.x, p0.y, x_ptr), acc);
        acc = fmaf(s1, dot_nvfp4_8bytes_bf16(p0.z, p0.w, x_ptr + 16), acc);
        acc = fmaf(s2, dot_nvfp4_8bytes_bf16(p1.x, p1.y, x_ptr + 32), acc);
        acc = fmaf(s3, dot_nvfp4_8bytes_bf16(p1.z, p1.w, x_ptr + 48), acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        out_bf16[row] = f32_to_bf16_rn(acc * global_scale);
    }
}

// Fused packed QKV `[S, 3*nh*hd]` -> separate `q_hsd, k_hsd, v_hsd [nh, S, hd]` in 1 launch (replaces 3 in GR00T!).
extern "C" __global__ void qkv_split_transpose_bf16_kernel(
    const unsigned short* __restrict__ qkv,
    unsigned short* __restrict__ q_hsd,
    unsigned short* __restrict__ k_hsd,
    unsigned short* __restrict__ v_hsd,
    int seq_len,
    int num_heads,
    int head_dim
) {
    int d_all = num_heads * head_dim;
    int total = seq_len * d_all;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int h = tmp % num_heads;
        int s = tmp / num_heads;
        int dst = (h * seq_len + s) * head_dim + d;
        int src_base = s * (3 * d_all) + h * head_dim + d;
        q_hsd[dst] = qkv[src_base];
        k_hsd[dst] = qkv[src_base + d_all];
        v_hsd[dst] = qkv[src_base + 2 * d_all];
    }
}

// Fused packed GQA QKV `[S, (nh + 2*nkvh)*hd]` + FP32 RoPE(Q,K) + transpose -> `q_hsd, k_hsd, v_hsd`
// in ONE launch (replaces 5 launches in SmolVLA self-attn!).
extern "C" __global__ void qkv_rope_transpose_bf16_kernel(
    const unsigned short* __restrict__ qkv,
    unsigned short* __restrict__ q_hsd,
    unsigned short* __restrict__ k_hsd,
    unsigned short* __restrict__ v_hsd,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float theta_base
) {
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int qkv_stride = q_dim + 2 * kv_dim;
    int half = head_dim >> 1;
    int stride = gridDim.x * blockDim.x;

    // 1. Q + K RoPE + transpose
    int total_qk = seq_len * (num_heads + num_kv_heads) * half;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_qk; idx += stride) {
        int i = idx % half;
        int tmp = idx / half;
        int h = tmp % (num_heads + num_kv_heads);
        int s = tmp / (num_heads + num_kv_heads);

        float angle = (float)s * powf(theta_base, -2.0f * (float)i / (float)head_dim);
        float sin_v, cos_v;
        sincosf(angle, &sin_v, &cos_v);

        int src_base = s * qkv_stride + h * head_dim;
        float x0 = bf16_to_f32_val(qkv[src_base + i]);
        float x1 = bf16_to_f32_val(qkv[src_base + half + i]);
        unsigned short r0 = f32_to_bf16_rn(x0 * cos_v - x1 * sin_v);
        unsigned short r1 = f32_to_bf16_rn(x1 * cos_v + x0 * sin_v);

        if (h < num_heads) {
            int dst = (h * seq_len + s) * head_dim;
            q_hsd[dst + i] = r0;
            q_hsd[dst + half + i] = r1;
        } else {
            int kvh = h - num_heads;
            int dst = (kvh * seq_len + s) * head_dim;
            k_hsd[dst + i] = r0;
            k_hsd[dst + half + i] = r1;
        }
    }

    // 2. V transpose
    int total_v = seq_len * kv_dim;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_v; idx += stride) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int kvh = tmp % num_kv_heads;
        int s = tmp / num_kv_heads;
        v_hsd[(kvh * seq_len + s) * head_dim + d] = qkv[s * qkv_stride + q_dim + kv_dim + kvh * head_dim + d];
    }
}

// Fused FP32 LayerNorm (no affine) -> FP8 E4M3 directly (replaces 4 launches with 1 for GR00T N1.7!).
extern "C" __global__ void layernorm_no_affine_f32_to_fp8_kernel(
    const float* __restrict__ x,
    unsigned char* __restrict__ out_fp8,
    int hidden,
    float eps,
    float inv_scale
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;
    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        local_sum += x[base + col];
    }
    float mean = block_reduce_sum_fp32(local_sum, smem) / (float)hidden;
    float local_var = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float d = x[base + col] - mean;
        local_var += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum_fp32(local_var, smem) / (float)hidden + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = (x[base + col] - mean) * inv_std * inv_scale;
        out_fp8[base + col] = f32_to_fp8_e4m3_rn(v);
    }
}

// Fused BF16 GELU-tanh -> FP8 E4M3 directly (replaces 4 launches with 1 for GR00T N1.7 FFN!).
extern "C" __global__ void gelu_bf16_to_fp8_kernel(
    const unsigned short* __restrict__ x,
    unsigned char* __restrict__ out_fp8,
    int n,
    float inv_scale
) {
    int stride = gridDim.x * blockDim.x;
    const float k = 0.7978845608f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        float v = bf16_to_f32_val(x[idx]);
        float inner = k * (v + 0.044715f * v * v * v);
        float g = 0.5f * v * (1.0f + tanhf(inner));
        out_fp8[idx] = f32_to_fp8_e4m3_rn(g * inv_scale);
    }
}

// Fused FP32 RMSNorm -> FP8 E4M3 directly (replaces 4 launches with 1 for SmolVLA!).
extern "C" __global__ void rmsnorm_f32_to_fp8_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    unsigned char* __restrict__ out_fp8,
    int hidden,
    float eps,
    float inv_scale
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;
    float local_sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = x[base + col];
        local_sq += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum_fp32(local_sq, smem) / (float)hidden + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = x[base + col] * inv_rms * gamma[col] * inv_scale;
        out_fp8[base + col] = f32_to_fp8_e4m3_rn(v);
    }
}

// Fused packed SwiGLU BF16 -> FP8 E4M3 directly (replaces 4 launches with 1 for SmolVLA FFN!).
extern "C" __global__ void swiglu_packed_bf16_to_fp8_kernel(
    const unsigned short* __restrict__ gate_up,
    unsigned char* __restrict__ out_fp8,
    int rows,
    int ffn,
    float inv_scale
) {
    int total = rows * ffn;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int r = idx / ffn;
        int c = idx % ffn;
        int base = r * (2 * ffn);
        float g = bf16_to_f32_val(gate_up[base + c]);
        float u = bf16_to_f32_val(gate_up[base + ffn + c]);
        float silu = g / (1.0f + __expf(-g));
        out_fp8[idx] = f32_to_fp8_e4m3_rn(silu * u * inv_scale);
    }
}

// Fused FP32 AdaRMSNorm -> FP8 E4M3 directly (replaces 4 launches with 1 for pi0.5!).
extern "C" __global__ void adarms_norm_f32_to_fp8_kernel(
    const float* __restrict__ x,
    const float* __restrict__ mod_3d,
    unsigned char* __restrict__ out_fp8,
    int hidden,
    float eps,
    float inv_scale
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;
    float local_sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = x[base + col];
        local_sq += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum_fp32(local_sq, smem) / (float)hidden + eps);
    const float* scale = mod_3d;
    const float* shift = mod_3d + hidden;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float normed = x[base + col] * inv_rms;
        float v = (normed * (1.0f + scale[col]) + shift[col]) * inv_scale;
        out_fp8[base + col] = f32_to_fp8_e4m3_rn(v);
    }
}

// Fused packed GeGLU BF16 -> FP8 E4M3 directly (replaces 4 launches with 1 for pi0.5 FFN!).
extern "C" __global__ void geglu_packed_bf16_to_fp8_kernel(
    const unsigned short* __restrict__ gate_up,
    unsigned char* __restrict__ out_fp8,
    int rows,
    int ffn,
    float inv_scale
) {
    int total = rows * ffn;
    int stride = gridDim.x * blockDim.x;
    const float k = 0.7978845608f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int r = idx / ffn;
        int c = idx % ffn;
        int base = r * (2 * ffn);
        float g = bf16_to_f32_val(gate_up[base + c]);
        float u = bf16_to_f32_val(gate_up[base + ffn + c]);
        float inner = k * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + tanhf(inner));
        out_fp8[idx] = f32_to_fp8_e4m3_rn(gelu * u * inv_scale);
    }
}

// Zero-transpose BF16-I/O FP32-acc 8-warp FlashAttention for head_dim == 64 (SmolVLA 16L Expert).
extern "C" __global__ void sdpa_flash_d64_shd_bf16_kernel(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int seq_q,
    int seq_k,
    int q_stride,
    int k_stride,
    int k_col_off,
    int v_stride,
    int v_col_off,
    int is_causal
) {
    constexpr int TILE_K = 32;
    __shared__ float sK[TILE_K][64];
    __shared__ float sV[TILE_K][64];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int h = blockIdx.y;
    int qi = blockIdx.x * 8 + warp;
    bool valid_q = (qi < seq_q);

    int group_size = num_heads / num_kv_heads;
    int kvh = h / group_size;
    int q_base = qi * q_stride + h * 64;
    const float scale = 0.125f;

    float q0 = valid_q ? bf16_to_f32_val(__ldg(&q[q_base + lane])) : 0.0f;
    float q1 = valid_q ? bf16_to_f32_val(__ldg(&q[q_base + lane + 32])) : 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    float max_score = -3.402823466e38f;
    float sum_exp = 0.0f;

    int k_limit = (is_causal != 0) ? (qi + 1) : seq_k;
    if (k_limit > seq_k) k_limit = seq_k;
    int block_k_max = seq_k;
    if (is_causal != 0) {
        int max_qi = blockIdx.x * 8 + 7;
        if (max_qi >= seq_q) max_qi = seq_q - 1;
        block_k_max = max_qi + 1;
        if (block_k_max > seq_k) block_k_max = seq_k;
    }

    for (int k_start = 0; k_start < block_k_max; k_start += TILE_K) {
        int tile_len = block_k_max - k_start;
        if (tile_len > TILE_K) tile_len = TILE_K;

        int total_tile = tile_len * 64;
        for (int i = tid; i < total_tile; i += 256) {
            int r = i >> 6;
            int c = i & 63;
            int ki = k_start + r;
            sK[r][c] = bf16_to_f32_val(__ldg(&k[ki * k_stride + k_col_off + kvh * 64 + c]));
            sV[r][c] = bf16_to_f32_val(__ldg(&v[ki * v_stride + v_col_off + kvh * 64 + c]));
        }
        __syncthreads();

        if (valid_q && k_start < k_limit) {
            int local_lim = k_limit - k_start;
            if (local_lim > tile_len) local_lim = tile_len;
            for (int j = 0; j < local_lim; ++j) {
                float dot = q0 * sK[j][lane] + q1 * sK[j][lane + 32];
                dot += __shfl_xor_sync(0xffffffff, dot, 16);
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float score = dot * scale;

                float v0 = sV[j][lane];
                float v1 = sV[j][lane + 32];
                if (score > max_score) {
                    float rescale = (max_score > -1e30f) ? __expf(max_score - score) : 0.0f;
                    sum_exp = sum_exp * rescale + 1.0f;
                    a0 = a0 * rescale + v0;
                    a1 = a1 * rescale + v1;
                    max_score = score;
                } else {
                    float w = __expf(score - max_score);
                    sum_exp += w;
                    a0 += w * v0;
                    a1 += w * v1;
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        int out_base = (qi * num_heads + h) * 64;
        out[out_base + lane]      = f32_to_bf16_rn(a0 * inv_sum);
        out[out_base + lane + 32] = f32_to_bf16_rn(a1 * inv_sum);
    }
}

// Fused AdaRMSNorm: FP32 x [rows, hidden] -> BF16 out = rms_norm(x, eps) * (1 + scale) + shift.
// `mod_3d` holds contiguous [scale(hidden), shift(hidden), gate(hidden)] in FP32.
extern "C" __global__ void adarms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ mod_3d,
    unsigned short* __restrict__ out_bf16,
    int hidden,
    float eps
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * hidden;
    float local_sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float v = x[base + col];
        local_sq += v * v;
    }
    float total_sq = block_reduce_sum_fp32(local_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)hidden + eps);

    const float* scale = mod_3d;
    const float* shift = mod_3d + hidden;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float normed = x[base + col] * inv_rms;
        out_bf16[base + col] = f32_to_bf16_rn(normed * (1.0f + scale[col]) + shift[col]);
    }
}

// Fused gated residual add: FP32 a[r, col] += gate[col] * bf16_to_f32(b[r, col]).
// `mod_3d` holds [scale(hidden), shift(hidden), gate(hidden)] in FP32.
extern "C" __global__ void gated_add_bf16_to_f32_inplace_kernel(
    float* __restrict__ a,
    const unsigned short* __restrict__ b,
    const float* __restrict__ mod_3d,
    int rows,
    int hidden
) {
    int total = rows * hidden;
    int stride = gridDim.x * blockDim.x;
    const float* gate = mod_3d + 2 * hidden;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int col = idx % hidden;
        a[idx] += gate[col] * bf16_to_f32_val(b[idx]);
    }
}

// Copy `n` FP32 elements from `src[0..n]` to `dst[dst_offset .. dst_offset + n]`.
extern "C" __global__ void copy_f32_offset_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int dst_offset,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        dst[dst_offset + idx] = src[idx];
    }
}

// Convert `n` FP32 elements from `src[0..n]` to BF16 at `dst[dst_offset .. dst_offset + n]`.
extern "C" __global__ void f32_to_bf16_offset_kernel(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int dst_offset,
    int n
) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        dst[dst_offset + idx] = f32_to_bf16_rn(src[idx]);
    }
}

// Write BF16 `src [src_rows, cols]` transposed into `dst [cols, dst_stride]` at column offset `col_off`:
// `dst[c * dst_stride + col_off + r] = src[r * cols + c]`.
extern "C" __global__ void transpose_write_bf16_cols_kernel(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    int src_rows,
    int cols,
    int dst_stride,
    int col_off
) {
    int total = src_rows * cols;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int c = idx % cols;
        int r = idx / cols;
        dst[c * dst_stride + col_off + r] = src[idx];
    }
}

// Fused scaled Softmax with BF16 I/O and FP32 accumulation on `[rows, cols]`.
extern "C" __global__ void softmax_scaled_bf16_fp32acc_kernel(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int cols,
    float scale
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int base = row * cols;

    float local_max = -3.402823466e38f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = bf16_to_f32_val(x[base + col]) * scale;
        local_max = fmaxf(local_max, v);
    }
    float row_max = block_reduce_max_fp32(local_max, smem);

    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = bf16_to_f32_val(x[base + col]) * scale;
        local_sum += __expf(v - row_max);
    }
    float row_sum = block_reduce_sum_fp32(local_sum, smem);
    float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = bf16_to_f32_val(x[base + col]) * scale;
        out[base + col] = f32_to_bf16_rn(__expf(v - row_max) * inv_sum);
    }
}

// 8-warp Shared-Memory K/V Tiled FlashAttention for head_dim == 256 (pi0.5 Gemma-300M Expert).
// When num_kv_heads == 1 && num_heads == 8 (MQA), each CTA processes 1 query token across ALL 8 heads
// (1 warp per head) sharing a single K/V tile in SMEM -> 8x lower K/V DRAM bandwidth + float4 loads!
// Grid: (seq_q, 1, 1) for MQA 8:1; (ceil(seq_q / 8), num_heads, 1) otherwise. Block: (256, 1, 1).
extern "C" __global__ void sdpa_flash_d256_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int seq_q,
    int seq_k,
    int prefix_len,
    int is_causal
) {
    constexpr int TILE_K = 16;
    __shared__ float sK[TILE_K][256];
    __shared__ float sV[TILE_K][256];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    bool mqa8 = (num_heads == 8 && num_kv_heads == 1);
    int h = mqa8 ? warp : blockIdx.y;
    int qi = mqa8 ? blockIdx.x : (blockIdx.x * 8 + warp);
    bool valid_q = (qi < seq_q && h < num_heads);

    int group_size = num_heads / num_kv_heads;
    int kvh = h / group_size;
    int q_offset = (seq_k > seq_q) ? (seq_k - seq_q) : 0;
    int q_pos = q_offset + qi;
    int q_base = (h * seq_q + qi) * 256;
    const float scale = 0.0625f; // 1.0f / sqrtf(256.0f)

    float q0 = valid_q ? __ldg(&q[q_base + lane]) : 0.0f;
    float q1 = valid_q ? __ldg(&q[q_base + lane + 32]) : 0.0f;
    float q2 = valid_q ? __ldg(&q[q_base + lane + 64]) : 0.0f;
    float q3 = valid_q ? __ldg(&q[q_base + lane + 96]) : 0.0f;
    float q4 = valid_q ? __ldg(&q[q_base + lane + 128]) : 0.0f;
    float q5 = valid_q ? __ldg(&q[q_base + lane + 160]) : 0.0f;
    float q6 = valid_q ? __ldg(&q[q_base + lane + 192]) : 0.0f;
    float q7 = valid_q ? __ldg(&q[q_base + lane + 224]) : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float max_score = -3.402823466e38f;
    float sum_exp = 0.0f;

    int k_limit = (is_causal != 0) ? ((q_pos + 1 > prefix_len ? q_pos + 1 : prefix_len)) : seq_k;
    if (k_limit > seq_k) k_limit = seq_k;
    int block_k_max = seq_k;
    if (is_causal != 0) {
        int max_qi = mqa8 ? blockIdx.x : (blockIdx.x * 8 + 7);
        if (max_qi >= seq_q) max_qi = seq_q - 1;
        int max_pos = q_offset + max_qi + 1;
        block_k_max = (max_pos > prefix_len) ? max_pos : prefix_len;
        if (block_k_max > seq_k) block_k_max = seq_k;
    }

    const float4* k4 = reinterpret_cast<const float4*>(k + (kvh * seq_k) * 256);
    const float4* v4 = reinterpret_cast<const float4*>(v + (kvh * seq_k) * 256);

    for (int k_start = 0; k_start < block_k_max; k_start += TILE_K) {
        int tile_len = block_k_max - k_start;
        if (tile_len > TILE_K) tile_len = TILE_K;

        // Vectorized float4 cooperative load: 64 float4 per row (256 floats)
        int total_f4 = tile_len * 64;
        for (int i = tid; i < total_f4; i += 256) {
            int r = i >> 6;
            int c4 = i & 63;
            float4 kv = __ldg(&k4[(k_start + r) * 64 + c4]);
            float4 vv = __ldg(&v4[(k_start + r) * 64 + c4]);
            *reinterpret_cast<float4*>(&sK[r][c4 * 4]) = kv;
            *reinterpret_cast<float4*>(&sV[r][c4 * 4]) = vv;
        }
        __syncthreads();

        if (valid_q && k_start < k_limit) {
            int local_lim = k_limit - k_start;
            if (local_lim > tile_len) local_lim = tile_len;
            #pragma unroll 4
            for (int j = 0; j < local_lim; ++j) {
                float dot = q0 * sK[j][lane]
                          + q1 * sK[j][lane + 32]
                          + q2 * sK[j][lane + 64]
                          + q3 * sK[j][lane + 96]
                          + q4 * sK[j][lane + 128]
                          + q5 * sK[j][lane + 160]
                          + q6 * sK[j][lane + 192]
                          + q7 * sK[j][lane + 224];
                dot += __shfl_xor_sync(0xffffffff, dot, 16);
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float score = dot * scale;

                float v0 = sV[j][lane];
                float v1 = sV[j][lane + 32];
                float v2 = sV[j][lane + 64];
                float v3 = sV[j][lane + 96];
                float v4v = sV[j][lane + 128];
                float v5 = sV[j][lane + 160];
                float v6 = sV[j][lane + 192];
                float v7 = sV[j][lane + 224];

                if (score > max_score) {
                    float rescale = (max_score > -1e30f) ? __expf(max_score - score) : 0.0f;
                    sum_exp = sum_exp * rescale + 1.0f;
                    a0 = a0 * rescale + v0;
                    a1 = a1 * rescale + v1;
                    a2 = a2 * rescale + v2;
                    a3 = a3 * rescale + v3;
                    a4 = a4 * rescale + v4v;
                    a5 = a5 * rescale + v5;
                    a6 = a6 * rescale + v6;
                    a7 = a7 * rescale + v7;
                    max_score = score;
                } else {
                    float w = __expf(score - max_score);
                    sum_exp += w;
                    a0 += w * v0;
                    a1 += w * v1;
                    a2 += w * v2;
                    a3 += w * v3;
                    a4 += w * v4v;
                    a5 += w * v5;
                    a6 += w * v6;
                    a7 += w * v7;
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        out[q_base + lane]       = a0 * inv_sum;
        out[q_base + lane + 32]  = a1 * inv_sum;
        out[q_base + lane + 64]  = a2 * inv_sum;
        out[q_base + lane + 96]  = a3 * inv_sum;
        out[q_base + lane + 128] = a4 * inv_sum;
        out[q_base + lane + 160] = a5 * inv_sum;
        out[q_base + lane + 192] = a6 * inv_sum;
        out[q_base + lane + 224] = a7 * inv_sum;
    }
}
"#;

/// Pre-compiled NVRTC CUDA kernel bundle bound to a shared `CudaContext` and `CudaStream`.
pub struct CudaKernelContext {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    fn_preproc: CudaFunction,
    fn_rmsnorm: CudaFunction,
    fn_layernorm: CudaFunction,
    fn_ada_rmsnorm: CudaFunction,
    fn_rope: CudaFunction,
    fn_softmax: CudaFunction,
    fn_swiglu: CudaFunction,
    fn_gelu: CudaFunction,
    fn_sdpa: CudaFunction,
    fn_sdpa_flash_d64: CudaFunction,
    fn_sdpa_flash_d48: CudaFunction,
    fn_sdpa_flash_d256: CudaFunction,
    fn_add_inplace: CudaFunction,
    fn_shd_to_hsd: CudaFunction,
    fn_hsd_to_shd: CudaFunction,
    fn_f32_to_bf16: CudaFunction,
    fn_bf16_to_f32: CudaFunction,
    fn_rmsnorm_to_bf16: CudaFunction,
    fn_swiglu_bf16: CudaFunction,
    fn_add_bf16_to_f32: CudaFunction,
    fn_hsd_f32_to_shd_bf16: CudaFunction,
    fn_patch_im2col_16: CudaFunction,
    fn_pixel_shuffle_4: CudaFunction,
    fn_layernorm_to_bf16: CudaFunction,
    fn_layernorm_no_affine_to_bf16: CudaFunction,
    fn_gelu_bf16: CudaFunction,
    fn_geglu_bf16: CudaFunction,
    fn_adarms_to_bf16: CudaFunction,
    fn_gated_add_bf16_to_f32: CudaFunction,
    fn_copy_f32_offset: CudaFunction,
    fn_f32_to_bf16_offset: CudaFunction,
    fn_transpose_write_bf16_cols: CudaFunction,
    fn_softmax_scaled_bf16: CudaFunction,
    fn_swiglu_packed_bf16: CudaFunction,
    fn_reglu_packed_bf16: CudaFunction,
    fn_bf16_to_mxfp8_vec32: CudaFunction,
    fn_bf16_to_nvfp4_vec16: CudaFunction,
    fn_nvfp4_w4a16_gemv_bf16: CudaFunction,
    fn_geglu_packed_bf16: CudaFunction,
    fn_rope_bf16_strided: CudaFunction,
    fn_qkv_split_rope_mqa_bf16: CudaFunction,
    fn_sdpa_flash_d48_shd_bf16: CudaFunction,
    fn_sdpa_flash_d64_shd_bf16: CudaFunction,
    fn_amax_bf16: CudaFunction,
    fn_quantize_bf16_to_fp8: CudaFunction,
    fn_zero_i32: CudaFunction,
    fn_bf16_to_fp8_static: CudaFunction,
    fn_ln_no_affine_to_fp8: CudaFunction,
    fn_gelu_bf16_to_fp8: CudaFunction,
    fn_rmsnorm_to_fp8: CudaFunction,
    fn_swiglu_packed_to_fp8: CudaFunction,
    fn_adarms_to_fp8: CudaFunction,
    fn_geglu_packed_to_fp8: CudaFunction,
    fn_shd_to_hsd_bf16: CudaFunction,
    fn_hsd_to_shd_bf16: CudaFunction,
    fn_hsd_bf16_to_shd_fp8: CudaFunction,
    fn_softmax_causal_bf16: CudaFunction,
    fn_add_rmsnorm_to_bf16: CudaFunction,
    fn_add_ln_no_affine_to_bf16: CudaFunction,
    fn_qkv_split_transpose_bf16: CudaFunction,
    fn_qkv_rope_transpose_bf16: CudaFunction,
    fn_add_rmsnorm_to_fp8: CudaFunction,
    fn_add_ln_no_affine_to_fp8: CudaFunction,
    fn_gated_add_adarms_to_fp8: CudaFunction,
    amax_scratch_i32: CudaSlice<i32>,
    dummy_f32: CudaSlice<f32>,
}

impl CudaKernelContext {
    /// Initializes a new CUDA context on `ordinal` and compiles all `ert-kernels` PTX once.
    pub fn new(ordinal: usize) -> Result<Self, String> {
        let ctx = CudaContext::new(ordinal).map_err(|e| format!("CudaContext::new({ordinal}) failed: {e}"))?;
        let stream = ctx.default_stream();
        Self::with_context_and_stream(ctx, stream)
    }

    /// Attaches `ert-kernels` to an existing shared `CudaContext` and `CudaStream` (for `ert-tensor` / `CudaGraph`).
    pub fn with_context_and_stream(ctx: Arc<CudaContext>, stream: Arc<CudaStream>) -> Result<Self, String> {
        let ptx = compile_ptx(CUDA_KERNEL_SRC).map_err(|e| format!("NVRTC compile_ptx failed: {e}"))?;
        let module = ctx.load_module(ptx).map_err(|e| format!("load_module failed: {e}"))?;
        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| format!("load {name} failed: {e}"))
        };
        let fn_preproc = load("preprocess_rgb_u8_chw_kernel")?;
        let fn_rmsnorm = load("rmsnorm_fp32_kernel")?;
        let fn_layernorm = load("layernorm_fp32_kernel")?;
        let fn_ada_rmsnorm = load("ada_rmsnorm_fp32_kernel")?;
        let fn_rope = load("rope_fp32_inplace_kernel")?;
        let fn_softmax = load("softmax_fp32_kernel")?;
        let fn_swiglu = load("swiglu_fp32_kernel")?;
        let fn_gelu = load("gelu_tanh_fp32_kernel")?;
        let fn_sdpa = load("sdpa_fp32_kernel")?;
        let fn_sdpa_flash_d64 = load("sdpa_flash_d64_kernel")?;
        let fn_sdpa_flash_d48 = load("sdpa_flash_d48_kernel")?;
        let fn_sdpa_flash_d256 = load("sdpa_flash_d256_kernel")?;
        let fn_add_inplace = load("add_inplace_fp32_kernel")?;
        let fn_shd_to_hsd = load("transpose_shd_to_hsd_kernel")?;
        let fn_hsd_to_shd = load("transpose_hsd_to_shd_kernel")?;
        let fn_f32_to_bf16 = load("f32_to_bf16_kernel")?;
        let fn_bf16_to_f32 = load("bf16_to_f32_kernel")?;
        let fn_rmsnorm_to_bf16 = load("rmsnorm_f32_to_bf16_kernel")?;
        let fn_swiglu_bf16 = load("swiglu_bf16_fp32acc_kernel")?;
        let fn_add_bf16_to_f32 = load("add_bf16_to_f32_inplace_kernel")?;
        let fn_hsd_f32_to_shd_bf16 = load("transpose_hsd_f32_to_shd_bf16_kernel")?;
        let fn_patch_im2col_16 = load("patch_im2col_16x16_f32_to_bf16_kernel")?;
        let fn_pixel_shuffle_4 = load("pixel_shuffle_4x4_f32_to_bf16_kernel")?;
        let fn_layernorm_to_bf16 = load("layernorm_f32_to_bf16_kernel")?;
        let fn_layernorm_no_affine_to_bf16 = load("layernorm_no_affine_f32_to_bf16_kernel")?;
        let fn_gelu_bf16 = load("gelu_bf16_fp32acc_kernel")?;
        let fn_geglu_bf16 = load("geglu_bf16_fp32acc_kernel")?;
        let fn_adarms_to_bf16 = load("adarms_norm_f32_to_bf16_kernel")?;
        let fn_gated_add_bf16_to_f32 = load("gated_add_bf16_to_f32_inplace_kernel")?;
        let fn_copy_f32_offset = load("copy_f32_offset_kernel")?;
        let fn_f32_to_bf16_offset = load("f32_to_bf16_offset_kernel")?;
        let fn_transpose_write_bf16_cols = load("transpose_write_bf16_cols_kernel")?;
        let fn_softmax_scaled_bf16 = load("softmax_scaled_bf16_fp32acc_kernel")?;
        let fn_swiglu_packed_bf16 = load("swiglu_packed_bf16_fp32acc_kernel")?;
        let fn_reglu_packed_bf16 = load("reglu_packed_bf16_fp32acc_kernel")?;
        let fn_bf16_to_mxfp8_vec32 = load("bf16_to_mxfp8_vec32_kernel")?;
        let fn_bf16_to_nvfp4_vec16 = load("bf16_to_nvfp4_vec16_kernel")?;
        let fn_nvfp4_w4a16_gemv_bf16 = load("nvfp4_w4a16_gemv_bf16_kernel")?;
        let fn_geglu_packed_bf16 = load("geglu_packed_bf16_fp32acc_kernel")?;
        let fn_rope_bf16_strided = load("rope_bf16_strided_inplace_kernel")?;
        let fn_qkv_split_rope_mqa_bf16 = load("qkv_split_rope_mqa_bf16_kernel")?;
        let fn_sdpa_flash_d48_shd_bf16 = load("sdpa_flash_d48_shd_bf16_kernel")?;
        let fn_sdpa_flash_d64_shd_bf16 = load("sdpa_flash_d64_shd_bf16_kernel")?;
        let fn_amax_bf16 = load("amax_bf16_kernel")?;
        let fn_quantize_bf16_to_fp8 = load("quantize_bf16_to_fp8_e4m3_kernel")?;
        let fn_zero_i32 = load("zero_i32_kernel")?;
        let fn_bf16_to_fp8_static = load("bf16_to_fp8_static_kernel")?;
        let fn_ln_no_affine_to_fp8 = load("layernorm_no_affine_f32_to_fp8_kernel")?;
        let fn_gelu_bf16_to_fp8 = load("gelu_bf16_to_fp8_kernel")?;
        let fn_rmsnorm_to_fp8 = load("rmsnorm_f32_to_fp8_kernel")?;
        let fn_swiglu_packed_to_fp8 = load("swiglu_packed_bf16_to_fp8_kernel")?;
        let fn_adarms_to_fp8 = load("adarms_norm_f32_to_fp8_kernel")?;
        let fn_geglu_packed_to_fp8 = load("geglu_packed_bf16_to_fp8_kernel")?;
        let fn_shd_to_hsd_bf16 = load("transpose_shd_to_hsd_bf16_kernel")?;
        let fn_hsd_to_shd_bf16 = load("transpose_hsd_to_shd_bf16_kernel")?;
        let fn_hsd_bf16_to_shd_fp8 = load("transpose_hsd_bf16_to_shd_fp8_kernel")?;
        let fn_softmax_causal_bf16 = load("softmax_causal_scaled_bf16_kernel")?;
        let fn_add_rmsnorm_to_bf16 = load("add_rmsnorm_f32_to_bf16_kernel")?;
        let fn_add_ln_no_affine_to_bf16 = load("add_layernorm_no_affine_f32_to_bf16_kernel")?;
        let fn_qkv_split_transpose_bf16 = load("qkv_split_transpose_bf16_kernel")?;
        let fn_qkv_rope_transpose_bf16 = load("qkv_rope_transpose_bf16_kernel")?;
        let fn_add_rmsnorm_to_fp8 = load("add_rmsnorm_f32_to_fp8_kernel")?;
        let fn_add_ln_no_affine_to_fp8 = load("add_layernorm_no_affine_f32_to_fp8_kernel")?;
        let fn_gated_add_adarms_to_fp8 = load("gated_add_adarms_f32_to_fp8_kernel")?;
        let amax_scratch_i32 = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| format!("alloc amax_scratch_i32 failed: {e}"))?;
        let dummy_f32 = stream
            .alloc_zeros::<f32>(1)
            .map_err(|e| format!("alloc dummy_f32 failed: {e}"))?;
        Ok(Self {
            ctx,
            stream,
            _module: module,
            fn_preproc,
            fn_rmsnorm,
            fn_layernorm,
            fn_ada_rmsnorm,
            fn_rope,
            fn_softmax,
            fn_swiglu,
            fn_gelu,
            fn_sdpa,
            fn_sdpa_flash_d64,
            fn_sdpa_flash_d48,
            fn_sdpa_flash_d256,
            fn_add_inplace,
            fn_shd_to_hsd,
            fn_hsd_to_shd,
            fn_f32_to_bf16,
            fn_bf16_to_f32,
            fn_rmsnorm_to_bf16,
            fn_swiglu_bf16,
            fn_add_bf16_to_f32,
            fn_hsd_f32_to_shd_bf16,
            fn_patch_im2col_16,
            fn_pixel_shuffle_4,
            fn_layernorm_to_bf16,
            fn_layernorm_no_affine_to_bf16,
            fn_gelu_bf16,
            fn_geglu_bf16,
            fn_adarms_to_bf16,
            fn_gated_add_bf16_to_f32,
            fn_copy_f32_offset,
            fn_f32_to_bf16_offset,
            fn_transpose_write_bf16_cols,
            fn_softmax_scaled_bf16,
            fn_swiglu_packed_bf16,
            fn_reglu_packed_bf16,
            fn_bf16_to_mxfp8_vec32,
            fn_bf16_to_nvfp4_vec16,
            fn_nvfp4_w4a16_gemv_bf16,
            fn_geglu_packed_bf16,
            fn_rope_bf16_strided,
            fn_qkv_split_rope_mqa_bf16,
            fn_sdpa_flash_d48_shd_bf16,
            fn_sdpa_flash_d64_shd_bf16,
            fn_amax_bf16,
            fn_quantize_bf16_to_fp8,
            fn_zero_i32,
            fn_bf16_to_fp8_static,
            fn_ln_no_affine_to_fp8,
            fn_gelu_bf16_to_fp8,
            fn_rmsnorm_to_fp8,
            fn_swiglu_packed_to_fp8,
            fn_adarms_to_fp8,
            fn_geglu_packed_to_fp8,
            fn_shd_to_hsd_bf16,
            fn_hsd_to_shd_bf16,
            fn_hsd_bf16_to_shd_fp8,
            fn_softmax_causal_bf16,
            fn_add_rmsnorm_to_bf16,
            fn_add_ln_no_affine_to_bf16,
            fn_qkv_split_transpose_bf16,
            fn_qkv_rope_transpose_bf16,
            fn_add_rmsnorm_to_fp8,
            fn_add_ln_no_affine_to_fp8,
            fn_gated_add_adarms_to_fp8,
            amax_scratch_i32,
            dummy_f32,
        })
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Zero-allocation hot-loop launch: raw RGB u8 device buffer -> CHW f32 device buffer.
    pub fn preprocess_rgb_u8_chw_cuda(
        &self,
        raw_hwc: &CudaSlice<u8>,
        out_chw: &mut CudaSlice<f32>,
        cfg: &PreprocessConfig,
    ) -> Result<(), String> {
        assert!(cfg.in_h > 0 && cfg.in_w > 0 && cfg.out_h > 0 && cfg.out_w > 0);
        let total = (cfg.out_h * cfg.out_w) as u32;
        let grid = total.div_ceil(PREPROC_BLOCK).clamp(1, 65535);
        let launch_cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (PREPROC_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (in_h, in_w, out_h, out_w) = (cfg.in_h as i32, cfg.in_w as i32, cfg.out_h as i32, cfg.out_w as i32);
        let (mr, mg, mb) = (cfg.mean[0], cfg.mean[1], cfg.mean[2]);
        let (sr, sg, sb) = (cfg.std[0], cfg.std[1], cfg.std[2]);

        let mut builder = self.stream.launch_builder(&self.fn_preproc);
        builder.arg(raw_hwc);
        builder.arg(out_chw);
        builder.arg(&in_h);
        builder.arg(&in_w);
        builder.arg(&out_h);
        builder.arg(&out_w);
        builder.arg(&mr);
        builder.arg(&mg);
        builder.arg(&mb);
        builder.arg(&sr);
        builder.arg(&sg);
        builder.arg(&sb);
        unsafe { builder.launch(launch_cfg) }.map_err(|e| format!("launch preproc failed: {e}"))?;
        Ok(())
    }

    /// Zero-allocation hot-loop launch: FP32-accumulated RMSNorm on pre-allocated device buffers.
    pub fn rmsnorm_fp32_cuda(
        &self,
        x: &CudaSlice<f32>,
        gamma: Option<&CudaSlice<f32>>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        assert!(rows > 0 && hidden > 0);
        let (gamma_ref, has_gamma): (&CudaSlice<f32>, i32) = match gamma {
            Some(g) => (g, 1),
            None => (&self.dummy_f32, 0),
        };
        let hidden_i = hidden as i32;
        let launch_cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (NORM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(&self.fn_rmsnorm);
        builder.arg(x);
        builder.arg(gamma_ref);
        builder.arg(out);
        builder.arg(&hidden_i);
        builder.arg(&eps);
        builder.arg(&has_gamma);
        unsafe { builder.launch(launch_cfg) }.map_err(|e| format!("launch rmsnorm failed: {e}"))?;
        Ok(())
    }

    /// Zero-allocation hot-loop launch: two-pass FP32-accumulated LayerNorm on pre-allocated device buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_fp32_cuda(
        &self,
        x: &CudaSlice<f32>,
        gamma: Option<&CudaSlice<f32>>,
        beta: Option<&CudaSlice<f32>>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        assert!(rows > 0 && hidden > 0);
        let (gamma_ref, has_gamma): (&CudaSlice<f32>, i32) = match gamma {
            Some(g) => (g, 1),
            None => (&self.dummy_f32, 0),
        };
        let (beta_ref, has_beta): (&CudaSlice<f32>, i32) = match beta {
            Some(b) => (b, 1),
            None => (&self.dummy_f32, 0),
        };
        let hidden_i = hidden as i32;
        let launch_cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (NORM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(&self.fn_layernorm);
        builder.arg(x);
        builder.arg(gamma_ref);
        builder.arg(beta_ref);
        builder.arg(out);
        builder.arg(&hidden_i);
        builder.arg(&eps);
        builder.arg(&has_gamma);
        builder.arg(&has_beta);
        unsafe { builder.launch(launch_cfg) }.map_err(|e| format!("launch layernorm failed: {e}"))?;
        Ok(())
    }

    /// Host convenience wrapper for preprocessing (unit tests & offline parity audit).
    pub fn preprocess_rgb_u8_chw_host(&self, raw_hwc: &[u8], cfg: &PreprocessConfig) -> Result<Vec<f32>, String> {
        assert_eq!(raw_hwc.len(), cfg.input_bytes());
        let d_in = self.stream.clone_htod(raw_hwc).map_err(|e| format!("htod raw_hwc failed: {e}"))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(cfg.output_elems())
            .map_err(|e| format!("alloc out_chw failed: {e}"))?;
        self.preprocess_rgb_u8_chw_cuda(&d_in, &mut d_out, cfg)?;
        self.stream.clone_dtoh(&d_out).map_err(|e| format!("dtoh out_chw failed: {e}"))
    }

    /// Host convenience wrapper for RMSNorm.
    pub fn rmsnorm_fp32_host(
        &self,
        x: &[f32],
        gamma: Option<&[f32]>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        assert_eq!(x.len(), rows * hidden);
        let d_x = self.stream.clone_htod(x).map_err(|e| format!("htod x failed: {e}"))?;
        let d_g = match gamma {
            Some(g) => {
                assert_eq!(g.len(), hidden);
                Some(self.stream.clone_htod(g).map_err(|e| format!("htod gamma failed: {e}"))?)
            }
            None => None,
        };
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(rows * hidden)
            .map_err(|e| format!("alloc rmsnorm out failed: {e}"))?;
        self.rmsnorm_fp32_cuda(&d_x, d_g.as_ref(), &mut d_out, rows, hidden, eps)?;
        self.stream.clone_dtoh(&d_out).map_err(|e| format!("dtoh rmsnorm out failed: {e}"))
    }

    /// Host convenience wrapper for LayerNorm.
    pub fn layernorm_fp32_host(
        &self,
        x: &[f32],
        gamma: Option<&[f32]>,
        beta: Option<&[f32]>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        assert_eq!(x.len(), rows * hidden);
        let d_x = self.stream.clone_htod(x).map_err(|e| format!("htod x failed: {e}"))?;
        let d_g = match gamma {
            Some(g) => {
                assert_eq!(g.len(), hidden);
                Some(self.stream.clone_htod(g).map_err(|e| format!("htod gamma failed: {e}"))?)
            }
            None => None,
        };
        let d_b = match beta {
            Some(b) => {
                assert_eq!(b.len(), hidden);
                Some(self.stream.clone_htod(b).map_err(|e| format!("htod beta failed: {e}"))?)
            }
            None => None,
        };
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(rows * hidden)
            .map_err(|e| format!("alloc layernorm out failed: {e}"))?;
        self.layernorm_fp32_cuda(&d_x, d_g.as_ref(), d_b.as_ref(), &mut d_out, rows, hidden, eps)?;
        self.stream.clone_dtoh(&d_out).map_err(|e| format!("dtoh layernorm out failed: {e}"))
    }

    /// Zero-allocation hot-loop AdaRMSNorm on device buffers.
    pub fn ada_rmsnorm_fp32_cuda(
        &self,
        x: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        shift: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        let hidden_i = hidden as i32;
        let launch_cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (NORM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(&self.fn_ada_rmsnorm);
        b.arg(x).arg(scale).arg(shift).arg(out).arg(&hidden_i).arg(&eps);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch ada_rmsnorm failed: {e}"))?;
        Ok(())
    }

    /// Zero-allocation hot-loop in-place RoPE on device buffer `[seq_len, num_heads, head_dim]`.
    pub fn rope_fp32_inplace_cuda(
        &self,
        x: &mut CudaSlice<f32>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta_base: f32,
    ) -> Result<(), String> {
        let total = (seq_len * num_heads * (head_dim / 2)) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (sl, nh, hd, po) = (seq_len as i32, num_heads as i32, head_dim as i32, pos_offset as i32);
        let mut b = self.stream.launch_builder(&self.fn_rope);
        b.arg(x).arg(&sl).arg(&nh).arg(&hd).arg(&po).arg(&theta_base);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch rope failed: {e}"))?;
        Ok(())
    }

    /// Zero-allocation hot-loop row-wise FP32 Softmax on `[rows, cols]`.
    pub fn softmax_fp32_cuda(
        &self,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let cols_i = cols as i32;
        let launch_cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (NORM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(&self.fn_softmax);
        b.arg(x).arg(out).arg(&cols_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch softmax failed: {e}"))?;
        Ok(())
    }

    /// Zero-allocation hot-loop fused SwiGLU: `out = silu(gate) * up`.
    pub fn swiglu_fp32_cuda(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let n_i = n as i32;
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_swiglu);
        b.arg(gate).arg(up).arg(out).arg(&n_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch swiglu failed: {e}"))?;
        Ok(())
    }

    /// Zero-allocation hot-loop GELU (tanh approximation).
    pub fn gelu_tanh_fp32_cuda(
        &self,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let n_i = n as i32;
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_gelu);
        b.arg(x).arg(out).arg(&n_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch gelu failed: {e}"))?;
        Ok(())
    }

    /// Zero-allocation hot-loop GQA SDPA (supports cross-attention and prefix-bidirectional + causal mask).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_fp32_cuda(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        num_heads: usize,
        num_kv_heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        prefix_len: usize,
        is_causal: bool,
    ) -> Result<(), String> {
        let (nh, nkvh, sq, sk, hd, pl, causal) = (
            num_heads as i32,
            num_kv_heads as i32,
            seq_q as i32,
            seq_k as i32,
            head_dim as i32,
            prefix_len as i32,
            if is_causal { 1i32 } else { 0i32 },
        );
        // Dispatch to 8-warp shared-memory K/V tiled FlashAttention for head_dim == 64, 48, or 256.
        if head_dim == 64 || head_dim == 48 || head_dim == 256 {
            let (gx, gy) = if head_dim == 256 && num_heads == 8 && num_kv_heads == 1 {
                (seq_q as u32, 1u32)
            } else {
                ((seq_q as u32).div_ceil(8), num_heads as u32)
            };
            let launch_cfg = LaunchConfig {
                grid_dim: (gx, gy, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = match head_dim {
                64 => &self.fn_sdpa_flash_d64,
                48 => &self.fn_sdpa_flash_d48,
                _ => &self.fn_sdpa_flash_d256,
            };
            let mut b = self.stream.launch_builder(func);
            b.arg(q)
                .arg(k)
                .arg(v)
                .arg(out)
                .arg(&nh)
                .arg(&nkvh)
                .arg(&sq)
                .arg(&sk)
                .arg(&pl)
                .arg(&causal);
            unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch sdpa_flash_d{head_dim} failed: {e}"))?;
            return Ok(());
        }

        let total = (num_heads * seq_q) as u32;
        let launch_cfg = LaunchConfig { grid_dim: (total, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_sdpa);
        b.arg(q)
            .arg(k)
            .arg(v)
            .arg(out)
            .arg(&nh)
            .arg(&nkvh)
            .arg(&sq)
            .arg(&sk)
            .arg(&hd)
            .arg(&pl)
            .arg(&causal);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch sdpa failed: {e}"))?;
        Ok(())
    }

    /// Zero-allocation in-place scaled add: `a[i] += scale * b[i]` (residual or Euler ODE step).
    pub fn add_inplace_fp32_cuda(
        &self,
        a: &mut CudaSlice<f32>,
        b: &CudaSlice<f32>,
        scale: f32,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let n_i = n as i32;
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut builder = self.stream.launch_builder(&self.fn_add_inplace);
        builder.arg(a).arg(b).arg(&scale).arg(&n_i);
        unsafe { builder.launch(launch_cfg) }.map_err(|e| format!("launch add_inplace failed: {e}"))?;
        Ok(())
    }

    /// Transposes `[seq_len, num_heads, head_dim]` -> `[num_heads, seq_len, head_dim]`.
    pub fn transpose_shd_to_hsd_cuda(
        &self,
        inp: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        let total = (seq_len * num_heads * head_dim) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (sl, nh, hd) = (seq_len as i32, num_heads as i32, head_dim as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_shd_to_hsd);
        b.arg(inp).arg(out).arg(&sl).arg(&nh).arg(&hd);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch shd_to_hsd failed: {e}"))?;
        Ok(())
    }

    /// Transposes `[num_heads, seq_len, head_dim]` -> `[seq_len, num_heads, head_dim]`.
    pub fn transpose_hsd_to_shd_cuda(
        &self,
        inp: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        let total = (seq_len * num_heads * head_dim) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (sl, nh, hd) = (seq_len as i32, num_heads as i32, head_dim as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_hsd_to_shd);
        b.arg(inp).arg(out).arg(&sl).arg(&nh).arg(&hd);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch hsd_to_shd failed: {e}"))?;
        Ok(())
    }

    /// Converts FP32 device buffer to BF16 (IEEE round-to-nearest-even) for Tensor Core GEMM input.
    pub fn f32_to_bf16_cuda(
        &self,
        inp: &CudaSlice<f32>,
        out: &mut CudaSlice<half::bf16>,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let n_i = n as i32;
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_f32_to_bf16);
        b.arg(inp).arg(out).arg(&n_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch f32_to_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Converts BF16 device buffer back to FP32 for protected FP32 Norm/RoPE/SDPA/ODE ops.
    pub fn bf16_to_f32_cuda(
        &self,
        inp: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let n_i = n as i32;
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_bf16_to_f32);
        b.arg(inp).arg(out).arg(&n_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch bf16_to_f32 failed: {e}"))?;
        Ok(())
    }

    /// Fused FP32-accumulated RMSNorm -> BF16 output.
    pub fn rmsnorm_f32_to_bf16_cuda(
        &self,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        out_bf16: &mut CudaSlice<half::bf16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        let hidden_i = hidden as i32;
        let launch_cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (NORM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(&self.fn_rmsnorm_to_bf16);
        b.arg(x).arg(gamma).arg(out_bf16).arg(&hidden_i).arg(&eps);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch rmsnorm_f32_to_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Fused SwiGLU with BF16 I/O and FP32 internal math.
    pub fn swiglu_bf16_fp32acc_cuda(
        &self,
        gate: &CudaSlice<half::bf16>,
        up: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let n_i = n as i32;
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_swiglu_bf16);
        b.arg(gate).arg(up).arg(out).arg(&n_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch swiglu_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Fused residual add: FP32 `a[i] += bf16_to_f32(b[i])`.
    pub fn add_bf16_to_f32_inplace_cuda(
        &self,
        a: &mut CudaSlice<f32>,
        b: &CudaSlice<half::bf16>,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let n_i = n as i32;
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut builder = self.stream.launch_builder(&self.fn_add_bf16_to_f32);
        builder.arg(a).arg(b).arg(&n_i);
        unsafe { builder.launch(launch_cfg) }.map_err(|e| format!("launch add_bf16_to_f32 failed: {e}"))?;
        Ok(())
    }

    /// Fused transpose `[H, S, D]` FP32 -> `[S, H, D]` BF16.
    pub fn transpose_hsd_f32_to_shd_bf16_cuda(
        &self,
        inp: &CudaSlice<f32>,
        out_bf16: &mut CudaSlice<half::bf16>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        let total = (seq_len * num_heads * head_dim) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (sl, nh, hd) = (seq_len as i32, num_heads as i32, head_dim as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_hsd_f32_to_shd_bf16);
        b.arg(inp).arg(out_bf16).arg(&sl).arg(&nh).arg(&hd);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch hsd_f32_to_shd_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Extracts non-overlapping 16x16 patches from CHW FP32 image `[3, img_h, img_w]` into BF16 `[grid_h*grid_w, 768]`.
    pub fn patch_im2col_16x16_f32_to_bf16_cuda(
        &self,
        chw: &CudaSlice<f32>,
        out_bf16: &mut CudaSlice<half::bf16>,
        img_h: usize,
        img_w: usize,
    ) -> Result<(), String> {
        let total = ((img_h / 16) * (img_w / 16) * 768) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (ih, iw) = (img_h as i32, img_w as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_patch_im2col_16);
        b.arg(chw).arg(out_bf16).arg(&ih).arg(&iw);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch patch_im2col_16 failed: {e}"))?;
        Ok(())
    }

    /// 4x4 PixelShuffle `[grid_h, grid_w, hidden]` FP32 -> `[(grid_h/4)*(grid_w/4), 16*hidden]` BF16.
    pub fn pixel_shuffle_4x4_f32_to_bf16_cuda(
        &self,
        inp: &CudaSlice<f32>,
        out_bf16: &mut CudaSlice<half::bf16>,
        grid_h: usize,
        grid_w: usize,
        hidden: usize,
    ) -> Result<(), String> {
        let total = ((grid_h / 4) * (grid_w / 4) * 16 * hidden) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (gh, gw, hd) = (grid_h as i32, grid_w as i32, hidden as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_pixel_shuffle_4);
        b.arg(inp).arg(out_bf16).arg(&gh).arg(&gw).arg(&hd);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch pixel_shuffle_4 failed: {e}"))?;
        Ok(())
    }

    /// Fused two-pass FP32 LayerNorm -> BF16 output (for SigLIP ViT).
    pub fn layernorm_f32_to_bf16_cuda(
        &self,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out_bf16: &mut CudaSlice<half::bf16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        let hidden_i = hidden as i32;
        let launch_cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (NORM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(&self.fn_layernorm_to_bf16);
        b.arg(x).arg(gamma).arg(beta).arg(out_bf16).arg(&hidden_i).arg(&eps);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch layernorm_f32_to_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Fused two-pass FP32 LayerNorm (without learned affine) -> BF16 output (for DiT blocks).
    pub fn layernorm_no_affine_f32_to_bf16_cuda(
        &self,
        x: &CudaSlice<f32>,
        out_bf16: &mut CudaSlice<half::bf16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        let hidden_i = hidden as i32;
        let launch_cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (NORM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(&self.fn_layernorm_no_affine_to_bf16);
        b.arg(x).arg(out_bf16).arg(&hidden_i).arg(&eps);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch layernorm_no_affine failed: {e}"))?;
        Ok(())
    }

    /// Fused GELU-tanh with BF16 I/O and FP32 internal math.
    pub fn gelu_bf16_fp32acc_cuda(
        &self,
        x: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let n_i = n as i32;
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_gelu_bf16);
        b.arg(x).arg(out).arg(&n_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch gelu_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Fused GeGLU (GELU-tanh(gate) * up) with BF16 I/O and FP32 internal math.
    pub fn geglu_bf16_fp32acc_cuda(
        &self,
        gate: &CudaSlice<half::bf16>,
        up: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let n_i = n as i32;
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_geglu_bf16);
        b.arg(gate).arg(up).arg(out).arg(&n_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch geglu_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Fused AdaRMSNorm: FP32 `x` -> BF16 `rms_norm(x, eps) * (1 + scale) + shift`.
    pub fn adarms_norm_f32_to_bf16_cuda(
        &self,
        x: &CudaSlice<f32>,
        mod_3d: &CudaSlice<f32>,
        out_bf16: &mut CudaSlice<half::bf16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        let hidden_i = hidden as i32;
        let launch_cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (NORM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(&self.fn_adarms_to_bf16);
        b.arg(x).arg(mod_3d).arg(out_bf16).arg(&hidden_i).arg(&eps);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch adarms_norm_f32_to_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Fused gated residual add: FP32 `a[r, c] += gate[c] * bf16_to_f32(b[r, c])`.
    pub fn gated_add_bf16_to_f32_inplace_cuda(
        &self,
        a: &mut CudaSlice<f32>,
        b: &CudaSlice<half::bf16>,
        mod_3d: &CudaSlice<f32>,
        rows: usize,
        hidden: usize,
    ) -> Result<(), String> {
        let total = (rows * hidden) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (r_i, h_i) = (rows as i32, hidden as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut builder = self.stream.launch_builder(&self.fn_gated_add_bf16_to_f32);
        builder.arg(a).arg(b).arg(mod_3d).arg(&r_i).arg(&h_i);
        unsafe { builder.launch(launch_cfg) }.map_err(|e| format!("launch gated_add_bf16_to_f32 failed: {e}"))?;
        Ok(())
    }

    /// Copies `n` FP32 elements from `src[0..n]` into `dst[dst_offset .. dst_offset + n]`.
    pub fn copy_f32_offset_cuda(
        &self,
        src: &CudaSlice<f32>,
        dst: &mut CudaSlice<f32>,
        dst_offset: usize,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let (off_i, n_i) = (dst_offset as i32, n as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_copy_f32_offset);
        b.arg(src).arg(dst).arg(&off_i).arg(&n_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch copy_f32_offset failed: {e}"))?;
        Ok(())
    }

    /// Converts `n` FP32 elements into BF16 at `dst[dst_offset .. dst_offset + n]`.
    pub fn f32_to_bf16_offset_cuda(
        &self,
        src: &CudaSlice<f32>,
        dst: &mut CudaSlice<half::bf16>,
        dst_offset: usize,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(256).clamp(1, 65535);
        let (off_i, n_i) = (dst_offset as i32, n as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_f32_to_bf16_offset);
        b.arg(src).arg(dst).arg(&off_i).arg(&n_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch f32_to_bf16_offset failed: {e}"))?;
        Ok(())
    }

    /// Writes BF16 `src [src_rows, cols]` transposed into `dst [cols, dst_stride]` at `col_off`.
    pub fn transpose_write_bf16_cols_cuda(
        &self,
        src: &CudaSlice<half::bf16>,
        dst: &mut CudaSlice<half::bf16>,
        src_rows: usize,
        cols: usize,
        dst_stride: usize,
        col_off: usize,
    ) -> Result<(), String> {
        let total = (src_rows * cols) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (sr, c, ds, co) = (src_rows as i32, cols as i32, dst_stride as i32, col_off as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_transpose_write_bf16_cols);
        b.arg(src).arg(dst).arg(&sr).arg(&c).arg(&ds).arg(&co);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch transpose_write_bf16_cols failed: {e}"))?;
        Ok(())
    }

    /// Fused scaled Softmax with BF16 I/O and FP32 accumulation on `[rows, cols]`.
    pub fn softmax_scaled_bf16_fp32acc_cuda(
        &self,
        x: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        rows: usize,
        cols: usize,
        scale: f32,
    ) -> Result<(), String> {
        let cols_i = cols as i32;
        let launch_cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (NORM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(&self.fn_softmax_scaled_bf16);
        b.arg(x).arg(out).arg(&cols_i).arg(&scale);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch softmax_scaled_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Fused packed SwiGLU on `[rows, 2 * ffn]` BF16 -> `[rows, ffn]` BF16.
    pub fn swiglu_packed_bf16_fp32acc_cuda(
        &self,
        gate_up: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        rows: usize,
        ffn: usize,
    ) -> Result<(), String> {
        let total = (rows * ffn) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (r_i, f_i) = (rows as i32, ffn as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_swiglu_packed_bf16);
        b.arg(gate_up).arg(out).arg(&r_i).arg(&f_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch swiglu_packed_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Quantizes `[rows, k]` BF16 activations to Blackwell MXFP8 (`E4M3` + 128×4 swizzled `UE8M0` scales)
    /// using 1 warp per 32-element K-block (zero shared memory).
    pub fn bf16_to_mxfp8_vec32_cuda(
        &self,
        x_bf16: &CudaSlice<half::bf16>,
        out_fp8: &mut CudaSlice<u8>,
        out_scales_ue8m0: &mut CudaSlice<u8>,
        rows: usize,
        k: usize,
    ) -> Result<(), String> {
        let total_warps = (rows * (k / 32)) as u32;
        let threads = total_warps * 32;
        let grid = threads.div_ceil(256).max(1);
        let (r_i, k_i) = (rows as i32, k as i32);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_bf16_to_mxfp8_vec32);
        b.arg(x_bf16).arg(out_fp8).arg(out_scales_ue8m0).arg(&r_i).arg(&k_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch bf16_to_mxfp8_vec32 failed: {e}"))?;
        Ok(())
    }

    /// Quantizes `[rows, k]` BF16 activations to Blackwell 4-bit NVFP4 (`E2M1` packed +
    /// 128×4 swizzled `UE4M3` scales) using 1 half-warp per 16-element K-block.
    pub fn bf16_to_nvfp4_vec16_cuda(
        &self,
        x_bf16: &CudaSlice<half::bf16>,
        out_fp4: &mut CudaSlice<u8>,
        out_scales_ue4m3: &mut CudaSlice<u8>,
        rows: usize,
        k: usize,
        global_scale: f32,
    ) -> Result<(), String> {
        let total_blocks = (rows * (k / 16)) as u32;
        let threads = total_blocks * 16;
        let grid = threads.div_ceil(256).max(1);
        let (r_i, k_i) = (rows as i32, k as i32);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_bf16_to_nvfp4_vec16);
        b.arg(x_bf16).arg(out_fp4).arg(out_scales_ue4m3).arg(&r_i).arg(&k_i).arg(&global_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch bf16_to_nvfp4_vec16 failed: {e}"))?;
        Ok(())
    }

    /// High-bandwidth W4A16 Fused NVFP4 GEMV (`M = 1`) directly reading 4-bit E2M1 weights
    /// and 128×4 swizzled UE4M3 block scales against BF16 activations (zero activation quant).
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_w4a16_gemv_bf16_cuda(
        &self,
        x_bf16: &CudaSlice<half::bf16>,
        w_fp4: &CudaSlice<u8>,
        w_scales_ue4m3: &CudaSlice<u8>,
        global_scale: f32,
        out_bf16: &mut CudaSlice<half::bf16>,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let grid = (n as u32).div_ceil(8).max(1);
        let (k_i, n_i) = (k as i32, n as i32);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_nvfp4_w4a16_gemv_bf16);
        b.arg(x_bf16)
            .arg(w_fp4)
            .arg(w_scales_ue4m3)
            .arg(&global_scale)
            .arg(out_bf16)
            .arg(&k_i)
            .arg(&n_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch nvfp4_w4a16_gemv_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Fused packed ReGLU (`ReLU(gate) * up`) on `[rows, 2 * ffn]` BF16 -> `[rows, ffn]` BF16.
    pub fn reglu_packed_bf16_fp32acc_cuda(
        &self,
        gate_up: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        rows: usize,
        ffn: usize,
    ) -> Result<(), String> {
        let total = (rows * ffn) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (r_i, f_i) = (rows as i32, ffn as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_reglu_packed_bf16);
        b.arg(gate_up).arg(out).arg(&r_i).arg(&f_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch reglu_packed_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Fused packed GeGLU on `[rows, 2 * ffn]` BF16 -> `[rows, ffn]` BF16.
    pub fn geglu_packed_bf16_fp32acc_cuda(
        &self,
        gate_up: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        rows: usize,
        ffn: usize,
    ) -> Result<(), String> {
        let total = (rows * ffn) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (r_i, f_i) = (rows as i32, ffn as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_geglu_packed_bf16);
        b.arg(gate_up).arg(out).arg(&r_i).arg(&f_i);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch geglu_packed_bf16 failed: {e}"))?;
        Ok(())
    }

    /// In-place FP32-math RoPE directly on BF16 `[seq_len, row_stride]` at `col_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_bf16_strided_inplace_cuda(
        &self,
        x: &mut CudaSlice<half::bf16>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        row_stride: usize,
        col_off: usize,
        pos_offset: usize,
        theta_base: f32,
    ) -> Result<(), String> {
        let total = (seq_len * num_heads * (head_dim / 2)) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (sl, nh, hd, rs, co, po) = (
            seq_len as i32,
            num_heads as i32,
            head_dim as i32,
            row_stride as i32,
            col_off as i32,
            pos_offset as i32,
        );
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_rope_bf16_strided);
        b.arg(x).arg(&sl).arg(&nh).arg(&hd).arg(&rs).arg(&co).arg(&po).arg(&theta_base);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch rope_bf16_strided failed: {e}"))?;
        Ok(())
    }

    /// Fused QKV split + FP32 RoPE(Q, K) + transposed V write for MQA (`pi0.5`).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_split_rope_mqa_bf16_cuda(
        &self,
        qkv: &CudaSlice<half::bf16>,
        q_out: &mut CudaSlice<half::bf16>,
        k_joint: &mut CudaSlice<half::bf16>,
        v_joint_t: &mut CudaSlice<half::bf16>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        prefix_len: usize,
        theta_base: f32,
    ) -> Result<(), String> {
        let total = (seq_len * (num_heads + 1) * (head_dim / 2)) as u32;
        let grid = total.div_ceil(256).clamp(1, 65535);
        let (sl, nh, hd, pl) = (seq_len as i32, num_heads as i32, head_dim as i32, prefix_len as i32);
        let launch_cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_qkv_split_rope_mqa_bf16);
        b.arg(qkv).arg(q_out).arg(k_joint).arg(v_joint_t).arg(&sl).arg(&nh).arg(&hd).arg(&pl).arg(&theta_base);
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch qkv_split_rope_mqa_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Zero-transpose BF16-I/O FP32-acc FlashAttention for `head_dim == 48` or `64` in `[S, H, D]` layout.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_flash_shd_bf16_cuda(
        &self,
        q: &CudaSlice<half::bf16>,
        k: &CudaSlice<half::bf16>,
        v: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        num_heads: usize,
        num_kv_heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        q_stride: usize,
        k_stride: usize,
        k_col_off: usize,
        v_stride: usize,
        v_col_off: usize,
        is_causal: bool,
    ) -> Result<(), String> {
        let func = match head_dim {
            48 => &self.fn_sdpa_flash_d48_shd_bf16,
            64 => &self.fn_sdpa_flash_d64_shd_bf16,
            _ => return Err(format!("sdpa_flash_shd_bf16_cuda unsupported head_dim={head_dim}")),
        };
        let q_blocks = (seq_q as u32).div_ceil(8);
        let launch_cfg = LaunchConfig {
            grid_dim: (q_blocks, num_heads as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (nh, nkvh, sq, sk, qs, ks, kco, vs, vco, causal_i) = (
            num_heads as i32,
            num_kv_heads as i32,
            seq_q as i32,
            seq_k as i32,
            q_stride as i32,
            k_stride as i32,
            k_col_off as i32,
            v_stride as i32,
            v_col_off as i32,
            if is_causal { 1i32 } else { 0i32 },
        );
        let mut b = self.stream.launch_builder(func);
        b.arg(q)
            .arg(k)
            .arg(v)
            .arg(out)
            .arg(&nh)
            .arg(&nkvh)
            .arg(&sq)
            .arg(&sk)
            .arg(&qs)
            .arg(&ks)
            .arg(&kco)
            .arg(&vs)
            .arg(&vco);
        if head_dim == 64 {
            b.arg(&causal_i);
        }
        unsafe { b.launch(launch_cfg) }.map_err(|e| format!("launch sdpa_flash_d{head_dim}_shd_bf16 failed: {e}"))?;
        Ok(())
    }

    /// Multi-CTA parallel dynamic per-tensor BF16 -> FP8 E4M3 quantization (CudaGraph-capturable).
    pub fn quantize_bf16_to_fp8_e4m3_cuda(
        &self,
        x_bf16: &CudaSlice<half::bf16>,
        out_fp8: &mut CudaSlice<u8>,
        out_scale: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), String> {
        let n_i = n as i32;
        let z_cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 };
        let mut zb = self.stream.launch_builder(&self.fn_zero_i32);
        zb.arg(&self.amax_scratch_i32);
        unsafe { zb.launch(z_cfg) }.map_err(|e| format!("launch zero_i32 failed: {e}"))?;

        let grid_amax = (n as u32).div_ceil(1024).clamp(1, 256);
        let amax_cfg = LaunchConfig { grid_dim: (grid_amax, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut ab = self.stream.launch_builder(&self.fn_amax_bf16);
        ab.arg(x_bf16).arg(&self.amax_scratch_i32).arg(&n_i);
        unsafe { ab.launch(amax_cfg) }.map_err(|e| format!("launch amax_bf16 failed: {e}"))?;

        let grid_q = (n as u32).div_ceil(256).clamp(1, 1024);
        let q_cfg = LaunchConfig { grid_dim: (grid_q, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut qb = self.stream.launch_builder(&self.fn_quantize_bf16_to_fp8);
        qb.arg(x_bf16).arg(&self.amax_scratch_i32).arg(out_fp8).arg(out_scale).arg(&n_i);
        unsafe { qb.launch(q_cfg) }.map_err(|e| format!("launch quantize_bf16_to_fp8 failed: {e}"))?;
        Ok(())
    }

    pub fn bf16_to_fp8_static_cuda(
        &self,
        x_bf16: &CudaSlice<half::bf16>,
        out_fp8: &mut CudaSlice<u8>,
        n: usize,
        inv_scale: f32,
    ) -> Result<(), String> {
        let n_i = n as i32;
        let grid = (n as u32).div_ceil(256).clamp(1, 1024);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_bf16_to_fp8_static);
        b.arg(x_bf16).arg(out_fp8).arg(&n_i).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch bf16_to_fp8_static failed: {e}"))?;
        Ok(())
    }

    pub fn layernorm_no_affine_f32_to_fp8_cuda(
        &self,
        x: &CudaSlice<f32>,
        out_fp8: &mut CudaSlice<u8>,
        rows: usize,
        hidden: usize,
        eps: f32,
        inv_scale: f32,
    ) -> Result<(), String> {
        let h_i = hidden as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (NORM_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_ln_no_affine_to_fp8);
        b.arg(x).arg(out_fp8).arg(&h_i).arg(&eps).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch ln_no_affine_to_fp8 failed: {e}"))?;
        Ok(())
    }

    pub fn gelu_bf16_to_fp8_cuda(
        &self,
        x: &CudaSlice<half::bf16>,
        out_fp8: &mut CudaSlice<u8>,
        n: usize,
        inv_scale: f32,
    ) -> Result<(), String> {
        let n_i = n as i32;
        let grid = (n as u32).div_ceil(256).clamp(1, 1024);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_gelu_bf16_to_fp8);
        b.arg(x).arg(out_fp8).arg(&n_i).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch gelu_bf16_to_fp8 failed: {e}"))?;
        Ok(())
    }

    pub fn rmsnorm_f32_to_fp8_cuda(
        &self,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        out_fp8: &mut CudaSlice<u8>,
        rows: usize,
        hidden: usize,
        eps: f32,
        inv_scale: f32,
    ) -> Result<(), String> {
        let h_i = hidden as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (NORM_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_rmsnorm_to_fp8);
        b.arg(x).arg(gamma).arg(out_fp8).arg(&h_i).arg(&eps).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch rmsnorm_f32_to_fp8 failed: {e}"))?;
        Ok(())
    }

    pub fn swiglu_packed_bf16_to_fp8_cuda(
        &self,
        gate_up: &CudaSlice<half::bf16>,
        out_fp8: &mut CudaSlice<u8>,
        rows: usize,
        ffn: usize,
        inv_scale: f32,
    ) -> Result<(), String> {
        let (r_i, f_i) = (rows as i32, ffn as i32);
        let grid = ((rows * ffn) as u32).div_ceil(256).clamp(1, 1024);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_swiglu_packed_to_fp8);
        b.arg(gate_up).arg(out_fp8).arg(&r_i).arg(&f_i).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch swiglu_packed_to_fp8 failed: {e}"))?;
        Ok(())
    }

    pub fn adarms_norm_f32_to_fp8_cuda(
        &self,
        x: &CudaSlice<f32>,
        mod_3d: &CudaSlice<f32>,
        out_fp8: &mut CudaSlice<u8>,
        rows: usize,
        hidden: usize,
        eps: f32,
        inv_scale: f32,
    ) -> Result<(), String> {
        let h_i = hidden as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (NORM_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_adarms_to_fp8);
        b.arg(x).arg(mod_3d).arg(out_fp8).arg(&h_i).arg(&eps).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch adarms_norm_f32_to_fp8 failed: {e}"))?;
        Ok(())
    }

    pub fn geglu_packed_bf16_to_fp8_cuda(
        &self,
        gate_up: &CudaSlice<half::bf16>,
        out_fp8: &mut CudaSlice<u8>,
        rows: usize,
        ffn: usize,
        inv_scale: f32,
    ) -> Result<(), String> {
        let (r_i, f_i) = (rows as i32, ffn as i32);
        let grid = ((rows * ffn) as u32).div_ceil(256).clamp(1, 1024);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_geglu_packed_to_fp8);
        b.arg(gate_up).arg(out_fp8).arg(&r_i).arg(&f_i).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch geglu_packed_to_fp8 failed: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn transpose_shd_to_hsd_bf16_cuda(
        &self,
        inp: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        row_stride: usize,
        col_off: usize,
    ) -> Result<(), String> {
        let total = (seq_len * num_heads * head_dim) as u32;
        let grid = total.div_ceil(256).clamp(1, 1024);
        let (sl, nh, hd, rs, co) = (
            seq_len as i32,
            num_heads as i32,
            head_dim as i32,
            row_stride as i32,
            col_off as i32,
        );
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_shd_to_hsd_bf16);
        b.arg(inp).arg(out).arg(&sl).arg(&nh).arg(&hd).arg(&rs).arg(&co);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch shd_to_hsd_bf16 failed: {e}"))?;
        Ok(())
    }

    pub fn transpose_hsd_to_shd_bf16_cuda(
        &self,
        inp: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        let total = (seq_len * num_heads * head_dim) as u32;
        let grid = total.div_ceil(256).clamp(1, 1024);
        let (sl, nh, hd) = (seq_len as i32, num_heads as i32, head_dim as i32);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_hsd_to_shd_bf16);
        b.arg(inp).arg(out).arg(&sl).arg(&nh).arg(&hd);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch hsd_to_shd_bf16 failed: {e}"))?;
        Ok(())
    }

    pub fn transpose_hsd_bf16_to_shd_fp8_cuda(
        &self,
        inp: &CudaSlice<half::bf16>,
        out_fp8: &mut CudaSlice<u8>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        inv_scale: f32,
    ) -> Result<(), String> {
        let total = (seq_len * num_heads * head_dim) as u32;
        let grid = total.div_ceil(256).clamp(1, 1024);
        let (sl, nh, hd) = (seq_len as i32, num_heads as i32, head_dim as i32);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_hsd_bf16_to_shd_fp8);
        b.arg(inp).arg(out_fp8).arg(&sl).arg(&nh).arg(&hd).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch hsd_bf16_to_shd_fp8 failed: {e}"))?;
        Ok(())
    }

    pub fn softmax_causal_scaled_bf16_cuda(
        &self,
        x: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        num_heads: usize,
        seq_q: usize,
        seq_k: usize,
        scale: f32,
        is_causal: bool,
    ) -> Result<(), String> {
        let total_rows = (num_heads * seq_q) as i32;
        let grid = (total_rows as u32).div_ceil(8);
        let (sq, sk, c) = (seq_q as i32, seq_k as i32, if is_causal { 1i32 } else { 0i32 });
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_softmax_causal_bf16);
        b.arg(x).arg(out).arg(&total_rows).arg(&sq).arg(&sk).arg(&scale).arg(&c);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch softmax_causal_scaled_bf16 failed: {e}"))?;
        Ok(())
    }

    pub fn add_rmsnorm_f32_to_bf16_cuda(
        &self,
        h: &mut CudaSlice<f32>,
        delta_bf16: &CudaSlice<half::bf16>,
        gamma: &CudaSlice<f32>,
        out_bf16: &mut CudaSlice<half::bf16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        let h_i = hidden as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (NORM_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_add_rmsnorm_to_bf16);
        b.arg(h).arg(delta_bf16).arg(gamma).arg(out_bf16).arg(&h_i).arg(&eps);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch add_rmsnorm_f32_to_bf16 failed: {e}"))?;
        Ok(())
    }

    pub fn add_layernorm_no_affine_f32_to_bf16_cuda(
        &self,
        h: &mut CudaSlice<f32>,
        delta_bf16: &CudaSlice<half::bf16>,
        out_bf16: &mut CudaSlice<half::bf16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), String> {
        let h_i = hidden as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (NORM_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_add_ln_no_affine_to_bf16);
        b.arg(h).arg(delta_bf16).arg(out_bf16).arg(&h_i).arg(&eps);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch add_ln_no_affine_f32_to_bf16 failed: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_split_transpose_bf16_cuda(
        &self,
        qkv: &CudaSlice<half::bf16>,
        q_hsd: &mut CudaSlice<half::bf16>,
        k_hsd: &mut CudaSlice<half::bf16>,
        v_hsd: &mut CudaSlice<half::bf16>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        let total = (seq_len * num_heads * head_dim) as u32;
        let grid = total.div_ceil(256).clamp(1, 1024);
        let (sl, nh, hd) = (seq_len as i32, num_heads as i32, head_dim as i32);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_qkv_split_transpose_bf16);
        b.arg(qkv).arg(q_hsd).arg(k_hsd).arg(v_hsd).arg(&sl).arg(&nh).arg(&hd);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch qkv_split_transpose_bf16 failed: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_rope_transpose_bf16_cuda(
        &self,
        qkv: &CudaSlice<half::bf16>,
        q_hsd: &mut CudaSlice<half::bf16>,
        k_hsd: &mut CudaSlice<half::bf16>,
        v_hsd: &mut CudaSlice<half::bf16>,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        theta_base: f32,
    ) -> Result<(), String> {
        let total = (seq_len * (num_heads + num_kv_heads) * (head_dim / 2)) as u32;
        let grid = total.div_ceil(256).clamp(1, 1024);
        let (sl, nh, nkvh, hd) = (seq_len as i32, num_heads as i32, num_kv_heads as i32, head_dim as i32);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_qkv_rope_transpose_bf16);
        b.arg(qkv).arg(q_hsd).arg(k_hsd).arg(v_hsd).arg(&sl).arg(&nh).arg(&nkvh).arg(&hd).arg(&theta_base);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch qkv_rope_transpose_bf16 failed: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_f32_to_fp8_cuda(
        &self,
        h: &mut CudaSlice<f32>,
        delta_bf16: &CudaSlice<half::bf16>,
        gamma: &CudaSlice<f32>,
        out_fp8: &mut CudaSlice<u8>,
        rows: usize,
        hidden: usize,
        eps: f32,
        inv_scale: f32,
    ) -> Result<(), String> {
        let h_i = hidden as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (NORM_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_add_rmsnorm_to_fp8);
        b.arg(h).arg(delta_bf16).arg(gamma).arg(out_fp8).arg(&h_i).arg(&eps).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch add_rmsnorm_f32_to_fp8 failed: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_layernorm_no_affine_f32_to_fp8_cuda(
        &self,
        h: &mut CudaSlice<f32>,
        delta_bf16: &CudaSlice<half::bf16>,
        out_fp8: &mut CudaSlice<u8>,
        rows: usize,
        hidden: usize,
        eps: f32,
        inv_scale: f32,
    ) -> Result<(), String> {
        let h_i = hidden as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (NORM_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_add_ln_no_affine_to_fp8);
        b.arg(h).arg(delta_bf16).arg(out_fp8).arg(&h_i).arg(&eps).arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch add_ln_no_affine_f32_to_fp8 failed: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_add_adarms_f32_to_fp8_cuda(
        &self,
        h: &mut CudaSlice<f32>,
        delta_bf16: &CudaSlice<half::bf16>,
        prev_mod_3d: &CudaSlice<f32>,
        next_mod_3d: &CudaSlice<f32>,
        out_fp8: &mut CudaSlice<u8>,
        rows: usize,
        hidden: usize,
        eps: f32,
        inv_scale: f32,
    ) -> Result<(), String> {
        let h_i = hidden as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (NORM_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&self.fn_gated_add_adarms_to_fp8);
        b.arg(h)
            .arg(delta_bf16)
            .arg(prev_mod_3d)
            .arg(next_mod_3d)
            .arg(out_fp8)
            .arg(&h_i)
            .arg(&eps)
            .arg(&inv_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch gated_add_adarms_f32_to_fp8 failed: {e}"))?;
        Ok(())
    }

    /// Computes exact per-tensor `amax = max(|x|)` of a BF16 device buffer (used for 1-shot FP8 scale calibration).
    pub fn measure_bf16_amax_cuda(&self, x_bf16: &CudaSlice<half::bf16>, n: usize) -> Result<f32, String> {
        let n_i = n as i32;
        let z_cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 };
        let mut zb = self.stream.launch_builder(&self.fn_zero_i32);
        zb.arg(&self.amax_scratch_i32);
        unsafe { zb.launch(z_cfg) }.map_err(|e| format!("launch zero_i32 failed: {e}"))?;

        let grid = (n as u32).div_ceil(1024).clamp(1, 256);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut ab = self.stream.launch_builder(&self.fn_amax_bf16);
        ab.arg(x_bf16).arg(&self.amax_scratch_i32).arg(&n_i);
        unsafe { ab.launch(cfg) }.map_err(|e| format!("launch amax_bf16 failed: {e}"))?;

        self.stream.synchronize().map_err(|e| format!("sync amax: {e}"))?;
        let host = self
            .stream
            .clone_dtoh(&self.amax_scratch_i32)
            .map_err(|e| format!("dtoh amax: {e}"))?;
        Ok(f32::from_bits(host[0] as u32))
    }
}
