# Spec 02 · Unified Kernels & Train–Infer Parity (`ert-kernels`, `ert-parity`)

## 1. Dual-Layer Zero-Allocation Kernel Contract

Every core kernel in `ert-kernels` exposes two layers:
- **Hot-Loop Zero-Allocation Core**:
  - CPU: `*_into(..., out: &mut [f32])` writing directly into `StaticMemoryPool` slices;
  - macOS Metal (`cubecl-wgpu`): `*_device(rt: &CubeClRuntime, in_h: Handle, out_h: Handle, ...)`;
  - Jetson Thor CUDA (`cuda-nvrtc`): `*_cuda(ctx: &CudaKernelContext, stream: &CudaStream, in_view, out_view, ...)` reading/writing `ert-tensor` device views directly with zero temporary allocations and full `CudaGraph` capture compatibility.
- **Convenience Wrappers**: Allocating wrappers (`*_gpu(...) -> Vec<f32>` and 1D helpers) reserved strictly for unit tests, CLI demos, and offline parity audits.

---

## 2. Kernel Mathematical & Precision Contracts

### 2.1 Shared Train–Infer Fused Image Preprocessing (`preprocess_rgb_u8_chw`)
- **Input**: `raw_hwc: [in_h, in_w, 3]` (`u8`, RGB order; packed as little-endian `u32` words for WGSL 4-byte alignment, or read directly as `const uint8_t*` in CUDA NVRTC).
- **Output**: `out_chw: [3, out_h, out_w]` (`f32`, contiguous planar `CHW`).
- **Bilinear Coordinates (`align_corners = false`)**:
  $$\text{src}_y = \operatorname{clamp}\!\left((o_y + 0.5)\frac{H_{\text{in}}}{H_{\text{out}}} - 0.5,\; 0,\; H_{\text{in}} - 1\right)$$
  $$\text{src}_x = \operatorname{clamp}\!\left((o_x + 0.5)\frac{W_{\text{in}}}{W_{\text{out}}} - 0.5,\; 0,\; W_{\text{in}} - 1\right)$$
  With $y_0 = \lfloor \text{src}_y \rfloor$, $y_1 = \min(y_0 + 1, H_{\text{in}} - 1)$, $w_y = \text{src}_y - y_0$ (and analogously for $x$), accumulate the 4-neighbor bilinear blend in **FP32** and apply fused per-channel normalization:
  $$y[c, o_y, o_x] = \frac{p_c / 255.0 - \mu_c}{\sigma_c}$$
- **Standard Presets**:
  - `siglip_minus_one_to_one`: $\mu = [0.5, 0.5, 0.5]$, $\sigma = [0.5, 0.5, 0.5]$ (`π0` / SigLIP)
  - `imagenet`: $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$ (ViT / `SmolVLA`)
- **Parity Thresholds**:
  - Identity resolution (`in_h == out_h && in_w == out_w`): `max_abs_diff < 1e-6` (exact `0.0`);
  - Arbitrary bilinear resize (e.g., `480×640 → 224×224`): `SNR ≥ 80 dB`, `Cosine ≥ 0.999999`, `max_abs_diff < 1e-3` (accounts for 1-ULP hardware FMA vs. CPU mul-sub rounding at exact integer sample boundaries).

### 2.2 FP32-Accumulated `RMSNorm` (`rmsnorm_fp32_acc`)
- **Shapes**: Input `x: [rows, hidden]`, optional scale `gamma: [hidden]`, output `out: [rows, hidden]`.
- **Formula**:
  $$\text{inv\_rms} = \frac{1}{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1} x_j^2 + \epsilon}}, \quad y_j = x_j \cdot \text{inv\_rms} \cdot \gamma_j$$
- **Hard Requirements**:
  - Sum-of-squares accumulation must run in **FP32 (GPU) / FP64 (CPU reference)**, never FP16 (prevents overflow when `100.0² × 2048 = 2.048e7 >> 65504`);
  - One block per row with tree reduction (compile-time `#[unroll]` in WGSL/Metal to satisfy uniformity validation; warp `__shfl_down_sync` + shared memory in CUDA);
  - Supports arbitrary non-power-of-two `hidden` sizes (e.g., `768`, `1536`, `2048`, `4096`).

### 2.3 Two-Pass FP32-Accumulated `LayerNorm` (`layernorm_fp32_acc`, Required by SigLIP ViT)
- **Shapes**: `x: [rows, hidden]`, optional `gamma: [hidden]` and `beta: [hidden]`.
- **Hard Requirement**: Must use **two-pass reduction** (mean $\mu = \frac{1}{D}\sum x_j$ first, then centered variance $\sigma^2 = \frac{1}{D}\sum (x_j - \mu)^2$). Single-pass $E[x^2] - E[x]^2$ is prohibited to avoid catastrophic cancellation on shifted activations.

### 2.4 Phase 1.3 Extension Kernel Roster
| Kernel | Target Models | Precision & Implementation Requirement |
|---|---|---|
| `ada_rmsnorm_fp32` | `π0` / `GR00T 2` Flow Expert | Timestep $t$ modulation `(scale, shift, gate)` with FP32 accumulator |
| `rope_fp32_inplace` | Gemma / SmolLM / Action Expert | FP32 precomputed `sin/cos` table with `pos_offset` for KV cache |
| `softmax_fp32_online` | Attention / MoE Router | Row-wise max subtraction with FP32 accumulator |
| `sdpa_prefix_causal` | VLM + Frozen-KV Action Expert | Bidirectional image prefix + causal text/action mask over `FrozenKvWorkspace` |
| `silu_mul_fused` / `gelu_tanh` | SwiGLU (Gemma/SmolLM) / SigLIP MLP | Single-pass fused epilogue avoiding intermediate global writes |

---

## 3. Precision Protection Whitelist & `ert-parity` Gate Contract

### 3.1 Mandatory FP32/BF16 Protection Table (Never Quantize to FP8 / INT4)
The following components stay locked to **FP32 accumulation (minimum BF16 inputs/weights)**:
1. `RMSNorm`, `LayerNorm`, and `AdaRMSNorm` reduction accumulators;
2. `Softmax` exponential and normalization accumulators;
3. `RoPE` frequency and rotation angle math;
4. MoE router logits and top-k gating softmax;
5. Flow Matching / Diffusion **ODE integration state $x_t$** ($x_{t+\Delta t} = x_t + \Delta t \cdot v_\theta(x_t, t)$ strictly FP32);
6. Final action-head linear projection directly driving robot joint commands.

### 3.2 `ert-parity` Numerical Verification Contract
```rust
pub struct ParityReport {
    pub snr_db: f64,       // Gate: >= 30.0 dB (single GPU kernel vs CPU typically >= 80 dB)
    pub cosine_sim: f64,   // Gate: >= 0.999
    pub max_abs_diff: f64,
    pub passed: bool,
}
```
- **Zero-Signal Guard**: If `noise == 0.0`, return `snr_db = +inf, cosine_sim = 1.0, passed = true`; if `sig == 0.0 && noise > 0.0`, return `snr_db = -inf, cosine_sim = 0.0, passed = false`.
- **`bf16_whitelist.json` Auto-Fallback Schema** (emitted by `embodiedrt audit`):
  ```json
  {
    "model": "smolvla-base",
    "calibration_frames": 32,
    "min_snr_db": 30.0,
    "bf16_protected_layers": ["vision.encoder.layers.0.norm1", "action_head.out_proj"],
    "quantizable_layers": ["vlm.layers.0.mlp.gate_proj"]
  }
  ```
- **RL Post-Training Same-Weight Gate**: On GRPO/PPO trajectories (e.g., $T = 64$ steps), compute sequence importance ratio $r = \exp(\sum_{t=1}^T \Delta \log p_t)$ and enforce:
  - $r \in [0.90, 1.15]$ (safely within PPO clip `[0.8, 1.2]`);
  - Mean per-step $\text{KL} < 10^{-3}$.
  Any gate violation blocks deployment and reports the highest-drift layers.
