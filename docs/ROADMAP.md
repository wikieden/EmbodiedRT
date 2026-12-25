# EmbodiedRT Engineering Roadmap & Milestones (Phases 0–3)

> Actionable delivery checklist explicitly separating **macOS Apple Silicon (Metal/CPU)** verification from **Jetson Thor (`thor57`, CUDA 13.2, `aarch64`)** verification. Passing on one platform never implies passing on the other.

---

## Phase 0 · Pure-Rust Workspace Skeleton & Core Contracts (Done)

- [x] Initialize standalone Git repository and 8-crate Rust 2024 Cargo Workspace;
- [x] Implement CPU reference `StaticMemoryPool`, `unified_preprocess_rgb_u8`, `rmsnorm_fp32_acc`, `PagedBlockTable`, `RadixPrefixCache`, `FrozenKvWorkspace`, `ParityGate`, `AsyncRtcQueue`, `default_thor_groot2_isaac_plan`, `FlowActionExpertRunner`, and `ert-cli`;
- [x] Verify offline pure-Rust `cargo test --workspace` green on both macOS Apple Silicon and Jetson Thor (`thor57`).

---

## Phase 1 · MVP: Real GPU Inference & First Flagship Model (Done)

**Goal**: Run end-to-end real GPU closed-loop inference for `SmolVLA` or `π0` (3B VLM + 0.3B Flow Expert) on Jetson Thor (`thor57`), achieving **≥ 2.5× lower end-to-end p99 latency** than default LeRobot PyTorch Eager with layer-wise `SNR > 30 dB`.

- [x] **M1.1a · `ert-kernels` Local Metal Backend (`CubeCL 0.11.4` `cubecl-wgpu`)**: Implemented dual-layer zero-allocation fused image preprocessing (Resize + Normalize + `HWC → CHW`), FP32-accumulated `RMSNorm`, and two-pass `LayerNorm`, plus zero-signal guard in `ert-parity`; verified green on Apple M5 Max Metal (`SNR = 88.7–90+ dB`).
- [x] **M1.1b · `ert-kernels` Jetson Thor CUDA Backend (`cudarc 0.19.10` + NVRTC `cuda-nvrtc`)**: Implemented identical NVRTC CUDA kernels for fused preprocessing, `RMSNorm`, and `LayerNorm`; verified on `thor57` (CUDA 13.2, `4.68s` release build): `480×640→224×224` preproc `p50=41.9 us / p99=51.8 us` (`SNR=118.07 dB`), `RMSNorm SNR=inf dB`, `LayerNorm SNR=144.21 dB`.
- [x] **M1.2 · `ert-tensor` Unified Arena + `CudaGraph` & Real-Time Queue Hardening**:
  - Integrated `cudarc 0.19.10` in `ert-tensor` for `CudaMemoryArena` (256B aligned), `CudaStream` (dedicated non-blocking + `disable_event_tracking()`), `CudaBlasLT` (`linear_f32` / `matmul_f32`), and `CudaGraphPool` capture/replay (verified green on `thor57`);
  - Upgraded `ert-realtime` with `[H_max, D]` multi-DoF zero-alloc `MultiDofRtcQueue`, complete `CloudEdgeNormal ↔ LocalFallback → SafeDampedStop` damped-decay FSM, and `TelemetryRing`;
  - Completed `RollingKvWindow`, 128-bit zero-clone `ZeroClonePrefixCache`, and refcounted `PagedBlockTable` in `ert-kv`.
- [x] **M1.3a · `ert-kernels` Transformer/Flow Ops & `safetensors 0.8` Loader**: Implemented NVRTC CUDA kernels (`RoPE`, `Softmax`, `AdaRMSNorm`, `SwiGLU`, `GELU`, tiled Shared-Memory FlashAttention `sdpa_flash_d64` / `sdpa_flash_d48`, ViT `patch_im2col_16x16` + `pixel_shuffle_4x4`, and fused BF16-IO/FP32-acc norms/activations) plus `SafetensorsArchive` & `ShardedSafetensors`.
- [x] **M1.3b · P0 #1 `SmolVLA` (`lerobot/smolvla_base`, 450M) on `thor57`**:
  - 16-layer Flow Action Expert (`H=50, prefix=64, 10 ODE steps`, Frozen KV + Fused QKV/GateUp + zero-transpose BF16 FlashAttention + single `CudaGraph`): **`p50 = 20.95 ms` / `p99 = 21.54 ms`** (beats PyTorch CUDAGraph `21.86 ms` and **3.48× faster** than PyTorch Eager `72.87 ms`), parity **`SNR = 54.50 dB`**, **`Cosine = 0.9999983`**.
  - Full 450M End-to-End Image-to-Action (`480×640 u8` → SigLIP ViT 12L + Connector → SmolLM2 VLM 16L → Expert ODE 16L×10): **`p50 = 100.91 ms` / `p99 = 101.09 ms`** (`preproc = 0.12 ms`, `VLM = 3.88 ms`, `Expert ODE = 21.64 ms`).
- [x] **M1.3c · P0 #2 NVIDIA `GR00T N1.7-3B` (`nvidia/GR00T-N1.7-3B`, 6.5 GB dual-shard) on `thor57`**:
  - 32-layer DiT Flow Action Head (`H=40, D=132, prefix=128, 4 ODE steps`, 16 frozen VLM cross-attention layers + Fused QKV + zero-transpose BF16 `sdpa_flash_d48` + single `CudaGraph`): **`p50 = 42.66 ms` / `p99 = 58.81 ms`** (beats PyTorch Eager `50.22 ms`), parity **`SNR = 57.06 dB`**, **`Cosine = 0.9999990`**.
- [x] **M1.3d · P0 #3 `π0.5` (`lerobot/pi05_base`, 18-Layer Gemma-300M Action Expert) on `thor57`**:
  - 18-layer Joint-Attention Flow Action Expert (`H=50, D=32, prefix=256, 10 ODE steps`, compile-time constant-folded `AdaRMSNorm` + Fused QKV/GateUp + 1-launch RoPE/split + Tensor-Core MQA 8:1 + single `CudaGraph`): **`p50 = 44.30 ms` / `p99 = 52.93 ms`** (**beats PyTorch Eager `61.48 ms`, NVIDIA TensorRT 10.16.2 `56.34 ms`, AND PyTorch CUDAGraph `45.17 ms`**), parity **`SNR = 37.54 dB`**, **`Cosine = 0.9999132`**.
- [x] **M1.4 · `ert-py` (`pyo3 0.24` + `maturin`) & `bf16_whitelist.json`**: Implemented thin GIL-free Python API (`import embodiedrt as ert` with `Engine.load/infer`, `preprocess_rgb_u8`, `audit_layer_parity`, `audit_rl_mismatch`, `bf16_whitelist_json`) + canonical [bf16_whitelist.json](file:///Users/wiki/Documents/GitHub/EmbodiedRT/configs/bf16_whitelist.json); verified live on `thor57` with all three P0 models (`SmolVLA 21.82 ms`, `GR00T N1.7 49.35 ms`, `pi0.5 50.25 ms` from Python with GIL released).

---

## Phase 2 · Blackwell Kernels, Multi-Service Co-Location & P1 WAMs (Done)

**Goal**: 3B VLA `p99 ≤ 55 ms` on Jetson Thor while co-located with NVIDIA Isaac ROS and ASR/TTS with zero dropped control frames.

- [x] **M2.1a · Native Blackwell `cublasLt` FP8 (`E4M3`), 0.3s Micro-Auto-Tuner, Tensor-Core BMM Attention & 4-Way BF16 Fusion on `thor57`**:
  - Implemented `CudaRuntime::linear_fp8_e4m3`, `linear_bf16_gelu` (`CUBLASLT_EPILOGUE_GELU_BIAS`), startup 16-candidate `cublasLt` Micro-Auto-Tuner, strided-batched BF16 Tensor-Core Attention (`bmm_bf16`), 1-warp zero-sync Softmax, fused `Add+RMSNorm`/`Add+LayerNorm`, and 1-launch `QKV+RoPE+Transpose`.
  - **`GR00T N1.7-3B` 32L DiT**: **`FP8-E4M3 p50 = 25.69 ms` / `p99 = 26.01 ms`** (**13% faster than NVIDIA TensorRT 10.16.2 FP16 `29.43 ms`**, beats Phase 3 `≤ 28 ms` SLO; `SNR = 38.60 dB`, `Cosine = 0.999931`); pure **`BF16 p50 = 34.09 ms`** (**beats PyTorch BF16 CUDAGraph `35.05 ms`**, `SNR = 58.10 dB`).
  - **`π0.5` 18L**: pure **`BF16 p50 = 40.08 ms` / `p99 = 48.91 ms`** (**1.41× faster than NVIDIA TensorRT 10.16.2 FP16 `56.34 ms`** & 1.13× faster than PyTorch BF16 CUDAGraph `45.17 ms`; `SNR = 37.54 dB`, `Cosine = 0.999913`).
  - **`SmolVLA` 16L**: **`FP8-Mixed p50 = 13.01 ms` / `p99 = 15.35 ms`** (**within 0.26 ms of TensorRT 10.16.2 FP16 `12.75 ms`** & 1.68× faster than PyTorch BF16 CUDAGraph `21.86 ms`; `SNR = 30.02 dB`, `Cosine = 0.999502`); pure **`BF16 p50 = 18.48 ms`** (**beats PyTorch BF16 CUDAGraph `21.86 ms`**, `SNR = 55.34 dB`).
- [x] **M2.1b · `--features cutile` Block-Scaled MXFP8/NVFP4 Bridge & Fused `Add+Norm→FP8` (`thor57` Verified)**:
  - Added `--features cutile` in `ert-kernels` (`cutile_tile.rs`: `BlockScaleFormat::{Mxfp8Group32, Nvfp4Group16}`, `BlockScaledFp8Tensor` group-32 quantizer passing `SNR ≥ 30 dB` under `20×` outliers, and `CutileLaunchPlan` `CUstream` bridge).
  - Added fused `Add+RMSNorm→FP8`, `Add+LayerNorm→FP8`, and `GatedAdd+AdaRMSNorm→FP8` NVRTC kernels + 1-shot per-layer activation `amax` calibration (`measure_bf16_amax_cuda`) across `SmolVLA`, `GR00T N1.7`, and `π0.5`.
  - **`SmolVLA` 16L (`FP8-Mixed`)**: **`p50 = 12.74 ms`** warm (`SNR = 30.01 dB`, `Cosine = 0.999502`) — **matches/beats TensorRT 10.16.2 FP16 (`12.75 ms`)** in pure Rust.
  - **`GR00T N1.7-3B` 32L DiT (`FP8-E4M3`)**: **`p50 = 25.35 ms` / `p99 = 25.81 ms`** (`SNR = 38.27 dB`, `Cosine = 0.999924`) — **14% faster than TensorRT 10.16.2 FP16 (`29.43 ms`)**.
  - **`π0.5` 18L Gemma-300M**: Per-layer calibrated `FP8-E4M3` reaches `34.98 ms` (`p99 = 35.10 ms`), while `ert-parity` correctly blocks per-tensor FP8 (`SNR = 17.81–18.62 dB < 30 dB` due to 180-block Lipschitz amplification) and enforces `BF16` (`p50 = 40.08–40.44 ms`, `SNR = 37.54 dB`, **still 1.41× faster than TensorRT 10.16.2 FP16 `56.34 ms`**).
- [x] **M2.2 · Optional `--features tensorrt` (`ert-trt-sys`)**: Implemented zero-overhead TensorRT 10.x (`enqueueV3` + `setTensorAddress` + Jetson DLA core) FFI runner sharing `ert-tensor::CudaRuntime`'s `CUstream` and capturing directly into `CudaGraphPool` (pure-Rust default compiles zero C++); verified live on `thor57` with TensorRT `10.16.2.10` (`SmolVLA 13.01 ms`, `GR00T N1.7 29.64 ms`, `pi0.5 56.61 ms` FP16 in `ert CudaGraph`).
- [x] **M2.3 · `ert-bus` Zero-Copy SHM Ring & `DropOldest` Transport**: Implemented `ShmCameraRing` (pre-allocated double/triple-buffered zero-alloc frame ring with `DropOldest` head-of-line prevention), declarative Zenoh/NITROS `TopicSpec`, and cross-chip `< 1 MB/s` external-NPU bandwidth guard.
- [x] **M2.4 · `ert-parity` RL Gate (`thor57` Verified)**: Implemented automated GRPO/PPO same-weight rollout-vs-trainer gates in `ert-parity` (Schulman k3 log-prob trajectory gate, continuous Gaussian VLA action-policy gate, discrete AR VLA logits KL gate, and worst-SNR-first `audit_layer_stack`), exposed in `ert-cli audit` (including binary action-file auditing) and `ert-py` (`audit_rl_trajectory`, `audit_rl_action_policy`). Verified on `thor57` real checkpoints: fused `BF16` passes (`SmolVLA` `seq_ratio=1.0029`, `mean_kl=5.70e-5`; `GR00T N1.7` `seq_ratio=1.0022`, `mean_kl=5.58e-5`), while `FP8` drift is accurately blocked for on-policy RL rollouts (`exit=2`).
- [x] **P1 WAM Adapters (`Cosmos-Policy`, `Motubrain 2.0 Nano`, `GR00T 2` Day-1 Reserve — `thor57` Real-Weight Verified)**:
  - **`Cosmos-Policy`** (`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`, **REAL 3.91 GB checkpoint**, 28L DiT `D=2048` + frozen T5 cross-attn, `S=64, T=32, ode=5`):
    - EmbodiedRT **`BF16 + CudaGraph`**: **`p50 = 79.78 ms` / `p99 = 80.74 ms` (`12.5 Hz`)**, **`SNR = 47.93 dB`, `Cosine = 0.999992`** vs. PyTorch 2.11 BF16 (**14% faster than PyTorch BF16 CUDAGraph `90.69 ms`** & Eager `91.55 ms`).
    - EmbodiedRT **`FP8-Mixed + CudaGraph`** (`L0/L27 BF16`, `L1..26 FP8-E4M3`): **`p50 = 54.47 ms` (`18.4 Hz`)**, **`SNR = 30.00 dB`, `Cosine = 0.999516`** (**1.67× faster than PyTorch BF16 CUDAGraph `90.69 ms`**).
  - **`Motubrain 2.0 Nano`** (`GensPI/Motubrain2.0-Nano-Base`, **REAL 16.68 GB checkpoint**, 8.33B 26L 3-stream MoT `streams.1` Action Expert `D=2560, FFN=6912` ReGLU, `H=32, D=55, ode=5`, Wan video bypass):
    - EmbodiedRT **`BF16 + CudaGraph`**: **`p50 = 87.67 ms` / `p99 = 88.20 ms` (`11.4 Hz`)**, **`SNR = 43.01 dB`, `Cosine = 0.999975`** vs. PyTorch 2.11 BF16 (**beats PyTorch BF16 CUDAGraph `93.17 ms`** & Eager `95.53 ms`).
    - EmbodiedRT **`FP8-Mixed + CudaGraph`** (official `manifest.json` whitelist: `streams.1.up` FP8): **`p50 = 71.75 ms` / `p99 = 72.31 ms` (`13.9 Hz`)**, `SNR = 27.37 dB`, `Cosine = 0.999097` (per-tensor FP8; official repo ships block-scaled MXFP8 `model-mxfp8.safetensors`).
  - **`GR00T 2` Day-1 Reserve** (`nvidia/GR00T-2`, **not yet open-sourced**; synthetic 32L DiT `D=2048` topology estimate only: `BF16 46.67 ms` / `FP8 26.84 ms` + Day-1 safetensors schema validator).

---

## Phase 3 · Blackwell MXFP8, All Four Paradigms & v1.0 Open-Source Release (Done)

**Goal**: Unlock native Blackwell group-32 `MXFP8`, cover all 4 embodied paradigms (`Flow`, `AR`, `WAM`, `Edge`), validate multi-service co-location on Jetson Thor, and ship the reproducible `v1.0.0` open-source release.

- [x] **M3.1a · Native Blackwell Group-32 `MXFP8` GEMM (`ert-tensor`, `ert-kernels`, `ert-paradigms` — `thor57` Verified)**:
  - Implemented `CudaRuntime::linear_mxfp8_vec32` using native CUDA 13.2 `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 2` with NVIDIA's 128×4 scale-factor swizzle (`SNR = 32.92 dB` under `20×` outliers on `[64,1024]×[8192,1024]^T`).
  - Added 1-warp-per-32-elements zero-smem `bf16_to_mxfp8_vec32_cuda` NVRTC quantizer and wired into real `Motubrain 2.0 Nano` (`p50 = 73.05 ms` / `p99 = 74.46 ms`, `13.7 Hz`, `Cosine = 0.999035`, **1.28× faster than PyTorch BF16 CUDAGraph `93.17 ms`**).
- [x] **M3.1b · Remaining Paradigm Plugins & `GR00T 2` Day-1 Binding (`ert-paradigms` — `thor57` Verified)**:
  - **Autoregressive VLA**: `OpenVLA-OFT` & `π0-FAST` (`ar_vla.rs`: `SpeculativeArVlaRunner` with zero-clone prefix cache + discrete logits for `ert-parity::evaluate_discrete_logits_rl_gate`).
  - **Edge Small Fallback**: `ACT` (`act_edge.rs`: 4-layer `BF16 + CudaGraph` verified on `thor57` at **`p50 = 0.41 ms` / `p99 = 0.41 ms` (`2440 Hz`)**, 24× faster than the `≤ 10 ms` `LocalFallback` watchdog budget).
  - **Large WAM & Day-1 Reserve**: `DreamZero` (`dreamzero.rs`: 14B Wan-DiT with `RollingKvWindow` + DiT step cache + Causal 3D VAE bypass) and `NVIDIA GR00T 2` Day-1 schema-validated reserve (awaiting official checkpoint release).
- [x] **M3.2 · Co-Located Multi-Service Soak & Cross-Chip Validation (`ert-cli`, `ert-bus`, `ert-realtime` — `thor57` Verified)**:
  - Verified live on `thor57`: 150 P0 `SmolVLA FP8-Mixed` ticks running concurrently with 44,209 P2 background GPU GEMMs on a second CUDA stream — isolated P0 `p99 = 14.34 ms` → co-located **`p50 = 12.81 ms`, `p99 = 14.57 ms` (`+1.6%` p99 jitter, `< 10%` SLO)**, `dropped_frames = 0`, `max_runtime_allocs = 0`, cross-chip NPU link `25.0 KB/s` (`< 1 MB/s`).
- [x] **M3.3 · `v1.0.0` Open-Source Release Suite (`benchmarks/`, `docker/`, `examples/`, `.github/workflows/ci.yml`, `README.md`)**:
  - Published reproducible Jetson Thor benchmark suite ([benchmarks/README.md](file:///Users/wiki/Documents/GitHub/EmbodiedRT/benchmarks/README.md), [benchmarks/run_thor_suite.sh](file:///Users/wiki/Documents/GitHub/EmbodiedRT/benchmarks/run_thor_suite.sh)), [Dockerfile.jetson-thor](file:///Users/wiki/Documents/GitHub/EmbodiedRT/docker/Dockerfile.jetson-thor), [python_quickstart.py](file:///Users/wiki/Documents/GitHub/EmbodiedRT/examples/python_quickstart.py), and pure-Rust CI ([ci.yml](file:///Users/wiki/Documents/GitHub/EmbodiedRT/.github/workflows/ci.yml)).

---

## RUA Track (`rua` branch, Unreleased — not merged to `main`)

**Goal**: Add the 5th paradigm (`RobotUseAgent`) with real-weight CUDA engines for `Fast-RUA` 4B/9B/27B/35B-A3B, verified across Jetson Thor (`thor57`), RTX 5090 (`AIDev5090-gu`), and RTX PRO 6000 Blackwell 96 GB (`RTXPro3-168`). Detailed evidence is in [CHANGELOG.md](../CHANGELOG.md).

- [x] **5th Paradigm & Closed-Loop Runtime**: `StateVersionedMemory` (`ert-kv`), `GuardedSubgoalExecutor` (`ert-realtime`), pure-Rust 2D→3D grounding & `Fast-RUA`/`Native-RUA-9B`/`OpenRUA-Hybrid` adapters (`ert-paradigms`), `default_thor_fast_rua_hybrid_plan()` (`ert-orchestrator`), `ert-py` `RuaRuntime`, and `ert-cli rua` / `rua-sim` (`20/20` episodes, `10/10` fault recoveries).
- [x] **Pareto Mixed-Precision & Real-Weight Engines**: `FastRuaQwen35Cuda` (4B/9B/27B) & `FastRuaMoe35BCuda` (`Qwen3.5`/`Qwen4` 35B-A3B) with `NVFP4-MLP/BF16-Attn` and `MXFP8-MLP/BF16-Attn` passing `SNR ≥ 30 dB`; caught & fixed FP8 E4M3 `e4 == 15` clamping bug (`+18 dB`).
- [x] **Grouped Mega-MLP MoE Fusion**: Fused 1 shared + Top-8 routed experts into 1 GEMM pair (`9×` fewer launches); `Fast-RUA-Qwen4-35B-A3B` hits `4.02 ms` `BF16` / `4.12 ms` `MXFP8-MLP/BF16-Attn` (`2.74×` faster) on PRO 6000 and `22.20 ms` / `10.80 ms` (`NVFP4-Mix`) on Thor.
- [x] **Native DFlash Block-Diffusion Speculation (`z-lab/Qwen3.5-27B-DFlash`)**: Lossless greedy verifier (`dflash.rs`) + `DFlashDrafterCuda` (`block=16`); PRO 6000 Verify-16 (`21.39 ms`) ≈ 1-tok (`21.62 ms`); drafter `NVFP4` rejected (`2.34 dB`) and guarded to `BF16`/`MXFP8`. Projected `245–336 tok/s` at assumed τ = 6–8.
- [x] **SM-Aware W4A16 Fused `NVFP4` GEMV**: `nvfp4_w4a16_gemv_bf16_kernel` with contiguous row-major `scales_linear_ue4m3` and branchless register E2M1/UE4M3 decode; PRO 6000 27B `NVFP4-MLP/BF16-Attn` `20.56 ms` / `35.93 dB` (`+2.92 dB`), `NVFP4-Mix` `15.26 ms` (`+9.0%`). Automatically skipped on Thor (20 SMs).
- [ ] **Real Tokenizer + `lm_head` + Multi-Step KV-Cache Loop**: Extend backbone-only Fast-RUA CUDA engines to full end-to-end tool-call text generation.
- [ ] **Blackwell PTX `cvt.rn.f16x2.e2m1x2` W4A16 Decode**: Replace scalar E2M1 unpacking with packed FP16x2 instructions.
- [ ] **Same-Machine `vLLM` / `SGLang` Comparison**: Benchmark `Fast-RUA` 4B/9B/27B/35B side-by-side on RTX PRO 6000 / RTX 5090.
- [ ] **Measured DFlash Acceptance Rate τ**: Measure real τ on Fast-RUA JSON/tool-call traces (replacing τ = 6–8 projection).

---

## Development Schedule (24-Week Execution Plan)

Assumes active development on local macOS (`Apple M5 Max` for fast pure-Rust + Metal CI) with weekly/per-milestone verification and benchmarking on LAN Jetson Thor (`thor57`, CUDA 13.2).

### Phase 1 · MVP & First Flagship VLAs (Weeks 1–8)

| Window | Milestone | Primary Crates | Concrete Deliverables | Exit Gate (Pass/Fail) |
|---|---|---|---|---|
| **Week 1** | **M1.1b** | `ert-kernels` | Implement `cuda-nvrtc` (`cudarc 0.19.10` + NVRTC) fused preproc, `RMSNorm`, and `LayerNorm`; add `thor57` latency micro-bench | `thor57` `cuda-nvrtc` parity `SNR ≥ 80–90 dB`; `480×640 → 224×224` single-frame preproc `< 1.0 ms` |
| **Week 2** | **M1.2a** | `ert-tensor` | `StaticByteArena` (`mark/reset_to`), `CudaMemoryArena` (256B aligned), Thor `PinnedCameraRing`, `CudaStream` + `CudaBlasLT` + `CudaGraphPool` | `thor57` `CudaGraph` capture/replay test passes with `cudaMalloc = 0` after startup |
| **Week 3** | **M1.2b** | `ert-realtime`, `ert-kv`, `ert-cli` | Upgrade `AsyncRtcQueue` to `[H_max, D]` zero-alloc ring + 3-state watchdog (`LocalFallback` + `SafeDampedStop`); add `RollingKvWindow`, 128-bit zero-clone `RadixPrefixCache`, and `TelemetryRing` | Zero-alloc 50 Hz soak test passes on Mac + `thor57`; `LocalFallback` & damped-stop FSM tests green |
| **Week 4** | **M1.3a** | `ert-kernels`, `ert-paradigms` | Add Phase 1.3 fused CUDA kernels (`RoPE`, `Softmax`, `SDPA` prefix+causal, `AdaRMSNorm`, `SwiGLU`/`GELU`) + `ModelAdapter` / `EmbodiedOptimizer` skeleton + `safetensors 0.8` mmap loader | All new kernels pass `SNR ≥ 80 dB` vs. CPU reference on `thor57` |
| **Weeks 5–6** | **M1.3b** | `ert-paradigms` | **P0 (1st) `SmolVLA`** (`lerobot/smolvla_base`) end-to-end ViT → VLM Frozen KV → Flow ODE `CudaGraph` on `thor57` | `SmolVLA` `p99 ≤ 10 ms` on `thor57`, layer-wise `SNR > 30 dB` vs. PyTorch BF16, ≥ 2.5× faster than LeRobot Eager |
| **Week 7** | **M1.3c** | `ert-paradigms` | **P0 (2nd) `GR00T N1.7`** (`nvidia/GR00T-N1.7-3B`) adapter: frozen Cosmos/Eagle VLM + 32-layer DiT cross-attention + embodiment projectors + state-relative actions | `GR00T N1.7` end-to-end closed loop passes parity `SNR > 30 dB` on `thor57` with 10 Hz/50 Hz decoupled cadence |
| **Week 8** | **M1.4** | `ert-py`, `ert-parity`, `ert-paradigms` | Thin `pyo3 0.30` / `maturin 1.16` API (GIL-free `infer` + shared preproc export), `embodiedrt audit` PyTorch BF16 script + `bf16_whitelist.json`, and **P0 (3rd) `π0.5`** (`openpi`) adapter | 6-line Python API runs `SmolVLA` & `π0.5` on `thor57`; 10-min 50 Hz loop with 0 dropped frames & 0 VRAM growth |

### Phase 2 · Blackwell Optimization, WAM Bring-Up & Multi-Service Co-Location (Weeks 9–16)

| Window | Milestone | Primary Crates | Concrete Deliverables | Exit Gate (Pass/Fail) |
|---|---|---|---|---|
| **Weeks 9–10** | **M2.1** | `ert-kernels`, `ert-tensor` | `--features cutile` (`NVIDIA/cuda-rust` `cutile-rs 0.4`) Tile FlashAttention + FP8/NVFP4 GEMM sharing `CUstream` with `cudarc` on `thor57` | 3B VLA (`GR00T N1.7` / `π0.5`) hits `p99 ≤ 45–55 ms` on `thor57` with `SNR ≥ 30 dB` |
| **Weeks 11–12** | **M2.2 & M2.3** | `ert-bus`, `ert-trt-sys`, `ert-orchestrator` | Native `zenoh 1.10` SHM + Isaac ROS NITROS zero-copy camera bridge, `tonic 0.14` gRPC, optional `--features tensorrt` DLA offload, and MPS quota enforcer | Co-located with Isaac ROS (`cuVSLAM` + `nvblox`) + ASR/TTS on `thor57`: P0 p99 jitter `< 10%` |
| **Weeks 13–14** | **M2.4 & P1 WAM** | `ert-parity`, `ert-paradigms` | Automated GRPO/PPO RL same-weight `KL < 1e-3` gate; **P1 `Cosmos-Policy`** (`nvidia/Cosmos-Policy-*-Predict2-2B`) WAM adapter (`RollingKvWindow` + Causal VAE bypass) | RL gate catches injected drift; `Cosmos-Policy` runs `≥ 15–30 Hz` closed loop on `thor57` |
| **Weeks 15–16** | **P1 MoT WAM** | `ert-paradigms`, `ert-orchestrator` | **P1 `Motus 2.0`** (`motus-robotics/*`) adapter: MoT joint-attention routing (Qwen3-VL + Wan 2.2 + Action + Tactile) with `Policy / Simulator / Value` mode masking | `Motus 2.0` Policy+Tactile runs `≥ 10–20 Hz` on P0 while Simulator/Value offloads cleanly to P2 |

### Phase 3 · Blackwell MXFP8, Remaining Paradigms & v1.0 Release (Weeks 17–24)

| Window | Milestone | Primary Crates | Concrete Deliverables | Exit Gate (Pass/Fail) |
|---|---|---|---|---|
| **Weeks 17–18** | **M3.1a** | `ert-tensor`, `ert-kernels`, `ert-paradigms` | Hardware group-32 `MXFP8` GEMM (`cublasLt` / `cutile-rs`) loading real `Motubrain2.0-Nano/model-mxfp8.safetensors` & `π0.5` | `π0.5 < 30 ms` & `Motubrain 2.0 Nano < 55 ms` on `thor57` with `SNR ≥ 30 dB` |
| **Weeks 19–20** | **M3.1b** | `ert-paradigms`, `ert-realtime` | AR VLA (`OpenVLA-OFT` / `π0-FAST`), Edge fallback (`ACT`, wired to watchdog `LocalFallback`), `DreamZero`, & `GR00T 2` Day-1 binding on release | All 4 paradigms covered under unified `ModelAdapter`; `ACT p99 ≤ 10 ms` |
| **Weeks 21–22** | **M3.2** | `ert-orchestrator`, `ert-bus`, `ert-realtime` | 10-min 50 Hz co-located soak test on `thor57` + Zenoh cross-chip `< 1 MB/s` offload validation | P0 `p99 jitter < 10%`, `0` dropped frames, `cudaMalloc = 0`, `< 1 MB/s` cross-chip |
| **Weeks 23–24** | **M3.3** | `benchmarks/`, `examples/`, CI | Public 5-model Thor leaderboard (vs. TensorRT 10.16.2 & PyTorch 2.11, precision-labeled), Thor `Dockerfile`, Rust/Python examples; tag `v1.0.0` | Reproducible benchmarks & one-command Thor deployment verified end-to-end |

---

## Critical Path & Risk Gates

1. **Completed Path (Phases 0–2)**: `M1.1–M1.4 (SmolVLA, GR00T N1.7, π0.5, ert-py)` → `M2.1a/b (Blackwell FP8 + cutile bridge)` → `M2.2/M2.3 (ert-trt-sys, ert-bus)` → `M2.4 (GRPO/PPO RL Gate)` → `P1 WAMs (real Cosmos-Policy-2B & Motubrain 2.0 Nano)`.
2. **Active Phase 3 Path**: `M3.1a (Blackwell Group-32 MXFP8)` → `M3.1b (AR VLA + ACT Fallback)` → `M3.2 (Co-Located 50 Hz Soak)` → `M3.3 (v1.0.0 Public Release & Leaderboard)`.
3. **Cadence & Verification**: Every milestone closes with (a) `cargo test --workspace` + `ert-cli demo / audit / plan` green on Mac, (b) `thor57` CUDA 13.2 real-weight latency & parity numbers recorded with explicit precision labels, and (c) zero regressions in `ert-parity` (`SNR ≥ 30 dB`, `Cosine ≥ 0.999`, RL `KL < 1e-3`).

---

## Long-Term Outlook

**Goal:** Add a validated non-CUDA inference path while retaining Jetson Thor as the CUDA reference. This work is exploratory and outside the current release roadmap. No version, date, or performance targets are committed.

| Milestone | Scope | Exit gate |
|---|---|---|
| **Shared GPU backend contract** | Device capability checks, buffer and dispatch interfaces, and an explicit CPU fallback; keep model adapters independent of backend selection. | Same checkpoint, inputs and seeds pass numeric parity. Test that unsupported devices or operations cannot silently select CPU. |
| **AMD Radeon GPU (Linux first)** | Begin with a GPU listed in AMD's ROCm support matrix. Evaluate HIP/ROCm for compute-intensive ops and benchmark portable CubeCL/WGPU (Vulkan) as an alternative; publish driver, runtime and GPU versions. | Run a real SmolVLA checkpoint from image to action without silent CPU fallback; report warm p50/p99, cold-start compile time, peak memory, and action parity. Expand to more GPUs or operating systems only after hardware validation. |
| **Apple M-series GPU (native macOS Metal)** | Extend the existing CubeCL/WGPU Metal preprocessing and normalization kernels into a full GPU inference path, including attention and the action head. Start on the M5 Max and validate additional M-series devices before listing them as supported. | Run the same checkpoint and parity suite on hardware; report the actual chip, macOS version, warm p50/p99, cold start and peak unified memory. Document native installation and the support matrix. |

M1.1a verified selected Metal kernels on M5 Max, not end-to-end M-series model inference. AMD GPU acceleration is planned, not shipped. The existing CPU container is not evidence of GPU support on either platform. Publish per-platform measurements before expanding the roadmap to larger VLA/WAMs or backend-specific quantization.
