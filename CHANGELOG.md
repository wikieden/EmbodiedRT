# Changelog

All notable changes to **EmbodiedRT** are documented in this file.

## [0.2.1] - 2026-12-22

Multi-model **vLLM/SGLang-style `ModelRegistry` & declarative `config.json` auto-discovery** in zero-dependency pure Rust:

### Highlights
- **Normalized `ModelSpec` & Zero-Dependency `config.json` Parser (`crates/ert-paradigms/src/config.rs`)**:
  - Lightweight pure-Rust JSON AST parser extracts architecture keys (`architectures`, `model_type`, `type`, `policy_type`) and nested dimensions (`action_horizon`, `chunk_size`, `action_dim`, `num_steps`, `action_head_cfg.*`, `expert_config.*`) directly from Hugging Face / LeRobot / NVIDIA / Motus checkpoints with zero external crate dependencies.
  - **`ConfigOverrides` (`--override key=val`)**: Runtime overrides for `precision` (`fp32|bf16|fp16|fp8|mxfp8|nvfp4`), `boundary_bf16`, `ignore`, `ode_steps`, `horizon`, `action_dim`, `arch`, etc., with invariant validation.
  - **Prefix-Aware `QuantPolicy`**: Resolves per-layer precision from `default_dtype`, `boundary_bf16_first/last`, and wildcard `ignore_patterns` (`action_out_proj`, `adarms`, `norm`).
  - **Declarative `WeightMap`**: Combines checkpoint prefix remapping (`prefix_renames`) with SGLang-style `packed_modules` (`qkv_proj -> [q_proj, k_proj, v_proj]`, `gate_up_proj -> [gate_proj, up_proj]`).
- **Central `ModelRegistry` with Out-of-Tree Plugin Support (`crates/ert-paradigms/src/registry.rs`)**:
  - Pre-registers all 10 built-in embodied architectures (`SmolVLA`, `GR00T-N1.7`, `pi0.5`, `Cosmos-Policy`, `Motus-2.0`, `GR00T-2`, `OpenVLA-OFT`, `pi0-FAST`, `ACT`, `DreamZero`) and supports out-of-tree custom models via `ModelRegistry::register(...)`.
  - Verified live on `thor57` against real checkpoint directories (`smolvla_base`, `pi05_base`, `cosmos_policy`, `motubrain2_nano`).
- **New `embodiedrt` CLI Commands (`crates/ert-cli/src/main.rs`)**:
  - `embodiedrt models`: Lists all registered embodied architectures, paradigms, default quantization policies, KV modes, and horizons.
  - `embodiedrt resolve <checkpoint_dir_or_arch> [--override key=val ...]`: Auto-discovers a checkpoint directory or architecture alias, applies overrides, and prints the normalized `ModelSpec`, `QuantPolicy`, `WeightMap`, and `CompiledExecutionPlan`.

## [0.2.0] - 2026-12-22

Major Blackwell performance & memory release: **3×–31× Unified RAM reduction** via streaming Safetensors loading, native **4-bit Blackwell `NVFP4` (`CUDA_R_4F_E2M1`, `VEC16_UE4M3`)** Tensor Core GEMM (**2.25× speedup over `BF16`**), and boundary-protected `MXFP8-Mixed` tuning.

### Highlights
- **Streaming `SafetensorsArchive` Weight Loader (`ert-paradigms`)**:
  - Parses only the ~64 KB JSON header on `from_file` and streams individual tensors on demand (with zero-conversion `BF16` fast path), eliminating full multi-GB checkpoint residency in Unified RAM.
  - Verified live on Jetson Thor (`thor57`, `tegrastats`):
    - `GR00T N1.7-3B`: Unified RAM Δ **`+7,015 MB → +477 MB` (`14.7×` lower, `2.6×` smaller than TensorRT `+1,243 MB`)**, board power `VIN = 39.3 W`, **`Perf/Watt = 1.00 Hz/W` (`2.08×` TensorRT `0.48 Hz/W`)**.
    - `Motubrain 2.0 Nano`: Unified RAM Δ **`+16,073 MB → +511 MB` (`31.5×` lower)**, cold load `8.33s → 5.93s`.
    - `Cosmos-Policy-2B`: Unified RAM Δ **`+4,002 MB → +471 MB` (`8.5×` lower)**.
    - `π0.5 18L`: Unified RAM Δ **`+2,241 MB → +662 MB` (`3.4×` lower)**.
    - `SmolVLA 16L`: Unified RAM Δ **`+1,402 MB → +518 MB` (`2.7×` lower)**.
- **Native Blackwell 4-Bit `NVFP4` (`VEC16_UE4M3`) GEMM (`ert-tensor`)**:
  - Implemented `CudaRuntime::linear_nvfp4_vec16` using CUDA 13.2 `CUDA_R_4F_E2M1 = 33` + `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1` with 128×4 swizzled scales and two-level global×block scaling.
  - Verified on `thor57` (`128× [64, 1536]×[6144, 1536]^T`): **`2.25×` speedup over `BF16`** (`1.00 ms` vs `2.25 ms`, `SNR = 21.27 dB`).
- **Boundary-Protected `MXFP8-Mixed` (`Motubrain 2.0 Nano`)**:
  - Keeps first 2 and last 2 MoT Action Expert blocks in `BF16` and middle 22 blocks in native Blackwell `MXFP8-VEC32` (`p50 = 76.26 ms`, `SNR = 28.01 dB`, `Cosine = 0.999212`).

## [0.1.0] - 2026-12-20

Initial public open-source release of **EmbodiedRT** — a Rust-first deterministic inference engine, runtime, and optimizer for embodied AI (VLA / WAM / multimodal robotics).

### Highlights
- **Pure-Rust Zero-Dependency Core**: 10-crate Rust 2024 workspace (`ert-tensor`, `ert-kernels`, `ert-kv`, `ert-parity`, `ert-bus`, `ert-trt-sys`, `ert-realtime`, `ert-orchestrator`, `ert-paradigms`, `ert-cli`) plus GIL-free Python bindings (`crates/ert-py`, `pyo3 0.24`), compiling offline on macOS and Linux with zero CMake, C++, or LLVM required by default.
- **Cross-Platform GPU Backends**:
  - macOS Apple Silicon: `CubeCL` (`cubecl-wgpu` → Metal) unified image preprocessing & FP32-accumulated norms (`SNR ≥ 88 dB`).
  - NVIDIA Jetson Thor (`sm_110a`, CUDA 13.2): `cudarc` + NVRTC fused kernels, single-stream `CudaGraphPool`, `cublasLt` `BF16` / `FP8-E4M3` / native Blackwell group-32 **`MXFP8` (`VEC32_UE8M0`)**, and optional `--features tensorrt` (`ert-trt-sys` TensorRT 10 + DLA).
- **Five Real Open-Source Checkpoints Verified on Jetson Thor (`thor57`)**:
  - `SmolVLA 16L`: **`12.74 ms`** (`FP8-Mixed`, SNR `30.01 dB`, `524 mJ/infer`, `-33%` energy vs. TensorRT `10.16.2`).
  - `GR00T N1.7-3B 32L DiT`: **`25.35 ms`** / `p99 25.81 ms` (`FP8-E4M3`, SNR `38.27 dB`, **14% faster** & **`-46%` energy** vs. TensorRT `10.16.2`).
  - `π0.5 18L Gemma-300M`: **`40.08 ms`** (`BF16`, SNR `37.54 dB`, **1.41× faster** & **`-37%` energy** vs. TensorRT `10.16.2`).
  - `Cosmos-Policy-LIBERO-Predict2-2B 28L`: **`54.47 ms`** (`FP8-Mixed`, SNR `30.00 dB`, **1.67× faster** than PyTorch CUDAGraph).
  - `Motubrain 2.0 Nano 26L`: **`73.05 ms`** (`MXFP8-VEC32`) / **`87.67 ms`** (`BF16`, SNR `43.01 dB`, faster than PyTorch CUDAGraph `93.17 ms`).
- **All Four Embodied Paradigms Covered**: Flow Action Experts (`SmolVLA`, `GR00T N1.7`, `π0.5`), Video WAMs (`Cosmos-Policy`, `Motubrain 2.0 Nano`, `DreamZero`, `GR00T 2` Day-1 reserve), Autoregressive VLAs (`OpenVLA-OFT`, `π0-FAST`), and Edge Fallback (`ACT`, `0.41 ms` `p99` on Thor).
- **Train–Infer & RL Parity Gates**: Automated layer-wise `SNR ≥ 30 dB` / `Cosine ≥ 0.999` stack audit and GRPO/PPO same-weight rollout-vs-trainer `KL < 1e-3` gate (`ert-parity`, `ert-cli audit`, `ert-py`).
- **Deterministic Real-Time Control & Multi-Service Co-Location**: 50 Hz `MultiDofRtcQueue` + 300 ms watchdog FSM, zero-copy `ShmCameraRing` (`DropOldest`), `< 1 MB/s` cross-chip NPU guard, and `+1.6%` p99 jitter under 44,209 concurrent P2 GPU GEMMs on Thor.
- **Reproducible Release Suite**: `benchmarks/README.md` (with live `tegrastats` CPU/GPU/RAM/power telemetry and bottleneck analysis), `benchmarks/run_thor_suite.sh`, `benchmarks/profile_thor_telemetry.py`, `docker/Dockerfile.jetson-thor`, `examples/python_quickstart.py`, and `.github/workflows/ci.yml`.
