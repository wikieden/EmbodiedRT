# Changelog

All notable changes to **EmbodiedRT** are documented in this file.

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
