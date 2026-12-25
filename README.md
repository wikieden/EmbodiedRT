# EmbodiedRT

**English** | [简体中文](README_CN.md)

> **General-Purpose Rust-First Embodied Inference Framework, Deterministic Runtime & Optimizer (VLA / WAM / GR00T / Motus 2.0)**

<p align="center">
  <img src="benchmarks/embodiedrt_v010_benchmark_en.png" alt="EmbodiedRT v0.1.0 Jetson Thor Benchmark Overview" width="760" />
</p>

**Positioning — General-Purpose Embodied Framework / Runtime / Optimizer, NOT another GEMM wheel:**
- **What `EmbodiedRT` IS**: A general-purpose, model-agnostic **embodied inference framework, deterministic runtime, and graph/kernel/precision optimizer** (zero-copy vision/tactile/KV/action-loop orchestrator, multi-service GPU+NPU scheduler, 50 Hz RTC action executor + watchdog, and train–infer parity gate) with reference adapters for the latest open-source VLAs (`SmolVLA`, `π0.5`, `OpenVLA-OFT`), WAMs (`Motus 2.0`, `DreamZero`), NVIDIA `GR00T N1.7`, and day-one readiness for upcoming `GR00T 2`.
- **What `EmbodiedRT` is NOT**: We do **not** compete head-on with `TensorRT`, `FlashInfer`, `cuBLAS`, or `ONNX Runtime` by rewriting general-purpose graph compilers or GEMM libraries from scratch. Instead, `EmbodiedRT` treats them (plus NVIDIA `cutile-rs` / `CubeCL`) as **pluggable execution backends**, while owning the embodied-native runtime layer that none of them provide.

`EmbodiedRT` bridges the gap between cloud LLM serving engines (`vLLM` / `SGLang`), static single-graph compilers (`TensorRT`), and Python research stacks (`LeRobot`):

## Why EmbodiedRT?

1. **Faster *and* 1.48×–1.88× Higher Perf/Watt than TensorRT (`sm_110a` Verified)**
   - Beats NVIDIA TensorRT `10.16.2` (`FP16`) on `GR00T N1.7-3B` (**`25.35 vs 29.43 ms`**, **1.88× Perf/W**), `π0.5` (**`40.08 vs 56.34 ms`**, **1.56× Perf/W**), and matches `SmolVLA` (**`12.74 vs 12.75 ms`**, **1.48× Perf/W**) while cutting energy per inference by **33%–46%** (`41–47 W` vs `53–70 W`) — directly extending battery life on humanoid and mobile robots.
   - Zero 40–66s offline engine rebuilds; outperforms PyTorch `2.11` manual `CUDAGraph` (`BF16`) across all 5 tested open-source checkpoints (where `torch.compile` crashes on Blackwell `sm_110a`).
2. **Deterministic First (Zero-GIL, Zero-GC, Zero-Malloc)**
   - Pure-Rust static memory pool + single-stream `CudaGraphPool` + 50 Hz `MultiDofRtcQueue` + 300 ms watchdog (`CloudEdgeNormal ↔ LocalFallback → SafeDampedStop` with `0.41 ms` `ACT` fallback).
   - Under `44,209` concurrent background GPU GEMMs on Jetson Thor, P0 `SmolVLA` sustains **`+1.6%` p99 jitter**, `0` dropped frames, and `0` runtime allocations.
3. **Train–Infer & RL Parity as a First-Class Gate**
   - Single shared train–infer preprocessing kernel (`ert-kernels`) + built-in layer-wise `SNR ≥ 30 dB` / `Cosine ≥ 0.999` audit and **GRPO/PPO same-weight `KL < 1e-3` gate** (`ert-parity`, `ert-cli audit`, `ert-py`) — automatically blocking silent quantization or preprocessing drift before it ruins real-robot rollouts or RL post-training.
4. **All Five Embodied Paradigms, One Pure-Rust Runtime**
   - Native plugins for **Flow Action Experts** (`SmolVLA`, `GR00T N1.7`, `π0.5`), **Video World Action Models (WAMs)** (`Cosmos-Policy-2B`, `Motubrain 2.0 Nano`, `DreamZero`, `GR00T 2` Day-1 reserve), **Autoregressive VLAs** (`OpenVLA-OFT`, `π0-FAST`), **Edge Small Policies** (`ACT`), and **Robot-Use Agents (RUAs)** (`Fast-RUA` 4B/9B/27B/35B-A3B, `Native-RUA-9B`, `OpenRUA-Hybrid` — `rua` branch).
5. **Pure-Rust Default, Pluggable Hardware Backends**
   - Default build requires **zero CMake, zero C++, zero LLVM, and zero Python** (runs offline on macOS Apple Silicon and Linux).
   - Pluggable acceleration via `CubeCL` (Mac Metal), `cudarc` + NVRTC + Blackwell `cublasLt` `FP8` / native group-32 **`MXFP8` (`VEC32_UE8M0`)**, and optional `--features tensorrt` (`ert-trt-sys` TensorRT 10 + Jetson DLA) plus GIL-free `ert-py`.

## Workspace Architecture

```text
EmbodiedRT/
├── Cargo.toml                    # Single Rust Workspace (zero CMake!)
├── rfcs/0001-core-architecture.md
└── crates/
    ├── ert-tensor/               # Zero-malloc StaticMemoryPool, CudaGraphPool, cublasLt BF16/FP8/MXFP8/NVFP4, sm_count()
    ├── ert-kernels/              # Unified preproc, FP32-acc norms, GateUp/SwiGLU, Add+RMSNorm, on-device NVFP4/MXFP8 quant, W4A16 NVFP4 GEMV
    ├── ert-kv/                   # PagedBlockTable, ZeroClonePrefixCache, FrozenKvWorkspace, RollingKvWindow, StateVersionedMemory (RUA)
    ├── ert-parity/               # Layer-wise SNR / Cosine & RL Train-Infer KL parity gate
    ├── ert-bus/                  # Zero-copy ShmCameraRing (DropOldest), Zenoh/NITROS descriptors & <1 MB/s cross-chip guard
    ├── ert-trt-sys/              # Optional --features tensorrt (TensorRT 10 enqueueV3 + Jetson DLA)
    ├── ert-realtime/             # 50 Hz MultiDofRtcQueue, 300 ms watchdog FSM, GuardedSubgoalExecutor (RUA) & TelemetryRing
    ├── ert-orchestrator/         # P0-P2 priority scheduler, CUDA MPS quotas, DLA / NPU offload & RUA hybrid placement
    ├── ert-paradigms/            # 5 paradigm executors, ModelRegistry, Fast-RUA CUDA (4B/9B/27B/35B-A3B MoE) & DFlash drafter/verifier
    ├── ert-cli/                  # `embodiedrt` CLI (demo / audit / plan / models / resolve / rua / rua-sim)
    └── ert-py/                   # GIL-free PyO3 Python binding (incl. RuaRuntime; outside default pure-Rust build)
```

## Documentation & Specs

- **Product Requirements (PRD)**: [docs/PRD.md](docs/PRD.md)
- **System Architecture**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Engineering Specs (Per-Crate Contracts)**: [docs/spec/README.md](docs/spec/README.md)
- **Phase 0 → Phase 3 Roadmap**: [docs/ROADMAP.md](docs/ROADMAP.md)
- **Core RFC**: [rfcs/0001-core-architecture.md](rfcs/0001-core-architecture.md)

## Quickstart (Runs Offline on Mac / Linux or via Docker)

```bash
# Pure-Rust native (zero CMake / C++ / CUDA)
cargo test --workspace
cargo run -p ert-cli -- demo
cargo run -p ert-cli -- audit
cargo run -p ert-cli -- plan
cargo run -p ert-cli -- models
cargo run -p ert-cli -- resolve gr00t_n1_7 --override precision=nvfp4 --override boundary_bf16=2
cargo run -p ert-cli -- soak 200

# Or pull the prebuilt multi-arch container from GHCR (amd64 & arm64)
docker run --rm ghcr.io/wikieden/embodiedrt:0.2.0 demo
docker run --rm ghcr.io/wikieden/embodiedrt:0.2.0 audit
```

### Docker on Jetson Thor (ARM64, CUDA 13.2)

On Jetson Thor (Linux ARM64), use a CUDA 13.2-compatible JetPack/driver and configure Docker with the NVIDIA Container Runtime. Use `0.2.0-thor-cuda13.2` for Thor. The `0.2.0` tag above is CPU-only (amd64/arm64), and `0.2.0-cuda13.2` is x86-64 only.

```bash
img=ghcr.io/wikieden/embodiedrt:0.2.0-thor-cuda13.2
docker pull "$img"
docker run --rm --network none --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  --entrypoint /usr/local/libexec/embodiedrt-cuda-smoke "$img" \
  cuda_arena_alignment_and_graph_capture_replay --nocapture
```

Expect `1 passed`. This checks CUDA Graph replay and cuBLASLt without commanding a robot. The default `demo` is CPU-only and does not verify GPU access. Model weights are not bundled.

## Jetson Thor (`sm_110a`, CUDA 13.2) Real-Weight Benchmarks

Measured on **NVIDIA Jetson Thor** (`aarch64`, CUDA `13.2`, 120W) with **real open-source checkpoints** and live hardware power telemetry (`tegrastats` + `nvidia-smi`). Every engine's numerical precision is explicitly labeled:

| Model (Real Checkpoint) | **EmbodiedRT Pure Rust (Best Gate-Passing)** | **EmbodiedRT Pure Rust (`BF16`)** | **NVIDIA TensorRT `10.16.2` (`FP16`)** | **PyTorch `2.11` CUDAGraph (`BF16`)** | **PyTorch `2.11` Eager (`BF16`)** | **Energy / Infer (vs. TRT)** |
|---|---|---|---|---|---|---|
| **SmolVLA 16L** (`lerobot/smolvla_base`, `H=50, ode=10`) | **`12.74 ms`** (`FP8-Mixed`, SNR `30.01 dB`) | **`18.48 ms`** (SNR `55.34 dB`) | `12.75 ms` (39s build) | `21.86 ms` | `40.00 ms` | **`524 mJ`** vs `778 mJ` (**-33%**) |
| **GR00T N1.7-3B 32L DiT** (`nvidia/GR00T-N1.7-3B`, `H=40, ode=4`) | **`25.35 ms`** / `p99 25.81 ms` (`FP8-E4M3`, SNR `38.27 dB`) | **`34.09 ms`** (SNR `58.10 dB`) | `29.43 ms` (66s build) | `35.05 ms` | `50.22 ms` | **`1,115 mJ`** vs `2,066 mJ` (**-46%**) |
| **π0.5 18L Gemma-300M** (`lerobot/pi05_base`, `H=50, ode=10`) | **`40.08 ms`** (`BF16`, SNR `37.54 dB`) | **`40.08 ms`** (SNR `37.54 dB`) | `56.34 ms` (44s build) | `45.17 ms` | `61.48 ms` | **`1,884 mJ`** vs `2,969 mJ` (**-37%**) |
| **Cosmos-Policy 28L DiT** (`Cosmos-Policy-LIBERO-Predict2-2B`, `ode=5`) | **`54.47 ms`** (`FP8-Mixed`, SNR `30.00 dB`, `18.4 Hz`) | **`79.78 ms`** (SNR `47.93 dB`) | — | `90.69 ms` | `91.55 ms` | `3,236 mJ` (`59.4 W`) |
| **Motubrain 2.0 Nano 26L** (`Motubrain2.0-Nano-Base`, `streams.1`, `ode=5`) | **`73.05 ms`** (`MXFP8-VEC32`, Cos `0.9990`, `13.7 Hz`) | **`87.67 ms`** (SNR `43.01 dB`) | — | `93.17 ms` | `95.53 ms` | `4,595 mJ` (`62.9 W`) |

#### Hardware Resource, Power & Perf/Watt Telemetry (`tegrastats` + `nvidia-smi`, Idle `VIN ≈ 20.1 W`)

`Perf / Watt (Hz/W)` = `(1000 / p50_ms) / VIN_W` (control-loop Hz per Watt of total board power; higher is better).

| Engine & Model | Precision | CPU Avg (1-Core Peak) | GPU Util | Unified RAM Δ (`v0.2` Streaming) | `VDD_GPU` | Total `VIN` | Energy / Infer | **Perf / Watt (`Hz/W`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **EmbodiedRT SmolVLA 16L** | `FP8-Mixed` | `2.5%` (`56%`) | `56.4%` | **`+518 MB`** (`-2.7×`) | **`15.4 W`** | **`41.6 W`** | **`530 mJ`** (`-32%`) | **`1.89 Hz/W`** (**1.47×**) |
| **TensorRT 10.16.2 SmolVLA 16L** | `FP16` | `1.4%` (`53%`) | `95.7%` | `+225 MB` | `24.4 W` | `61.0 W` | `778 mJ` | `1.29 Hz/W` |
| **EmbodiedRT GR00T N1.7 32L** | `FP8-E4M3` | `4.8%` (`100%`) | `49.7%` | **`+477 MB`** (`-14.7×`, `2.6×` < TRT) | **`10.6 W`** | **`39.3 W`** | **`996 mJ`** (`-52%`) | **`1.00 Hz/W`** (**2.08×**) |
| **TensorRT 10.16.2 GR00T N1.7 32L** | `FP16` | `2.7%` (`100%`) | `86.4%` | `+1,243 MB` | `28.1 W` | `70.2 W` | `2,066 mJ` | `0.48 Hz/W` |
| **EmbodiedRT π0.5 18L** | `BF16` | `4.3%` (`100%`) | `61.0%` | **`+662 MB`** (`-3.4×`) | **`14.0 W`** | **`48.7 W`** | **`1,952 mJ`** (`-34%`) | **`0.51 Hz/W`** (**1.50×**) |
| **TensorRT 10.16.2 π0.5 18L** | `FP16` | `1.3%` (`46%`) | `89.4%` | `+235 MB` | `21.3 W` | `52.7 W` | `2,969 mJ` | `0.34 Hz/W` |
| **PyTorch 2.11 π0.5 18L** | `BF16` Eager | `10.0%` (`100%`) | **`3.3%`** | `+2,787 MB` | `6.6 W` | `29.4 W` | `1,808 mJ` (starved) | `0.55 Hz/W` (misses 20 Hz) |
| **EmbodiedRT Cosmos-Policy 28L** | `FP8-Mixed` | `4.0%` (`100%`) | `85.9%` | **`+471 MB`** (`-8.5×`) | `17.2 W` | `55.3 W` | `3,012 mJ` | **`0.33 Hz/W`** |
| **EmbodiedRT Motubrain 2.0 Nano 26L** | `MXFP8-Mix` | `3.7%` (`100%`) | `88.1%` | **`+511 MB`** (`-31.5×`) | `18.9 W` | `64.4 W` | `4,911 mJ` | **`0.20 Hz/W`** |

> - **`v0.2.0` Streaming `SafetensorsArchive`**: Cuts steady-state Unified RAM Δ by **2.7×–31.5×** across all 5 checkpoints (`GR00T N1.7` `+477 MB` is **2.6× smaller than TensorRT** and hits **`1.00 Hz/W`**, **2.08×** TensorRT's `0.48 Hz/W`; `Motubrain 2.0 Nano` drops from `+16,073 MB` → `+511 MB`).
> - **`v0.2.0` Native Blackwell 4-Bit `NVFP4` (`VEC16_UE4M3`)**: Verified on `thor57` `cublasLt` (`CUDA_R_4F_E2M1`), delivering **`2.25×` speedup** over `BF16` (`1.00 ms` vs `2.25 ms` across 128 GEMMs).
> - **`torch.compile`** crashes on Jetson Thor Blackwell `sm_110a` across all 5 models (`ptxas-blackwell` / `InductorError`).
#### EmbodiedRT Async RTC vs. Hugging Face LeRobot Async (`PolicyServer ↔ RobotClient`, `thor57`)

| Dimension | **EmbodiedRT Pure-Rust Async RTC** | **LeRobot Async (`PolicyServer ↔ RobotClient`)** | Impact |
|---|---|---|---|
| **Same-Host Transport + RGB Preproc** (`480×640→224×224`) | **`0.05 ms`** (`p99 0.06 ms`, zero-copy `ShmCameraRing` + NVRTC GPU preproc) | `2.01 ms` (`p99 2.90 ms`, localhost TCP/pickle + PyTorch CPU resize/H2D) | **38× faster**, zero copies |
| **`SmolVLA 16L` Async Step RTT** | **`12.79 ms`** (`FP8-Mixed`) / **`18.53 ms`** (`BF16`) | `~42.0 ms` (`BF16` PyTorch Eager + 2.01 ms RPC/preproc) | **3.28×** (`FP8-Mixed`) / **2.27×** (`BF16`) |
| **`π0.5 18L` Async Step RTT** | **`40.13 ms`** (`BF16`, SNR `37.54 dB`) | `~63.5 ms` (`BF16` PyTorch Eager + 2.01 ms RPC/preproc) | **1.58× faster** (same `BF16`) |
| **Control-Loop Runtime** | Pure Rust, zero GIL/GC/malloc (`+1.6%` p99 jitter under P2 GPU load) | Python `threading.Thread` + `Queue` (GIL/GC jitter; `π0.5` GPU util `3.3%`) | Deterministic 50 Hz hard real-time |
| **Failover & Horizon Safety** | Formal `H >= d + R + M` + `300 ms` watchdog (`0.41 ms ACT` fallback → `SafeDampedStop`) | Queue-length threshold only (`chunk_size_threshold`), no local fallback FSM | Safe degradation on stall |
| **Train–Infer & RL Parity Gate** | Shared GPU preproc + `SNR ≥ 30 dB` + GRPO/PPO `KL < 1e-3` gate | None built-in | Blocks silent drift |

> - **Co-located 50 Hz Soak**: P0 `SmolVLA` running alongside `44,209` concurrent P2 GPU GEMMs sustains **`+1.6%` p99 jitter** (`14.34 → 14.57 ms`), `0` dropped frames, `0` runtime allocations; `ACT` edge fallback runs in **`0.41 ms` (`2440 Hz`)**.
> - Full CPU/GPU/Unified-RAM/power telemetry, GRPO/PPO RL gate results, bottleneck analysis, and reproduction scripts are in [benchmarks/README.md](benchmarks/README.md).

## Robot-Use Agent (RUA) Real-Weight Benchmarks (Unreleased · `rua` branch)

All RUA numbers below are measured on real open-source checkpoints with single-stream `CudaGraph` replay (`B=1` transformer backbone decode). **Precision labels and platforms are stated explicitly** (`thor57` = Jetson Thor `sm_110a` CUDA 13.2, `273 GB/s`; `AIDev5090-gu` = RTX 5090 `sm_120` CUDA 12.8, `1,792 GB/s`; `RTXPro3-168` = RTX PRO 6000 Blackwell 96 GB `sm_120` CUDA 12.8, `1,792 GB/s`). Full details are in [CHANGELOG.md](CHANGELOG.md).

### 1. Dense 4B & 9B: Jetson Thor vs. RTX 5090

| Model | Precision Mode | Jetson Thor (`thor57`, `sm_110a`) | RTX 5090 (`AIDev5090-gu`, `sm_120`) | 5090 Speedup | SNR / Cosine vs. `BF16` |
|---|---|---|---|---:|---|
| **`Fast-RUA-4B-SFT`** (`32L H=2560`) | `BF16` | `29.28 ms` (`34.2 tok/s`) | `5.46 ms` / `p99 5.47 ms` (`183.1 tok/s`) | **5.36×** | Reference |
| | `NVFP4-MLP/BF16-Attn` | **`24.13 ms`** (`41.4 tok/s`) | **`4.41 ms`** (`226.9 tok/s`, 64-tok prefill `4.88 ms`) | **5.47×** | Thor `36.40 dB` / 5090 `36.04 dB` (`Cos 0.999876`) **PASS** |
| | `MXFP8-Mix` | `23.38 ms` (`42.8 tok/s`) | `5.71 ms` (`175.1 tok/s`) | 4.09× | `23.35 dB` (fail) |
| | `NVFP4-Mix` | `15.36 ms` (`65.1 tok/s`) | `4.18 ms` (`239.5 tok/s`) | 3.70× | `12.50 dB` (fail) |
| **`Fast-RUA-9B-SFT`** (`32L H=4096`) | `BF16` | `55.55 ms` (`18.0 tok/s`) | `9.54 ms` / `p99 9.55 ms` (`104.9 tok/s`) | **5.82×** | Reference |
| | `NVFP4-MLP/BF16-Attn` | **`33.27 ms`** (`30.1 tok/s`) | **`7.33 ms`** / `p99 7.35 ms` (`136.4 tok/s`, 64-tok prefill `7.88 ms`) | **4.54×** | Thor `35.41 dB` (`Cos 0.999856`) **PASS** |
| | `MXFP8-Mix` | `34.45 ms` (`29.0 tok/s`) | `9.35 ms` (`107.0 tok/s`) | 3.68× | `23.90 dB` (fail) |
| | `NVFP4-Mix` | `28.99 ms` (`34.5 tok/s`) | `6.60 ms` (`151.6 tok/s`) | 4.40× | `14.09 dB` (fail) |

### 2. Dense 27B & Native **DFlash** (`z-lab/Qwen3.5-27B-DFlash`, `block=16`): PRO 6000 vs. Thor

| Configuration (`Fast-RUA-27B-RL`, `64L H=5120`) | Precision Mode | Jetson Thor (`thor57`) | RTX PRO 6000 96 GB (`RTXPro3-168`) | SNR / Cosine vs. `BF16` |
|---|---|---|---|---|
| 1-tok AR | `BF16` | OOM (L57/64) | `32.80 ms` / `p99 32.82 ms` (`30.5 tok/s`, 64-tok prefill `39.73 ms`) | Reference |
| 1-tok AR | `MXFP8-MLP/BF16-Attn` | — | `27.23 ms` (`36.7 tok/s`) | `40.82 dB` (`Cos 0.999959`) **PASS** |
| 1-tok AR (W4A16 GEMV on PRO 6000) | **`NVFP4-MLP/BF16-Attn`** | — | **`20.56 ms`** (`48.6 tok/s`) | **`35.93 dB`** (`Cos 0.999872`) **PASS** |
| 1-tok AR (W4A16 GEMV on PRO 6000; cuBLASLt on Thor) | `NVFP4-Mix` | `68.41 ms` (`14.6 tok/s`) | `15.26 ms` (`65.5 tok/s`) | PRO 6000 `19.10 dB` (fail) |
| DFlash 6L Drafter (`4.26 GB`, 16-tok) | `BF16` / `MXFP8-MLP/BF16-Attn` | — | `3.11 ms` / `2.39 ms` (`NVFP4` rejected at `2.34 dB`) | `BF16` Ref / `MXFP8` `28.23 dB` (`Cos 0.999248`) |
| **27B + DFlash** (projected @ τ=6–8 tok/cycle) | `BF16` + `BF16` | — | Cycle `37.46 ms` → **`160–214 tok/s`** (32-tok `~150–200 ms`) | Lossless vs. `BF16` |
| **27B + DFlash** (projected @ τ=6–8 tok/cycle) | `NVFP4-MLP/BF16-Attn` + `MXFP8`/`BF16` | — | Verify-16 `21.39 ms` (vs 1-tok `21.62 ms`), cycle `23.8–24.5 ms` → **`245–336 tok/s`** (32-tok `~95–131 ms`) | Target `33.01 dB` (`cuBLASLt`) **PASS** |

*Note:* DFlash throughput numbers are projected from **measured cycle time × assumed mean emitted tokens per cycle (τ = 6–8)**, not from an end-to-end measured acceptance rate on Fast-RUA traces.

### 3. Sparse MoE `Fast-RUA-Qwen4-35B-A3B-SFT` (`40L E=256×512 Top-8`, Grouped Mega-MLP)

| Precision Mode | Jetson Thor (`thor57`, `273 GB/s`) | RTX PRO 6000 96 GB (`RTXPro3-168`, `1,792 GB/s`) | Gain vs. Pre-Fusion | SNR / Cosine vs. `BF16` |
|---|---|---|---|---|
| `BF16` (lossless) | `27.08 ms` (`36.9 tok/s`) | **`4.02 ms`** (`248.9 tok/s`) | Thor `1.07×` / PRO 6000 `1.33×` | Reference |
| **`MXFP8-MLP/BF16-Attn`** | **`22.20 ms`** (`45.0 tok/s`) | **`4.12 ms`** / `p99 4.13 ms` (`242.8 tok/s`, 64-tok prefill `4.65 ms`) | Thor `1.16×` / PRO 6000 **`2.74×`** | Thor `32.88 dB` / PRO 6000 `33.11 dB` (`Cos 0.999755`) **PASS** |
| `NVFP4-MLP/BF16-Attn` | `19.51 ms` (`51.3 tok/s`) | `3.68 ms` (`271.4 tok/s`) | Thor `1.20×` / PRO 6000 `2.28×` | `22.42 dB` (fail) |
| `NVFP4-Mix` | `10.80 ms` (`92.6 tok/s`) | `3.52 ms` / `p99 3.54 ms` (`284.0 tok/s`) | Thor `1.39×` / PRO 6000 `2.32×` | `14.73–15.03 dB` (fail) |

### RUA Optimization Stack

- **Operators (`ert-kernels`, `ert-tensor`)**: Fused `Gate+Up` + `swiglu_packed`, fused `Add+RMSNorm` (FP32 acc), on-device `bf16_to_nvfp4_vec16` / `bf16_to_mxfp8_vec32` quantizers, Blackwell `cublasLt` `NVFP4`/`MXFP8` GEMM, pure-register `nvfp4_w4a16_gemv_bf16_kernel` (`M=1`), Grouped Mega-MLP MoE fusion (1 shared + Top-8 routed → 1 GEMM pair, 9× fewer launches), and shared-input activation quant reuse across `qkv/z` and `q/k/v`.
- **Cache & Memory Access**: 128-bit `uint4` `__ldg` weight loads, contiguous row-major `scales_linear_ue4m3` (128 B/warp vs 512 B swizzle stride), branchless register E2M1/UE4M3 decode (no `__constant__` LUT serialization), streaming `SafetensorsArchive` (unpacked Qwen4-MoE streams only active experts, ~3 s load), `StateVersionedMemory` versioned 3D anchors, and `cublasLt` algo caching.
- **Inference Path**: Single-stream `CudaGraph` replay (`p50–p99` spread `0.01–0.03 ms`), Pareto mixed precision (Attention + MoE router + first/last 2 layers in `BF16`, MLP/experts in `NVFP4`/`MXFP8`), SM-count dispatch (`sm_count() >= 64` → W4A16 GEMV at `M=1`; Thor 20 SMs and `M >= 2` → `cuBLASLt` FP4 Tensor Cores), native DFlash block-diffusion speculation with shallow-drafter precision guard, and `GuardedSubgoalExecutor` with 300 ms watchdog / 50 Hz VLA handoff.

**Caveats**: Fast-RUA timings measure the **transformer backbone + `CudaGraph` only** and exclude the tokenizer, `lm_head`, and multi-step KV-cache text-generation loop. On Jetson Thor (20 SMs), W4A16 GEMV is slower than `cuBLASLt` FP4 (`181.8 ms` vs `68.4 ms` on 27B `NVFP4-Mix`), so it is automatically disabled there. DFlash gives limited gain on fine-grained MoE (`35B-A3B` has only ~3B active parameters, and 16-token parallel verification widens the active expert union).

## Status (`v0.2.1` — Phase 0 → Phase 3 + Streaming RAM, Blackwell `NVFP4` & Multi-Model `ModelRegistry`)

- **Phase 0–3 (`v0.1.0`, Done)**: Pure-Rust zero-dependency workspace, `CubeCL` Metal + `cudarc` NVRTC CUDA backends, `CudaGraphPool`, native Blackwell `FP8` & group-32 `MXFP8`, optional `ert-trt-sys` (TensorRT 10 + DLA), `ert-bus` zero-copy SHM ring, GRPO/PPO RL KL gate, real-weight `SmolVLA`, `GR00T N1.7-3B`, `π0.5`, `Cosmos-Policy-2B`, `Motubrain 2.0 Nano`, AR VLA (`OpenVLA-OFT`, `π0-FAST`), `ACT` fallback (`0.41 ms`), `DreamZero`, and co-located 50 Hz Thor soak (`+1.6%` p99 jitter).
- **`v0.2.0` (Done)**:
  - **Streaming `SafetensorsArchive` (`ert-paradigms`)**: Zero-dependency streaming header parser + per-tensor seek/read cuts steady-state Unified RAM Δ by **2.7×–31.5×** (`GR00T N1.7` `+477 MB`, `2.6×` smaller than TensorRT, `2.08× Perf/W`; `Motubrain 2.0 Nano` `+16.1 GB → +511 MB`).
  - **Native Blackwell 4-Bit `NVFP4` (`ert-tensor`)**: Hardware `CUDA_R_4F_E2M1` + `VEC16_UE4M3` swizzled block-scaled GEMM verified on `thor57` at **`2.25×`** faster than `BF16`.
  - **Boundary-Protected `MXFP8-Mixed` (`Motubrain 2.0 Nano`)**: Protects first/last 2 MoT Action Expert blocks in `BF16` (`76.26 ms`, `Cos 0.9992`, `SNR 28.01 dB`).
- **`v0.2.1` (Done)**:
  - **vLLM/SGLang-Style `ModelRegistry` & Declarative Config (`ert-paradigms`)**: Zero-dependency `config.json` auto-discovery across all 10 built-in embodied architectures (+ out-of-tree `register()`), runtime `--override key=val` (`ConfigOverrides`), prefix-aware `QuantPolicy` (`BF16`/`FP8`/`MXFP8`/`NVFP4` + boundary protection + ignore patterns), `WeightMap` (`prefix_renames` + `packed_modules`), and `embodiedrt models` / `embodiedrt resolve` CLI commands.
- **`rua` branch (Unreleased)**: Adds the 5th paradigm (`RobotUseAgent`: `Fast-RUA`, `Native-RUA-9B`, `OpenRUA-Hybrid`), `StateVersionedMemory`, `GuardedSubgoalExecutor`, `ert-cli rua` / `rua-sim`, real-weight CUDA engines for `Fast-RUA` 4B/9B/27B and `Qwen3.5`/`Qwen4` 35B-A3B MoE (Grouped Mega-MLP), native DFlash block-diffusion speculative decoding, SM-aware W4A16 `NVFP4` GEMV, and verified Thor / RTX 5090 / RTX PRO 6000 benchmarks. Details in [CHANGELOG.md](CHANGELOG.md).

## Future Roadmap (Post-v0.2.0)

- **RUA Track (`rua` branch, next)**
  - Wire a real tokenizer, `lm_head`, and multi-step KV-cache generation loop into `FastRuaQwen35Cuda` / `FastRuaMoe35BCuda` for end-to-end tool-call output.
  - Replace scalar E2M1 unpacking in W4A16 GEMV with Blackwell PTX `cvt.rn.f16x2.e2m1x2` + packed FP16 FMA.
  - Run same-machine, same-checkpoint comparisons against `vLLM` and `SGLang` on RTX PRO 6000 / RTX 5090.
  - Measure real DFlash acceptance rate τ on Fast-RUA traces (replacing the assumed τ = 6–8 projection).

- **`v0.2.x` · Full-Model `NVFP4` Quantized Adapters & Automated `MXFP8` Sensitivity Tuner**
  - Wire `linear_nvfp4_vec16` end-to-end into `GR00T N1.7-3B` (target `< 18 ms`) and `Cosmos-Policy-2B` (target `< 35 ms`) with `SNR ≥ 30 dB` boundary-layer protection.
  - Automated per-layer `MXFP8`/`NVFP4` sensitivity search for `π0.5` and `Motubrain 2.0 Nano`.
- **`v0.3` · `GR00T 2` Day-1 Real Weights, Live Zenoh/NITROS Bridge & Real-Robot Demos**
  - **NVIDIA `GR00T 2` Day-1 Support**: Bind official `GR00T 2` checkpoints on release day using the pre-built `Groot2Adapter` and publish Thor real-weight parity & latency benchmarks.
  - **Live Robot Transport & Hardware Demos**: End-to-end `zenoh` SHM + Isaac ROS NITROS zero-copy camera/joint-state integration and real-robot examples (LeRobot SO-100/101, ALOHA, Astribot S1, Unitree G1).
  - **Full Real-Weight Coverage for AR & 14B WAMs**: Add real-weight Thor benchmarks for `OpenVLA-OFT`, `π0-FAST` (speculative AR decoding), and `DreamZero` (14B Wan-DiT).
- **`v1.0` · Production Packaging & Continuous Hardware Parity CI**
  - Publish `crates.io` packages and prebuilt `pip install embodiedrt` wheels (`aarch64` Jetson Thor + `x86_64` CUDA + macOS Apple Silicon).
  - Continuous hardware-in-the-loop Jetson Thor + Apple Silicon CI gating every PR on `p99` latency, `SNR ≥ 30 dB`, GRPO/PPO `KL < 1e-3`, and `mJ/inference`.

### Long-Term Outlook

AMD Radeon on Linux and end-to-end Apple M-series GPU inference on native macOS Metal are [long-term goals](docs/ROADMAP.md#long-term-outlook), not near-term releases. No version or date is committed.
