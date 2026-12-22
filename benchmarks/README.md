# EmbodiedRT Jetson Thor (`thor57`, CUDA 13.2) Public Benchmark Leaderboard

All measurements below were collected on **NVIDIA Jetson Thor** (`aarch64`, Blackwell `sm_110a`, CUDA `13.2`, 120W) using **real open-source checkpoints** (zero synthetic weights), with **numerical precision explicitly labeled** for every engine and hardware telemetry sampled live via `tegrastats` + `nvidia-smi` ([profile_thor_telemetry.py](profile_thor_telemetry.py)).

---

## 1. Latency & Train–Infer Parity Leaderboard (5 Real Open-Source Models)

| Model (Real Checkpoint) | **EmbodiedRT Pure Rust (Gate-Passing Best)** | **EmbodiedRT Pure Rust (`BF16`)** | **EmbodiedRT `--features tensorrt`** | **NVIDIA TensorRT `10.16.2` Standalone** | **PyTorch `2.11` Manual CUDAGraph (`BF16`)** | **PyTorch `2.11` Eager (`BF16`)** | **PyTorch `torch.compile`** |
|---|---|---|---|---|---|---|---|
| **SmolVLA 16L** (`lerobot/smolvla_base`, `H=50, ode=10`) | **`12.74 ms`** (`FP8-Mixed`, SNR `30.01 dB`, Cos `0.9995`) | **`18.48 ms`** (`BF16`, SNR `55.34 dB`) | `13.01 ms` (`FP16`, CudaGraph) | `12.75 ms` (`FP16`, 39s build) | `21.86 ms` (`BF16`) | `40.00 ms` (`BF16`) | Crashes (`sm_110a`) |
| **GR00T N1.7-3B 32L DiT** (`nvidia/GR00T-N1.7-3B`, `H=40, D=132, ode=4`) | **`25.35 ms`** / `p99 25.81 ms` (`FP8-E4M3`, SNR `38.27 dB`, Cos `0.9999`) | **`34.09 ms`** (`BF16`, SNR `58.10 dB`) | `29.64 ms` (`FP16`, CudaGraph) | `29.43 ms` (`FP16`, 66s build) | `35.05 ms` (`BF16`) | `50.22 ms` (`BF16`) | Crashes (`sm_110a`) |
| **π0.5 18L Gemma-300M** (`lerobot/pi05_base`, `H=50, D=32, ode=10`) | **`40.08–40.44 ms`** (`BF16`, SNR `37.54 dB`, Cos `0.9999`) | **`40.08–40.44 ms`** (`BF16`, SNR `37.54 dB`) | `56.61 ms` (`FP16`, CudaGraph) | `56.34 ms` (`FP16`, 44s build) | `45.17 ms` (`BF16`) | `61.48 ms` (`BF16`) | Crashes (`sm_110a`) |
| **Cosmos-Policy 28L DiT** (`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`, `S=64, T=32, ode=5`) | **`54.47 ms`** (`FP8-Mixed`, SNR `30.00 dB`, Cos `0.9995`, `18.4 Hz`) | **`79.78 ms`** (`BF16`, SNR `47.93 dB`, `12.5 Hz`) | — | — | `90.69 ms` (`BF16`) | `91.55 ms` (`BF16`) | Crashes (`sm_110a`) |
| **Motubrain 2.0 Nano 26L** (`GensPI/Motubrain2.0-Nano-Base`, `streams.1`, `H=32, D=55, ode=5`) | **`73.05 ms`** (`MXFP8-VEC32`, Cos `0.9990`, `13.7 Hz`) / **`87.67 ms`** (`BF16`, SNR `43.01 dB`) | **`87.67 ms`** (`BF16`, SNR `43.01 dB`, `11.4 Hz`) | — | — | `93.17 ms` (`BF16`) | `95.53 ms` (`BF16`) | Crashes (`sm_110a`) |

---

## 2. Hardware Resource & Power Telemetry (`tegrastats` + `nvidia-smi` on `thor57`)

Idle baseline on `thor57`: `RAM ≈ 14.5 GB / 125.7 GB`, `VDD_GPU ≈ 2.0 W`, `VIN ≈ 20.1 W`.
**Energy per inference** = `VIN (W) × p50 (ms)` in millijoules (`mJ`).
**Perf / Watt (`Hz/W`)** = `(1000 / p50_ms) / VIN (W)` (control-loop Hz per Watt of total board power; higher is better).

| Engine & Model | Precision | `p50` | CPU Avg (1-Core Peak) | GPU Util | Unified RAM Δ (`v0.2` Streaming) | `VDD_GPU` | `VDD_CPU_SOC` | Total Board `VIN` | **Energy / Infer** | **Perf / Watt (`Hz/W`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EmbodiedRT SmolVLA 16L** | `FP8-Mixed` | **`12.74 ms`** | `2.5%` (`56%`) | `56.4%` | **`+518 MB`** (`-2.7×`) | **`15.4 W`** | `9.2 W` | **`41.6 W`** | **`530 mJ`** (**-32%**) | **`1.89 Hz/W`** (**1.47×**) |
| **TensorRT 10.16.2 SmolVLA 16L** | `FP16` | `12.75 ms` | `1.4%` (`53%`) | `95.7%` | `+225 MB` | `24.4 W` | `13.6 W` | `61.0 W` | `778 mJ` | `1.29 Hz/W` |
| **EmbodiedRT GR00T N1.7 32L** | `FP8-E4M3` | **`25.35 ms`** | `4.8%` (`100%`) | `49.7%` | **`+477 MB`** (`-14.7×`, `2.6×` < TRT) | **`10.6 W`** | `9.1 W` | **`39.3 W`** | **`996 mJ`** (**-52%**) | **`1.00 Hz/W`** (**2.08×**) |
| **EmbodiedRT GR00T N1.7 32L** | `BF16` | `34.09 ms` | `4.4%` (`100%`) | `73.0%` | `+7,034 MB` (`v0.1`) | `12.5 W` | `12.4 W` | `48.3 W` | `1,647 mJ` | `0.61 Hz/W` (**1.27×**) |
| **TensorRT 10.16.2 GR00T N1.7 32L** | `FP16` | `29.43 ms` | `2.7%` (`100%`) | `86.4%` | `+1,243 MB` | `28.1 W` | `16.7 W` | `70.2 W` | `2,066 mJ` | `0.48 Hz/W` |
| **EmbodiedRT π0.5 18L** | `BF16` | **`40.08 ms`** | `4.3%` (`100%`) | `61.0%` | **`+662 MB`** (`-3.4×`) | **`14.0 W`** | `11.7 W` | **`48.7 W`** | **`1,952 mJ`** (**-34%**) | **`0.51 Hz/W`** (**1.50×**) |
| **TensorRT 10.16.2 π0.5 18L** | `FP16` | `56.34 ms` | `1.3%` (`46%`) | `89.4%` | `+235 MB` | `21.3 W` | `11.7 W` | `52.7 W` | `2,969 mJ` | `0.34 Hz/W` |
| **PyTorch 2.11 π0.5 18L** | `BF16` Eager | `61.48 ms` | `10.0%` (`100%`) | **`3.3%`** | `+2,787 MB` | `6.6 W` | `9.1 W` | `29.4 W` | `1,808 mJ` (starved) | `0.55 Hz/W` (misses 20 Hz) |
| **EmbodiedRT Cosmos-Policy 28L** | `FP8-Mixed` | **`54.47 ms`** | `4.0%` (`100%`) | `85.9%` | **`+471 MB`** (`-8.5×`) | `17.2 W` | `12.1 W` | `55.3 W` | `3,012 mJ` | **`0.33 Hz/W`** |
| **EmbodiedRT Motubrain 2.0 Nano 26L** | `MXFP8-Mix` | **`76.26 ms`** | `3.7%` (`100%`) | `88.1%` | **`+511 MB`** (`-31.5×`) | `18.9 W` | `15.5 W` | `64.4 W` | `4,911 mJ` | **`0.20 Hz/W`** |

> **Note on `v0.2.0` Streaming `SafetensorsArchive` & Blackwell `NVFP4`**:
> - Streaming per-tensor file seek/read (`ert-paradigms/src/weights.rs`) eliminated multi-GB host mmap residency across all 5 checkpoints (`GR00T N1.7` `+7,015 MB → +477 MB`, `2.6×` smaller than TensorRT; `Motubrain 2.0 Nano` `+16,073 MB → +511 MB`, `31.5×` lower).
> - Native Blackwell 4-bit **`NVFP4` (`CUDA_R_4F_E2M1`, `VEC16_UE4M3`)** GEMM in `ert-tensor` (`linear_nvfp4_vec16`) is verified on `thor57` at **`2.25×`** speedup over `BF16` (`1.00 ms` vs `2.25 ms` across 128 `[64, 1536]×[6144, 1536]^T` GEMMs).

---

## 3. Root-Cause Bottleneck Analysis per Engine

### A. PyTorch 2.11 (`BF16` Eager / `torch.compile`) — **Host Dispatch & Compiler Bottleneck**
1. **CPU-Bound Kernel Launch Starvation**: At robotic batch size `B=1, H=40–50`, each transformer op takes only `5–25 µs` on Blackwell, while Python Eager + GIL dispatch takes `30–60 µs`. As `tegrastats` proves on `π0.5`, **1 CPU core is pinned at `100%` while GPU utilization collapses to `3.3%`**.
2. **`torch.compile` Broken on Blackwell `sm_110a`**: `torch.compile(mode="reduce-overhead")` crashes on Jetson Thor (`ptxas-blackwell fatal: Value 'sm_110a' is not defined` / `InductorError`). Even manual `torch.cuda.CUDAGraph` still trails `EmbodiedRT BF16` by `6–18%` across all 5 models due to unfused `Add+Norm`, un-constant-folded `AdaRMSNorm`, and extra QKV transpose kernels.

### B. NVIDIA TensorRT `10.16.2` (`FP16`) — **Power/Memory-Bandwidth & Static-Graph Rigidity**
1. **1.5×–1.6× Higher GPU Power (`21–28 W` vs `11–14 W`) & 33%–46% Higher Energy/Step**: TensorRT's `FP16` kernels read **2× more weight bytes** from LPDDR5X than `EmbodiedRT`'s `FP8-E4M3` / `MXFP8` path and sustain higher SM/memory controller power (`VIN 61–70 W` vs `41–47 W`).
2. **Static Graph Cannot Fold Embodied ODE Loops (`π0.5` `56.34 ms` vs `40.08 ms`)**: `trtexec` executes 10 separate 1-step ODE invocations without compile-time constant folding of per-step `AdaRMSNorm` time MLPs or cross-step frozen VLM KV layout optimization, costing `+16 ms` on `π0.5`.
3. **40–66s Offline Engine Build & Zero Parity Gate**: Any model or horizon change requires a 40–66 second ONNX → TRT rebuild, and TensorRT provides no built-in layer-wise `SNR ≥ 30 dB` or GRPO/PPO `KL < 1e-3` gate.

### C. EmbodiedRT Pure Rust — **Remaining Optimization Headroom (Honest Self-Audit)**
1. **Memory-Bandwidth-Bound Regime (`M = 16–64`)**: At `B=1, H=40`, `GR00T N1.7 FP8` sits at **`GPU 53.3%` / `VDD_GPU 11.1 W`** — performance is bounded by LPDDR5X weight reads rather than Tensor Core FLOPs. Moving from `FP8` (8-bit) to **Blackwell `NVFP4` (`VEC16_UE4M3`, 4-bit)** will halve memory traffic again and push `GR00T N1.7` under `~16 ms`.
2. **Mmap Page-Cache Footprint on Multi-Stream Checkpoints**: Keeping unused VLM / Video stream pages resident in OS page cache inflates `RAM Δ` (`+7.0 GB` on `GR00T N1.7`, `+16.1 GB` on `Motubrain 2.0 Nano`). Issuing `posix_madvise(MADV_DONTNEED)` immediately after GPU weight upload will drop steady-state RAM footprint by **3–5×** to match TensorRT.
3. **Outlier-Sensitive Architectures (`π0.5` & `Motubrain 2.0 Nano`)**: Per-tensor FP8 drops `π0.5` to `17.25 dB` (180-block Lipschitz amplification) and `Motubrain 2.0 Nano` to `27.37 dB` (`ReGLU` outliers). Native Blackwell `MXFP8 VEC32_UE8M0` (already verified at `32.92 dB` per-layer and `73.05 ms` on `Motubrain 2.0 Nano`) combined with boundary-layer BF16 whitelisting is the cleanest path to `SNR ≥ 30 dB` at low precision.

---

## 4. EmbodiedRT Async RTC vs. Hugging Face LeRobot Async Inference (`thor57`)

Hugging Face **LeRobot Async Inference** (`PolicyServer ↔ RobotClient`) decouples observation capture from policy inference via a Python gRPC/pickle client-server loop backed by **PyTorch `BF16` Eager**. Below is a side-by-side comparison measured on `thor57` (same-host `480×640×3` RGB → `224×224`, `SmolVLA 16L` & `π0.5 18L`):

| Dimension | **EmbodiedRT Pure-Rust Async RTC** | **LeRobot Async (`PolicyServer ↔ RobotClient`)** | Delta / Impact |
|---|---|---|---|
| **Same-Host Transport + RGB Preproc** (`480×640→224×224`) | **`0.05 ms`** (`p99 0.06 ms`, zero-copy `ShmCameraRing` + NVRTC GPU preproc) | `2.01 ms` (`p99 2.90 ms`, localhost TCP/pickle + PyTorch CPU resize/H2D) | **38× faster**, zero serialization copies |
| **`SmolVLA 16L` Async Step RTT** | **`12.79 ms`** (`FP8-Mixed`) / **`18.53 ms`** (`BF16`) | `~42.0 ms` (`BF16` PyTorch Eager + 2.01 ms RPC/preproc) | **3.28× faster** (`FP8-Mixed`) / **2.27× faster** (`BF16`) |
| **`π0.5 18L` Async Step RTT** | **`40.13 ms`** (`BF16`, SNR `37.54 dB`) | `~63.5 ms` (`BF16` PyTorch Eager + 2.01 ms RPC/preproc) | **1.58× faster** (same `BF16` precision) |
| **Control-Loop Runtime** | Pure Rust, zero GIL, zero GC, zero runtime malloc (`+1.6%` p99 jitter under P2 GPU load) | Python `threading.Thread` + `Queue` (subject to Python GIL/GC stalls; `π0.5` GPU util `3.3%`) | Deterministic 50 Hz hard real-time |
| **Failover & Horizon Safety** | Formal `H >= d + R + M` check + `300 ms` watchdog (`LocalFallback` `0.41 ms ACT` → `SafeDampedStop`) | Queue-length threshold (`chunk_size_threshold`), no local fallback policy or damped-stop FSM | Safe degradation on stall/disconnect |
| **Train–Infer & RL Parity Gate** | Shared GPU preproc kernel + `SNR ≥ 30 dB` + GRPO/PPO `KL < 1e-3` gate | None built-in | Blocks silent quantization/preproc drift |

---

## 5. Real-Time Co-Location, Edge Fallback & RL Parity Gates (`thor57`)

- **Co-Located 50 Hz Soak (M3.2)**: 150 P0 `SmolVLA FP8-Mixed` ticks running concurrently with 44,209 P2 background GPU GEMMs on a second CUDA stream:
  - Isolated P0 `p99 = 14.34 ms` → Co-located P0 `p50 = 12.81 ms`, `p99 = 14.57 ms` (**`+1.6%` p99 jitter**, `< 10%` SLO).
  - `dropped_frames = 0`, `max_runtime_allocs = 0`, cross-chip NPU link `25.0 KB/s` (`< 1 MB/s`).
- **ACT Edge Fallback (M3.1b)**: 4-layer `D=512` `BF16 + CudaGraph`: **`p50 = 0.41 ms` / `p99 = 0.41 ms` (`2440 Hz`)**, 24× faster than the `≤ 10 ms` `LocalFallback` watchdog budget.
- **GRPO/PPO Same-Weight RL Gate (M2.4, `sigma=1.0`)**:
  - Fused `BF16` vs Reference `BF16`: `SmolVLA` `r=1.0029, KL=5.70e-5` (**PASS**); `GR00T N1.7` `r=1.0022, KL=5.58e-5` (**PASS**).
  - `FP8` vs `BF16`: accurately blocked for on-policy RL rollouts (`exit=2`), preventing PPO clip collapse.

---

## 5. Reproducing on Jetson Thor

```bash
# Full latency + parity suite
bash benchmarks/run_thor_suite.sh

# Live hardware telemetry (CPU%, GPU%, Unified RAM, VDD_GPU, VIN power)
python3 benchmarks/profile_thor_telemetry.py
```
