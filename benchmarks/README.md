# EmbodiedRT Jetson Thor (`thor57`, CUDA 13.2) Public Benchmark Leaderboard

All measurements below were collected on **NVIDIA Jetson Thor** (`aarch64`, Blackwell `sm_110a`, CUDA `13.2`, 120W) using **real open-source checkpoints** (zero synthetic weights in the leaderboard below), with **numerical precision explicitly labeled** for every engine.

---

## 1. Flagship VLA & WAM Latency and Parity Leaderboard

| Model (Real Checkpoint) | **EmbodiedRT Pure Rust (Gate-Passing Best)** | **EmbodiedRT Pure Rust (`BF16`)** | **EmbodiedRT `--features tensorrt`** | **NVIDIA TensorRT `10.16.2` Standalone** | **PyTorch `2.11` Manual CUDAGraph (`BF16`)** | **PyTorch `2.11` Eager (`BF16`)** | **PyTorch `torch.compile`** |
|---|---|---|---|---|---|---|---|
| **SmolVLA 16L** (`lerobot/smolvla_base`, `H=50, ode=10`) | **`12.74 ms`** (`FP8-Mixed`, SNR `30.01 dB`, Cos `0.9995`) | **`18.48 ms`** (`BF16`, SNR `55.34 dB`) | `13.01 ms` (`FP16`, CudaGraph) | `12.75 ms` (`FP16`, 39s build) | `21.86 ms` (`BF16`) | `40.00 ms` (`BF16`) | Crashes (`sm_110a`) |
| **GR00T N1.7-3B 32L DiT** (`nvidia/GR00T-N1.7-3B`, `H=40, D=132, ode=4`) | **`25.35 ms`** / `p99 25.81 ms` (`FP8-E4M3`, SNR `38.27 dB`, Cos `0.9999`) | **`34.09 ms`** (`BF16`, SNR `58.10 dB`) | `29.64 ms` (`FP16`, CudaGraph) | `29.43 ms` (`FP16`, 66s build) | `35.05 ms` (`BF16`) | `50.22 ms` (`BF16`) | Crashes (`sm_110a`) |
| **π0.5 18L Gemma-300M** (`lerobot/pi05_base`, `H=50, D=32, ode=10`) | **`40.08–40.44 ms`** (`BF16`, SNR `37.54 dB`, Cos `0.9999`) | **`40.08–40.44 ms`** (`BF16`, SNR `37.54 dB`) | `56.61 ms` (`FP16`, CudaGraph) | `56.34 ms` (`FP16`, 44s build) | `45.17 ms` (`BF16`) | `61.48 ms` (`BF16`) | Crashes (`sm_110a`) |
| **Cosmos-Policy 28L DiT** (`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`, `S=64, T=32, ode=5`) | **`54.47 ms`** (`FP8-Mixed`, SNR `30.00 dB`, Cos `0.9995`, `18.4 Hz`) | **`79.78 ms`** (`BF16`, SNR `47.93 dB`, `12.5 Hz`) | — | — | `90.69 ms` (`BF16`) | `91.55 ms` (`BF16`) | Crashes (`sm_110a`) |
| **Motubrain 2.0 Nano 26L** (`GensPI/Motubrain2.0-Nano-Base`, `streams.1`, `H=32, D=55, ode=5`) | **`73.05 ms`** (`MXFP8-VEC32`, Cos `0.9990`, `13.7 Hz`) / **`87.67 ms`** (`BF16`, SNR `43.01 dB`) | **`87.67 ms`** (`BF16`, SNR `43.01 dB`, `11.4 Hz`) | — | — | `93.17 ms` (`BF16`) | `95.53 ms` (`BF16`) | Crashes (`sm_110a`) |

---

## 2. Real-Time Co-Location, Edge Fallback & RL Parity Gates (`thor57`)

- **Co-Located 50 Hz Soak (M3.2)**: 150 P0 `SmolVLA FP8-Mixed` ticks running concurrently with 44,209 P2 background GPU GEMMs on a second CUDA stream:
  - Isolated P0 `p99 = 14.34 ms` → Co-located P0 `p50 = 12.81 ms`, `p99 = 14.57 ms` (**`+1.6%` p99 jitter**, `< 10%` SLO).
  - `dropped_frames = 0`, `max_runtime_allocs = 0`, cross-chip NPU link `25.0 KB/s` (`< 1 MB/s`).
- **ACT Edge Fallback (M3.1b)**: 4-layer `D=512` `BF16 + CudaGraph`: **`p50 = 0.41 ms` / `p99 = 0.41 ms` (`2440 Hz`)**, well inside the `≤ 10 ms` `LocalFallback` watchdog budget.
- **GRPO/PPO Same-Weight RL Gate (M2.4, `sigma=1.0`)**:
  - Fused `BF16` vs Reference `BF16`: `SmolVLA` `r=1.0029, KL=5.70e-5` (**PASS**); `GR00T N1.7` `r=1.0022, KL=5.58e-5` (**PASS**).
  - `FP8` vs `BF16`: accurately blocked for on-policy RL rollouts (`exit=2`), preventing PPO clip collapse.

---

## 3. Reproducing on Jetson Thor

```bash
bash benchmarks/run_thor_suite.sh
```
