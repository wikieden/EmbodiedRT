# EmbodiedRT System Architecture & Technical Design (v1.1)

> Requirements: [docs/PRD.md](PRD.md) · Engineering Specs: [docs/spec/README.md](spec/README.md) · Roadmap: [docs/ROADMAP.md](ROADMAP.md) · RFCs: [RFC-0001](../rfcs/0001-core-architecture.md) / [RFC-0002](../rfcs/0002-next-gen-embodied-multimodal-rua-engine.md) · Research: [2026 Landscape](research/2026-embodied-multimodal-rua-landscape.md)
> Verified Hardware Baselines (2026-12): Local `Apple M5 Max` (macOS `27.3` / `rustc 1.95.0`) + LAN `thor57` (`NVIDIA Jetson Thor` / `aarch64` / Driver `595.78` / CUDA `13.2.86` / `rustc 1.100.1` / 122 GiB unified memory).

---

## 1. Tech Stack: Pure-Rust Default + Hardware-Verified GPU Backends

| Layer | Technology & Version | Role & Hardware-Verified Rationale |
|---|---|---|
| **Core Runtime / Async RT** | Pure Rust (`std` + static lock-free ring buffers) | Zero GIL, zero GC, zero external dependencies in default build; compiles offline in seconds on macOS, Linux, and Jetson |
| **NVIDIA GPU Tier-1 Base** | `cudarc` `0.19.10` (Driver / `CudaStream` / `CudaGraph` / `CudaBlasLT` / NVRTC) | **Primary Jetson Thor production base**: owns the single `StaticMemoryPool` and `CUstream`; verified compiling cleanly in seconds on `thor57` (CUDA 13.2) with zero LLVM/CMake dependencies; drives NVRTC custom kernels, `CudaBlasLT` dense GEMMs, and full-ODE `CudaGraph` capture/replay |
| **macOS Local GPU Backend** | `CubeCL` `0.11.4` (`--features cubecl-wgpu` → Metal) | **Local Apple Silicon dev & parity backend**: verified green on M5 Max Metal for fused preprocessing, `RMSNorm`, and `LayerNorm` (`SNR ≥ 88.7–90+ dB`). Note: `cubecl-cuda 0.11.4` is excluded on Jetson Thor due to upstream `cubecl-llvm` / `pliron-llvm` link breakage on `aarch64` Linux |
| **Blackwell High-Perf Tier-2** | `NVIDIA/cuda-rust` (`cutile-rs 0.4` + `cuda-oxide 0.3` / `cute-rs`) | Optional acceleration track (`--features cutile`): Phase 2 on Jetson Thor (`rustc 1.100.1` + CUDA 13.2) for Tile FlashAttention / NVFP4 / `tcgen05`, sharing `CUstream` and `CUdeviceptr` with `cudarc` |
| **Optional Closed-Source Slot** | `--features tensorrt` (thin `ert-trt-sys` C ABI) | Opt-in Jetson on-chip DLA offload or prebuilt TensorRT `.engine` execution; default build has zero C++ dependencies |
| **Weights, Bus & Python** | `safetensors 0.8` · `zenoh 1.10` · `tonic 0.14` · `pyo3 0.30` / `maturin 1.16` | Zero-copy mmap weight loading, shared-memory zero-copy robot bus (Isaac ROS NITROS compatible), ~200-line thin Python API |

---

## 2. Acyclic Crate Dependency DAG

```text
                        ┌──────────────────────┐
                        │  ert-cli / ert-py    │  CLI (demo/audit/serve/bench) & thin PyO3 binding
                        └──────────┬───────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          ▼                        ▼                        ▼
┌──────────────────┐    ┌────────────────────┐    ┌────────────────────┐
│  ert-paradigms   │    │    ert-realtime    │    │  ert-orchestrator  │
│ AR/Flow/WAM/Edge │    │ AsyncRTC + Watchdog│    │ MPS / DLA / ExtNPU │
└────────┬─────────┘    └──────────┬─────────┘    └─────────┬──────────┘
         │                         │                        │
         ├──────────────┬──────────┴─────────┐              │
         ▼              ▼                    ▼              ▼
  ┌────────────┐  ┌───────────┐       ┌────────────┐  ┌───────────┐
  │   ert-kv   │  │ert-kernels│       │ ert-parity │  │  ert-bus  │
  │Paged/Radix │  │wgpu/NVRTC │       │ SNR/RL-KL  │  │Zenoh/gRPC │
  │Frozen/Roll │  │FP32-Norm  │       │ Whitelist  │  │  NITROS   │
  └─────┬──────┘  └─────┬─────┘       └────────────┘  └───────────┘
        └───────┬───────┘
                ▼
         ┌─────────────┐
         │ ert-tensor  │  StaticMemoryPool (0 runtime malloc) + cudarc CudaStream / CudaGraph
         └─────────────┘
```

---

## 3. Core Contracts & Execution Flow

### 3.1 Dual-Layer Zero-Allocation Kernel Contract
To prevent allocator or stream fragmentation across backends (which breaks zero-copy execution and `CudaGraph` capture), every kernel exposes two layers:
1. **Hot-Loop Zero-Allocation Core**:
   - CPU: `*_into(..., out: &mut [f32])` writing directly into `StaticMemoryPool` slices;
   - macOS Metal (`cubecl-wgpu`): `*_device(rt, in_handle, out_handle, ...)` reusing pre-allocated device handles;
   - Jetson Thor CUDA (`cuda-nvrtc`): `*_cuda(ctx, stream, in_view, out_view, ...)` operating directly on `ert-tensor` `CudaView` / `CudaViewMut` over the shared `CudaStream`, ready for `CudaGraph` capture.
2. **Convenience Wrappers**: Allocating wrappers reserved strictly for unit tests, CLI demos, and offline `audit`.

### 3.2 Static Memory Pool & Three-Stage Execution (Flow Action Expert)
1. **Startup**:
   - `StaticMemoryPool` / `CudaMemoryArena` allocates a single contiguous arena per bucket cap (on Jetson Thor's 122 GiB unified memory, camera inputs use Pinned/Mapped zero-copy ring slots to eliminate redundant H2D copies);
   - `FrozenKvWorkspace` pre-allocates `[0..prefix_len]` (read-only frozen VLM KV) and `[prefix_len..prefix_len+H]` (in-place overwritten action KV);
   - `cudarc::driver::CudaStream::begin_capture / end_capture` captures the full 4–10 step FP32 Flow ODE (`CudaBlasLT` GEMMs + NVRTC fused kernels) into a single bucketed `CudaGraph`.
2. **Hot Loop (50 Hz Async, Zero `malloc`)**:
   - Camera frames arrive via NITROS / Pinned Memory into `ert-kernels` fused preprocessing (Bilinear Resize `align_corners=false` + Normalize + `HWC → CHW`), landing directly in the ViT input slot;
   - `RadixPrefixCache` (128-bit content fingerprint) hits static instructions and reference images, running VLM Prefill only on the dynamic current frame into `FrozenKvWorkspace`;
   - `CudaGraph::launch(&stream)` executes the entire FP32 Euler ODE in a single CPU launch, producing an `[H, D]` multi-DoF action chunk;
   - `AsyncRtcQueue` (pre-allocated `[H_max, D]` ring buffer) skips $d$ expired steps and blends $M$ seam steps for $O(1)$ zero-allocation popping by the 50 Hz control thread.

### 3.3 Train–Infer Parity Gate Pipeline
1. **Shared Preprocessing Kernel**: CPU reference, macOS Metal (`cubecl-wgpu`), and Jetson Thor (`cuda-nvrtc`) implement identical bilinear coordinates and normalization; Python training reuses the same kernel via `ert-py`.
2. **Mandatory FP32/BF16 Protection**: `RMSNorm`, two-pass `LayerNorm`, `AdaRMSNorm`, `Softmax`, `RoPE`, MoE routers, and Flow ODE integration state remain locked to FP32/BF16 accumulation.
3. **Layer-Wise & RL Gates**: `ert-parity` enforces `SNR ≥ 30 dB` and `Cosine ≥ 0.999` (with zero-signal guard), plus RL same-weight `ratio ∈ [0.9, 1.15]` (per-step `KL < 1e-3`). Failing layers automatically fall back via `bf16_whitelist.json`.

### 3.4 Multi-Service Co-Location & Safety Watchdog (Jetson Thor + Isaac ROS + GR00T 2)
- **Single-Chip Isolation**: `ert-orchestrator` validates main-GPU CUDA MPS SM quotas (`sum ≤ 100%`, e.g., P0 GR00T 2 + cuVSLAM 60%, P1 nvblox 25%), offloads 2D safety detection to on-chip DLA via `ert-trt-sys`, and pins ASR/TTS to isolated CPU cores. Under overload, conversational VLMs offload to an external NPU over `< 1 MB/s` structured Zenoh messages.
- **Three-State Watchdog FSM**: Enforces $H \ge d + R + M$; `300 ms` primary heartbeat timeout transitions `CloudEdgeNormal → LocalFallback` (edge small policy), and falls back to `SafeDampedStop` (smooth damped deceleration, never abrupt zero-torque drop) if fallback also times out or the queue empties.

### 3.5 5th Paradigm: Robot-Use Agent (RUA, `rua` branch)
- **Hybrid VLM Planner + Guarded Executor + 50 Hz VLA Handoff**: `ert-orchestrator::default_thor_fast_rua_hybrid_plan()` co-locates a P1 `Fast-RUA` / `Native-RUA` VLM planner and 3D perception tool with a P0 `GuardedSubgoalExecutor` (`ert-realtime/src/rua_guard.rs`). Unchanged 3D scene anchors persist in `ert-kv::StateVersionedMemory` across turns; contact stalls, grasp slips, or empty grasps mark anchors dirty, return structured `ExecutionReceipt`s (`SafeDampedStop` + `requires_regrounding`), and optionally hand off fine-grained control to a 50 Hz VLA (`SmolVLA` / `GR00T N1.7`). The crate DAG invariant stays strictly downward.
- **Hardware-Aware `M=1` Decode Dispatch**: `CudaRuntime::sm_count()` routes 4-bit `NVFP4` linear ops by GPU SM count and batch size — discrete Blackwell GPUs (`sm_count() >= 64`: RTX 5090 `170 SMs`, RTX PRO 6000 `188 SMs`) run `nvfp4_w4a16_gemv_bf16_kernel` at `M=1` (faster and `+2.9 dB` higher SNR than W4A4), while edge Blackwell (`Jetson Thor`, `20 SMs`) and all `M >= 2` calls (DFlash 16-tok verify, prefill) use `cuBLASLt` FP4 Tensor Cores.
