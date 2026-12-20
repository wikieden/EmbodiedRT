# EmbodiedRT

> **General-Purpose Rust-First Embodied Inference Framework, Deterministic Runtime & Optimizer (VLA / WAM / GR00T / Motus 2.0)**

**Positioning — General-Purpose Embodied Framework / Runtime / Optimizer, NOT another GEMM wheel:**
- **What `EmbodiedRT` IS**: A general-purpose, model-agnostic **embodied inference framework, deterministic runtime, and graph/kernel/precision optimizer** (zero-copy vision/tactile/KV/action-loop orchestrator, multi-service GPU+NPU scheduler, 50 Hz RTC action executor + watchdog, and train–infer parity gate) with reference adapters for the latest open-source VLAs (`SmolVLA`, `π0.5`, `OpenVLA-OFT`), WAMs (`Motus 2.0`, `DreamZero`), NVIDIA `GR00T N1.7`, and day-one readiness for upcoming `GR00T 2`.
- **What `EmbodiedRT` is NOT**: We do **not** compete head-on with `TensorRT`, `FlashInfer`, `cuBLAS`, or `ONNX Runtime` by rewriting general-purpose graph compilers or GEMM libraries from scratch. Instead, `EmbodiedRT` treats them (plus NVIDIA `cutile-rs` / `CubeCL`) as **pluggable execution backends**, while owning the embodied-native runtime layer that none of them provide.

`EmbodiedRT` bridges the gap between cloud LLM serving engines (`vLLM` / `SGLang`), static single-graph compilers (`TensorRT`), and Python research stacks (`LeRobot`):

- **Deterministic First (Zero-GIL, Zero-GC, Zero-Malloc)**: Rust core runtime + static memory pool + CUDA Graph replay pool for rock-solid p99 control loops (20–50 Hz).
- **Parity by Construction**: Unified train–infer preprocessing kernel + built-in layer-wise SNR (`> 30 dB`) and RL `Train–Infer KL` parity gates.
- **Four Model Paradigms, One Runtime**: Native plugins for **AR / Thinking VLA**, **VLM + Flow Action Experts (π0 / GR00T)**, **Video World Action Models (WAM)**, and **Edge Small Policies (SmolVLA / ACT / VLA-JEPA)**.
- **Heterogeneous Native**: Single-chip multi-service scheduling (CUDA MPS + Isaac ROS NITROS + Jetson DLA/VIC) and multi-chip offload (GPU + external NPU).
- **Modern Rust GPU Stack**: Designed for NVIDIA official **CUDA Rust** (`cutile-rs` + `cuda-oxide`), **CubeCL** (Mac Metal + Linux CUDA), and **cudarc**, with an optional thin `trt-sys` feature flag for TensorRT / DLA.

## Workspace Architecture

```text
EmbodiedRT/
├── Cargo.toml                    # Single Rust Workspace (zero CMake!)
├── rfcs/0001-core-architecture.md
└── crates/
    ├── ert-tensor/               # Zero-malloc StaticMemoryPool & static tensor views
    ├── ert-kernels/              # Unified train-infer preproc, FP32-acc RMSNorm (cutile-rs/CubeCL ready)
    ├── ert-kv/                   # PagedBlockTable, RadixPrefixCache, FrozenKvWorkspace, RollingKvWindow
    ├── ert-parity/               # Layer-wise SNR / Cosine & RL Train-Infer KL parity gate
    ├── ert-realtime/             # 50 Hz AsyncRtcQueue, H >= d + R + M budget, 300 ms watchdog FSM
    ├── ert-orchestrator/         # P0-P2 priority scheduler, CUDA MPS quotas, DLA / NPU offload planner
    ├── ert-paradigms/            # AR VLA, Flow Action Expert, WAM, Edge Small Policy executors
    └── ert-cli/                  # `embodiedrt` CLI (demo / audit / plan)
```

## Documentation & Specs

- **Product Requirements (PRD)**: [docs/PRD.md](docs/PRD.md)
- **System Architecture**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Engineering Specs (Per-Crate Contracts)**: [docs/spec/README.md](docs/spec/README.md)
- **Phase 0 → Phase 3 Roadmap**: [docs/ROADMAP.md](docs/ROADMAP.md)
- **Core RFC**: [rfcs/0001-core-architecture.md](rfcs/0001-core-architecture.md)

## Quickstart (Runs Offline on Mac / Linux)

```bash
cargo test --workspace
cargo run -p ert-cli -- demo
cargo run -p ert-cli -- audit
cargo run -p ert-cli -- plan
cargo run -p ert-cli -- soak 200
```

## Jetson Thor (`sm_110a`, CUDA 13.2) Real-Weight Benchmarks

See [benchmarks/README.md](benchmarks/README.md) for the complete precision-labeled 5-model leaderboard (`SmolVLA`, `GR00T N1.7-3B`, `π0.5`, `Cosmos-Policy-2B`, `Motubrain 2.0 Nano`) vs. NVIDIA TensorRT `10.16.2` and PyTorch `2.11`, co-located 50 Hz soak (`+1.6%` p99 jitter), and GRPO/PPO RL parity gate results.

## Status (Phase 0 → Phase 3 Complete)

- **Phase 0–1 (Done)**: Pure-Rust zero-dependency workspace, `CubeCL` Metal + `cudarc` NVRTC CUDA backends, `CudaGraphPool`, and real-weight `SmolVLA`, `GR00T N1.7-3B`, `π0.5` + GIL-free `ert-py`.
- **Phase 2 (Done)**: Native Blackwell `cublasLt` FP8, optional `ert-trt-sys` (TensorRT 10 + DLA), `ert-bus` zero-copy SHM ring, GRPO/PPO RL KL gate (`ert-parity`), and real-weight P1 WAMs (`Cosmos-Policy-2B`, `Motubrain 2.0 Nano`, plus `GR00T 2` Day-1 reserve).
- **Phase 3 (Done)**: Native Blackwell group-32 `MXFP8` (`VEC32_UE8M0`), AR VLA (`OpenVLA-OFT`, `π0-FAST`), `ACT` Edge Fallback (`0.41 ms`), `DreamZero`, co-located 50 Hz Thor soak, and `v1.0.0` release suite (`benchmarks/`, `docker/`, `examples/`, CI).
