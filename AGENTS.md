# EmbodiedRT — Agent Guide

Rust-first deterministic inference engine for embodied AI (VLA, Flow Action Experts, WAM, edge policies), targeting zero-allocation 20–50 Hz control loops and train–infer parity. Workspace edition: Rust 2024 (`Cargo.toml`).

## Context Pointers

Read only the doc matching your branch:

- **SLOs, acceptance criteria, or feature scope** → `docs/PRD.md`
- **Crate layering, GPU stack (`CubeCL` / `cudarc` / `cutile-rs`), or three-stage execution flow** → `docs/ARCHITECTURE.md`
- **Detailed per-crate engineering contracts (memory pool, kernels, parity, KV, paradigms, RTC, bus, PyO3)** → `docs/spec/README.md`
- **Milestone planning, next Phase 1–3 deliverable, or MVP status** → `docs/ROADMAP.md`
- **Subsystem motivation and design rationale** → `rfcs/0001-core-architecture.md`
- **Deep numerical derivations, 6 precision badcases, or multi-service placement** → `/Users/wiki/Documents/GitHub/AIResearching/inference-engines/notes/lessons/`
- **Rust-CUDA ecosystem capability boundaries (`cutile-rs` / `cuda-oxide` / `CubeCL` / `cudarc`)** → `/Users/wiki/Documents/GitHub/AIResearching/cuda-programming/notes/01-rust-ecosystem.md` and `03-rust-vs-cpp.md`

## Architectural Invariants

### Crate Layering (Acyclic DAG)
Keep dependencies strictly downward — lower crates never depend on upper ones:
1. Foundation: `ert-tensor`
2. Core primitives: `ert-kernels`, `ert-kv`, `ert-parity` (and future `ert-bus`)
3. Execution & scheduling: `ert-paradigms`, `ert-realtime`, `ert-orchestrator`
4. Entrypoints: `ert-cli` (and future `ert-py`)

Add new model families as isolated modules or plugin crates under `ert-paradigms`, keeping `ert-realtime`, `ert-kv`, and `ert-orchestrator` paradigm-agnostic.

### Deterministic Hot Loop
- Pre-allocate runtime buffers in `ert-tensor::StaticMemoryPool` (or pre-sized workspaces like `FrozenKvWorkspace`) at startup so the 50 Hz inference and control loop executes with zero heap or device allocations.
- Enforce the async horizon invariant $H \ge d + R + M$ and the `300 ms` watchdog failover path (`CloudEdgeNormal ↔ LocalFallback → SafeDampedStop`) in `ert-realtime`.

### Parity & Numerical Precision
- Keep train and inference image preprocessing on the single shared kernel in `ert-kernels` (zero pixel diff).
- Keep `RMSNorm`, `LayerNorm`, `Softmax`, `RoPE`, MoE routers, and Flow ODE integration state in FP32/BF16 accumulation.
- Any kernel, quantization, or backend change must pass `ert-parity` gates: layer-wise `SNR ≥ 30 dB`, `Cosine ≥ 0.999`, and RL sequence importance ratio `∈ [0.9, 1.15]` (per-step `KL < 1e-3`).

### Pure-Rust Default & Cross-Platform GPU
- Keep `cargo test --workspace` green offline on macOS (without CUDA) and Linux/Jetson.
- Gate GPU and closed-source backends behind Cargo feature flags (`cubecl-wgpu` for macOS Metal, `cuda-nvrtc` via `cudarc` for NVIDIA/Jetson Thor CUDA, `cutile` for Blackwell dense kernels, `tensorrt` for optional `ert-trt-sys`); the default build stays pure Rust with zero CMake, LLVM, or C++ toolchain requirement.
- Keep NVIDIA CUDA execution on a single shared `cudarc` `CudaStream` + `StaticMemoryPool` so kernels and `CudaBlasLT` capture cleanly into one `CudaGraph` (avoid `cubecl-cuda 0.11.4` on `aarch64` Linux due to upstream `pliron-llvm` link breakage).
- Distinguish Apple Silicon (Metal/CPU) verification from Jetson Thor (`thor57`, CUDA 13.2) verification; never infer one passed from the other.

## Verification

Before reporting a task done, run and confirm green:

```bash
cargo test --workspace
cargo run -p ert-cli -- demo
cargo run -p ert-cli -- audit
cargo run -p ert-cli -- plan
```

When adding a new kernel, KV policy, or paradigm, include unit tests covering both the nominal path and the failure/boundary condition (e.g., parity drift rejection, cache miss vs. hit, watchdog timeout, or pool exhaustion).

## Release Notes & Changelog Standard

Every version entry in `CHANGELOG.md` and every GitHub Release note MUST explicitly explain for each optimization or architectural change:
1. **Why**: The concrete bottleneck, failure mode, or hardware constraint that motivated the change.
2. **Principle & Design Rationale**: How the optimization works at the numerical/systems level and why the chosen trade-off beats alternatives.
3. **Verified Evidence**: Measured before/after numbers with explicit precision labels (`BF16`, `FP8-E4M3`, `MXFP8-VEC32`, `NVFP4-VEC16`) and hardware platform (`macOS` vs. `thor57` CUDA 13.2).
