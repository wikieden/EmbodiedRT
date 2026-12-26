# EmbodiedRT Engineering Specifications (v1.0)

This directory defines the actionable engineering contracts for `EmbodiedRT` from Phase 1 MVP through Phase 3 v1.0. All Rust crates, GPU kernels, Python bindings, and acceptance benchmarks conform to these specifications. For next-generation EPDG / hybrid-state / grammar-aware speculative design, see [RFC-0002](../../rfcs/0002-next-gen-embodied-multimodal-rua-engine.md) and [2026 Landscape Research](../research/2026-embodied-multimodal-rua-landscape.md).

## Spec Index

| Document | Covered Crates | Scope |
|---|---|---|
| [01-memory-and-backend.md](01-memory-and-backend.md) | `ert-tensor` | Zero-allocation `StaticMemoryPool`, Thor 122 GiB unified-memory zero-copy camera ring, `CudaStream` / `CudaGraph` capture contract, Cargo feature matrix |
| [02-kernels-and-parity.md](02-kernels-and-parity.md) | `ert-kernels`, `ert-parity` | Dual-layer zero-allocation kernel contract, exact math for preproc / Norm / RoPE / SDPA, FP32 precision protection table, `bf16_whitelist.json`, and RL KL gate |
| [03-kv-and-paradigms.md](03-kv-and-paradigms.md) | `ert-kv`, `ert-paradigms` | Five KV memory layouts (Paged / Radix / Frozen / Rolling / StateVersioned), three-stage policy trait, `SmolVLA` / `π0` MVP weight & execution spec, AR / WAM / Edge / RUA (`Fast-RUA`, DFlash, Grouped MoE) paradigms |
| [04-realtime-orchestrator-bus.md](04-realtime-orchestrator-bus.md) | `ert-realtime`, `ert-orchestrator`, `ert-bus`, `ert-py` | `[H_max, D]` multi-DoF zero-allocation ring RTC queue, three-state watchdog damped stop, MPS / DLA / external-NPU scheduling, Zenoh / NITROS, PyO3 API, and dual-hardware verification |
| [05-optimizer-and-adapters.md](05-optimizer-and-adapters.md) | `ert-paradigms`, `ert-cli` | Five startup-time optimizer passes (stage-split, precision auto-quant, static arena planner, `CudaGraph` & DiT-cache, backend dispatch), declarative `ModelAdapter` contract, and zero-alloc `TelemetryRing` |

## Cross-Cutting Hard Invariants

1. **Zero-Allocation Hot Loop**: Once the 50 Hz closed loop starts, `malloc`, `cudaMalloc`, `Vec` growth, and `HashMap` insertions on the hot path are strictly `0`.
2. **Single-Stream CUDA Ownership**: On NVIDIA CUDA, `ert-tensor` (`cudarc 0.19.10`) owns the single `CudaMemoryArena` and `CudaStream`; all custom kernels and `CudaBlasLT` share that stream so the ODE loop captures cleanly into one `CudaGraph`.
3. **Train–Infer Parity Gate**: Every kernel, quantization, or backend change must pass `ert-parity` gates (layer-wise `SNR ≥ 30 dB`, `Cosine ≥ 0.999`; RL same-weight `ratio ∈ [0.9, 1.15]`, `KL < 1e-3`).
4. **Explicit Hardware Verification Split**: Apple Silicon (Metal/CPU) verification and Jetson Thor (`thor57`, CUDA 13.2, `aarch64`) verification are tracked independently and never inferred from each other.
