# RFC-0001: EmbodiedRT Core Architecture

- **Status**: Draft (Phase 0 Implemented)
- **Date**: 2026-12-18

## 1. Motivation

Existing inference stacks optimize for different constraints than physical robots:
1. `vLLM` / `SGLang` optimize multi-request cloud throughput (`tokens/s`), lacking native GPU camera preprocessing, frozen-KV multi-step Flow ODE execution, and 50 Hz async RTC queues.
2. `TensorRT` excels at static single-graph execution, but lacks Radix prefix reuse, multi-paradigm scheduling, and automated RL train–infer parity gates.
3. `LeRobot` accelerates research iteration, but suffers from Python GIL / GC p99 latency spikes and multi-process CUDA Context memory bloat when co-located with Isaac ROS and ASR/TTS.

## 2. Six Core Subsystems

1. **Zero-Copy Sensing & Unified Preproc (`ert-kernels`)**: Train and inference execute the exact same GPU preprocessing kernel (`uint8` → normalized tensor), eliminating PIL-vs-GPU accuracy drift.
2. **Heterogeneous Three-Stage Graph & KV Scheduler (`ert-kv`, `ert-paradigms`)**: Decouples `Encoder` → `Backbone (Radix Prefix Cache / Frozen KV / Rolling KV)` → `ActionHead (4-step ODE / Speculative AR)`.
3. **Precision Governance & Parity Gate (`ert-parity`)**: Enforces FP32 accumulators on `RMSNorm / Softmax / RoPE / ODE` and blocks deployment whenever layer-wise `SNR < 30 dB` or RL `ratio > 1.20`.
4. **Deterministic HAL & Multi-Service Orchestrator (`ert-tensor`, `ert-orchestrator`)**: Pre-allocated `StaticMemoryPool` (0 runtime `malloc`), CUDA MPS P0–P2 quotas, on-chip DLA/VIC offload, and external NPU domain separation (`< 1 MB/s` cross-chip structured bus).
5. **Async RTC Queue & Safety Watchdog (`ert-realtime`)**: Enforces $H \ge d + R + M$, skips expired $d$ steps, smooths seams via $M$-step blending / RTC, and fails over to local fallback or damped stop after `300 ms` heartbeat timeout.
6. **Rust-First Core & Thin Bindings (`ert-cli`, future `ert-bus` / `ert-py`)**: Single `cargo build` workspace with native Rust `zenoh` bus and optional `cutile-rs` / `CubeCL` / `trt-sys` backends.
