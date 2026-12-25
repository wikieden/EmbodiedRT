# EmbodiedRT Product Requirements Document (PRD v1.0)

> Positioning: **General-Purpose Rust-First Embodied Inference Framework, Deterministic Runtime & Optimizer**
> Target Repository: `EmbodiedRT` (License: Apache-2.0)
> Purpose: Provide a unified, model-agnostic embodied inference framework, deterministic 20–50 Hz runtime, and graph/kernel/precision optimizer — validated against the latest open-source VLAs, WAMs, NVIDIA `GR00T N1.7`, and day-one ready for upcoming `GR00T 2`.

---

## 1. Background & Pain Points

Deploying embodied AI models (VLA / WAM / multimodal robotics) from research to real-robot production exposes three fundamental gaps in existing inference stacks:

1. **Cloud LLM Serving Engines (`vLLM` / `SGLang`) Misalign with Robotics**: Optimized for multi-request cloud throughput (`tokens/s`), lacking native GPU zero-copy camera preprocessing, frozen-KV + multi-step Flow ODE single-CUDA-Graph execution, and 50 Hz async RTC action queues with safety watchdogs.
2. **Static Graph Compilers (`TensorRT`) Lack Embodied Semantics**: Fast on isolated static graphs, but lack multi-turn Radix Prefix Caching, unified plugin abstractions across four embodied model paradigms, and automated **RL post-training (GRPO/PPO) ↔ inference parity gates**.
3. **Python Research Stacks (`LeRobot` / PyTorch Eager) Suffer Tail-Latency Spikes**: Bottlenecked by the Python GIL, periodic GC, CPU `PIL` preprocessing (~9.6 ms), and multi-process CUDA Context VRAM bloat (e.g., 8 processes burning ~5.6 GB). When co-located with NVIDIA Isaac ROS (`cuVSLAM` / `nvblox`) and ASR/TTS, p99 latency spikes > 2×, causing robot arm jitter and dropped control frames.

---

## 2. Target Model Support Matrix

`EmbodiedRT` targets production deployment of the **latest open-source VLAs**, **latest open-source WAMs**, **NVIDIA Isaac `GR00T N1.7`** (latest release), and day-one readiness for upcoming **`GR00T 2`** on Jetson Thor (122 GiB unified memory):

| Priority | Family / Model (Latest HF Checkpoint) | Paradigm | Backbone & Action Head | Target Jetson Thor SLO | Phase |
|---|---|---|---|---|---|
| **P0 (1st)** | **SmolVLA** (`lerobot/smolvla_base`, ~450M) | Edge / Flow VLA | Lightweight VLM + Flow Matching action expert | `p99 ≤ 10 ms` (50 Hz + fallback) | Phase 1 (M1.3) |
| **P0 (2nd)** | **NVIDIA GR00T N1.7** (`nvidia/GR00T-N1.7-3B`) | Dual-System DiT Flow VLA | Frozen Cosmos-Reason / Qwen-VL backbone + 32-layer DiT Flow Head + embodiment projectors (state-relative actions) | `p99 ≤ 45 ms` (P2) → `≤ 25 ms` (P3) | Phase 1–2 |
| **P0 (3rd)** | **$\pi_{0.5}$ / $\pi_0$** (`openpi` / `lerobot/pi0_base`, ~3B) | Dual-System Flow VLA | PaliGemma VLM (subtask reasoning) + Flow Expert + RTC (`π0-FAST` AR variant) | `p99 ≤ 55 ms` (P2) → `≤ 28 ms` (P3) | Phase 1–2 |
| **P1** | **Cosmos-Policy** (`nvidia/Cosmos-Policy-*-Predict2-2B`) | Latent-Video WAM | 2B `Cosmos-Predict2` video diffusion encoding actions, future states & values as latent frames | `≥ 15–30 Hz` real-time closed loop | Phase 2 |
| **P1** | **Motus / Motus 2.0** (`motus-robotics/*`, ~5B Wan 2.2 + 2.1B Qwen3-VL) | Unified MoT WAM + Tactile | Mixture-of-Transformers (Qwen3-VL + Wan 2.2 video + Action + Tactile expert), sliding working memory, Policy/Simulator/Value modes | `≥ 10–20 Hz` policy mode (`RollingKvWindow` + video bypass) | Phase 2–3 |
| **P1 (Day-1)** | **NVIDIA GR00T 2** (Upcoming) | Next-Gen WAM / Bimanual VLA | Unified world-action model for hyper-dexterous bimanual manipulation & sim-to-real transfer | Day-1 plugin readiness (`p99 ≤ 28 ms` control loop) | Phase 2–3 |
| **P2** | **DreamZero** (`GEAR-Dreams/DreamZero-DROID` / `-AgiBot`, 14B) | Video Diffusion WAM | 14B Wan-DiT jointly predicting future video latents + actions (DiT cache + Causal VAE bypass) | `≥ 7–15 Hz` real-time closed loop | Phase 3 |
| **P2** | **X-VLA** / **WALL-OSS** / **OpenVLA-OFT** / **GigaBrain-0.7** (`open-gigaai/GigaBrain-0.7-3.5B-Base`) | Cross-Embodiment / AR / World-RL VLA | Soft-prompted / Qwen / Llama VLM + Flow / OFT / EAGLE-3 heads + RTC | `p99 ≤ 55 ms` → `≤ 28 ms` | Phase 3 |
| **P1 (`rua` branch)** | **Fast-RUA** (`4B` / `9B` / `27B` / `Qwen4-35B-A3B` MoE) | Robot-Use Agent (RUA, 5th paradigm) | Qwen3.5 dense / Qwen4-MoE (256 experts, Top-8) + 2D→3D grounding + `GuardedSubgoalExecutor` | Thor `30–45 tok/s`; PRO 6000 `243–249 tok/s` (35B MoE) | Unreleased (`rua`) |
| **P1 (`rua` branch)** | **Native-RUA-9B** / **OpenRUA-Hybrid** | Robot-Use Agent (RUA) | Two-view 3D anchor VLM / hybrid VLM + 50 Hz VLA handoff | Sub-second turn + 50 Hz P0 guard | Unreleased (`rua`) |
| **P1 (`rua` branch)** | **`z-lab/Qwen3.5-27B-DFlash`** | Speculative Drafter (paired w/ 27B) | 6-layer block-diffusion (`block=16`, 8 target-layer taps, `fc: [5120, 40960]`) | `2.39 ms` (`MXFP8-MLP`) / `3.11 ms` (`BF16`) on PRO 6000 | Unreleased (`rua`) |

---

## 3. Core Design Goals & Service Level Objectives (SLOs)

| Dimension | Target Metric (Acceptance Gate) | Engineering Constraint |
|---|---|---|
| **Deterministic Tail Latency (p99)** | 3B Flow VLA (π0 / GR00T class) on Jetson Thor 120 W: `p99 ≤ 55 ms` (Phase 2), `≤ 28 ms` (Phase 3); edge small policies (`SmolVLA` / `ACT`): `p99 ≤ 10 ms` | Runtime `cudaMalloc = 0`, zero Python GIL / zero GC on hot path |
| **Train–Infer Numerical Parity** | Layer-wise activation `SNR ≥ 30 dB`, `Cosine ≥ 0.999`; preprocessing pixel diff `0` (shared train–infer kernel); RL same-weight 64-step `ratio ∈ [0.9, 1.15]` (per-step `KL < 1e-3`) | Any compilation or quantization change must pass automated CI parity gates before release |
| **Multi-Paradigm Coverage** | Single runtime natively supporting 4 paradigms: (1) AR / Thinking VLA, (2) VLM + Diffusion/Flow Action Experts, (3) Video World Action Models (WAM), (4) Edge Small / Latent Policies | Paradigms extend as isolated modules/plugins under `ert-paradigms` with zero intrusion into core scheduling |
| **Multi-Service Co-Location & Offload** | Co-located with Isaac ROS (`cuVSLAM` + `nvblox`) + ASR/TTS with P0 control p99 jitter `< 10%`; offload 2D detection to on-chip DLA and speech to isolated CPU / external NPU | Cross-chip (GPU ↔ external NPU) bus bandwidth `< 1 MB/s` |
| **Real-Time Safety Failover** | Strictly enforce async horizon invariant $H \ge d + R + M$; `300 ms` cloud/edge heartbeat timeout seamlessly fails over to local fallback policy or safe damped stop | Network drops or single-frame stalls must never cause abrupt torque jumps or arm drops |

---

## 3. Functional Requirements (FR)

### FR-1 · Zero-Copy Sensing & Shared Train–Infer Preprocessing (`ert-kernels`)
- Accept raw `uint8` multi-camera frames zero-copy from Pinned/Mapped Memory, V4L2, and NVIDIA Isaac ROS NITROS.
- Implement fused preprocessing (Bilinear Resize + Normalize + `HWC → CHW`) with identical math across CPU reference, macOS Metal (`CubeCL`), and NVIDIA Jetson Thor CUDA (`cudarc` + NVRTC), exported to Python training pipelines via `ert-py` for **100% train–infer kernel parity**.
- Provide background streaming ViT prefetch ring buffers to move historical visual encoding off the critical path.

### FR-2 · Heterogeneous Three-Stage Graph & Multi-Mode KV Management (`ert-kv` / `ert-paradigms`)
- Explicitly split multimodal models into three independent execution stages: `VisionEncoder`, `Backbone`, and `ActionHead`.
- Support four KV policies selectable per paradigm:
  - `PagedBlockTable` (16 tokens/block, fragmentation `< 2%`);
  - `RadixPrefixCache` (static instructions + reference images first, dynamic frames last; content-fingerprint keys to prevent collisions);
  - `FrozenKvWorkspace` (pre-allocated static slots: read-only frozen prefix + in-place overwritten action tail, zero `torch.cat`);
  - `RollingKvWindow` (Frame-0 Attention Sink + ring-buffer sliding window for $O(1)$ long-horizon WAM execution).

### FR-3 · Precision Governance & Train–Infer Parity Gate (`ert-parity`)
- Enforce mandatory FP32/BF16 accumulation on `RMSNorm`, `LayerNorm`, `AdaRMSNorm`, `Softmax`, `RoPE`, MoE routers, and Flow ODE integration state.
- Provide `embodiedrt audit`: ingests real robot observation frames, runs layer-wise SNR / MaxDiff / RL same-weight KL checks, and automatically emits a quantizable layer list alongside a mandatory `bf16_whitelist.json`.

### FR-4 · Deterministic Runtime & Heterogeneous Orchestration (`ert-tensor` / `ert-orchestrator`)
- Pre-allocate `StaticMemoryPool` / `CudaMemoryArena` at startup with strictly zero `malloc` / `cudaMalloc` during closed-loop execution.
- Manage unified `CudaStream`, `CudaBlasLT`, and static-bucketed **full-ODE `CudaGraph` replay pools** via `cudarc`.
- Provide a multi-service orchestrator enforcing P0/P1/P2 priorities, CUDA MPS SM quotas (`sum ≤ 100%`), and offload to Jetson on-chip DLA / VIC / NVENC, isolated CPU cores, or external NPUs.

### FR-5 · Async RTC Executor & Dual-Stream Watchdog (`ert-realtime` / `ert-bus`)
- Implement a 50 Hz zero-allocation multi-DoF async action queue: expired $d$-step skip + $M$-step linear / RTC soft-mask seam blending.
- Built-in `300 ms` watchdog FSM (`CloudEdgeNormal ↔ LocalFallback → SafeDampedStop`).
- Native pure-Rust `zenoh` zero-copy bus and `tonic` gRPC control plane, plus a thin PyO3 Python API (`ert-py`).

---

## 4. MVP Acceptance Criteria

1. **Local macOS (Apple Silicon, no CUDA)**: `cargo test --workspace` passes offline; `cubecl-wgpu` (Metal) passes unified preprocessing, `RMSNorm`, and `LayerNorm` parity checks against CPU reference; `embodiedrt audit` catches injected quantization drift and RL ratio blow-up.
2. **NVIDIA GPU (RTX 4090/5090 or Jetson Orin/Thor)**: Load `SmolVLA` or `π0` safetensors weights and benchmark against default `LeRobot PyTorch Eager`:
   - End-to-end p99 latency reduced by **≥ 2.5×**;
   - Layer-wise `SNR > 30 dB` against PyTorch BF16 reference;
   - 10-minute continuous 50 Hz async closed-loop run with zero dropped frames and zero runtime VRAM growth.
