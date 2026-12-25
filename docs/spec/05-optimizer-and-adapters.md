# Spec 05 · Embodied Optimizer Passes, Pluggable Model Adapters & Zero-Alloc Telemetry

## 1. Role in the Framework / Runtime / Optimizer Triad

`EmbodiedRT` separates **startup-time optimization** from **hot-loop execution**:
- **Framework Layer (`ModelAdapter` + `EmbodiedPolicy`)**: Declaratively describes model topology, checkpoint tensor mappings (`safetensors`), embodiment projectors, and execution modes (`Policy` / `Simulator` / `Value`).
- **Optimizer Layer (`EmbodiedOptimizer`)**: Runs **once at startup** to lower a `ModelAdapter` into an immutable, zero-allocation `CompiledExecutionPlan` targeting the active hardware backend.
- **Deterministic Runtime Layer**: Executes `CompiledExecutionPlan` inside a 20–50 Hz closed loop with zero heap/device allocations and continuous telemetry.

---

## 2. Five Startup-Time Optimizer Passes

Every pass is deterministic, inspectable (`embodiedrt plan --dump-ir`), and completes before the first control tick:

### Pass 1 · Stage-Split & Async Cadence Planner
- Partitions the model into up to 3 stages (`VisionEncoder`, `Backbone`, `ActionHead`) plus optional auxiliary streams (`VideoDecode`, `ValueHead`).
- Supports **decoupled dual-system cadence** (e.g., `GR00T N1.7` / `π0.5` running System-2 VLM at 10 Hz while System-1 DiT/Flow runs at 50 Hz; `Motus 2.0` keeping only `Policy + Tactile` on P0 while routing `Simulator / Value` to P2).
- Binds handoff tensors to `FrozenKvWorkspace` or `RollingKvWindow` so stages exchange data strictly via fixed device pointers.

### Pass 2 · Precision Governance & Auto-Quantization Pass
- Ingests `bf16_whitelist.json` produced by `embodiedrt audit` (`ert-parity`).
- Locks mandatory protected ops (`RMSNorm`, `LayerNorm`, `AdaRMSNorm`, `Softmax`, `RoPE`, MoE routers, Flow ODE state $x_t$, final action projection) to **FP32 accumulation / BF16 inputs**.
- Lowers eligible dense GEMMs to hardware-optimal precision:
  - Jetson Thor / Blackwell (`--features cutile`): **FP8 / NVFP4** via `cutile-rs` or `CudaBlasLT`;
  - **Pareto Mixed-Precision Rule (`rua` branch)**: Keep Attention (`q/k/v/o_proj`, `in_proj_qkv/z/out_proj`), MoE routers (`mlp.gate`), and the **first/last 2 layers** in `BF16`; quantize heavy SwiGLU MLPs/experts (~70–75% of weights) to `NVFP4` (`VEC16_UE4M3`) or `MXFP8` (`VEC32_UE8M0`). Controlled via `FAST_RUA_PRECISION` (`bf16`, `mxfp8_mlp_bf16_attn`, `nvfp4_mlp_bf16_attn`, `mxfp8_mix`, `nvfp4_mlp_mxfp8_attn`, `nvfp4_mix`).
  - Standard CUDA (`--features cuda-nvrtc`): **BF16 / FP16** via `CudaBlasLT`;
  - Apple Silicon (`--features cubecl-wgpu`): **FP32 / F16** reference verification.

### Pass 3 · Static Memory & Bucket High-Water Planner
- Walks every stage and bucket (`prefix_bucket`, `action_horizon`, `ode_steps`) to compute exact byte offsets with **256-byte GPU / 64-byte CPU alignment**:
  $$\text{ArenaBytes} = \text{PersistentWeights} + \text{KvWorkspace} + \max_{\text{stage}}(\text{ScratchBytes}_{\text{stage}})$$
- Issues **one** startup allocation in `CudaMemoryArena` / `StaticByteArena` and binds fixed offsets to every tensor view. Any runtime allocation attempt is a contract violation.

### Pass 4 · `CudaGraph` & DiT-Cache Planner
- Marks pointer-stable subgraphs (e.g., full 4–10 step Flow/DiT ODE loop, single-graph Edge policies like `SmolVLA` / `ACT`) for warmup + `CudaGraphPool` capture.
- For WAMs (`DreamZero`, `Cosmos-Policy`, `Motus 2.0`, upcoming `GR00T 2`), configures **DiT step/feature cache schedules** (which spatial-temporal blocks reuse cached activations across denoising steps or adjacent frames) and **Causal 3D VAE bypass** on the P0 control path.

### Pass 5 · Pluggable Backend Dispatch
Routes each op to the highest-priority enabled backend without rewriting standard GEMM/compiler wheels:

| Op Category | Jetson Thor (Production) | macOS (Local Dev) | Offline CI |
|---|---|---|---|
| Dense GEMM / Attention | `CudaBlasLT` (`cudarc`) / `cutile-rs` (Phase 2) / `ert-trt-sys` (optional) | `CubeCL` (`wgpu` → Metal) | Pure-Rust CPU |
| Fused Preproc / Norm / RoPE / ODE | `cuda-nvrtc` (`cudarc`, shared `CudaStream`) | `CubeCL` (`wgpu` → Metal) | Pure-Rust CPU |
| 2D Safety / Aux Models | `ert-trt-sys` → Jetson On-Chip DLA | CPU | CPU |

**SM-Count Dispatch (`rua` branch)**: For 4-bit `NVFP4` `M=1` decode (`k % 64 == 0`), `FastRuaQwen35Cuda` checks `CudaRuntime::sm_count()`: `>= 64` (RTX 5090 `170 SMs`, RTX PRO 6000 `188 SMs`) selects `nvfp4_w4a16_gemv_bf16_kernel`; `< 64` (Jetson Thor `20 SMs`) and all `M >= 2` calls stay on `cuBLASLt` FP4 Tensor Cores. Override with `ERT_FORCE_W4A16=1|0`.

---

## 3. Declarative Model Adapter Contract (Day-1 Onboarding)

Adding a new open-source model (e.g., `GR00T 2` on release day) requires implementing only a thin adapter module under `ert-paradigms/src/adapters/` — zero changes to `ert-tensor`, `ert-kv`, `ert-realtime`, or `ert-orchestrator`:

```rust
pub struct ModelManifest {
    pub id: &'static str,               // e.g. "nvidia/GR00T-N1.7-3B", "motus-robotics/Motus"
    pub paradigm: ParadigmKind,         // FlowActionExpert | AutoregressiveVla | VideoWam | EdgeSmall
    pub num_cameras: usize,
    pub tactile_channels: usize,        // 0 if no tactile sensors; >0 for Motus 2.0 / GR00T 2 hands
    pub action_horizon: usize,          // H
    pub action_dim: usize,              // D
    pub state_relative_actions: bool,   // true for GR00T N1.7
    pub kv_mode: KvMode,                // Paged | Radix | Frozen | Rolling
    pub preproc: PreprocessConfig,
}

pub trait ModelAdapter {
    fn manifest(&self) -> &ModelManifest;
    /// Maps Hugging Face safetensors tensor names into canonical internal slot IDs.
    fn map_weights(&self, header: &SafetensorsHeader) -> Result<WeightBindingPlan, AdapterError>;
    /// Emits the declarative stage graph consumed by `EmbodiedOptimizer`.
    fn build_stage_graph(&self) -> StageGraphIr;
}
```

---

## 4. Zero-Allocation Telemetry & Latency Profiler (`TelemetryRing`)

To verify SLOs (`p99 ≤ 55 ms → 28 ms`, `p99 jitter < 10%`, `cudaMalloc = 0`) without disturbing the 50 Hz loop:
- Pre-allocate a fixed-size ring buffer `TelemetryRing<const N: usize>` (e.g., `N = 4096` ticks ≈ 80 seconds at 50 Hz) of POD structs:
  ```rust
  #[derive(Debug, Clone, Copy, Default)]
  pub struct TickTelemetry {
      pub tick_id: u64,
      pub preproc_us: u32,
      pub vision_us: u32,
      pub backbone_us: u32,
      pub action_head_us: u32,
      pub total_us: u32,
      pub prefix_cache_hit: bool,
      pub failover_state: u8,
      pub runtime_alloc_count: u32, // Must stay 0 in hot loop
  }
  ```
- Background P2 thread (or post-run `embodiedrt bench`) drains the ring to compute `p50 / p95 / p99`, prefix hit rate, watchdog transitions, and assert `max(runtime_alloc_count) == 0`.
