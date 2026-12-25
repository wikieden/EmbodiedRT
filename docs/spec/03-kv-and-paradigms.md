# Spec 03 · Multi-Mode KV Management & Four Model Paradigms (`ert-kv`, `ert-paradigms`)

## 1. Multi-Mode KV Management (`ert-kv`)

`ert-kv` is paradigm-agnostic and provides four composable, startup-pre-allocated KV policies with zero heap allocations on the hot path:

### 1.1 `PagedBlockTable` (General Paged KV Allocator)
- **Fixed Block Size**: `BLOCK_SIZE = 16` tokens/block, keeping internal fragmentation `< 2%`.
- **Core Operations**: `allocate_for_len(seq_len) -> Option<BlockSpan>` and `free_blocks(span)` returning blocks to a pre-allocated free-list with per-block `refcount` for prefix sharing.
- **Device Layout**: Physical KV pool allocated once as `[num_blocks, num_layers, 2 (K/V), num_kv_heads, BLOCK_SIZE, head_dim]`, indexed indirectly via block tables.

### 1.2 `RadixPrefixCache` (Multimodal Content-Fingerprint Prefix Cache)
- **Token Ordering**: Place **static system prompt + task instruction + reference image tokens** first, and **dynamic camera frames + proprioception** last to maximize cross-frame prefix hit rate.
- **Collision-Safe Key**: 128-bit content fingerprint `PrefixKey { text_hash: u64, image_hash: u64, token_len: u32 }` (replacing Phase 0's exact `String` lookup).
- **Zero-Clone Hits**: Cache hits return read-only views (`KvSliceRef` / block ID lists) into pre-allocated slots — **never `.clone()` large KV tensors**. When full, evict leaf nodes with `refcount == 0` via LRU.

### 1.3 `FrozenKvWorkspace` (Zero-Copy Flow Action Expert Workspace)
- **Physical Layout**: Single contiguous startup-allocated buffer per bucket:
  - `[0 .. prefix_len]`: **Read-Only Frozen Region** (written once during VLM Prefill for the current frame, strictly read-only across all $N$ Flow ODE steps);
  - `[prefix_len .. prefix_len + action_horizon]`: **In-Place Action Tail** (overwritten in place on each ODE step; zero `torch.cat`, zero reallocation).
- **`CudaGraph` Compatibility**: Both regions stay at fixed device addresses for the lifetime of the runtime, satisfying `CudaGraph` pointer-stability rules.

### 1.4 `RollingKvWindow` ($O(1)$ Long-Horizon WAM Window)
- **Physical Layout**: Fixed capacity `sink_tokens + window_tokens`:
  - `[0 .. sink_tokens]`: **Attention Sink Region** (retains Frame-0 initial scene anchor, never overwritten);
  - `[sink_tokens .. sink_tokens + window_tokens]`: **Ring-Buffer Sliding Window** advancing `write_cursor % window_tokens` to overwrite the oldest frame's KV.
- **Position Remapping**: Paired with relative `RoPE` window remapping so long-horizon video world models run in strictly $O(1)$ memory and latency.

### 1.5 `StateVersionedMemory` (RUA Episodic 3D Anchor Cache, `rua` branch)
- Assigns monotonically increasing `state_version` tags to 3D scene anchors derived from two-view RGB triangulation. Unchanged geometry is reused across agent turns; grasp slips or contact stalls call `mark_dirty()` for targeted invalidation and stale pruning instead of inflating KV context.

---

## 2. Three-Stage Heterogeneous Policy Trait (`ert-paradigms`)

Model families register as isolated modules under `ert-paradigms`; `ert-realtime`, `ert-kv`, and `ert-orchestrator` remain completely paradigm-agnostic.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Policy,    // P0 real-time action generation (VLA / WAM)
    Simulator, // P2 action-conditioned world rollout (Motus 2.0 / DreamZero)
    Value,     // P2 trajectory evaluation / MBRL critic (Motus 2.0 / Cosmos-Policy)
}

pub struct ObservationFrame<'a> {
    pub rgb_cameras: &'a [&'a [u8]],     // Multi-camera raw uint8 HWC frames
    pub tactile_sensors: &'a [&'a [f32]],// Optional tactile / force arrays (Motus 2.0 / GR00T 2)
    pub joint_state: &'a [f32],          // Current proprioception (joints / gripper)
    pub embodiment_id: u32,              // Selects per-embodiment projectors (GR00T N1.7 / X-VLA)
    pub instruction_key: u64,            // Static instruction content fingerprint
    pub mode: ExecutionMode,             // Policy | Simulator | Value
    pub timestamp_ms: f64,
}

pub struct ActionChunk {
    pub horizon: usize,    // H, e.g. 16 or 50
    pub action_dim: usize, // D, e.g. 7 / 14 / 32
    pub data: Vec<f32>,    // Offline convenience; hot path writes into &[f32] ([H, D] row-major)
}

pub trait EmbodiedPolicy {
    fn paradigm(&self) -> ParadigmKind;
    fn action_horizon(&self) -> usize;
    fn action_dim(&self) -> usize;
    /// Hot-loop zero-allocation inference writing [H, D] actions directly into `out_chunk`.
    fn infer_into(&mut self, obs: &ObservationFrame<'_>, out_chunk: &mut [f32]) -> Result<InferStats, ParadigmError>;
}
```

---

## 3. Four Model Paradigm Specifications & Concrete Target Models

### 3.1 Paradigm 1 (Phase 1–2 Priority): Dual-System VLM + Flow / DiT Action Expert
Targets the latest Hugging Face open-weights releases: **`SmolVLA`** (`lerobot/smolvla_base`, ~450M), **`π0.5` / `π0`** (`openpi` / `lerobot/pi0_base`, ~3B), **NVIDIA `GR00T N1.7`** (`nvidia/GR00T-N1.7-3B`), **`X-VLA`**, **`WALL-OSS`**, and **`GigaBrain-0.7`** (`open-gigaai/GigaBrain-0.7-3.5B-Base`).

- **Three-Stage Execution**:
  1. **Stage 1 · Vision Encoder (SigLIP / Eagle / Cosmos ViT)**:
     - Multi-camera raw `uint8` frames pass through `ert-kernels` fused preprocessing directly into the ViT input slot;
     - `Conv2d` patch embed → $L_{\text{vis}}$ Transformer layers (`layernorm_fp32_acc` + `CudaBlasLT` QKV/MLP GEMMs + `gelu_tanh`) → visual adapter / PixelShuffle projection.
  2. **Stage 2 · VLM Backbone (SmolLM / Gemma / Frozen Eagle-Cosmos VLM)**:
     - Query `RadixPrefixCache` to reuse static instruction KV;
     - Run Prefill only on dynamic visual tokens + proprioception (`rmsnorm_fp32_acc` + `rope_fp32_inplace` + `CudaBlasLT`), writing full KV / visual-language tokens into `FrozenKvWorkspace[0..prefix_len]`;
     - For **`GR00T N1.7`** (and `N1.6` / `N1.5`), supports decoupled System-2 cadence (e.g., 10 Hz frozen Cosmos/Eagle VLM refresh asynchronously feeding System-1 50 Hz DiT action head) and frozen VLM adapter LayerNorm.
  3. **Stage 3 · Flow Matching / DiT Action Expert (Single `CudaGraph`)**:
     - Initialize noise $x_0 \in \mathbb{R}^{H \times D}$ in a fixed FP32 buffer;
     - **Multi-Embodiment Projectors (`GR00T N1.7` / `π0.5`)**: Select per-embodiment `state_encoder` and `action_decoder` by `embodiment_id` at startup, supporting both absolute and **state-relative** action trajectory predictions;
     - For $k = 0 \dots N-1$ ($N = 4$ or $10$, $\Delta t = 1/N$):
       - Timestep embedding $t_k \to$ `ada_rmsnorm_fp32`;
       - Joint Attention (`π0.5` / `SmolVLA`: overwrite action KV in place at `FrozenKvWorkspace[prefix_len..]`) or Cross-Attention (`GR00T N1.7` 32-layer DiT cross-attending directly to frozen VLM tokens);
       - MLP → velocity field $v_\theta(x_k, t_k)$ → **FP32 Euler step** $x_{k+1} = x_k + \Delta t \cdot v_\theta(x_k, t_k)$;
     - The full $N$-step loop is captured into one `CudaGraph` and replayed via a single `graph.launch()`.
- **Weight Loading (M1.3)**:
  - Zero-copy mmap loading via `safetensors 0.8`;
  - Startup tensor-name mappers (`SmolVlaWeightMap`, `Pi05WeightMap`, `GrootN17WeightMap`) validate shapes/dtypes and stage weights into `CudaMemoryArena`'s persistent region.

### 3.2 Paradigm 2 (Phase 2–3): AR / Thinking & Parallel-Head VLA (`OpenVLA-OFT`, `π0-FAST`, `π0.5` Subtasks)
- Uses `PagedBlockTable` + `RadixPrefixCache`;
- Supports discrete action-token decoding accelerated via **EAGLE-3 lightweight draft head + tree verification** (2–3× fewer serial decode steps) as well as **OpenVLA-OFT** parallel continuous action heads;
- Separates `<think>` / high-level subtask tokens (`π0.5`) from low-level action decoding under `ert-realtime` deadline budgets (early-exits reasoning on deadline pressure).

### 3.3 Paradigm 3 (Phase 2–3 & Day-1 Ready): Video & MoT World Action Models (`Cosmos-Policy`, `Motus 2.0`, `DreamZero`, Upcoming **NVIDIA `GR00T 2`**)
- Uses **`RollingKvWindow`** (Frame-0 Attention Sink + ring-buffer sliding window) for $O(1)$ long-horizon working memory;
- **Latent-Frame Video Diffusion WAM (`nvidia/Cosmos-Policy-*-Predict2-2B`)**: Encodes actions, future states, and expected values as native latent frames inside a compact 2B video diffusion backbone — ideal first WAM bring-up target on Jetson Thor (`≥ 15–30 Hz`);
- **Mixture-of-Transformers (MoT) & Multi-Mode Masking (`Motus 2.0` / `motus-robotics/*`)**: Supports shared joint-attention routing across VLM (~2.1B `Qwen3-VL`), video (~5B `Wan 2.2`), action, and **tactile** experts with mode-selectable attention masks (`Policy / WAM`, `Simulator / AC-WM`, `Evaluator / Value Model`), keeping only the active policy/tactile path on the P0 real-time control loop while offloading video simulation/value rollouts to P2;
- **DiT Feature / Step Caching (`GEAR-Dreams/DreamZero-DROID` / `-AgiBot`, 14B Wan-DiT)**: Reuses slowly changing spatial-temporal DiT block activations across denoising steps and adjacent frames to push 14B-scale WAMs to real-time closed-loop control (7–15+ Hz on Jetson Thor 122 GiB unified memory);
- **Causal 3D VAE Chunking & Bypass**: Control loop decodes only latent action trajectories (bypassing pixel-level video synthesis on the critical path), optionally offloading video visualization to a P2 background stream;
- **`GR00T 2` Day-1 Readiness Contract**: Modular `WorldActionBackbone` + `BimanualActionHead` plugin boundary supporting mixed BF16/NVFP4 (`cutile-rs`), multi-camera + tactile inputs, and dual-system async execution so `GR00T 2` weights can be wired via a thin weight-map & config module upon release without changing core runtime crates.

### 3.4 Paradigm 4 (Phase 1–3): Edge Small Policy (`SmolVLA`, `ACT`, `VLA-JEPA`)
- Minimal single-graph execution targeting `p99 ≤ 10 ms` on Jetson Thor;
- Doubles as the `ert-realtime` watchdog's **`LocalFallback` safety policy**, kept resident in the arena (`< 256 MB`) for zero-latency failover when the primary VLA/WAM exceeds `300 ms`.

### 3.5 Paradigm 5 (`rua` branch): Robot-Use Agent (`Fast-RUA`, `Native-RUA-9B`, `OpenRUA-Hybrid`)
- **2D→3D Grounding & Guarded Execution**: Pure-Rust pinhole projection, two-view triangulation (`triangulate_two_view`, reprojection gate `<= 2.0 px`), and support-plane projection (`ert-paradigms/src/adapters/rua.rs`), paired with `StateVersionedMemory` and `ert-realtime::GuardedSubgoalExecutor` (contact stall / slip / empty-grasp detection, `300 ms` watchdog → `SafeDampedStop`, optional 50 Hz VLA handoff).
- **Dense & Grouped Mega-MLP MoE Backbones (`fast_rua_cuda.rs`)**: `FastRuaQwen35Cuda` (4B/9B/27B) and `FastRuaMoe35BCuda` (auto-detecting `qwen3_5` packed 3D and `qwen4_moe` unpacked per-expert tensors, streaming only active experts). **Grouped Mega-MLP** fuses 1 shared + Top-8 routed experts into ONE `[2 * 4608, 2048]` `GateUp` and ONE `[2048, 4608]` `Down` projection (`9×` fewer launches, zero SNR regression).
- **Native DFlash Block-Diffusion Speculation (`dflash.rs`, `DFlashDrafterCuda`)**: `block_size = 16`, concatenates 8 target hidden layers (`target_layer_ids = [1, 10, 18, 27, 35, 44, 52, 61]`) via `fc: [5120, 40960]`. `verify_dflash_block` performs lossless greedy prefix verification (`1..=16` tokens committed per cycle). A **drafter precision guard** locks the 6-layer drafter to `BF16` or `MXFP8-MLP/BF16-Attn` because 4-bit `NVFP4` collapses it to `2.34 dB`. DFlash is intended for dense 27B, not fine-grained `35B-A3B` MoE (~3B active, expert union expands under 16-token verification).
