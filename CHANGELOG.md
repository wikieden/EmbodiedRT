# Changelog

All notable changes to **EmbodiedRT** are documented in this file.  
Every release entry explicitly records **Why** each optimization was introduced, the underlying **Principle & Design Rationale**, and **Verified Hardware Evidence**.

---

## [Unreleased · `rua` branch] - 2026-12-22

**5th Paradigm: Robot-Use Agents (`ParadigmKind::RobotUseAgent`)**, Blackwell 4-Bit `NVFP4-MLP / BF16-Attn` Pareto quantization, native `Qwen3.5` & `Qwen4-MoE` real-weight CUDA engines, and RUA closed-loop simulation.

### 1. 5th Paradigm: `RobotUseAgent` (Fast-RUA, Native-RUA-9B, OpenRUA-Hybrid)
- **Why**: Short-horizon VLAs fail on long-horizon planning, dynamic object shifts, and grasp-slip recovery, while existing Python RUA harnesses (`uni-robot-agent`, `Native-RUA`, `Fast-RUA`) suffer from GIL jitter, slow 2D→3D geometry glue, and lack hardware safety watchdogs or 50 Hz VLA handoff.
- **Principle & Design Rationale**:
  - **2D→3D Spatial Grounding (`ert-paradigms/src/adapters/rua.rs`)**: Pure-Rust pinhole camera projection, closed-form two-view ray triangulation (`triangulate_two_view`), and support-plane projection with pixel reprojection-error gating (`<= 2.0 px`) lift RGB detections into metric 3D anchors in microseconds with zero depth camera or OpenCV dependency.
  - **State-Versioned Episodic Memory (`ert-kv::StateVersionedMemory`)**: Assigns monotonically increasing `state_version` tags to 3D anchors so unchanged scene geometry stays cached across turns while grasp slips or contact stalls trigger targeted `mark_dirty()` invalidation instead of KV context bloat.
  - **Guarded Subgoal Executor (`ert-realtime::GuardedSubgoalExecutor`)**: Wraps macro-actions (`MoveRelative`, `Grasp`, `Hold`, `Segment3d`, `DelegateVla`) with real-time contact-force, slip, empty-grasp, and `300 ms` watchdog checks, returning structured `ExecutionReceipt`s (`SafeDampedStop` + `requires_regrounding`) and supporting seamless handoff to P0 50 Hz VLAs (`SmolVLA` / `GR00T-N1.7`).
  - **GIL-Free Python Bridge (`ert-py` + `examples/rua_sim_closed_loop.py`)**: Exposes `embodiedrt.RuaRuntime` and `embodiedrt.resolve_model` so Python RUA frameworks plug directly into the deterministic Rust runtime.
- **Verified Evidence**:
  - `ert-cli rua-sim 20` (macOS & Thor): `20/20 (100%)` episode success, `10/10` slip/stall fault recoveries, `mean_reproj_err = 0.0000 px`, `p99 = 5 µs`.

### 2. Pareto Mixed-Precision Calibration: `NVFP4-MLP / BF16-Attn` & `MXFP8-MLP / BF16-Attn`
- **Why**: Uniform 4-bit (`NVFP4-Mix`) and uniform 8-bit (`MXFP8-Mix`) quantization across all layers of 32–40 layer Qwen3.5/Qwen4 RUA backbones dropped output `SNR` to `12–25 dB`, failing EmbodiedRT's strict `SNR ≥ 30 dB` & `Cosine ≥ 0.999` train–infer parity gate.
- **Principle & Design Rationale**:
  - **Asymmetry between Bandwidth and Numerical Sensitivity**: In Qwen3.5/Qwen4, SwiGLU MLPs (`gate_proj`, `up_proj`, `down_proj`) account for **~70%–75% of weights and LPDDR5X bandwidth** on `B=1` decode, yet are token-independent and highly resilient to block-scaled 4-bit/8-bit quantization. Conversely, **Attention projections (`q/k/v/o_proj`, `in_proj_qkv/z/out_proj`)** represent only **~25%–30% of weights** but amplify quantization noise exponentially through `Softmax` and recurrent `linear_attention` state updates.
  - **Boundary-Layer & Router Protection**: Keeping Attention + MoE Router (`mlp.gate`) + first/last 2 layers in `BF16` while quantizing heavy MLPs/Experts to Blackwell `NVFP4` (`VEC16_UE4M3`) or `MXFP8` (`VEC32_UE8M0`) captures the bulk of `B=1` memory-bandwidth speedup while raising `SNR` by **`+11.5 to +20 dB`**.
  - **On-Device `bf16_to_nvfp4_vec16_kernel` (`ert-kernels`) + Fused `GateUp` / `AddRMSNorm` + Shared-Input Quant Reuse + 8-Thread Parallel Quantization**: Eliminates host sync inside `CudaGraph`, fuses `gate_proj + up_proj` + `swiglu_packed` and `Add + RMSNorm`, reuses quantized `h_norm` across `qkv/z` and `q/k/v`, and cuts multi-GB quantization load time by **1.7×–2.3×**.
  - **Parity Gate Bug Catch**: Live `SNR` auditing caught and fixed an IEEE FP8 E4M3 `e4 == 15` clamping bug (`[256, 448]` clamped to `448`), immediately restoring `+18 dB` on `MXFP8`.
- **Verified Evidence (Jetson Thor `thor57`, `sm_110a`, CUDA 13.2 vs. Desktop RTX 5090 `AIDev5090-gu`, `sm_120`, CUDA 12.8 — 1-tok Decode + `CudaGraph`)**:
  - **`Fast-RUA-4B-SFT` (`32L H=2560`)**:
    - **Jetson Thor**: `BF16` `29.28 ms` (`34.2 tok/s`) → `NVFP4-MLP/BF16-Attn` **`24.13 ms` (`41.4 tok/s`, 32-tok `~772 ms`)** at **`SNR = 36.40 dB, Cosine = 0.999885` (PASS)**; peak `NVFP4-Mix` `15.36 ms` (`65.1 tok/s`).
    - **RTX 5090 (`sm_120`)**: `BF16` `5.46 ms` / `p99 5.47 ms` (`183.1 tok/s`, `5.36×` Thor) → `NVFP4-MLP/BF16-Attn` **`4.41 ms` (`226.9 tok/s`, `SNR = 36.04 dB, Cosine = 0.999876` PASS)**, 64-tok prefill **`4.88 ms` (`13,121 tok/s`)** → full RUA turn **`~146 ms` (`~7 Hz`)**; peak `NVFP4-Mix` **`4.18 ms` (`239.5 tok/s`)**.
  - **`Fast-RUA-9B-SFT` (`32L H=4096`)**:
    - **Jetson Thor**: `BF16` `55.55 ms` (`18.0 tok/s`) → `NVFP4-MLP/BF16-Attn` **`33.27 ms` (`30.1 tok/s`, `1.67×` vs `BF16`)** at **`SNR = 35.41 dB, Cosine = 0.999856` (PASS)**; peak `NVFP4-Mix` `28.99 ms` (`34.5 tok/s`).
    - **RTX 5090 (`sm_120`)**: `BF16` `9.54 ms` / `p99 9.55 ms` (`104.9 tok/s`, `5.82×` Thor) → `NVFP4-MLP/BF16-Attn` **`7.33 ms` / `p99 7.35 ms` (`136.4 tok/s`, `4.54×` Thor, PASS)**, 64-tok prefill **`7.88 ms` (`8,126 tok/s`)** → full RUA turn **`~242 ms` (`< 0.25 s`)**; peak `NVFP4-Mix` **`6.60 ms` (`151.6 tok/s`)**.
  - **RTX 5090 Launch-Overhead Finding**: On RTX 5090's `1,792 GB/s` GDDR7, `NVFP4-MLP/BF16-Attn` (`4.41 ms` / `7.33 ms`) is both **+12 dB more accurate** AND **`23%–28%` faster** than uniform `MXFP8-Mix` (`5.71 ms` / `9.35 ms`) because keeping Attention in `BF16` eliminates redundant on-device activation quantization launches on small Attention GEMMs.
  - **`Fast-RUA-27B-RL` (`64L H=5120`, 2 shards `55.6 GB`)**:
    - **Jetson Thor (`thor57`)**: `BF16` OOMs at layer 57/64 on Thor Unified RAM; `MXFP8-Mix` runs cleanly at `113.86 ms` (`8.8 tok/s`); `NVFP4-Mix` cuts weights to `~14 GB` and accelerates to **`68.41 ms` (`14.6 tok/s`, `1.67×` vs `MXFP8`, load `171s → 81.8s`)**.
    - **RTX PRO 6000 Blackwell 96 GB (`RTXPro3-168`, `sm_120`, CUDA 12.8)**: Full `BF16` fits cleanly at **`32.80 ms` / `p99 32.82 ms` (`30.5 tok/s`)** (64-tok prefill `39.73 ms`, `1,611 tok/s`); **`NVFP4-MLP/BF16-Attn`** passes the parity gate at **`21.64 ms` (`46.2 tok/s`, 32-tok `~692 ms`, `SNR = 33.01 dB, Cos = 0.999750` PASS)**—beating `MXFP8-Mix` (`25.02 ms`, `26.82 dB`) in both accuracy (`+6.19 dB`) and speed (`+15.6%`); `MXFP8-MLP/BF16-Attn` hits **`41.62 dB`** (`27.26 ms`); peak `NVFP4-Mix` reaches **`16.63 ms` (`60.1 tok/s`, `4.11×` Thor)**.

### 3. MoE 35B-A3B (`Qwen3.5-35B-A3B` & `Fast-RUA-Qwen4-35B-A3B-SFT`) Real-Weight CUDA Engine
- **Why**: Dense 27B models are bandwidth-limited (`8.8–14.6 tok/s`) on Jetson Thor's LPDDR5X (`273 GB/s`), whereas sparse MoE models (`35B-A3B`, 256 experts, Top-8 active ≈ 3B active params) decouple model capacity from per-token memory traffic.
- **Principle & Design Rationale**:
  - `FastRuaMoe35BCuda` auto-detects both `qwen3_5` (packed 3D expert tensors) and `qwen4_moe` (`attn/mlp_hyper_connection.hc_norm` + unpacked per-expert `mlp.experts.{0..255}.*`), keeps the MoE router in `BF16`, and streams only the active experts on unpacked `qwen4_moe` checkpoints (avoiding reading 248 inactive experts from disk).
  - **Grouped Mega-MLP MoE Fusion (`9×` fewer MoE kernel launches)**: On high-bandwidth discrete Blackwell (`1,792 GB/s` GDDR7), each active Qwen4-MoE expert (`2048 × 512`, `2 MB` in `BF16`) reads in `< 1.1 µs`; launching 9 separate tiny experts (1 shared + Top-8 routed) incurred `40 × 9 × 6 = 2,160` micro-kernel launches and redundant per-expert activation quantization, making quantized MoE (`11.29 ms` `MXFP8`, `8.18 ms` `NVFP4`) slower than `BF16` (`5.35 ms`). Because all 9 active experts share the exact same `h_norm` input and sum linearly into the residual stream `h`, we vertically fuse all 9 `gate_up` matrices into ONE `[2 × 4608, 2048]` matrix and horizontally fuse all 9 `down_proj` matrices into ONE `[2048, 4608]` matrix—executing all 9 experts in **1 `GateUp` GEMM + 1 `swiglu_packed` + 1 `Down` GEMM + 1 residual `Add`** (`1,920` kernel launches eliminated, exact 128/256 tile alignment for Blackwell `MXFP8`/`NVFP4` Tensor Cores, mathematically equivalent with zero SNR regression).
- **Verified Evidence (Jetson Thor `thor57`, CUDA 13.2 vs. RTX PRO 6000 Blackwell 96 GB `RTXPro3-168`, `sm_120`, CUDA 12.8)**:
  - **`Qwen3.5-35B-A3B` (`71.9 GB`, 14 shards, Jetson Thor)**: `NVFP4-MLP/BF16-Attn` passes gate at **`23.67 ms` (`42.2 tok/s`, `SNR = 31.27 dB, Cos = 0.9996`)**; `MXFP8-MLP/BF16-Attn` hits **`40.16 dB`** (`25.79 ms`); peak `NVFP4-Mix` reaches **`15.11 ms` (`66.2 tok/s`, `p99 15.37 ms`, 32-tok `~483 ms`)**.
  - **`Fast-RUA-Qwen4-35B-A3B-SFT` (`111.9 GB`, 3 shards) — Before vs. After Grouped Mega-MLP Fusion**:
    - **Jetson Thor (`thor57`, 273 GB/s)**:
      - `BF16`: `29.10 ms →` **`27.08 ms` (`36.9 tok/s`, `+7.5%`)**
      - `MXFP8-MLP/BF16-Attn` (`SNR = 32.88 dB, Cos = 0.999742` ✅ PASS): `25.73 ms →` **`22.20 ms` (`45.0 tok/s`, `+15.9%`)**
      - `NVFP4-MLP/BF16-Attn`: `23.47 ms →` **`19.51 ms` (`51.3 tok/s`, `+20.3%`)**
      - `MXFP8-Mix`: `20.07 ms →` **`16.16 ms` (`61.9 tok/s`, `+24.2%`)**
      - `NVFP4-Mix`: `15.04 ms →` **`10.80 ms` (`92.6 tok/s`, `1.39×`, 32-tok `~346 ms`)**
    - **RTX PRO 6000 Blackwell 96 GB (`RTXPro3-168`, 1,792 GB/s GDDR7)**:
      - `BF16` (lossless): `5.35 ms →` **`4.02 ms` (`248.9 tok/s`, `1.33×`, `6.74×` Thor)**
      - `MXFP8-MLP/BF16-Attn` (`SNR = 33.11 dB, Cos = 0.999755` ✅ PASS): `11.29 ms →` **`4.12 ms` / `p99 4.13 ms` (`242.8 tok/s`, `2.74×`)**, 64-tok prefill **`4.65 ms` (`13,771 tok/s`)** → full 32-tok RUA turn **`~132 ms` (`7.6 Hz`)**
      - `NVFP4-MLP/BF16-Attn`: `8.38 ms →` **`3.68 ms` (`271.4 tok/s`, `2.28×` — now faster than `BF16`!)**
      - `NVFP4-Mix`: `8.18 ms →` **`3.52 ms` / `p99 3.54 ms` (`284.0 tok/s`, `2.32×`, 32-tok `~113 ms` / `~9 Hz`)**

### 4. Native **DFlash** Block-Diffusion Speculative Decoding (`z-lab/Qwen3.5-27B-DFlash` + `Fast-RUA-27B-RL`)
- **Why**: Dense 27B RUA backbones (`Fast-RUA-27B-RL`, `64L H=5120`) remain memory-bandwidth-bound on `B=1` autoregressive decode (`32.78 ms` `BF16`, `21.62 ms` `NVFP4-MLP/BF16-Attn`), leaving >90% of Blackwell Tensor Core FLOPS idle.
- **Principle & Design Rationale**:
  - **Pure-Rust Lossless Block Verifier (`ert-paradigms/src/adapters/dflash.rs`)**: Implements `DFlashConfig`, greedy lossless prefix verification (`verify_dflash_block`, guaranteed exact target distribution with `1..=16` emitted tokens per cycle), and `DFlashSpeedupStats`.
  - **Real-Weight CUDA Block-Diffusion Drafter (`DFlashDrafterCuda` in `fast_rua_cuda.rs`)**: Loads `z-lab/Qwen3.5-27B-DFlash` (`fc: [5120, 40960]` projecting 8 concatenated target hidden layers `[1, 10, 18, 27, 35, 44, 52, 61]` + 6 GQA/SwiGLU layers) and drafts all `block_size = 16` positions in ONE parallel `CudaGraph` forward pass.
  - **Zero-Overhead 16-Token Verification + Drafter Precision Guard**: Because `B=1` decode is 100% bandwidth-bound on GDDR7 (`1,792 GB/s`), verifying 16 tokens in parallel takes virtually the exact same time as 1 token (`21.39 ms` vs `21.62 ms` in `NVFP4-MLP/BF16-Attn`; `34.34 ms` vs `32.78 ms` in `BF16`). Meanwhile, live SNR auditing caught that 4-bit `NVFP4` collapses the shallow 6-layer drafter to `2.34 dB` (`Cos 0.7085`), so EmbodiedRT automatically keeps the lightweight drafter in `BF16` (`3.11 ms`) or `MXFP8-MLP/BF16-Attn` (`2.39 ms`, `Cos 0.999248`) while running the 64-layer 27B verifier in `NVFP4-MLP/BF16-Attn` (`33.01 dB` PASS).
- **Verified Evidence (RTX PRO 6000 Blackwell 96 GB `RTXPro3-168`, `sm_120`, CUDA 12.8 — Real `Fast-RUA-27B-RL` + `z-lab/Qwen3.5-27B-DFlash`, `block=16`)**:
  - **DFlash 27B Drafter (`6L H=5120`, `4.26 GB`, `block=16`)**: `BF16` **`3.11 ms` / `p99 3.14 ms`** (`load = 4.25 s`); `MXFP8-MLP/BF16-Attn` **`2.39 ms` / `p99 2.40 ms`** (`SNR = 28.23 dB, Cos = 0.999248`).
  - **End-to-End Lossless `BF16` (27B `BF16` + DFlash `BF16`)**: `AR-1tok = 32.78 ms` (`30.5 tok/s`) vs `Cycle = 3.12 + 34.34 = 37.46 ms` → at $\tau = 6$ tok/cycle: **`160.2 tok/s` (`5.25×` vs AR, 32-tok `~200 ms` / `5 Hz`)**; at $\tau = 8$ tok/cycle: **`213.6 tok/s` (`7.00×` vs AR, 32-tok `~150 ms`)**.
  - **End-to-End Pareto Hybrid (27B `NVFP4-MLP/BF16-Attn` `21.39 ms` + DFlash `MXFP8-MLP/BF16-Attn` `2.39 ms` / `BF16` `3.11 ms`)**: `Cycle = 23.78–24.50 ms` → at $\tau = 6$ tok/cycle: **`245–252 tok/s` (`5.3×–5.5×` vs NVFP4-AR / `8.0×–8.3×` vs BF16-AR, 32-tok `~127–131 ms` / `~7.8 Hz`)**; at $\tau = 8$ tok/cycle: **`327–336 tok/s` (32-tok `~95–98 ms` / `> 10 Hz`)**.

### 5. Hardware-Aware W4A16 Fused `NVFP4` GEMV (`nvfp4_w4a16_gemv_bf16_kernel`, `SM >= 64`)
- **Why**: At `M=1` single-token decode on high-SM discrete Blackwell GPUs (`RTX 5090` 170 SMs, `RTX PRO 6000` 188 SMs), `cuBLASLt` W4A4 (`NVFP4 × NVFP4`) incurs both an extra `bf16_to_nvfp4` activation quantization launch per GEMM and `M=1` Tensor Core tile padding, while 4-bit activation quantization reduces output `SNR` by ~2.9 dB.
- **Principle & Design Rationale**:
  - **Pure-Register Branchless ALU + Coalesced Row-Major Scales (`ert-kernels/src/cuda_nvrtc.rs`)**: Reads packed 4-bit `E2M1` weights via 128-bit `uint4` loads and contiguous row-major `scales_linear_ue4m3` (`128 B` per warp, eliminating `512 B` swizzle-stride bandwidth amplification), decoding `E2M1` and `UE4M3` purely in registers (eliminating `__constant__` LUT warp serialization) against full-precision `BF16` activations.
  - **Automatic SM-Count Dispatch (`rt.sm_count() >= 64`)**: Discrete Blackwell GPUs (`170–188 SMs`) have `~16×` the scalar CUDA-core ALU throughput of Jetson Thor (`20 SMs`), so `M=1` automatically routes to W4A16 Fused GEMV on discrete Blackwell (gaining both speed AND `+2.9 dB` SNR) while `M >= 2` (DFlash 16-tok verify / prefill) and low-SM edge Blackwell (`Jetson Thor`, 20 SMs) stay on `cuBLASLt` FP4 Tensor Cores (avoiding scalar ALU saturation on 20 SMs).
- **Verified Evidence (RTX PRO 6000 Blackwell 96 GB `RTXPro3-168`, `188 SMs`, `Fast-RUA-27B-RL` `M=1`)**:
  - `NVFP4-MLP/BF16-Attn`: `21.64 ms / 33.01 dB` → **`20.56 ms` (`48.6 tok/s`) / `35.93 dB` (`+2.92 dB`, `Cos = 0.999872` ✅ PASS)**
  - `NVFP4-MLP/MXFP8-Attn`: `19.30 ms` → **`18.52 ms` (`54.0 tok/s`)**
  - `NVFP4-Mix`: `16.63 ms / 16.34 dB` → **`15.26 ms` (`65.5 tok/s`, `+9.0%`) / `19.10 dB` (`+2.76 dB`)**

### 6. RFC-0002 Pure-Rust Core Building Blocks (`HybridSeqState`, `EncoderCache`, `RuaGrammarFsm`, `TaylorSeer`)
- **Why**: Hybrid linear-attention/GQA models (`Qwen3.5/Qwen4`) suffer state corruption on partial speculative rejection; RUA tool-call drafting wastes cycles on schema-invalid tokens; repeated RGB frames and multi-step WAM DiT denoising waste compute.
- **Principle & Design Rationale**:
  - **`RecurrentStatePool` & `HybridSeqState` (`ert-kv`)**: Pre-allocated ping-pong recurrent state slots (`active_slot` / `draft_slot`) with atomic `FastSwapCommit` (full block), `DiscardDraft` (zero accept), and `RecomputePrefix` (partial accept, keeping `active_slot` bit-identical).
  - **`EncoderCache` (`ert-kv`)**: 128-bit content-fingerprinted (`MediaFingerprint`) zero-clone LRU cache for disaggregated EPDG ViT/Audio embeddings.
  - **`RuaGrammarFsm` & `verify_dflash_block_with_grammar` (`ert-paradigms`)**: Zero-allocation `TagDispatch`-style `<think> → <tool_call>` JSON schema FSM coupled directly into DFlash verification.
  - **`DiffusionFeatureForecaster` (`ert-paradigms/src/adapters/taylor_seer.rs`)**: Pre-allocated training-free `TeaCache` (L1 threshold reuse) and 1st/2nd-order `TaylorSeer` finite-difference forecasting for WAM/DiT loops.
- **Verified Evidence (macOS pure Rust, offline)**:
  - All workspace unit tests green including rollback integrity, LRU eviction, invalid-tool grammar rejection, and quadratic TaylorSeer checks; `ert-cli rfc2` passes `ert-parity` `SNR >= 30 dB` gate.

---

## [0.2.1] - 2026-12-22

Multi-model **vLLM/SGLang-style `ModelRegistry` & declarative `config.json` auto-discovery** in zero-dependency pure Rust.

### Why & Design Rationale
- **Problem**: Embodied AI checkpoints (LeRobot `SmolVLA` / `π0.5`, NVIDIA `GR00T N1.7` / `Cosmos-Policy`, Motus `Motubrain 2.0`) have highly fragmented `config.json` schemas, weight prefixes, and layer-sensitivity profiles. Hardcoding per-model branches inside executors or CLI commands does not scale.
- **Principle (Adapted from vLLM & SGLang)**: Separate **(1) raw checkpoint parsing (`JsonValue` + `ConfigOverrides`)**, **(2) architecture discovery (`ModelRegistry` with out-of-tree `register()`)**, **(3) prefix-aware mixed-precision policy (`QuantPolicy`)**, and **(4) weight remapping/packing (`WeightMap`)** into startup-only pure-Rust layers—leaving the 50 Hz `CudaGraph` hot loop completely untouched (**zero regression** verified on `thor57`).

### Highlights
- **Normalized `ModelSpec` & Zero-Dependency `config.json` Parser (`crates/ert-paradigms/src/config.rs`)**: Extracts architecture keys and nested dimensions (`action_horizon`, `chunk_size`, `action_dim`, `num_steps`, `text_config.*`, `action_head_cfg.*`, `expert_config.*`) with zero external crate dependencies; supports `--override key=val` (`precision`, `boundary_bf16`, `ignore`, `ode_steps`, `horizon`, `arch`).
- **Central `ModelRegistry` (`crates/ert-paradigms/src/registry.rs`)**: Pre-registers all built-in embodied architectures (`SmolVLA`, `GR00T-N1.7`, `pi0.5`, `Cosmos-Policy`, `Motus-2.0`, `GR00T-2`, `OpenVLA-OFT`, `pi0-FAST`, `ACT`, `DreamZero`) + out-of-tree `register()`.
- **CLI Commands (`crates/ert-cli/src/main.rs`)**: `embodiedrt models` and `embodiedrt resolve <checkpoint_dir_or_arch> [--override key=val ...]`.
- **Zero-Regression Verification (`thor57`, CUDA 13.2)**: All 5 real-weight VLA/WAM models, `NVFP4` GEMM, `ACT` fallback (`0.13 ms`), and M3.2 50 Hz soak (`+3.0%` p99 jitter, `0` allocs) verified with zero latency regression.

---

## [0.2.0] - 2026-12-22

Major Blackwell performance & memory release: **2.7×–31.5× Unified RAM reduction** via streaming Safetensors loading, native **4-bit Blackwell `NVFP4` (`CUDA_R_4F_E2M1`, `VEC16_UE4M3`)** Tensor Core GEMM (**2.25× speedup over `BF16`**), and boundary-protected `MXFP8-Mixed` tuning.

### 1. Streaming `SafetensorsArchive` Weight Loader (`ert-paradigms/src/weights.rs`)
- **Why**: In `v0.1.0`, `std::fs::read` loaded entire multi-component `.safetensors` files (`6.5 GB` for `GR00T N1.7`, `16.68 GB` for `Motubrain 2.0 Nano`) into Jetson Thor's Unified RAM before uploading only the Action Expert tensors, inflating steady-state RAM Δ to `+7–16 GB` and wasting memory bandwidth/power.
- **Principle & Design Rationale**: Parse only the `~64 KB` JSON header via a zero-dependency streaming parser (`parse_safetensors_header_json`), then seek and read each requested tensor on demand (`File::seek` + `read_exact`) with a direct `BF16` upload fast path—dropping host buffers immediately after GPU transfer so unused VLM/video streams never touch RAM.
- **Verified Evidence (`thor57`, live `tegrastats`)**:
  - `GR00T N1.7-3B`: Unified RAM Δ **`+7,015 MB → +477 MB` (`14.7×` lower, `2.6×` smaller than TensorRT `+1,243 MB`)**, board power `VIN = 39.3 W`, **`Perf/Watt = 1.00 Hz/W` (`2.08×` TensorRT `0.48 Hz/W`)**.
  - `Motubrain 2.0 Nano`: Unified RAM Δ **`+16,073 MB → +511 MB` (`31.5×` lower)**, cold load `8.33s → 5.93s`.
  - `Cosmos-Policy-2B`: `+4,002 MB → +471 MB` (`8.5×` lower); `π0.5 18L`: `+2,241 MB → +662 MB` (`3.4×` lower); `SmolVLA 16L`: `+1,402 MB → +518 MB` (`2.7×` lower).

### 2. Native Blackwell 4-Bit `NVFP4` (`VEC16_UE4M3`) GEMM (`ert-tensor/src/cuda.rs`)
- **Why**: At robotic batch size `B=1`, Action Expert DiT & RUA models are strictly LPDDR5X memory-bandwidth-bound (`GPU Util 50%–56%`, `VDD_GPU 10–15 W`). Cutting weight size from 16-bit (`BF16`) / 8-bit (`FP8`) to 4-bit (`NVFP4`) halves memory traffic again.
- **Principle & Design Rationale**: Uses Blackwell's native `cublasLt` `CUDA_R_4F_E2M1` + `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3` with 128×4 swizzled per-16-element `UE4M3` block scales and a two-level `global_scale × block_scale` factor to preserve dynamic range in 4-bit representation.
- **Verified Evidence (`thor57`)**: `128× [64, 1536]×[6144, 1536]^T` → **`2.25×` speedup over `BF16`** (`1.00 ms` vs `2.25 ms`, `SNR = 21.27 dB`).

### 3. Boundary-Protected `MXFP8-Mixed` (`ert-paradigms/src/adapters/motus2.rs`)
- **Why**: Uniform per-tensor FP8 on `Motubrain 2.0 Nano` suffered from `ReGLU` activation outliers (`SNR 27.37 dB`), while uniform `MXFP8` still saw boundary amplification in the entry/exit Action Expert blocks.
- **Principle & Design Rationale**: Protects the first 2 and last 2 MoT Action Expert blocks (`l < 2 || l + 2 >= 26`) in `BF16` while running the middle 22 blocks in native Blackwell group-32 `MXFP8-VEC32` (`p50 = 76.26 ms`, `SNR = 28.01 dB`, `Cosine = 0.999212`).

---

## [0.1.0] - 2026-12-20

Initial public open-source release of **EmbodiedRT** — a Rust-first deterministic inference engine, runtime, and optimizer for embodied AI (VLA / WAM / multimodal robotics).

### Why & Design Rationale
- **Problem**: Cloud LLM serving engines (`vLLM` / `SGLang`) optimize for high-batch token throughput rather than 20–50 Hz hard real-time control loops; static compilers (`TensorRT`) require 40–66s offline rebuilds, consume 1.5×–2× more board power on `FP16`, and cannot fold embodied ODE loops or enforce RL parity; Python stacks (`LeRobot` / PyTorch Eager) suffer from GIL/GC jitter (`3.3%` GPU util on `π0.5`) and `torch.compile` crashes on Blackwell `sm_110a`.
- **Principle**: Build a zero-CMake, zero-GIL, zero-malloc pure-Rust runtime combining:
  1. **Single-Stream `CudaGraphPool` + Static Memory Pool** (`ert-tensor`, `ert-kernels`) to eliminate CPU launch starvation at `B=1`;
  2. **Unified Train–Infer Preprocessing & `ert-parity` Gates** (`SNR ≥ 30 dB`, `Cosine ≥ 0.999`, GRPO/PPO `KL < 1e-3`) to block silent numerical drift;
  3. **Embodied-Native Real-Time Control** (`ert-realtime`, `ert-bus`, `ert-orchestrator`) enforcing $H \ge d + R + M$, `300 ms` watchdog failover (`CloudEdgeNormal ↔ LocalFallback → SafeDampedStop`), zero-copy `ShmCameraRing`, and P0–P2 MPS/DLA heterogeneous placement.

### Highlights & Verified Evidence (Jetson Thor `thor57`, CUDA 13.2)
- **Five Real Open-Source Checkpoints**:
  - `SmolVLA 16L`: **`12.74 ms`** (`FP8-Mixed`, SNR `30.01 dB`, `524 mJ/infer`, `-33%` energy vs. TensorRT `10.16.2`).
  - `GR00T N1.7-3B 32L DiT`: **`25.35 ms`** / `p99 25.81 ms` (`FP8-E4M3`, SNR `38.27 dB`, **14% faster** & **`-46%` energy** vs. TensorRT `10.16.2`).
  - `π0.5 18L Gemma-300M`: **`40.08 ms`** (`BF16`, SNR `37.54 dB`, **1.41× faster** & **`-37%` energy** vs. TensorRT `10.16.2`).
  - `Cosmos-Policy-LIBERO-Predict2-2B 28L`: **`54.47 ms`** (`FP8-Mixed`, SNR `30.00 dB`, **1.67× faster** than PyTorch CUDAGraph).
  - `Motubrain 2.0 Nano 26L`: **`73.05 ms`** (`MXFP8-VEC32`) / **`87.67 ms`** (`BF16`, SNR `43.01 dB`, faster than PyTorch CUDAGraph `93.17 ms`).
- **Four Embodied Paradigms + Co-Located 50 Hz Soak**: Flow Action Experts, Video WAMs, Autoregressive VLAs (`OpenVLA-OFT`, `π0-FAST`), and Edge Fallback (`ACT`, `0.41 ms` `p99`), sustaining **`+1.6%` p99 jitter**, `0` dropped frames, and `0` runtime allocations alongside `44,209` concurrent P2 GPU GEMMs.
