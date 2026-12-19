# Spec 04 · Real-Time RTC, Heterogeneous Orchestrator, Bus & Python API (`ert-realtime`, `ert-orchestrator`, `ert-bus`, `ert-py`)

## 1. 50 Hz Async RTC Action Queue & Three-State Watchdog (`ert-realtime`)

### 1.1 Async Horizon Safety Budget (Hard Invariant)
Given control frequency $f_{\text{ctrl}}$ (20–50 Hz), end-to-end inference latency $L$ (ms), replanning interval $R$ (steps), and seam blend window $M$ (steps), the expired latency step count is $d = \lceil (L / 1000) \cdot f_{\text{ctrl}} \rceil$, and the runtime enforces:
$$H \ge d + R + M$$
- Startup calls `verify_horizon_budget(H, L, hz, R, M)` returning `margin = H - (d + R + M)`; `margin < 0` rejects async control startup.

### 1.2 Multi-DoF Zero-Allocation Ring Queue (`AsyncRtcQueue` Upgrade Spec)
Phase 0's 1D `Vec<f32>` + `remove(0)` upgrades in M1.2 to a pre-allocated 2D static ring buffer:
- **Static Layout**: Startup-allocated `buf: Vec<f32>` (`max_horizon * action_dim`), `head: usize`, `len: usize`, and `last_action: Vec<f32>` (`action_dim`).
- **Zero-Allocation Update `push_chunk(chunk: &[f32], chunk_h: usize, delay_d: usize, now_ms: f64)`**:
  1. Skip `delay_d` expired steps, keeping `fresh_len = chunk_h.saturating_sub(delay_d).min(max_horizon)`;
  2. Blend the first `m = blend_m.min(self.len).min(fresh_len)` overlapping steps per joint via linear (or RTC soft-mask) weights $w_k \in (0, 1)$:
     $$a_{\text{new}}[k, j] = (1 - w_k)\, a_{\text{old}}[k, j] + w_k\, a_{\text{fresh}}[k, j], \quad w_k = \frac{k + 1}{m + 1}$$
  3. Write in place into the ring buffer and reset `head = 0, len = fresh_len` (zero heap allocations).
- **$O(1)$ Pop `pop_control_step(now_ms: f64, out_action: &mut [f32]) -> FailoverState`**:
  - Advance `head = (head + 1) % max_horizon`, copy the active step into `out_action`, and refresh `last_action`.

### 1.3 Three-State Watchdog FSM (`300 ms` Heartbeat Timeout)
```text
                  timeout > 300ms (fallback available)
CloudEdgeNormal ───────────────────────────────────────▶ LocalFallback
       ▲                                                      │
       │ fresh primary chunk arrives                          │ fallback timeout / queue empty
       └──────────────────────────────────────────────────────┤
                                                              ▼
                                                       SafeDampedStop
```
- **`CloudEdgeNormal`**: Normal execution consuming primary VLA / cloud-edge action chunks.
- **`LocalFallback`**: Triggered when primary heartbeat exceeds `300 ms` and an edge fallback policy is armed; applies the same $M$-step seam blending on handoff to prevent torque discontinuities.
- **`SafeDampedStop`**: Triggered if fallback also times out or the queue empties — **never drops torque abruptly to zero**. Instead, decays velocity smoothly by damping factor $\alpha \in (0.8, 0.95)$ per tick (position mode holds `last_action`; velocity mode applies $v_t = \alpha \cdot v_{t-1} \to 0$) until safely stationary.

---

## 2. Multi-Service Heterogeneous Orchestrator (`ert-orchestrator`)

### 2.1 Priority Tiers & Hardware Targets
| Tier | Example Services | Allowed Targets | Latency SLA |
|---|---|---|---|
| `P0HardRealtime` | Primary VLA (GR00T 2 / π0), `cuVSLAM`, 2D safety detection | `MainGpuMps(quota)`, `OnChipDla(core)` | p99 jitter `< 10%` |
| `P1SoftRealtime` | Isaac ROS `nvblox` (NITROS) | `MainGpuMps(quota)` | Never preempts P0 |
| `P2Background` | Teleop H.265 stream, ASR/TTS, 7B dialog VLM | `OnChipNvenc`, `CpuIsolatedCore`, `ExternalNpu` | Physically isolated from main GPU |

### 2.2 Validation Invariants
1. Sum of `MainGpuMps(p)` quotas on the same main GPU must be `≤ 100%` (reserving ≥ 15% headroom against driver jitter).
2. `ExternalNpu` cross-chip links carry only structured low-bandwidth payloads (text instructions, 6D poses, task events; peak `< 1 MB/s`) — never raw high-res frames or KV tensors.
3. Startup emits an executable isolation manifest (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`, CPU `taskset` core masks, and DLA core assignments).

---

## 3. Zero-Copy Bus (`ert-bus`, Phase 2) & Thin Python API (`ert-py`, M1.4)

### 3.1 `ert-bus` (`zenoh 1.10` + `tonic 0.14` + Isaac ROS NITROS)
- **Same-Host Zero-Copy Sensing**: Maps camera `uint8` frames from Zenoh SHM / Isaac ROS NITROS directly into `ert-tensor::PinnedCameraRing` with zero CPU serialization or copies.
- **Cross-Host Head-of-Line Prevention**: Zenoh telemetry and cloud action delivery use latest-frame overwrite (`DropOldest`) to prevent TCP head-of-line blocking from inflating latency $d$.
- **gRPC Control Plane**: `tonic 0.14` exposes health checks, model hot-swap, and remote `embodiedrt audit` triggers.

### 3.2 `ert-py` (`pyo3 0.30` + `maturin 1.16`, ~200-line Thin Layer)
Provides a 6-line Python API and exports the exact shared preprocessing kernel for training pipelines:
```python
import embodiedrt as ert

# 1. Training pipeline reuses the exact Rust/GPU preprocessing kernel (0 pixel diff)
chw_tensor = ert.preprocess_rgb_u8(raw_hwc_np, out_h=224, out_w=224, preset="imagenet")

# 2. Deterministic inference engine (releases Python GIL inside hot loop)
engine = ert.Engine.load("smolvla-base.safetensors", device="cuda:0")
action_chunk = engine.infer(images=[cam0, cam1], state=qpos, prompt="pick red cup")

# 3. Layer-wise SNR & RL KL parity audit against PyTorch BF16 reference
report = ert.audit_layer_parity(ref_np, infer_np, min_snr_db=30.0)
```
- **Hard Requirement**: `engine.infer(...)` immediately releases the GIL via `py.allow_threads(...)` so Python never stalls the 50 Hz control loop.

---

## 4. Dual-Hardware Verification & Benchmark Protocol

Every PR and milestone records results independently per hardware target; **macOS results never substitute for Jetson Thor verification**:

| Target Hardware | Required Commands | Acceptance Gate |
|---|---|---|
| **Local macOS (`Apple M5 Max`)** | `cargo test --workspace`<br>`cargo test -p ert-kernels --features cubecl-wgpu`<br>`cargo run -p ert-cli -- demo / audit / plan` | Zero warnings, all tests green; Metal GPU identity preproc `max_abs_diff < 1e-6`, resize `SNR ≥ 80 dB`, Norm `SNR ≥ 90 dB` |
| **Jetson Thor (`thor57`, CUDA 13.2)** | `cargo test --workspace`<br>`cargo test -p ert-kernels --features cuda-nvrtc`<br>(M1.3+) `SmolVLA` / `π0` 10-min 50 Hz closed-loop stress test | M1.1b: `cuda-nvrtc` parity green & single-frame preproc `< 1.0 ms`;<br>M1.3: end-to-end p99 `≥ 2.5×` faster than LeRobot PyTorch, `SNR ≥ 30 dB`, 10 min zero dropped frames, runtime `cudaMalloc = 0`;<br>Phase 2/3: 3B VLA `p99 ≤ 55 ms` → `≤ 28 ms` |
