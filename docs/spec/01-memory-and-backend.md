# Spec 01 · Memory Pool, Tensor Views & GPU Backend (`ert-tensor`)

## 1. Scope & Responsibilities

`ert-tensor` is the lowest-layer foundation crate (zero internal crate dependencies), responsible for:
1. Startup-time pre-allocation of CPU and GPU static memory pools (`StaticMemoryPool` / `CudaMemoryArena`);
2. Non-owning, zero-allocation tensor views (`TensorView` / `TensorViewMut`) and static bucket shape metadata;
3. Unified ownership of the NVIDIA CUDA context (`CudaContext`), primary execution stream (`CudaStream`), `CudaBlasLT` handle, and static-bucketed `CudaGraphPool`.

---

## 2. DType, Device & Shape Contracts

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    U8,
    F16,
    BF16,
    F32,
    I32,
    U32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    WgpuMetal,   // Apple Silicon local development via CubeCL
    Cuda(usize), // NVIDIA GPU ordinal
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorShape {
    pub dims: [usize; 4], // N, C/H, H/S, W/D (unused trailing dims = 1)
    pub rank: u8,
}
```

- **Alignment Requirements**:
  - CPU slices: **64-byte** aligned (cache line / SIMD);
  - GPU device offsets: **256-byte** aligned (`cuMemAlloc` / `CudaBlasLT` / TMA alignment).
- **Error Model**: Hot-loop APIs never `panic` (except invalid startup configuration). Pool exhaustion or shape/dtype mismatches return `Result<T, TensorError>` (`OutOfMemory { requested, remaining }`, `ShapeMismatch`, `DTypeMismatch`, `CudaDriver(String)`).

---

## 3. Static Memory Pool Specifications

### 3.1 CPU `StaticMemoryPool` (Pure-Rust Default)
- Preserve existing `with_capacity`, `alloc_slice`, `reset`, and `used_elems` APIs for backward compatibility.
- Add a byte-level arena (`StaticByteArena`) supporting `alloc_aligned<T>(count, 64)` so multi-dtype buffers (`u8` raw frames, `u32` packed words, `f32` activations and actions) share one pre-allocated slab.
- Support nested **checkpoint / restore** scopes via `mark() -> usize` and `reset_to(mark)` to separate persistent buffers (weights / KV workspaces) from per-frame scratch activations.

### 3.2 CUDA `CudaMemoryArena` (`--features cuda-nvrtc`)
Built on `cudarc 0.19.10`:
- Allocates one contiguous device slab at startup via `stream.alloc_zeros::<u8>(total_bytes)`.
- Sub-allocations advance `cursor = align_up(cursor, 256)` and return `CudaView<'_, u8>` / `CudaViewMut<'_, u8>` with zero `cuMemAlloc` or `cuMemFree` in the hot loop.
- **Jetson Thor (122 GiB Unified Memory) Zero-Copy Camera Ring**:
  - `PinnedCameraRing<const N: usize>` pre-allocates `N = 3` frame slots at startup using mapped pinned memory (`CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE` or `cudarc` pinned host buffers).
  - Camera / NITROS producer threads write directly into the active slot and advance the atomic index; preprocessing kernels read the mapped device pointer directly, eliminating redundant H2D copies.

---

## 4. `CudaStream` & `CudaGraph` Capture/Replay Contract

### 4.1 Stream Responsibilities
- **`compute_stream` (Primary Inference Stream)**: Runs preprocessing → ViT → VLM Prefill → Flow ODE end-to-end; `CudaBlasLT::new(compute_stream.clone())` is bound to this same stream.
- **`io_stream` (Async Sensing Stream)**: Used on discrete GPUs (non-unified memory such as RTX 4090) to overlap next-frame H2D prefetch, synchronized with `compute_stream` via `CudaEvent`.

### 4.2 `CudaGraphPool` (Static Bucketing)
```rust
pub struct GraphBucketKey {
    pub prefix_bucket: usize,  // e.g. 256, 512, 1024
    pub action_horizon: usize, // e.g. 16, 50
    pub ode_steps: usize,      // e.g. 4, 10
}
```
- **Capture Preconditions (Strictly Enforced)**:
  1. All input, output, and KV buffers reside at fixed device addresses inside `CudaMemoryArena` (`FrozenKvWorkspace`);
  2. At least one warmup pass runs prior to capture (completing NVRTC PTX loading and `CudaBlasLT` workspace setup);
  3. Capture wraps the full 4–10 step ODE loop with `stream.begin_capture(CUstreamCaptureMode::cudaStreamCaptureModeThreadLocal)` → `stream.end_capture()` and caches the resulting `CudaGraph` by `GraphBucketKey`.
- **Hot-Loop Replay**: Update only fixed input slots and invoke `graph.launch(&compute_stream)` in a single CPU launch (target CPU launch overhead `< 50 μs`).

---

## 5. Cargo Feature Matrix & Platform Policy

| Feature | Dependency | Target Platform | Role & Verification Status |
|---|---|---|---|
| `default` (none) | Zero external crates | macOS / Linux / Jetson | Pure-Rust CPU reference and offline CI (verified on Mac + `thor57`) |
| `cubecl-wgpu` | `cubecl = "0.11.0"` (`wgpu`) | macOS Apple Silicon | Local Metal GPU kernel development & parity (verified on M5 Max) |
| `cuda-nvrtc` | `cudarc = "0.19.10"` (`driver`, `nvrtc`, `cublaslt`, `cuda-version-from-build-system`) | Linux / Jetson Thor | **Tier-1 NVIDIA production base** (zero LLVM / zero CMake) |
| `cutile` | `NVIDIA/cuda-rust` (`cutile-rs 0.4`) | Linux `sm_80+` / Thor (`rustc 1.99.1+`) | Phase 2 optional Blackwell Tile GEMM / FlashAttention / NVFP4 acceleration |
| `tensorrt` | `ert-trt-sys` | Linux / Jetson DLA | Phase 2 optional TensorRT `.engine` and on-chip DLA offload |

> Explicit Exclusion: `cubecl-cuda 0.11.4` is excluded from the Jetson Thor production path due to upstream `cubecl-llvm` / `pliron-llvm` link breakage on `aarch64` Linux.
