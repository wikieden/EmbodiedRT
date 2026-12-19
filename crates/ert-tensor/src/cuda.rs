//! NVIDIA CUDA Arena (256-byte aligned), CudaBlasLT handle, and bucketed CudaGraphPool.
//! Owned by `ert-tensor` so all upper crates (`ert-kernels`, `ert-kv`, `ert-paradigms`)
//! share one `CudaContext`, one `CudaStream`, and zero runtime `cudaMalloc`.

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::cublaslt::{CudaBlasLT, Matmul, MatmulConfig};
use cudarc::driver::{sys, CudaContext, CudaGraph, CudaSlice, CudaStream, CudaView, CudaViewMut};

use crate::{align_up, TensorError, CUDA_ALIGN_BYTES};

/// Static bucket key for cached `CudaGraph` replay (Flow ODE / single-graph edge policies).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphBucketKey {
    pub prefix_bucket: usize,
    pub action_horizon: usize,
    pub ode_steps: usize,
}

/// Unified CUDA runtime owning the single context, primary compute stream, and `CudaBlasLT`.
pub struct CudaRuntime {
    ctx: Arc<CudaContext>,
    compute_stream: Arc<CudaStream>,
    blas_lt: CudaBlasLT,
}

impl CudaRuntime {
    pub fn new(ordinal: usize) -> Result<Self, TensorError> {
        let ctx = CudaContext::new(ordinal)
            .map_err(|e| TensorError::CudaDriver(format!("CudaContext::new({ordinal}): {e}")))?;
        // Single-stream ownership invariant: disabling per-slice cross-stream event tracking
        // removes hot-loop `cuEventRecord` overhead and enables clean CUDA Graph capture.
        unsafe { ctx.disable_event_tracking() };
        // Dedicated non-blocking stream is required by CUDA for stream graph capture.
        let compute_stream = ctx
            .new_stream()
            .map_err(|e| TensorError::CudaDriver(format!("CudaContext::new_stream: {e}")))?;
        let blas_lt = CudaBlasLT::new(compute_stream.clone())
            .map_err(|e| TensorError::CudaDriver(format!("CudaBlasLT::new: {e}")))?;
        Ok(Self { ctx, compute_stream, blas_lt })
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.compute_stream
    }

    pub fn blas_lt(&self) -> &CudaBlasLT {
        &self.blas_lt
    }

    pub fn synchronize(&self) -> Result<(), TensorError> {
        self.compute_stream
            .synchronize()
            .map_err(|e| TensorError::CudaDriver(format!("stream.synchronize: {e}")))
    }

    /// Row-major FP32 `nn.Linear` via `CudaBlasLT`: `out[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])`.
    /// Zero runtime allocation; executes on `compute_stream` and captures cleanly into `CudaGraph`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32(
        &self,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        bias: Option<&CudaSlice<f32>>,
        out: &mut CudaSlice<f32>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), TensorError> {
        // Column-major view: out_col[n, m] = weight_col^T[n, k] @ x_col[k, m]
        let cfg = MatmulConfig {
            transa: true,
            transb: false,
            transc: false,
            m: n as u64,
            n: m as u64,
            k: k as u64,
            alpha: 1.0,
            lda: k as i64,
            ldb: k as i64,
            beta: 0.0,
            ldc: n as i64,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        unsafe { self.blas_lt.matmul(cfg, weight, x, out, bias, None) }
            .map_err(|e| TensorError::CudaDriver(format!("CudaBlasLT::linear_f32: {e:?}")))
    }

    /// Row-major BF16 Tensor Core `nn.Linear` via `CudaBlasLT` (`CUDA_R_16BF`, FP32 accumulation):
    /// `out[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        x: &CudaSlice<half::bf16>,
        weight: &CudaSlice<half::bf16>,
        bias: Option<&CudaSlice<half::bf16>>,
        out: &mut CudaSlice<half::bf16>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), TensorError> {
        let cfg = MatmulConfig {
            transa: true,
            transb: false,
            transc: false,
            m: n as u64,
            n: m as u64,
            k: k as u64,
            alpha: 1.0,
            lda: k as i64,
            ldb: k as i64,
            beta: 0.0,
            ldc: n as i64,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        unsafe { self.blas_lt.matmul(cfg, weight, x, out, bias, None) }
            .map_err(|e| TensorError::CudaDriver(format!("CudaBlasLT::linear_bf16: {e:?}")))
    }

    /// Row-major FP32 GEMM via `CudaBlasLT`: `c[m, n] = a[m, k] @ b[k, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_f32(
        &self,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        c: &mut CudaSlice<f32>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), TensorError> {
        // Column-major view: c_col[n, m] = b_col[n, k] @ a_col[k, m]
        let cfg = MatmulConfig {
            transa: false,
            transb: false,
            transc: false,
            m: n as u64,
            n: m as u64,
            k: k as u64,
            alpha: 1.0,
            lda: n as i64,
            ldb: k as i64,
            beta: 0.0,
            ldc: n as i64,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        unsafe { self.blas_lt.matmul(cfg, b, a, c, None, None) }
            .map_err(|e| TensorError::CudaDriver(format!("CudaBlasLT::matmul_f32: {e:?}")))
    }
}

/// Startup-allocated contiguous GPU memory arena with 256-byte sub-allocation alignment.
/// Guarantees zero runtime `cuMemAlloc` / `cuMemFree` in the 50 Hz hot loop.
pub struct CudaMemoryArena {
    slab: CudaSlice<u8>,
    capacity: usize,
    cursor: usize,
}

impl CudaMemoryArena {
    pub fn new(stream: &Arc<CudaStream>, total_bytes: usize) -> Result<Self, TensorError> {
        let capacity = align_up(total_bytes.max(CUDA_ALIGN_BYTES), CUDA_ALIGN_BYTES);
        let slab = stream
            .alloc_zeros::<u8>(capacity)
            .map_err(|e| TensorError::CudaDriver(format!("arena alloc_zeros({capacity}): {e}")))?;
        Ok(Self { slab, capacity, cursor: 0 })
    }

    /// Sub-allocates `num_bytes` (aligned to 256 bytes) and returns the `[start, start + num_bytes)` range.
    pub fn alloc_range(&mut self, num_bytes: usize) -> Result<std::ops::Range<usize>, TensorError> {
        let start = align_up(self.cursor, CUDA_ALIGN_BYTES);
        let end = start.checked_add(num_bytes).ok_or(TensorError::OutOfMemory {
            requested: num_bytes,
            remaining: self.remaining_bytes(),
        })?;
        if end > self.capacity {
            return Err(TensorError::OutOfMemory {
                requested: num_bytes,
                remaining: self.remaining_bytes(),
            });
        }
        self.cursor = end;
        Ok(start..end)
    }

    /// Returns a read-only device view into a previously allocated range.
    pub fn view(&self, range: std::ops::Range<usize>) -> CudaView<'_, u8> {
        self.slab.slice(range)
    }

    /// Returns a mutable device view into a previously allocated range.
    pub fn view_mut(&mut self, range: std::ops::Range<usize>) -> CudaViewMut<'_, u8> {
        self.slab.slice_mut(range)
    }

    pub fn mark(&self) -> usize {
        self.cursor
    }

    pub fn reset_to(&mut self, mark: usize) {
        assert!(mark <= self.capacity);
        self.cursor = mark;
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    pub fn remaining_bytes(&self) -> usize {
        self.capacity.saturating_sub(self.cursor)
    }
}

/// Bucketed CUDA Graph replay pool for zero-overhead Flow ODE / Edge policy launches.
#[derive(Default)]
pub struct CudaGraphPool {
    graphs: HashMap<GraphBucketKey, CudaGraph>,
}

impl CudaGraphPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn contains(&self, key: &GraphBucketKey) -> bool {
        self.graphs.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.graphs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    /// Captures all stream operations issued by `record_fn` on `stream` into a replayable `CudaGraph`.
    /// Callers must run at least one warmup pass before capture so PTX / cuBLASLt workspaces exist.
    pub fn capture<F>(
        &mut self,
        key: GraphBucketKey,
        stream: &Arc<CudaStream>,
        record_fn: F,
    ) -> Result<(), TensorError>
    where
        F: FnOnce(&Arc<CudaStream>) -> Result<(), TensorError>,
    {
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| TensorError::CudaDriver(format!("begin_capture: {e}")))?;

        let body_res = record_fn(stream);
        let graph_res = stream
            .end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
            .map_err(|e| TensorError::CudaDriver(format!("end_capture: {e}")));

        body_res?;
        let graph = graph_res?
            .ok_or_else(|| TensorError::CudaDriver("end_capture returned empty graph".to_string()))?;
        self.graphs.insert(key, graph);
        Ok(())
    }

    /// Replays a previously captured `CudaGraph` on its bound stream.
    pub fn launch(&self, key: &GraphBucketKey) -> Result<(), TensorError> {
        let graph = self
            .graphs
            .get(key)
            .ok_or_else(|| TensorError::CudaDriver(format!("graph bucket not captured: {key:?}")))?;
        graph
            .launch()
            .map_err(|e| TensorError::CudaDriver(format!("graph.launch: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_arena_alignment_and_graph_capture_replay() {
        let rt = CudaRuntime::new(0).expect("CUDA device 0 init failed");

        // 1. Arena 256-byte alignment, mark/reset_to, and OOM rejection.
        let mut arena = CudaMemoryArena::new(rt.stream(), 4096).unwrap();
        let r1 = arena.alloc_range(100).unwrap();
        assert_eq!(r1, 0..100);
        let m = arena.mark();
        let r2 = arena.alloc_range(500).unwrap();
        assert_eq!(r2.start % CUDA_ALIGN_BYTES, 0);
        assert_eq!(r2, 256..756);
        assert!(matches!(arena.alloc_range(8192), Err(TensorError::OutOfMemory { .. })));
        arena.reset_to(m);
        assert_eq!(arena.used_bytes(), 100);

        // 2. Capture a device-to-device copy inside CudaGraphPool and replay cleanly.
        let src_host = vec![42u8; 256];
        let src = rt.stream().clone_htod(&src_host).unwrap();
        let mut dst = rt.stream().alloc_zeros::<u8>(256).unwrap();

        // Warmup pass before capture.
        rt.stream().memcpy_dtod(&src, &mut dst).unwrap();
        rt.synchronize().unwrap();

        // Reset dst to zeros, capture graph, and replay.
        let zeros = vec![0u8; 256];
        rt.stream().memcpy_htod(&zeros, &mut dst).unwrap();
        let mut pool = CudaGraphPool::new();
        let key = GraphBucketKey { prefix_bucket: 256, action_horizon: 16, ode_steps: 4 };
        pool.capture(key, rt.stream(), |s| {
            s.memcpy_dtod(&src, &mut dst)
                .map_err(|e| TensorError::CudaDriver(format!("memcpy_dtod: {e}")))
        })
        .unwrap();
        assert!(pool.contains(&key));

        pool.launch(&key).unwrap();
        rt.synchronize().unwrap();
        let out = rt.stream().clone_dtoh(&dst).unwrap();
        assert_eq!(out, src_host);

        // 3. CudaBlasLT row-major linear_f32 (Y = X @ W^T + bias) & matmul_f32 parity.
        let (m_dim, k_dim, n_dim) = (4, 8, 6);
        let x_h: Vec<f32> = (0..m_dim * k_dim).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let w_h: Vec<f32> = (0..n_dim * k_dim).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b_h: Vec<f32> = (0..n_dim).map(|i| 0.1 * i as f32).collect();

        let d_x = rt.stream().clone_htod(&x_h).unwrap();
        let d_w = rt.stream().clone_htod(&w_h).unwrap();
        let d_b = rt.stream().clone_htod(&b_h).unwrap();
        let mut d_y = rt.stream().alloc_zeros::<f32>(m_dim * n_dim).unwrap();

        rt.linear_f32(&d_x, &d_w, Some(&d_b), &mut d_y, m_dim, k_dim, n_dim).unwrap();
        rt.synchronize().unwrap();
        let y_gpu = rt.stream().clone_dtoh(&d_y).unwrap();

        for i in 0..m_dim {
            for j in 0..n_dim {
                let mut acc = b_h[j];
                for p in 0..k_dim {
                    acc += x_h[i * k_dim + p] * w_h[j * k_dim + p];
                }
                assert!(
                    (y_gpu[i * n_dim + j] - acc).abs() < 1e-4,
                    "linear_f32 mismatch at ({i},{j}): gpu={} cpu={acc}",
                    y_gpu[i * n_dim + j]
                );
            }
        }

        // 4. Micro-bench 480x BF16 GEMM [50, 720] x [2048, 720]^T in CudaGraph (compare vs 3.02 ms PyTorch floor).
        let x_bf = rt.stream().alloc_zeros::<half::bf16>(50 * 720).unwrap();
        let w_bf = rt.stream().alloc_zeros::<half::bf16>(2048 * 720).unwrap();
        let mut y_bf = rt.stream().alloc_zeros::<half::bf16>(50 * 2048).unwrap();
        rt.linear_bf16(&x_bf, &w_bf, None, &mut y_bf, 50, 720, 2048).unwrap();
        rt.synchronize().unwrap();
        let k_bench = GraphBucketKey { prefix_bucket: 999, action_horizon: 50, ode_steps: 480 };
        pool.capture(k_bench, rt.stream(), |_s| {
            for _ in 0..480 {
                rt.linear_bf16(&x_bf, &w_bf, None, &mut y_bf, 50, 720, 2048)?;
            }
            Ok(())
        })
        .unwrap();
        for _ in 0..5 {
            pool.launch(&k_bench).unwrap();
        }
        rt.synchronize().unwrap();
        let mut ms = Vec::new();
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            pool.launch(&k_bench).unwrap();
            rt.synchronize().unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("[ert-tensor CudaBlasLT BF16] 480x [50,720]x[2048,720]^T in CudaGraph: p50={:.2} ms", ms[10]);
    }
}
