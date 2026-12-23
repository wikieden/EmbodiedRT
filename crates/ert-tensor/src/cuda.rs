//! NVIDIA CUDA Arena (256-byte aligned), CudaBlasLT handle, and bucketed CudaGraphPool.
//! Owned by `ert-tensor` so all upper crates (`ert-kernels`, `ert-kv`, `ert-paradigms`)
//! share one `CudaContext`, one `CudaStream`, and zero runtime `cudaMalloc`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cudarc::cublaslt::{result as lt_result, sys as lt_sys, CudaBlasLT, Matmul, MatmulConfig};
use cudarc::driver::{sys, CudaContext, CudaGraph, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut};

use crate::{align_up, TensorError, CUDA_ALIGN_BYTES};

/// Static bucket key for cached `CudaGraph` replay (Flow ODE / single-graph edge policies).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphBucketKey {
    pub prefix_bucket: usize,
    pub action_horizon: usize,
    pub ode_steps: usize,
}

/// Cache key for startup-autotuned `cublasLt` Blackwell SM110 algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct AlgoKey {
    /// 0 = BF16 linear, 1 = FP8-E4M3 linear, 2 = BF16 BMM (A @ B^T), 3 = BF16 BMM (A @ B)
    kind: u8,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    has_bias: bool,
}

/// Unified CUDA runtime owning the single context, primary compute stream, and `CudaBlasLT`.
pub struct CudaRuntime {
    ctx: Arc<CudaContext>,
    compute_stream: Arc<CudaStream>,
    blas_lt: CudaBlasLT,
    lt_handle: lt_sys::cublasLtHandle_t,
    lt_workspace: CudaSlice<u8>,
    algo_cache: Mutex<HashMap<AlgoKey, lt_sys::cublasLtMatmulAlgo_t>>,
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

impl Drop for CudaRuntime {
    fn drop(&mut self) {
        if !self.lt_handle.is_null() {
            let _ = unsafe { lt_result::destroy_handle(self.lt_handle) };
            self.lt_handle = std::ptr::null_mut();
        }
    }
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
        let lt_handle = lt_result::create_handle()
            .map_err(|e| TensorError::CudaDriver(format!("cublasLtCreate: {e:?}")))?;
        let lt_workspace = unsafe { compute_stream.alloc::<u8>(33_554_432) }
            .map_err(|e| TensorError::CudaDriver(format!("alloc lt_workspace: {e}")))?;
        Ok(Self {
            ctx,
            compute_stream,
            blas_lt,
            lt_handle,
            lt_workspace,
            algo_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Selects and caches the fastest `cublasLt` algorithm on this GPU by timing up to 16
    /// heuristic candidates once per unique shape (outside `CudaGraph` capture).
    #[allow(clippy::too_many_arguments)]
    unsafe fn select_or_tune_algo(
        &self,
        key: AlgoKey,
        desc: lt_sys::cublasLtMatmulDesc_t,
        a_ptr: *const core::ffi::c_void,
        a_layout: lt_sys::cublasLtMatrixLayout_t,
        b_ptr: *const core::ffi::c_void,
        b_layout: lt_sys::cublasLtMatrixLayout_t,
        d_ptr: *mut core::ffi::c_void,
        d_layout: lt_sys::cublasLtMatrixLayout_t,
        ws_ptr: *mut core::ffi::c_void,
        ws_size: usize,
    ) -> Result<lt_sys::cublasLtMatmulAlgo_t, TensorError> {
        if let Some(&cached) = self.algo_cache.lock().unwrap().get(&key) {
            return Ok(cached);
        }

        let pref = lt_result::create_matmul_pref()
            .map_err(|e| TensorError::CudaDriver(format!("create_pref: {e:?}")))?;
        let _ = unsafe {
            lt_result::set_matmul_pref_attribute(
                pref,
                lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &ws_size as *const _ as *const _,
                core::mem::size_of_val(&ws_size),
            )
        };

        const MAX_CANDS: usize = 16;
        let mut results: [lt_sys::cublasLtMatmulHeuristicResult_t; MAX_CANDS] =
            unsafe { core::mem::zeroed() };
        let mut found: core::ffi::c_int = 0;
        let st = unsafe {
            lt_sys::cublasLtMatmulAlgoGetHeuristic(
                self.lt_handle,
                desc,
                a_layout,
                b_layout,
                d_layout,
                d_layout,
                pref,
                MAX_CANDS as core::ffi::c_int,
                results.as_mut_ptr(),
                &mut found,
            )
        };
        let _ = unsafe { lt_result::destroy_matmul_pref(pref) };
        if st != lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS || found <= 0 {
            return Err(TensorError::CudaDriver(format!(
                "cublasLtMatmulAlgoGetHeuristic failed: st={st:?}, found={found}, key={key:?}"
            )));
        }

        let n_cands = (found as usize).min(MAX_CANDS);
        let mut best_algo = results[0].algo;

        // Only auto-tune when stream is NOT capturing (warmup runs before CudaGraph capture).
        let mut cap_status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let _ = unsafe { sys::cuStreamIsCapturing(self.compute_stream.cu_stream(), &mut cap_status) };
        if cap_status == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE && n_cands > 1 {
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let cu_s = self.compute_stream.cu_stream() as lt_sys::cudaStream_t;
            let mut best_ns = u128::MAX;
            for cand in results.iter().take(n_cands) {
                if cand.state != lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    || cand.workspaceSize > ws_size
                {
                    continue;
                }
                // Warmup 1x
                let s0 = unsafe {
                    lt_sys::cublasLtMatmul(
                        self.lt_handle,
                        desc,
                        &alpha as *const _ as *const _,
                        a_ptr,
                        a_layout,
                        b_ptr,
                        b_layout,
                        &beta as *const _ as *const _,
                        d_ptr as *const _,
                        d_layout,
                        d_ptr,
                        d_layout,
                        &cand.algo,
                        ws_ptr,
                        ws_size,
                        cu_s,
                    )
                };
                if s0 != lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    continue;
                }
                let _ = self.compute_stream.synchronize();
                let t0 = Instant::now();
                for _ in 0..3 {
                    let _ = unsafe {
                        lt_sys::cublasLtMatmul(
                            self.lt_handle,
                            desc,
                            &alpha as *const _ as *const _,
                            a_ptr,
                            a_layout,
                            b_ptr,
                            b_layout,
                            &beta as *const _ as *const _,
                            d_ptr as *const _,
                            d_layout,
                            d_ptr,
                            d_layout,
                            &cand.algo,
                            ws_ptr,
                            ws_size,
                            cu_s,
                        )
                    };
                }
                let _ = self.compute_stream.synchronize();
                let elapsed = t0.elapsed().as_nanos();
                if elapsed < best_ns {
                    best_ns = elapsed;
                    best_algo = cand.algo;
                }
            }
        }

        self.algo_cache.lock().unwrap().insert(key, best_algo);
        Ok(best_algo)
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Returns the number of Streaming Multiprocessors (`CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`)
    /// on the active CUDA device (e.g., `20` on Jetson Thor, `170` on RTX 5090, `188` on RTX PRO 6000).
    pub fn sm_count(&self) -> usize {
        self.ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map(|v| v.max(1) as usize)
            .unwrap_or(1)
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

    /// Row-major BF16 Tensor Core `nn.Linear` via auto-tuned `cublasLt` (`CUDA_R_16BF`, FP32 acc):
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
        let map_lt = |ctx: &str, e: cudarc::cublaslt::result::CublasError| {
            TensorError::CudaDriver(format!("cublasLt BF16 {ctx}: {e:?}"))
        };
        let stream = &self.compute_stream;
        let (a_ptr, _ga) = weight.device_ptr(stream);
        let (b_ptr, _gb) = x.device_ptr(stream);
        let (d_ptr, _gd) = out.device_ptr_mut(stream);
        let (ws_ptr, _gws) = self.lt_workspace.device_ptr(stream);
        let ws_size = self.lt_workspace.len();

        unsafe {
            let desc = lt_result::create_matmul_desc(
                lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt_sys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| map_lt("create_matmul_desc", e))?;
            let trans_a: i32 = 1; // CUBLAS_OP_T
            let trans_b: i32 = 0; // CUBLAS_OP_N
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                &trans_a as *const _ as *const _,
                core::mem::size_of_val(&trans_a),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                &trans_b as *const _ as *const _,
                core::mem::size_of_val(&trans_b),
            );

            let _bias_guard;
            if let Some(b) = bias {
                let (bp, bg) = b.device_ptr(stream);
                _bias_guard = Some(bg);
                let ep = lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
                let bp_ptr = bp as *const core::ffi::c_void;
                let b_dtype = lt_sys::cudaDataType_t::CUDA_R_16BF;
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    &ep as *const _ as *const _,
                    core::mem::size_of_val(&ep),
                );
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    &bp_ptr as *const _ as *const _,
                    core::mem::size_of_val(&bp_ptr),
                );
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    &b_dtype as *const _ as *const _,
                    core::mem::size_of_val(&b_dtype),
                );
            }

            let a_layout = lt_result::create_matrix_layout(lt_sys::cudaDataType_t::CUDA_R_16BF, k as u64, n as u64, k as i64)
                .map_err(|e| map_lt("a_layout", e))?;
            let b_layout = lt_result::create_matrix_layout(lt_sys::cudaDataType_t::CUDA_R_16BF, k as u64, m as u64, k as i64)
                .map_err(|e| map_lt("b_layout", e))?;
            let d_layout = lt_result::create_matrix_layout(lt_sys::cudaDataType_t::CUDA_R_16BF, n as u64, m as u64, n as i64)
                .map_err(|e| map_lt("d_layout", e))?;

            let key = AlgoKey { kind: 0, batch: 1, m, k, n, has_bias: bias.is_some() };
            let res = self
                .select_or_tune_algo(
                    key,
                    desc,
                    a_ptr as *const _,
                    a_layout,
                    b_ptr as *const _,
                    b_layout,
                    d_ptr as *mut _,
                    d_layout,
                    ws_ptr as *mut _,
                    ws_size,
                )
                .and_then(|algo| {
                    let alpha: f32 = 1.0;
                    let beta: f32 = 0.0;
                    let st = lt_sys::cublasLtMatmul(
                        self.lt_handle,
                        desc,
                        &alpha as *const _ as *const _,
                        a_ptr as *const _,
                        a_layout,
                        b_ptr as *const _,
                        b_layout,
                        &beta as *const _ as *const _,
                        d_ptr as *const _,
                        d_layout,
                        d_ptr as *mut _,
                        d_layout,
                        &algo,
                        ws_ptr as *mut _,
                        ws_size,
                        stream.cu_stream() as lt_sys::cudaStream_t,
                    );
                    if st == lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                        Ok(())
                    } else {
                        Err(TensorError::CudaDriver(format!("cublasLtMatmul BF16 status={st:?}")))
                    }
                });

            let _ = lt_result::destroy_matrix_layout(a_layout);
            let _ = lt_result::destroy_matrix_layout(b_layout);
            let _ = lt_result::destroy_matrix_layout(d_layout);
            let _ = lt_result::destroy_matmul_desc(desc);
            res
        }
    }

    /// Row-major BF16 Tensor Core `nn.Linear` with fused `GELU + Bias` epilogue (`CUBLASLT_EPILOGUE_GELU_BIAS`):
    /// `out[m, n] = gelu(x[m, k] @ weight[n, k]^T + bias[n])` — eliminates standalone GELU kernel launch & DRAM round-trip!
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_gelu(
        &self,
        x: &CudaSlice<half::bf16>,
        weight: &CudaSlice<half::bf16>,
        bias: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), TensorError> {
        let map_lt = |ctx: &str, e: cudarc::cublaslt::result::CublasError| {
            TensorError::CudaDriver(format!("cublasLt BF16 GELU {ctx}: {e:?}"))
        };
        let stream = &self.compute_stream;
        let (a_ptr, _ga) = weight.device_ptr(stream);
        let (b_ptr, _gb) = x.device_ptr(stream);
        let (d_ptr, _gd) = out.device_ptr_mut(stream);
        let (bp, _gbias) = bias.device_ptr(stream);
        let (ws_ptr, _gws) = self.lt_workspace.device_ptr(stream);
        let ws_size = self.lt_workspace.len();

        unsafe {
            let desc = lt_result::create_matmul_desc(
                lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt_sys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| map_lt("create_matmul_desc", e))?;
            let trans_a: i32 = 1;
            let trans_b: i32 = 0;
            let ep = lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_BIAS;
            let bp_ptr = bp as *const core::ffi::c_void;
            let b_dtype = lt_sys::cudaDataType_t::CUDA_R_16BF;
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                &trans_a as *const _ as *const _,
                core::mem::size_of_val(&trans_a),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                &trans_b as *const _ as *const _,
                core::mem::size_of_val(&trans_b),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                &ep as *const _ as *const _,
                core::mem::size_of_val(&ep),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bp_ptr as *const _ as *const _,
                core::mem::size_of_val(&bp_ptr),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                &b_dtype as *const _ as *const _,
                core::mem::size_of_val(&b_dtype),
            );

            let a_layout = lt_result::create_matrix_layout(lt_sys::cudaDataType_t::CUDA_R_16BF, k as u64, n as u64, k as i64)
                .map_err(|e| map_lt("a_layout", e))?;
            let b_layout = lt_result::create_matrix_layout(lt_sys::cudaDataType_t::CUDA_R_16BF, k as u64, m as u64, k as i64)
                .map_err(|e| map_lt("b_layout", e))?;
            let d_layout = lt_result::create_matrix_layout(lt_sys::cudaDataType_t::CUDA_R_16BF, n as u64, m as u64, n as i64)
                .map_err(|e| map_lt("d_layout", e))?;

            let key = AlgoKey { kind: 4, batch: 1, m, k, n, has_bias: true };
            let res = self
                .select_or_tune_algo(
                    key,
                    desc,
                    a_ptr as *const _,
                    a_layout,
                    b_ptr as *const _,
                    b_layout,
                    d_ptr as *mut _,
                    d_layout,
                    ws_ptr as *mut _,
                    ws_size,
                )
                .and_then(|algo| {
                    let alpha: f32 = 1.0;
                    let beta: f32 = 0.0;
                    let st = lt_sys::cublasLtMatmul(
                        self.lt_handle,
                        desc,
                        &alpha as *const _ as *const _,
                        a_ptr as *const _,
                        a_layout,
                        b_ptr as *const _,
                        b_layout,
                        &beta as *const _ as *const _,
                        d_ptr as *const _,
                        d_layout,
                        d_ptr as *mut _,
                        d_layout,
                        &algo,
                        ws_ptr as *mut _,
                        ws_size,
                        stream.cu_stream() as lt_sys::cudaStream_t,
                    );
                    if st == lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                        Ok(())
                    } else {
                        Err(TensorError::CudaDriver(format!("cublasLtMatmul BF16 GELU status={st:?}")))
                    }
                });

            let _ = lt_result::destroy_matrix_layout(a_layout);
            let _ = lt_result::destroy_matrix_layout(b_layout);
            let _ = lt_result::destroy_matrix_layout(d_layout);
            let _ = lt_result::destroy_matmul_desc(desc);
            res
        }
    }

    /// Native Blackwell/Hopper FP8 (`CUDA_R_8F_E4M3`) Tensor Core `nn.Linear` via `cublasLt`:
    /// `out_bf16[m, n] = (x_fp8[m, k] * x_scale) @ (weight_fp8[n, k] * w_scale)^T (+ bias_bf16[n])`.
    /// Cuts weight memory bandwidth 2x vs BF16 while accumulating in FP32 and writing BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_e4m3(
        &self,
        x_fp8: &CudaSlice<u8>,
        x_scale: &CudaSlice<f32>,
        weight_fp8: &CudaSlice<u8>,
        w_scale: &CudaSlice<f32>,
        bias_bf16: Option<&CudaSlice<half::bf16>>,
        out_bf16: &mut CudaSlice<half::bf16>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), TensorError> {
        let map_lt = |ctx: &str, e: cudarc::cublaslt::result::CublasError| {
            TensorError::CudaDriver(format!("cublasLt FP8 {ctx}: {e:?}"))
        };
        let stream = &self.compute_stream;
        let (a_ptr, _ga) = weight_fp8.device_ptr(stream);
        let (b_ptr, _gb) = x_fp8.device_ptr(stream);
        let (d_ptr, _gd) = out_bf16.device_ptr_mut(stream);
        let (a_scale_ptr, _gas) = w_scale.device_ptr(stream);
        let (b_scale_ptr, _gbs) = x_scale.device_ptr(stream);
        let (ws_ptr, _gws) = self.lt_workspace.device_ptr(stream);
        let ws_size = self.lt_workspace.len();

        unsafe {
            let desc = lt_result::create_matmul_desc(
                lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt_sys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| map_lt("create_matmul_desc", e))?;

            let trans_a: i32 = 1; // CUBLAS_OP_T
            let trans_b: i32 = 0; // CUBLAS_OP_N
            let fast_acc: i8 = 1;
            let a_sc_dev = a_scale_ptr as *const core::ffi::c_void;
            let b_sc_dev = b_scale_ptr as *const core::ffi::c_void;

            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                &trans_a as *const _ as *const _,
                core::mem::size_of_val(&trans_a),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                &trans_b as *const _ as *const _,
                core::mem::size_of_val(&trans_b),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                &fast_acc as *const _ as *const _,
                core::mem::size_of_val(&fast_acc),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                &a_sc_dev as *const _ as *const _,
                core::mem::size_of_val(&a_sc_dev),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                &b_sc_dev as *const _ as *const _,
                core::mem::size_of_val(&b_sc_dev),
            );

            let _bias_guard;
            if let Some(bias) = bias_bf16 {
                let (bp, bg) = bias.device_ptr(stream);
                _bias_guard = Some(bg);
                let ep = lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
                let bp_ptr = bp as *const core::ffi::c_void;
                let b_dtype = lt_sys::cudaDataType_t::CUDA_R_16BF;
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    &ep as *const _ as *const _,
                    core::mem::size_of_val(&ep),
                );
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    &bp_ptr as *const _ as *const _,
                    core::mem::size_of_val(&bp_ptr),
                );
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    &b_dtype as *const _ as *const _,
                    core::mem::size_of_val(&b_dtype),
                );
            }

            // Column-major view: D[n, m] = A^T[n, k] @ B[k, m]
            let a_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                k as u64,
                n as u64,
                k as i64,
            )
            .map_err(|e| map_lt("a_layout", e))?;
            let b_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                k as u64,
                m as u64,
                k as i64,
            )
            .map_err(|e| map_lt("b_layout", e))?;
            let d_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_16BF,
                n as u64,
                m as u64,
                n as i64,
            )
            .map_err(|e| map_lt("d_layout", e))?;

            let key = AlgoKey {
                kind: 1,
                batch: 1,
                m,
                k,
                n,
                has_bias: bias_bf16.is_some(),
            };
            let res = self
                .select_or_tune_algo(
                    key,
                    desc,
                    a_ptr as *const _,
                    a_layout,
                    b_ptr as *const _,
                    b_layout,
                    d_ptr as *mut _,
                    d_layout,
                    ws_ptr as *mut _,
                    ws_size,
                )
                .and_then(|algo| {
                    let alpha: f32 = 1.0;
                    let beta: f32 = 0.0;
                    let st = lt_sys::cublasLtMatmul(
                        self.lt_handle,
                        desc,
                        &alpha as *const _ as *const _,
                        a_ptr as *const _,
                        a_layout,
                        b_ptr as *const _,
                        b_layout,
                        &beta as *const _ as *const _,
                        d_ptr as *const _,
                        d_layout,
                        d_ptr as *mut _,
                        d_layout,
                        &algo,
                        ws_ptr as *mut _,
                        ws_size,
                        stream.cu_stream() as lt_sys::cudaStream_t,
                    );
                    if st == lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                        Ok(())
                    } else {
                        Err(TensorError::CudaDriver(format!("cublasLtMatmul FP8 status={st:?}")))
                    }
                });

            let _ = lt_result::destroy_matrix_layout(a_layout);
            let _ = lt_result::destroy_matrix_layout(b_layout);
            let _ = lt_result::destroy_matrix_layout(d_layout);
            let _ = lt_result::destroy_matmul_desc(desc);
            res
        }
    }

    /// Computes NVIDIA Blackwell `cublasLt` 128×4 swizzled scale buffer length (in bytes)
    /// for a `[rows, k]` MXFP8 (`VEC32_UE8M0`) matrix (`k` must be a multiple of 32).
    pub fn mxfp8_swizzled_scale_len(rows: usize, k: usize) -> usize {
        let k_blocks = k.div_ceil(32);
        let r_tiles = rows.div_ceil(128);
        let k_tiles = k_blocks.div_ceil(4);
        r_tiles * k_tiles * 512
    }

    /// Computes NVIDIA Blackwell `cublasLt` 128×4 swizzled byte offset for `(row, kb)`
    /// where `kb = k_idx / 32` and `k_blocks = k / 32`.
    #[inline]
    pub fn mxfp8_swizzle_offset(row: usize, kb: usize, k_blocks: usize) -> usize {
        let k_tiles = k_blocks.div_ceil(4);
        let tile_r = row / 128;
        let tile_k = kb / 4;
        let r_in = row % 128;
        let k_in = kb % 4;
        (tile_r * k_tiles + tile_k) * 512 + (r_in % 32) * 16 + (r_in / 32) * 4 + k_in
    }

    /// Native Blackwell (`sm_100` / `sm_110a`) Block-Scaled **MXFP8 (`VEC32_UE8M0`)** Tensor Core
    /// `nn.Linear` via `cublasLt` (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 2`):
    /// `out_bf16[m, n] = dequant_vec32(x_fp8[m, k], x_scales_ue8m0) @ dequant_vec32(weight_fp8[n, k], w_scales_ue8m0)^T (+ bias)`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mxfp8_vec32(
        &self,
        x_fp8: &CudaSlice<u8>,
        x_scales_ue8m0: &CudaSlice<u8>,
        weight_fp8: &CudaSlice<u8>,
        w_scales_ue8m0: &CudaSlice<u8>,
        bias_bf16: Option<&CudaSlice<half::bf16>>,
        out_bf16: &mut CudaSlice<half::bf16>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), TensorError> {
        let map_lt = |ctx: &str, e: cudarc::cublaslt::result::CublasError| {
            TensorError::CudaDriver(format!("cublasLt MXFP8 {ctx}: {e:?}"))
        };
        let stream = &self.compute_stream;
        let (a_ptr, _ga) = weight_fp8.device_ptr(stream);
        let (b_ptr, _gb) = x_fp8.device_ptr(stream);
        let (d_ptr, _gd) = out_bf16.device_ptr_mut(stream);
        let (a_scale_ptr, _gas) = w_scales_ue8m0.device_ptr(stream);
        let (b_scale_ptr, _gbs) = x_scales_ue8m0.device_ptr(stream);
        let (ws_ptr, _gws) = self.lt_workspace.device_ptr(stream);
        let ws_size = self.lt_workspace.len();

        unsafe {
            let desc = lt_result::create_matmul_desc(
                lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt_sys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| map_lt("create_matmul_desc", e))?;

            let trans_a: i32 = 1; // CUBLAS_OP_T
            let trans_b: i32 = 0; // CUBLAS_OP_N
            let scale_mode_vec32: i32 = 2; // CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0
            let a_sc_dev = a_scale_ptr as *const core::ffi::c_void;
            let b_sc_dev = b_scale_ptr as *const core::ffi::c_void;

            // Raw enum values verified in CUDA 13.2 cublasLt.h:
            // CUBLASLT_MATMUL_DESC_A_SCALE_MODE = 31, CUBLASLT_MATMUL_DESC_B_SCALE_MODE = 32
            let attr_a_scale_mode: lt_sys::cublasLtMatmulDescAttributes_t = core::mem::transmute(31u32);
            let attr_b_scale_mode: lt_sys::cublasLtMatmulDescAttributes_t = core::mem::transmute(32u32);

            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                &trans_a as *const _ as *const _,
                core::mem::size_of_val(&trans_a),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                &trans_b as *const _ as *const _,
                core::mem::size_of_val(&trans_b),
            );
            lt_result::set_matmul_desc_attribute(
                desc,
                attr_a_scale_mode,
                &scale_mode_vec32 as *const _ as *const _,
                core::mem::size_of_val(&scale_mode_vec32),
            )
            .map_err(|e| map_lt("A_SCALE_MODE=VEC32_UE8M0", e))?;
            lt_result::set_matmul_desc_attribute(
                desc,
                attr_b_scale_mode,
                &scale_mode_vec32 as *const _ as *const _,
                core::mem::size_of_val(&scale_mode_vec32),
            )
            .map_err(|e| map_lt("B_SCALE_MODE=VEC32_UE8M0", e))?;
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                &a_sc_dev as *const _ as *const _,
                core::mem::size_of_val(&a_sc_dev),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                &b_sc_dev as *const _ as *const _,
                core::mem::size_of_val(&b_sc_dev),
            );

            let _bias_guard;
            if let Some(bias) = bias_bf16 {
                let (bp, bg) = bias.device_ptr(stream);
                _bias_guard = Some(bg);
                let ep = lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
                let bp_ptr = bp as *const core::ffi::c_void;
                let b_dtype = lt_sys::cudaDataType_t::CUDA_R_16BF;
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    &ep as *const _ as *const _,
                    core::mem::size_of_val(&ep),
                );
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    &bp_ptr as *const _ as *const _,
                    core::mem::size_of_val(&bp_ptr),
                );
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    &b_dtype as *const _ as *const _,
                    core::mem::size_of_val(&b_dtype),
                );
            }

            let a_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                k as u64,
                n as u64,
                k as i64,
            )
            .map_err(|e| map_lt("a_layout", e))?;
            let b_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                k as u64,
                m as u64,
                k as i64,
            )
            .map_err(|e| map_lt("b_layout", e))?;
            let d_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_16BF,
                n as u64,
                m as u64,
                n as i64,
            )
            .map_err(|e| map_lt("d_layout", e))?;

            let key = AlgoKey {
                kind: 4,
                batch: 1,
                m,
                k,
                n,
                has_bias: bias_bf16.is_some(),
            };
            let res = self
                .select_or_tune_algo(
                    key,
                    desc,
                    a_ptr as *const _,
                    a_layout,
                    b_ptr as *const _,
                    b_layout,
                    d_ptr as *mut _,
                    d_layout,
                    ws_ptr as *mut _,
                    ws_size,
                )
                .and_then(|algo| {
                    let alpha: f32 = 1.0;
                    let beta: f32 = 0.0;
                    let st = lt_sys::cublasLtMatmul(
                        self.lt_handle,
                        desc,
                        &alpha as *const _ as *const _,
                        a_ptr as *const _,
                        a_layout,
                        b_ptr as *const _,
                        b_layout,
                        &beta as *const _ as *const _,
                        d_ptr as *const _,
                        d_layout,
                        d_ptr as *mut _,
                        d_layout,
                        &algo,
                        ws_ptr as *mut _,
                        ws_size,
                        stream.cu_stream() as lt_sys::cudaStream_t,
                    );
                    if st == lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                        Ok(())
                    } else {
                        Err(TensorError::CudaDriver(format!("cublasLtMatmul MXFP8 status={st:?}")))
                    }
                });

            let _ = lt_result::destroy_matrix_layout(a_layout);
            let _ = lt_result::destroy_matrix_layout(b_layout);
            let _ = lt_result::destroy_matrix_layout(d_layout);
            let _ = lt_result::destroy_matmul_desc(desc);
            res
        }
    }

    /// Computes NVIDIA Blackwell `cublasLt` 128×4 swizzled scale buffer length (in bytes)
    /// for a `[rows, k]` **NVFP4 (`VEC16_UE4M3`)** matrix (`k` must be a multiple of 16).
    pub fn nvfp4_swizzled_scale_len(rows: usize, k: usize) -> usize {
        let k_blocks = k.div_ceil(16);
        let r_tiles = rows.div_ceil(128);
        let k_tiles = k_blocks.div_ceil(4);
        r_tiles * k_tiles * 512
    }

    /// Computes NVIDIA Blackwell `cublasLt` 128×4 swizzled byte offset for `(row, kb)`
    /// where `kb = k_idx / 16` and `k_blocks = k / 16`.
    #[inline]
    pub fn nvfp4_swizzle_offset(row: usize, kb: usize, k_blocks: usize) -> usize {
        Self::mxfp8_swizzle_offset(row, kb, k_blocks)
    }

    /// Native Blackwell (`sm_100` / `sm_110a`) 4-bit **NVFP4 (`CUDA_R_4F_E2M1`, `VEC16_UE4M3`)**
    /// Tensor Core `nn.Linear` via `cublasLt` (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1`):
    /// `out_bf16[m, n] = alpha * dequant_vec16(x_fp4[m, k], x_scales_ue4m3) @ dequant_vec16(w_fp4[n, k], w_scales_ue4m3)^T (+ bias)`.
    /// Cuts weight memory traffic **4× vs BF16** (and **2× vs FP8**) on bandwidth-bound `B=1` DiT loops.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_nvfp4_vec16(
        &self,
        x_fp4_packed: &CudaSlice<u8>,
        x_scales_ue4m3: &CudaSlice<u8>,
        weight_fp4_packed: &CudaSlice<u8>,
        w_scales_ue4m3: &CudaSlice<u8>,
        alpha: f32,
        bias_bf16: Option<&CudaSlice<half::bf16>>,
        out_bf16: &mut CudaSlice<half::bf16>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), TensorError> {
        let map_lt = |ctx: &str, e: cudarc::cublaslt::result::CublasError| {
            TensorError::CudaDriver(format!("cublasLt NVFP4 {ctx}: {e:?}"))
        };
        let stream = &self.compute_stream;
        let (a_ptr, _ga) = weight_fp4_packed.device_ptr(stream);
        let (b_ptr, _gb) = x_fp4_packed.device_ptr(stream);
        let (d_ptr, _gd) = out_bf16.device_ptr_mut(stream);
        let (a_scale_ptr, _gas) = w_scales_ue4m3.device_ptr(stream);
        let (b_scale_ptr, _gbs) = x_scales_ue4m3.device_ptr(stream);
        let (ws_ptr, _gws) = self.lt_workspace.device_ptr(stream);
        let ws_size = self.lt_workspace.len();

        unsafe {
            let desc = lt_result::create_matmul_desc(
                lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt_sys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| map_lt("create_matmul_desc", e))?;

            let trans_a: i32 = 1; // CUBLAS_OP_T
            let trans_b: i32 = 0; // CUBLAS_OP_N
            let scale_mode_vec16: i32 = 1; // CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
            let a_sc_dev = a_scale_ptr as *const core::ffi::c_void;
            let b_sc_dev = b_scale_ptr as *const core::ffi::c_void;

            let attr_a_scale_mode: lt_sys::cublasLtMatmulDescAttributes_t = core::mem::transmute(31u32);
            let attr_b_scale_mode: lt_sys::cublasLtMatmulDescAttributes_t = core::mem::transmute(32u32);
            // CUDA_R_4F_E2M1 = 33 (verified in CUDA 13.2 library_types.h)
            let dtype_fp4_e2m1: lt_sys::cudaDataType_t = core::mem::transmute(33u32);

            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                &trans_a as *const _ as *const _,
                core::mem::size_of_val(&trans_a),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                &trans_b as *const _ as *const _,
                core::mem::size_of_val(&trans_b),
            );
            lt_result::set_matmul_desc_attribute(
                desc,
                attr_a_scale_mode,
                &scale_mode_vec16 as *const _ as *const _,
                core::mem::size_of_val(&scale_mode_vec16),
            )
            .map_err(|e| map_lt("A_SCALE_MODE=VEC16_UE4M3", e))?;
            lt_result::set_matmul_desc_attribute(
                desc,
                attr_b_scale_mode,
                &scale_mode_vec16 as *const _ as *const _,
                core::mem::size_of_val(&scale_mode_vec16),
            )
            .map_err(|e| map_lt("B_SCALE_MODE=VEC16_UE4M3", e))?;
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                &a_sc_dev as *const _ as *const _,
                core::mem::size_of_val(&a_sc_dev),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                &b_sc_dev as *const _ as *const _,
                core::mem::size_of_val(&b_sc_dev),
            );

            let _bias_guard;
            if let Some(bias) = bias_bf16 {
                let (bp, bg) = bias.device_ptr(stream);
                _bias_guard = Some(bg);
                let ep = lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
                let bp_ptr = bp as *const core::ffi::c_void;
                let b_dtype = lt_sys::cudaDataType_t::CUDA_R_16BF;
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    &ep as *const _ as *const _,
                    core::mem::size_of_val(&ep),
                );
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    &bp_ptr as *const _ as *const _,
                    core::mem::size_of_val(&bp_ptr),
                );
                let _ = lt_result::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    &b_dtype as *const _ as *const _,
                    core::mem::size_of_val(&b_dtype),
                );
            }

            let a_layout = lt_result::create_matrix_layout(dtype_fp4_e2m1, k as u64, n as u64, k as i64)
                .map_err(|e| map_lt("a_layout", e))?;
            let b_layout = lt_result::create_matrix_layout(dtype_fp4_e2m1, k as u64, m as u64, k as i64)
                .map_err(|e| map_lt("b_layout", e))?;
            let d_layout = lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_16BF,
                n as u64,
                m as u64,
                n as i64,
            )
            .map_err(|e| map_lt("d_layout", e))?;

            let key = AlgoKey {
                kind: 5,
                batch: 1,
                m,
                k,
                n,
                has_bias: bias_bf16.is_some(),
            };
            let res = self
                .select_or_tune_algo(
                    key,
                    desc,
                    a_ptr as *const _,
                    a_layout,
                    b_ptr as *const _,
                    b_layout,
                    d_ptr as *mut _,
                    d_layout,
                    ws_ptr as *mut _,
                    ws_size,
                )
                .and_then(|algo| {
                    let beta: f32 = 0.0;
                    let st = lt_sys::cublasLtMatmul(
                        self.lt_handle,
                        desc,
                        &alpha as *const _ as *const _,
                        a_ptr as *const _,
                        a_layout,
                        b_ptr as *const _,
                        b_layout,
                        &beta as *const _ as *const _,
                        d_ptr as *const _,
                        d_layout,
                        d_ptr as *mut _,
                        d_layout,
                        &algo,
                        ws_ptr as *mut _,
                        ws_size,
                        stream.cu_stream() as lt_sys::cudaStream_t,
                    );
                    if st == lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                        Ok(())
                    } else {
                        Err(TensorError::CudaDriver(format!("cublasLtMatmul NVFP4 status={st:?}")))
                    }
                });

            let _ = lt_result::destroy_matrix_layout(a_layout);
            let _ = lt_result::destroy_matrix_layout(b_layout);
            let _ = lt_result::destroy_matrix_layout(d_layout);
            let _ = lt_result::destroy_matmul_desc(desc);
            res
        }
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

    /// Strided-batched BF16 Tensor Core GEMM via auto-tuned `cublasLt`:
    /// - `trans_b == true`:  `c[b, m, n] = a[b, m, k] @ b[b, n, k]^T` (for Attention `Q @ K^T`)
    /// - `trans_b == false`: `c[b, m, n] = a[b, m, k] @ b[b, k, n]`   (for Attention `P @ V`)
    #[allow(clippy::too_many_arguments)]
    pub fn bmm_bf16(
        &self,
        a: &CudaSlice<half::bf16>,
        b: &CudaSlice<half::bf16>,
        c: &mut CudaSlice<half::bf16>,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        trans_b: bool,
        stride_a: i64,
        stride_b: i64,
        stride_c: i64,
    ) -> Result<(), TensorError> {
        let map_lt = |ctx: &str, e: cudarc::cublaslt::result::CublasError| {
            TensorError::CudaDriver(format!("cublasLt BMM BF16 {ctx}: {e:?}"))
        };
        let stream = &self.compute_stream;
        let (a_ptr, _ga) = b.device_ptr(stream);
        let (b_ptr, _gb) = a.device_ptr(stream);
        let (d_ptr, _gd) = c.device_ptr_mut(stream);
        let (ws_ptr, _gws) = self.lt_workspace.device_ptr(stream);
        let ws_size = self.lt_workspace.len();

        unsafe {
            let desc = lt_result::create_matmul_desc(
                lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt_sys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| map_lt("create_matmul_desc", e))?;
            let trans_a_op: i32 = if trans_b { 1 } else { 0 };
            let trans_b_op: i32 = 0;
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                &trans_a_op as *const _ as *const _,
                core::mem::size_of_val(&trans_a_op),
            );
            let _ = lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                &trans_b_op as *const _ as *const _,
                core::mem::size_of_val(&trans_b_op),
            );

            let (a_rows, a_cols, a_ld) = if trans_b {
                (k as u64, n as u64, k as i64)
            } else {
                (n as u64, k as u64, n as i64)
            };
            let a_layout = lt_result::create_matrix_layout(lt_sys::cudaDataType_t::CUDA_R_16BF, a_rows, a_cols, a_ld)
                .map_err(|e| map_lt("a_layout", e))?;
            let b_layout = lt_result::create_matrix_layout(lt_sys::cudaDataType_t::CUDA_R_16BF, k as u64, m as u64, k as i64)
                .map_err(|e| map_lt("b_layout", e))?;
            let d_layout = lt_result::create_matrix_layout(lt_sys::cudaDataType_t::CUDA_R_16BF, n as u64, m as u64, n as i64)
                .map_err(|e| map_lt("d_layout", e))?;

            let batch_i = batch as i32;
            for (layout, stride) in [(a_layout, stride_b), (b_layout, stride_a), (d_layout, stride_c)] {
                let _ = lt_result::set_matrix_layout_attribute(
                    layout,
                    lt_sys::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                    &batch_i as *const _ as *const _,
                    core::mem::size_of_val(&batch_i),
                );
                let _ = lt_result::set_matrix_layout_attribute(
                    layout,
                    lt_sys::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                    &stride as *const _ as *const _,
                    core::mem::size_of_val(&stride),
                );
            }

            let key = AlgoKey {
                kind: if trans_b { 2 } else { 3 },
                batch,
                m,
                k,
                n,
                has_bias: false,
            };
            let res = self
                .select_or_tune_algo(
                    key,
                    desc,
                    a_ptr as *const _,
                    a_layout,
                    b_ptr as *const _,
                    b_layout,
                    d_ptr as *mut _,
                    d_layout,
                    ws_ptr as *mut _,
                    ws_size,
                )
                .and_then(|algo| {
                    let alpha: f32 = 1.0;
                    let beta: f32 = 0.0;
                    let st = lt_sys::cublasLtMatmul(
                        self.lt_handle,
                        desc,
                        &alpha as *const _ as *const _,
                        a_ptr as *const _,
                        a_layout,
                        b_ptr as *const _,
                        b_layout,
                        &beta as *const _ as *const _,
                        d_ptr as *const _,
                        d_layout,
                        d_ptr as *mut _,
                        d_layout,
                        &algo,
                        ws_ptr as *mut _,
                        ws_size,
                        stream.cu_stream() as lt_sys::cudaStream_t,
                    );
                    if st == lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                        Ok(())
                    } else {
                        Err(TensorError::CudaDriver(format!("cublasLt BMM BF16 status={st:?}")))
                    }
                });

            let _ = lt_result::destroy_matrix_layout(a_layout);
            let _ = lt_result::destroy_matrix_layout(b_layout);
            let _ = lt_result::destroy_matrix_layout(d_layout);
            let _ = lt_result::destroy_matmul_desc(desc);
            res
        }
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

        // 5. Native Blackwell FP8 E4M3 vs BF16 GEMM benchmark (GR00T FFN [40,1536]x[6144,1536]^T x 128)
        let (fm, fk, fn_) = (40usize, 1536usize, 6144usize);
        let x_fp8 = rt.stream().alloc_zeros::<u8>(fm * fk).unwrap();
        let w_fp8 = rt.stream().alloc_zeros::<u8>(fn_ * fk).unwrap();
        let xs = rt.stream().clone_htod(&[1.0_f32]).unwrap();
        let ws = rt.stream().clone_htod(&[1.0_f32]).unwrap();
        let mut y_fp8 = rt.stream().alloc_zeros::<half::bf16>(fm * fn_).unwrap();
        let x_bf2 = rt.stream().alloc_zeros::<half::bf16>(fm * fk).unwrap();
        let w_bf2 = rt.stream().alloc_zeros::<half::bf16>(fn_ * fk).unwrap();

        rt.linear_fp8_e4m3(&x_fp8, &xs, &w_fp8, &ws, None, &mut y_fp8, fm, fk, fn_)
            .expect("linear_fp8_e4m3 warmup failed");
        rt.linear_bf16(&x_bf2, &w_bf2, None, &mut y_fp8, fm, fk, fn_).unwrap();
        rt.synchronize().unwrap();

        let k_bf = GraphBucketKey { prefix_bucket: 801, action_horizon: fm, ode_steps: 128 };
        let k_fp8 = GraphBucketKey { prefix_bucket: 802, action_horizon: fm, ode_steps: 128 };
        pool.capture(k_bf, rt.stream(), |_| {
            for _ in 0..128 {
                rt.linear_bf16(&x_bf2, &w_bf2, None, &mut y_fp8, fm, fk, fn_)?;
            }
            Ok(())
        })
        .unwrap();
        pool.capture(k_fp8, rt.stream(), |_| {
            for _ in 0..128 {
                rt.linear_fp8_e4m3(&x_fp8, &xs, &w_fp8, &ws, None, &mut y_fp8, fm, fk, fn_)?;
            }
            Ok(())
        })
        .unwrap();

        let bench_key = |k: GraphBucketKey| {
            for _ in 0..5 {
                pool.launch(&k).unwrap();
            }
            rt.synchronize().unwrap();
            let mut ts = Vec::new();
            for _ in 0..20 {
                let t0 = std::time::Instant::now();
                pool.launch(&k).unwrap();
                rt.synchronize().unwrap();
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ts[10]
        };
        let bf_ms = bench_key(k_bf);
        let fp8_ms = bench_key(k_fp8);
        println!(
            "[ert-tensor Blackwell GEMM 128x [40,1536]x[6144,1536]^T] BF16 p50={bf_ms:.2} ms | FP8-E4M3 p50={fp8_ms:.2} ms ({:.2}x speedup)",
            bf_ms / fp8_ms
        );
    }

    #[test]
    fn cuda_mxfp8_vec32_blackwell_gemm_parity() {
        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let (m, k, n) = (64usize, 1024usize, 8192usize); // pi0.5 gate_up shape!
        let k_blocks = k / 32;

        // Quantize matrix [rows, k] to MXFP8 (E4M3 + 128x4 swizzled UE8M0 scales)
        let quantize_mxfp8 = |vals: &[f32], rows: usize| -> (Vec<u8>, Vec<u8>) {
            let mut q = vec![0u8; rows * k];
            let mut sc = vec![127u8; CudaRuntime::mxfp8_swizzled_scale_len(rows, k)];
            for r in 0..rows {
                for kb in 0..k_blocks {
                    let base = r * k + kb * 32;
                    let amax = vals[base..base + 32].iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
                    // UE8M0 exponent scale = 2^(e - 127) >= amax / 448.0
                    let e_raw = if amax <= 1e-30 {
                        0u8
                    } else {
                        let req = amax / 448.0;
                        let exp = req.log2().ceil() as i32 + 127;
                        exp.clamp(1, 254) as u8
                    };
                    let scale = if e_raw == 0 { 1.0 } else { f32::from_bits((e_raw as u32) << 23) };
                    let inv = 1.0 / scale;
                    sc[CudaRuntime::mxfp8_swizzle_offset(r, kb, k_blocks)] = e_raw;
                    for j in 0..32 {
                        let x = vals[base + j] * inv;
                        let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
                        let ax = x.abs().min(448.0);
                        let code = if ax < 1.953125e-3 {
                            sign | ((ax * 512.0).round() as u8).min(7)
                        } else {
                            let bits = ax.to_bits();
                            let exp_f32 = ((bits >> 23) & 0xFF) as i32 - 127;
                            let mant_f32 = bits & 0x7F_FFFF;
                            let mut exp = exp_f32 + 7;
                            let mut m3 = (mant_f32 + (1 << 19)) >> 20;
                            if m3 >= 8 {
                                m3 = 0;
                                exp += 1;
                            }
                            if exp <= 0 {
                                sign
                            } else if exp > 15 || (exp == 15 && m3 >= 7) {
                                sign | 0x7E
                            } else {
                                sign | (((exp as u8) << 3) | (m3 as u8 & 7))
                            }
                        };
                        q[base + j] = code;
                    }
                }
            }
            (q, sc)
        };

        // Include 20x outliers to stress-test MXFP8 block-32 vs per-tensor FP8!
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| if i % 64 == 0 { 18.0 } else { ((i as f32) * 0.013).sin() * 0.8 })
            .collect();
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.007).cos() * 0.05)
            .collect();

        let (x_q, x_sc) = quantize_mxfp8(&x_f32, m);
        let (w_q, w_sc) = quantize_mxfp8(&w_f32, n);

        let d_xq = rt.stream().clone_htod(&x_q).unwrap();
        let d_xsc = rt.stream().clone_htod(&x_sc).unwrap();
        let d_wq = rt.stream().clone_htod(&w_q).unwrap();
        let d_wsc = rt.stream().clone_htod(&w_sc).unwrap();
        let mut d_out_mx = rt.stream().alloc_zeros::<half::bf16>(m * n).unwrap();

        let d_xbf = rt.stream().clone_htod(&x_f32.iter().map(|&v| half::bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let d_wbf = rt.stream().clone_htod(&w_f32.iter().map(|&v| half::bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let mut d_out_bf = rt.stream().alloc_zeros::<half::bf16>(m * n).unwrap();

        rt.linear_bf16(&d_xbf, &d_wbf, None, &mut d_out_bf, m, k, n).unwrap();
        rt.linear_mxfp8_vec32(&d_xq, &d_xsc, &d_wq, &d_wsc, None, &mut d_out_mx, m, k, n).unwrap();
        rt.synchronize().unwrap();

        let h_bf: Vec<f32> = rt.stream().clone_dtoh(&d_out_bf).unwrap().into_iter().map(|v| v.to_f32()).collect();
        let h_mx: Vec<f32> = rt.stream().clone_dtoh(&d_out_mx).unwrap().into_iter().map(|v| v.to_f32()).collect();

        let sig: f64 = h_bf.iter().map(|&v| (v as f64).powi(2)).sum();
        let noise: f64 = h_bf.iter().zip(&h_mx).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let snr = 10.0 * (sig / (noise + 1e-12)).log10();
        println!("[ert-tensor Blackwell MXFP8 VEC32_UE8M0 GEMM [{m},{k}]x[{n},{k}]^T w/ 20x outliers] SNR={snr:.2} dB");
        assert!(snr >= 28.0, "Blackwell MXFP8 VEC32_UE8M0 SNR too low: {snr:.2} dB");
    }

    #[test]
    fn cuda_nvfp4_vec16_blackwell_gemm_parity_and_speed() {
        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let (m, k, n) = (64usize, 1536usize, 6144usize); // GR00T N1.7 MLP shape!
        let k_blocks = k / 16;

        let f32_to_e2m1 = |x: f32| -> u8 {
            let sign = if x.is_sign_negative() { 0x8u8 } else { 0u8 };
            let ax = x.abs();
            // E2M1 magnitudes: 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
            let mag = if ax < 0.25 {
                0
            } else if ax < 0.75 {
                1
            } else if ax < 1.25 {
                2
            } else if ax < 1.75 {
                3
            } else if ax < 2.5 {
                4
            } else if ax < 3.5 {
                5
            } else if ax < 5.0 {
                6
            } else {
                7
            };
            sign | mag
        };
        let f32_to_ue4m3 = |val: f32| -> (u8, f32) {
            let ax = val.abs().min(448.0);
            if ax < 1.953125e-3 {
                let sub = (ax * 512.0).round() as u8;
                let c = sub.min(7);
                return (c, (c as f32) / 512.0);
            }
            let bits = ax.to_bits();
            let exp_f32 = ((bits >> 23) & 0xFF) as i32 - 127;
            let mant_f32 = bits & 0x7F_FFFF;
            let mut exp = exp_f32 + 7;
            let mut m3 = (mant_f32 + (1 << 19)) >> 20;
            if m3 >= 8 {
                m3 = 0;
                exp += 1;
            }
            if exp <= 0 {
                return (0, 0.0);
            }
            if exp > 15 || (exp == 15 && m3 >= 7) {
                return (0x7E, 448.0);
            }
            let code = ((exp as u8) << 3) | (m3 as u8 & 7);
            let recon = (1.0 + (m3 as f32) / 8.0) * 2.0_f32.powi(exp - 7);
            (code, recon)
        };

        let quantize_nvfp4 = |vals: &[f32], rows: usize| -> (Vec<u8>, Vec<u8>, f32) {
            let global_amax = vals.iter().fold(0.0_f32, |a, &b| a.max(b.abs())).max(1e-6);
            // Global scale keeps per-block UE4M3 scales centered in [0..448]
            let global_scale = global_amax / (6.0 * 448.0);
            let mut packed = vec![0u8; rows * (k / 2)];
            let mut sc = vec![0u8; CudaRuntime::nvfp4_swizzled_scale_len(rows, k)];
            for r in 0..rows {
                for kb in 0..k_blocks {
                    let base = r * k + kb * 16;
                    let amax = vals[base..base + 16].iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
                    let raw_block_sc = (amax / (6.0 * global_scale)).max(1e-6);
                    let (ue4m3_code, recon_sc) = f32_to_ue4m3(raw_block_sc);
                    sc[CudaRuntime::nvfp4_swizzle_offset(r, kb, k_blocks)] = ue4m3_code;
                    let eff_scale = (recon_sc * global_scale).max(1e-12);
                    let inv = 1.0 / eff_scale;
                    for j in (0..16).step_by(2) {
                        let lo = f32_to_e2m1(vals[base + j] * inv);
                        let hi = f32_to_e2m1(vals[base + j + 1] * inv);
                        packed[(base + j) / 2] = (hi << 4) | (lo & 0x0F);
                    }
                }
            }
            (packed, sc, global_scale)
        };

        let x_f32: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin() * 1.2).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.009).cos() * 0.05).collect();

        let (x_q, x_sc, x_gsc) = quantize_nvfp4(&x_f32, m);
        let (w_q, w_sc, w_gsc) = quantize_nvfp4(&w_f32, n);
        let alpha = x_gsc * w_gsc;

        let d_xq = rt.stream().clone_htod(&x_q).unwrap();
        let d_xsc = rt.stream().clone_htod(&x_sc).unwrap();
        let d_wq = rt.stream().clone_htod(&w_q).unwrap();
        let d_wsc = rt.stream().clone_htod(&w_sc).unwrap();
        let mut d_out_nv4 = rt.stream().alloc_zeros::<half::bf16>(m * n).unwrap();

        let d_xbf = rt.stream().clone_htod(&x_f32.iter().map(|&v| half::bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let d_wbf = rt.stream().clone_htod(&w_f32.iter().map(|&v| half::bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let mut d_out_bf = rt.stream().alloc_zeros::<half::bf16>(m * n).unwrap();

        rt.linear_bf16(&d_xbf, &d_wbf, None, &mut d_out_bf, m, k, n).unwrap();
        rt.linear_nvfp4_vec16(&d_xq, &d_xsc, &d_wq, &d_wsc, alpha, None, &mut d_out_nv4, m, k, n).unwrap();
        rt.synchronize().unwrap();

        let h_bf: Vec<f32> = rt.stream().clone_dtoh(&d_out_bf).unwrap().into_iter().map(|v| v.to_f32()).collect();
        let h_nv4: Vec<f32> = rt.stream().clone_dtoh(&d_out_nv4).unwrap().into_iter().map(|v| v.to_f32()).collect();
        let sig: f64 = h_bf.iter().map(|&v| (v as f64).powi(2)).sum();
        let noise: f64 = h_bf.iter().zip(&h_nv4).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let snr = 10.0 * (sig / (noise + 1e-12)).log10();

        // Graph speed comparison (128x GEMM: BF16 vs NVFP4!)
        let mut pool = CudaGraphPool::default();
        let k_bf = GraphBucketKey { prefix_bucket: 10, action_horizon: m, ode_steps: 1 };
        let k_nv4 = GraphBucketKey { prefix_bucket: 11, action_horizon: m, ode_steps: 1 };
        pool.capture(k_bf, rt.stream(), |_| {
            for _ in 0..128 {
                rt.linear_bf16(&d_xbf, &d_wbf, None, &mut d_out_bf, m, k, n)?;
            }
            Ok(())
        }).unwrap();
        pool.capture(k_nv4, rt.stream(), |_| {
            for _ in 0..128 {
                rt.linear_nvfp4_vec16(&d_xq, &d_xsc, &d_wq, &d_wsc, alpha, None, &mut d_out_nv4, m, k, n)?;
            }
            Ok(())
        }).unwrap();
        let bench = |k: GraphBucketKey| {
            for _ in 0..5 { pool.launch(&k).unwrap(); }
            rt.synchronize().unwrap();
            let mut ts = Vec::new();
            for _ in 0..20 {
                let t0 = std::time::Instant::now();
                pool.launch(&k).unwrap();
                rt.synchronize().unwrap();
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ts[10]
        };
        let bf_ms = bench(k_bf);
        let nv4_ms = bench(k_nv4);
        println!(
            "[ert-tensor Blackwell NVFP4 VEC16_UE4M3 128x [{m},{k}]x[{n},{k}]^T] SNR={snr:.2} dB | BF16={bf_ms:.2} ms | NVFP4={nv4_ms:.2} ms ({:.2}x speedup!)",
            bf_ms / nv4_ms
        );
        assert!(snr >= 14.0, "NVFP4 SNR unexpectedly low: {snr:.2} dB");
    }
}
