//! Optional NVIDIA TensorRT 10.x & Jetson DLA execution backend (`--features tensorrt`).
//!
//! Architectural invariant:
//! - Default pure-Rust builds compile zero C++ and require zero TensorRT libraries.
//! - With `--features tensorrt`, `TrtEngineRunner` loads a serialized `.engine` plan and executes
//!   `enqueueV3` directly on `ert-tensor::CudaRuntime`'s shared `CUstream`, capturing cleanly into
//!   `CudaGraph` alongside pure-Rust preprocessing, Frozen KV, RTC, and watchdog logic.

#[cfg(feature = "tensorrt")]
use std::ffi::{CStr, CString};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrtError {
    FeatureDisabled,
    InvalidPath(String),
    LoadFailed(String),
    BindFailed(String),
    EnqueueFailed,
}

impl std::fmt::Display for TrtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrtError::FeatureDisabled => {
                write!(f, "ert-trt-sys built without `--features tensorrt`")
            }
            TrtError::InvalidPath(p) => write!(f, "invalid engine path: {p}"),
            TrtError::LoadFailed(p) => write!(f, "TensorRT failed to deserialize engine: {p}"),
            TrtError::BindFailed(n) => write!(f, "TensorRT failed to bind tensor address: {n}"),
            TrtError::EnqueueFailed => write!(f, "TensorRT enqueueV3 returned false"),
        }
    }
}

impl std::error::Error for TrtError {}

#[cfg(feature = "tensorrt")]
mod ffi {
    use core::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        pub fn ert_trt_load_engine(path: *const c_char, dla_core: c_int) -> *mut c_void;
        pub fn ert_trt_num_io_tensors(h: *mut c_void) -> c_int;
        pub fn ert_trt_io_tensor_name(h: *mut c_void, idx: c_int) -> *const c_char;
        pub fn ert_trt_set_tensor_address(
            h: *mut c_void,
            name: *const c_char,
            dev_ptr: *mut c_void,
        ) -> c_int;
        pub fn ert_trt_enqueue_v3(h: *mut c_void, cu_stream: *mut c_void) -> c_int;
        pub fn ert_trt_destroy(h: *mut c_void);
    }
}

/// Safe RAII wrapper around a TensorRT 10.x `ICudaEngine` + `IExecutionContext`.
pub struct TrtEngineRunner {
    #[cfg(feature = "tensorrt")]
    handle: *mut core::ffi::c_void,
    dla_core: Option<i32>,
}

// Safety: Exclusive `&mut self` is required for binding and enqueuing on the caller's stream.
unsafe impl Send for TrtEngineRunner {}

impl TrtEngineRunner {
    /// Returns whether this binary was compiled with native `--features tensorrt`.
    pub const fn is_available() -> bool {
        cfg!(feature = "tensorrt")
    }

    /// Loads a serialized TensorRT `.engine` file, optionally targeting a Jetson on-chip DLA core.
    pub fn load_file(path: impl AsRef<Path>, dla_core: Option<i32>) -> Result<Self, TrtError> {
        let p_str = path.as_ref().to_string_lossy().to_string();
        #[cfg(not(feature = "tensorrt"))]
        {
            let _ = (p_str, dla_core);
            Err(TrtError::FeatureDisabled)
        }
        #[cfg(feature = "tensorrt")]
        {
            let c_path = CString::new(p_str.as_str()).map_err(|_| TrtError::InvalidPath(p_str.clone()))?;
            let dla = dla_core.unwrap_or(-1);
            let handle = unsafe { ffi::ert_trt_load_engine(c_path.as_ptr(), dla) };
            if handle.is_null() {
                return Err(TrtError::LoadFailed(p_str));
            }
            Ok(Self { handle, dla_core })
        }
    }

    pub fn dla_core(&self) -> Option<i32> {
        self.dla_core
    }

    /// Lists all input/output tensor names declared in the TensorRT engine.
    pub fn io_tensor_names(&self) -> Vec<String> {
        #[cfg(not(feature = "tensorrt"))]
        {
            Vec::new()
        }
        #[cfg(feature = "tensorrt")]
        {
            let n = unsafe { ffi::ert_trt_num_io_tensors(self.handle) };
            let mut out = Vec::with_capacity(n.max(0) as usize);
            for i in 0..n {
                let ptr = unsafe { ffi::ert_trt_io_tensor_name(self.handle, i) };
                if !ptr.is_null() {
                    let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
                    out.push(s);
                }
            }
            out
        }
    }

    /// Binds a pre-allocated GPU device pointer to a named I/O tensor (zero runtime allocation).
    ///
    /// # Safety
    /// `dev_ptr` must be a valid CUDA device pointer sized for the named tensor and stay alive
    /// across all subsequent `enqueue_v3` / `CudaGraph` replays.
    pub unsafe fn set_tensor_address(
        &mut self,
        name: &str,
        dev_ptr: *mut core::ffi::c_void,
    ) -> Result<(), TrtError> {
        #[cfg(not(feature = "tensorrt"))]
        {
            let _ = (name, dev_ptr);
            Err(TrtError::FeatureDisabled)
        }
        #[cfg(feature = "tensorrt")]
        {
            let c_name = CString::new(name).map_err(|_| TrtError::BindFailed(name.to_string()))?;
            let ok = unsafe { ffi::ert_trt_set_tensor_address(self.handle, c_name.as_ptr(), dev_ptr) };
            if ok == 0 {
                return Err(TrtError::BindFailed(name.to_string()));
            }
            Ok(())
        }
    }

    /// Enqueues the TensorRT subgraph asynchronously on `cu_stream` (capturable in `CudaGraph`).
    ///
    /// # Safety
    /// `cu_stream` must be a valid `CUstream` / `cudaStream_t` with all I/O tensor addresses bound.
    pub unsafe fn enqueue_v3(&mut self, cu_stream: *mut core::ffi::c_void) -> Result<(), TrtError> {
        #[cfg(not(feature = "tensorrt"))]
        {
            let _ = cu_stream;
            Err(TrtError::FeatureDisabled)
        }
        #[cfg(feature = "tensorrt")]
        {
            let ok = unsafe { ffi::ert_trt_enqueue_v3(self.handle, cu_stream) };
            if ok == 0 {
                return Err(TrtError::EnqueueFailed);
            }
            Ok(())
        }
    }
}

#[cfg(feature = "tensorrt")]
impl Drop for TrtEngineRunner {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { ffi::ert_trt_destroy(self.handle) };
            self.handle = core::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_rust_default_reports_disabled_cleanly() {
        if !TrtEngineRunner::is_available() {
            let err = TrtEngineRunner::load_file("nonexistent.engine", None)
                .err()
                .expect("expected FeatureDisabled");
            assert_eq!(err, TrtError::FeatureDisabled);
        }
    }

    /// Live Jetson Thor test: loads `/tmp/trt_smolvla_16l.engine` into `TrtEngineRunner`,
    /// binds pre-allocated `ert-tensor::CudaRuntime` buffers, and captures 10 ODE steps into
    /// ONE `ert-tensor::CudaGraphPool` on the shared `CUstream`!
    #[cfg(all(feature = "tensorrt", feature = "cuda-nvrtc"))]
    #[test]
    fn trt_smolvla_engine_captured_in_ert_cuda_graph() {
        let Ok(path) = std::env::var("ERT_TRT_ENGINE") else {
            return;
        };
        use cudarc::driver::{DevicePtr, DevicePtrMut};
        use ert_tensor::{CudaGraphPool, CudaRuntime, GraphBucketKey};

        let rt = CudaRuntime::new(0).expect("CudaRuntime init failed");
        let mut runner = TrtEngineRunner::load_file(&path, None).expect("TRT load_file failed");
        let names = runner.io_tensor_names();
        assert!(names.len() >= 2, "expected >= 2 IO tensors, got {names:?}");

        let inp_elems: usize = std::env::var("ERT_TRT_ELEMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(50 * 32);
        let ode_steps: usize = std::env::var("ERT_TRT_STEPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(10);

        let d_in = rt.stream().alloc_zeros::<half::f16>(inp_elems).unwrap();
        let mut d_out = rt.stream().alloc_zeros::<half::f16>(inp_elems).unwrap();
        let (in_ptr, _gi) = d_in.device_ptr(rt.stream());
        let (out_ptr, _go) = d_out.device_ptr_mut(rt.stream());

        unsafe {
            runner.set_tensor_address(&names[0], in_ptr as *mut _).unwrap();
            runner.set_tensor_address(&names[1], out_ptr as *mut _).unwrap();
        }

        let cu_s = rt.stream().cu_stream() as *mut core::ffi::c_void;
        // Warmup once outside capture
        unsafe { runner.enqueue_v3(cu_s).expect("TRT warmup enqueueV3 failed") };
        rt.synchronize().unwrap();

        // Capture full N-step ODE loop of TensorRT engine into EmbodiedRT's CudaGraphPool!
        let mut pool = CudaGraphPool::new();
        let key = GraphBucketKey {
            prefix_bucket: 64,
            action_horizon: 50,
            ode_steps,
        };
        pool.capture(key, rt.stream(), |_s| {
            for _ in 0..ode_steps {
                unsafe {
                    runner
                        .enqueue_v3(cu_s)
                        .map_err(|e| ert_tensor::TensorError::CudaDriver(e.to_string()))?;
                }
            }
            Ok(())
        })
        .expect("TRT CudaGraph capture failed");

        for _ in 0..5 {
            pool.launch(&key).unwrap();
        }
        rt.synchronize().unwrap();

        let iters = 40;
        let mut ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            pool.launch(&key).unwrap();
            rt.synchronize().unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[EmbodiedRT + --features tensorrt] engine={path} ({names:?}) x {ode_steps} ODE in ert CudaGraph: p50={:.2} ms, p99={:.2} ms",
            ms[iters / 2],
            ms[(iters * 99) / 100]
        );
    }
}
