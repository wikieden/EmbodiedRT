//! Zero-runtime-malloc static memory pools, tensor shape/dtype metadata, and CUDA arena/graph runtime.
#[cfg(feature = "cuda-nvrtc")]
pub mod cuda;

#[cfg(feature = "cuda-nvrtc")]
pub use cuda::{CudaGraphPool, CudaMemoryArena, CudaRuntime, GraphBucketKey};

pub const CPU_ALIGN_BYTES: usize = 64;
pub const CUDA_ALIGN_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    U8,
    F16,
    BF16,
    F32,
    I32,
    U32,
}

impl DType {
    pub const fn byte_size(self) -> usize {
        match self {
            DType::U8 => 1,
            DType::F16 | DType::BF16 => 2,
            DType::F32 | DType::I32 | DType::U32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    WgpuMetal,
    Cuda(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorShape {
    pub dims: [usize; 4],
    pub rank: u8,
}

impl TensorShape {
    pub const fn new_1d(d0: usize) -> Self {
        Self { dims: [d0, 1, 1, 1], rank: 1 }
    }

    pub const fn new_2d(d0: usize, d1: usize) -> Self {
        Self { dims: [d0, d1, 1, 1], rank: 2 }
    }

    pub const fn new_3d(d0: usize, d1: usize, d2: usize) -> Self {
        Self { dims: [d0, d1, d2, 1], rank: 3 }
    }

    pub const fn new_4d(d0: usize, d1: usize, d2: usize, d3: usize) -> Self {
        Self { dims: [d0, d1, d2, d3], rank: 4 }
    }

    pub const fn num_elems(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2] * self.dims[3]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    OutOfMemory { requested: usize, remaining: usize },
    ShapeMismatch { expected: usize, actual: usize },
    DTypeMismatch { expected: DType, actual: DType },
    CudaDriver(String),
}

impl std::fmt::Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TensorError::OutOfMemory { requested, remaining } => {
                write!(f, "static pool OOM: requested {requested} bytes, remaining {remaining} bytes")
            }
            TensorError::ShapeMismatch { expected, actual } => {
                write!(f, "tensor shape mismatch: expected {expected} elems, got {actual}")
            }
            TensorError::DTypeMismatch { expected, actual } => {
                write!(f, "tensor dtype mismatch: expected {expected:?}, got {actual:?}")
            }
            TensorError::CudaDriver(msg) => write!(f, "CUDA driver error: {msg}"),
        }
    }
}

impl std::error::Error for TensorError {}

#[inline]
pub const fn align_up(offset: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (offset + align - 1) & !(align - 1)
}

/// Startup-allocated f32 static memory pool (backward-compatible Phase 0 API).
#[derive(Debug, Clone)]
pub struct StaticMemoryPool {
    buf: Vec<f32>,
    cursor: usize,
}

impl StaticMemoryPool {
    /// Pre-allocate a fixed-size pool at startup (0 runtime allocations in control loop).
    pub fn with_capacity(num_elems: usize) -> Self {
        Self { buf: vec![0.0; num_elems], cursor: 0 }
    }

    pub fn alloc_slice(&mut self, len: usize) -> Option<&mut [f32]> {
        if self.cursor + len > self.buf.len() {
            return None;
        }
        let start = self.cursor;
        self.cursor += len;
        Some(&mut self.buf[start..start + len])
    }

    pub fn mark(&self) -> usize {
        self.cursor
    }

    pub fn reset_to(&mut self, mark: usize) {
        assert!(mark <= self.buf.len());
        self.cursor = mark;
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    pub fn used_elems(&self) -> usize {
        self.cursor
    }
}

/// Startup-allocated multi-dtype CPU byte arena with 64-byte alignment and nested `mark`/`reset_to`.
#[derive(Debug, Clone)]
pub struct StaticByteArena {
    buf: Vec<u8>,
    cursor: usize,
}

impl StaticByteArena {
    pub fn with_capacity(total_bytes: usize) -> Self {
        Self { buf: vec![0u8; align_up(total_bytes.max(CPU_ALIGN_BYTES), CPU_ALIGN_BYTES)], cursor: 0 }
    }

    pub fn alloc_bytes(&mut self, len: usize) -> Result<&mut [u8], TensorError> {
        let start = align_up(self.cursor, CPU_ALIGN_BYTES);
        let end = start.checked_add(len).ok_or(TensorError::OutOfMemory {
            requested: len,
            remaining: self.remaining_bytes(),
        })?;
        if end > self.buf.len() {
            return Err(TensorError::OutOfMemory {
                requested: len,
                remaining: self.remaining_bytes(),
            });
        }
        self.cursor = end;
        Ok(&mut self.buf[start..end])
    }

    pub fn mark(&self) -> usize {
        self.cursor
    }

    pub fn reset_to(&mut self, mark: usize) {
        assert!(mark <= self.buf.len());
        self.cursor = mark;
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    pub fn remaining_bytes(&self) -> usize {
        self.buf.len().saturating_sub(self.cursor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_pool_alloc_and_reset() {
        let mut pool = StaticMemoryPool::with_capacity(64);
        let s1 = pool.alloc_slice(32).unwrap();
        s1[0] = 3.14;
        assert_eq!(pool.used_elems(), 32);
        assert!(pool.alloc_slice(40).is_none());
        pool.reset();
        assert_eq!(pool.used_elems(), 0);
    }

    #[test]
    fn byte_arena_alignment_and_nested_scopes() {
        let mut arena = StaticByteArena::with_capacity(512);
        let b1 = arena.alloc_bytes(10).unwrap();
        b1[0] = 7;
        assert_eq!(arena.used_bytes(), 10);
        let mark = arena.mark();
        let b2 = arena.alloc_bytes(128).unwrap();
        assert_eq!(b2.len(), 128);
        assert_eq!(arena.used_bytes(), 64 + 128);
        assert!(matches!(arena.alloc_bytes(1024), Err(TensorError::OutOfMemory { .. })));
        arena.reset_to(mark);
        assert_eq!(arena.used_bytes(), 10);
    }
}
