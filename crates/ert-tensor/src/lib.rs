//! Zero-runtime-malloc static memory pool and static-shape tensor views.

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

    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    pub fn used_elems(&self) -> usize {
        self.cursor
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
}
