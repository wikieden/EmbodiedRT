//! Paged BlockTable, Radix Prefix Cache, Frozen KV Workspace, and WAM Rolling KV Window.
use std::collections::HashMap;

pub struct PagedBlockTable {
    pub block_size: usize,
    pub free_blocks: Vec<usize>,
}

impl PagedBlockTable {
    pub fn new(total_blocks: usize, block_size: usize) -> Self {
        Self { block_size, free_blocks: (0..total_blocks).rev().collect() }
    }

    pub fn allocate_for_len(&mut self, seq_len: usize) -> Option<Vec<usize>> {
        let needed = seq_len.div_ceil(self.block_size);
        if needed > self.free_blocks.len() {
            return None;
        }
        let mut blocks = Vec::with_capacity(needed);
        for _ in 0..needed {
            blocks.push(self.free_blocks.pop().unwrap());
        }
        Some(blocks)
    }
}

#[derive(Default)]
pub struct RadixPrefixCache {
    store: HashMap<String, Vec<f32>>,
}

impl RadixPrefixCache {
    pub fn get_or_compute(&mut self, key: &str, compute: impl FnOnce() -> Vec<f32>) -> (Vec<f32>, bool) {
        if let Some(v) = self.store.get(key) {
            return (v.clone(), true);
        }
        let val = compute();
        self.store.insert(key.to_string(), val.clone());
        (val, false)
    }
}

/// Zero-copy static workspace: frozen VLM prefix [0..prefix_len], action tail overwritten in-place.
pub struct FrozenKvWorkspace {
    prefix_len: usize,
    data: Vec<f32>,
}

impl FrozenKvWorkspace {
    pub fn new(prefix_len: usize, action_len: usize) -> Self {
        Self { prefix_len, data: vec![0.0; prefix_len + action_len] }
    }

    pub fn freeze_prefix(&mut self, prefix: &[f32]) {
        assert_eq!(prefix.len(), self.prefix_len);
        self.data[..self.prefix_len].copy_from_slice(prefix);
    }

    pub fn update_action_tail(&mut self, tail: &[f32]) {
        assert_eq!(tail.len(), self.data.len() - self.prefix_len);
        self.data[self.prefix_len..].copy_from_slice(tail);
    }

    pub fn view(&self) -> &[f32] {
        &self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_radix_and_frozen_kv() {
        let mut table = PagedBlockTable::new(64, 16);
        let blocks = table.allocate_for_len(520).unwrap();
        assert_eq!(blocks.len(), 33);

        let mut radix = RadixPrefixCache::default();
        let (_, hit1) = radix.get_or_compute("sys_prompt", || vec![1.0, 2.0]);
        let (_, hit2) = radix.get_or_compute("sys_prompt", || vec![9.0, 9.0]);
        assert!(!hit1 && hit2);

        let mut ws = FrozenKvWorkspace::new(2, 2);
        ws.freeze_prefix(&[1.0, 2.0]);
        ws.update_action_tail(&[3.0, 4.0]);
        assert_eq!(ws.view(), &[1.0, 2.0, 3.0, 4.0]);
    }
}
