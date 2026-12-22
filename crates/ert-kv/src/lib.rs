//! Multi-Mode KV Management:
//! 1. `PagedBlockTable` (16-token blocks, refcount + free-list)
//! 2. `RadixPrefixCache` (128-bit content fingerprint + zero-clone read view + LRU eviction)
//! 3. `FrozenKvWorkspace` (read-only VLM prefix + in-place overwritten action tail)
//! 4. `RollingKvWindow` (Frame-0 Attention Sink + O(1) ring-buffer sliding window for WAMs)

use std::collections::HashMap;

/// 128-bit collision-safe multimodal prefix key (static prompt + reference image).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixKey {
    pub text_hash: u64,
    pub image_hash: u64,
    pub token_len: u32,
}

impl PrefixKey {
    /// FNV-1a 64-bit hash helper for deterministic offline content fingerprinting.
    pub fn from_bytes(text: &[u8], image: &[u8], token_len: u32) -> Self {
        Self { text_hash: fnv1a_64(text), image_hash: fnv1a_64(image), token_len }
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub struct PagedBlockTable {
    pub block_size: usize,
    pub free_blocks: Vec<usize>,
    refcounts: Vec<u32>,
}

impl PagedBlockTable {
    pub fn new(total_blocks: usize, block_size: usize) -> Self {
        Self {
            block_size,
            free_blocks: (0..total_blocks).rev().collect(),
            refcounts: vec![0; total_blocks],
        }
    }

    pub fn allocate_for_len(&mut self, seq_len: usize) -> Option<Vec<usize>> {
        let needed = seq_len.div_ceil(self.block_size);
        if needed > self.free_blocks.len() {
            return None;
        }
        let mut blocks = Vec::with_capacity(needed);
        for _ in 0..needed {
            let id = self.free_blocks.pop().unwrap();
            self.refcounts[id] = 1;
            blocks.push(id);
        }
        Some(blocks)
    }

    pub fn inc_ref(&mut self, block_id: usize) {
        self.refcounts[block_id] += 1;
    }

    pub fn free_blocks(&mut self, blocks: &[usize]) {
        for &id in blocks {
            if self.refcounts[id] > 0 {
                self.refcounts[id] -= 1;
                if self.refcounts[id] == 0 {
                    self.free_blocks.push(id);
                }
            }
        }
    }
}

struct PrefixSlot {
    key: Option<PrefixKey>,
    last_used_tick: u64,
    offset: usize,
    len: usize,
}

/// Pre-allocated zero-clone multimodal prefix cache with 128-bit content keys and LRU eviction.
pub struct ZeroClonePrefixCache {
    slab: Vec<f32>,
    slot_stride: usize,
    slots: Vec<PrefixSlot>,
    index: HashMap<PrefixKey, usize>,
    tick: u64,
}

impl ZeroClonePrefixCache {
    pub fn new(max_entries: usize, slot_stride: usize) -> Self {
        assert!(max_entries > 0 && slot_stride > 0);
        let slots = (0..max_entries)
            .map(|i| PrefixSlot { key: None, last_used_tick: 0, offset: i * slot_stride, len: 0 })
            .collect();
        Self {
            slab: vec![0.0_f32; max_entries * slot_stride],
            slot_stride,
            slots,
            index: HashMap::with_capacity(max_entries),
            tick: 0,
        }
    }

    /// Looks up `key` with zero allocation and returns a read-only slice view into the slab.
    pub fn get(&mut self, key: PrefixKey) -> Option<&[f32]> {
        self.tick += 1;
        let &slot_idx = self.index.get(&key)?;
        let slot = &mut self.slots[slot_idx];
        slot.last_used_tick = self.tick;
        Some(&self.slab[slot.offset..slot.offset + slot.len])
    }

    /// Inserts `data` into a free or LRU-evicted pre-allocated slot (zero slab reallocation).
    pub fn insert(&mut self, key: PrefixKey, data: &[f32]) -> &[f32] {
        assert!(data.len() <= self.slot_stride);
        self.tick += 1;
        let slot_idx = if let Some(&existing) = self.index.get(&key) {
            existing
        } else if let Some(free_idx) = self.slots.iter().position(|s| s.key.is_none()) {
            free_idx
        } else {
            // LRU eviction.
            let lru_idx = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used_tick)
                .map(|(i, _)| i)
                .unwrap();
            if let Some(old_key) = self.slots[lru_idx].key.take() {
                self.index.remove(&old_key);
            }
            lru_idx
        };

        let offset = self.slots[slot_idx].offset;
        self.slab[offset..offset + data.len()].copy_from_slice(data);
        self.slots[slot_idx].key = Some(key);
        self.slots[slot_idx].len = data.len();
        self.slots[slot_idx].last_used_tick = self.tick;
        self.index.insert(key, slot_idx);
        &self.slab[offset..offset + data.len()]
    }
}

/// Backward-compatible string-keyed RadixPrefixCache (used by Phase 0 demos/tests).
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

/// O(1) long-horizon WAM KV window:
/// `[0..sink_tokens * token_dim]` stays pinned to Frame-0 Attention Sink;
/// `[sink_tokens..sink_tokens + window_tokens]` ring-overwrites the oldest tokens in place.
pub struct RollingKvWindow {
    sink_tokens: usize,
    window_tokens: usize,
    token_dim: usize,
    data: Vec<f32>,
    write_cursor: usize,
    window_filled: usize,
}

impl RollingKvWindow {
    pub fn new(sink_tokens: usize, window_tokens: usize, token_dim: usize) -> Self {
        assert!(window_tokens > 0 && token_dim > 0);
        Self {
            sink_tokens,
            window_tokens,
            token_dim,
            data: vec![0.0_f32; (sink_tokens + window_tokens) * token_dim],
            write_cursor: 0,
            window_filled: 0,
        }
    }

    /// Pins Frame-0 Attention Sink tokens (never overwritten by rolling updates).
    pub fn set_sink(&mut self, sink_data: &[f32]) {
        assert_eq!(sink_data.len(), self.sink_tokens * self.token_dim);
        self.data[..sink_data.len()].copy_from_slice(sink_data);
    }

    /// Appends one new token into the sliding ring window in O(1) with zero allocation.
    pub fn push_window_token(&mut self, token: &[f32]) {
        assert_eq!(token.len(), self.token_dim);
        let slot = self.sink_tokens + self.write_cursor;
        let base = slot * self.token_dim;
        self.data[base..base + self.token_dim].copy_from_slice(token);
        self.write_cursor = (self.write_cursor + 1) % self.window_tokens;
        if self.window_filled < self.window_tokens {
            self.window_filled += 1;
        }
    }

    pub fn active_tokens(&self) -> usize {
        self.sink_tokens + self.window_filled
    }

    pub fn sink_view(&self) -> &[f32] {
        &self.data[..self.sink_tokens * self.token_dim]
    }

    pub fn full_view(&self) -> &[f32] {
        &self.data
    }
}

/// A 3D scene anchor tracked across multi-turn Robot-Use Agent (RUA) episodes.
#[derive(Debug, Clone, PartialEq)]
pub struct AnchoredStateEntry {
    pub key: String,
    pub position_m: [f32; 3],
    pub reprojection_err_px: f32,
    pub state_version: u64,
    pub dirty: bool,
}

/// State-versioned episodic memory for long-horizon RUA episodes (inspired by Native-RUA):
/// preserves valid 3D anchors across turns while marking moved/slipped objects dirty for
/// targeted observation refresh instead of bloating KV context.
#[derive(Debug, Default, Clone)]
pub struct StateVersionedMemory {
    version: u64,
    anchors: HashMap<String, AnchoredStateEntry>,
}

impl StateVersionedMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn current_version(&self) -> u64 {
        self.version
    }

    /// Advances the global scene state version (e.g., after a physical action or receipt).
    pub fn bump_version(&mut self) -> u64 {
        self.version += 1;
        self.version
    }

    /// Inserts or refreshes a 3D anchor at the current state version and clears its dirty flag.
    pub fn upsert_anchor(&mut self, key: &str, position_m: [f32; 3], reprojection_err_px: f32) -> u64 {
        self.version += 1;
        let v = self.version;
        self.anchors.insert(
            key.to_string(),
            AnchoredStateEntry {
                key: key.to_string(),
                position_m,
                reprojection_err_px,
                state_version: v,
                dirty: false,
            },
        );
        v
    }

    /// Marks an anchor dirty (e.g. after a grasp slip or contact stall) so the RUA knows to re-ground it.
    pub fn mark_dirty(&mut self, key: &str) -> bool {
        if let Some(entry) = self.anchors.get_mut(key) {
            entry.dirty = true;
            self.version += 1;
            true
        } else {
            false
        }
    }

    /// Returns a valid (non-dirty) anchor if present.
    pub fn get_valid_anchor(&self, key: &str) -> Option<&AnchoredStateEntry> {
        self.anchors.get(key).filter(|e| !e.dirty)
    }

    /// Prunes entries older than `min_version` (or marked dirty) to bound episodic memory size.
    pub fn prune_stale(&mut self, min_version: u64) -> usize {
        let before = self.anchors.len();
        self.anchors
            .retain(|_, e| !e.dirty && e.state_version >= min_version);
        before - self.anchors.len()
    }

    pub fn len(&self) -> usize {
        self.anchors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.anchors.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_versioned_memory_tracks_anchors_dirty_and_pruning() {
        let mut mem = StateVersionedMemory::new();
        let v1 = mem.upsert_anchor("red_cup", [0.42, -0.15, 0.78], 0.8);
        let v2 = mem.upsert_anchor("blue_bowl", [0.55, 0.10, 0.76], 1.1);
        assert_eq!(v1, 1);
        assert_eq!(v2, 2);
        assert!(mem.get_valid_anchor("red_cup").is_some());

        // Slip detected on red_cup -> marked dirty, no longer returned as valid
        assert!(mem.mark_dirty("red_cup"));
        assert!(mem.get_valid_anchor("red_cup").is_none());
        assert!(mem.get_valid_anchor("blue_bowl").is_some());

        // Prune dirty & stale entries
        let pruned = mem.prune_stale(v2);
        assert_eq!(pruned, 1);
        assert_eq!(mem.len(), 1);
    }

    #[test]
    fn paged_radix_and_frozen_kv() {
        let mut table = PagedBlockTable::new(64, 16);
        let blocks = table.allocate_for_len(520).unwrap();
        assert_eq!(blocks.len(), 33);
        table.inc_ref(blocks[0]);
        table.free_blocks(&blocks);
        // blocks[0] still referenced once, other 32 freed.
        assert_eq!(table.free_blocks.len(), 63);
        table.free_blocks(&[blocks[0]]);
        assert_eq!(table.free_blocks.len(), 64);

        let mut radix = RadixPrefixCache::default();
        let (_, hit1) = radix.get_or_compute("sys_prompt", || vec![1.0, 2.0]);
        let (_, hit2) = radix.get_or_compute("sys_prompt", || vec![9.0, 9.0]);
        assert!(!hit1 && hit2);

        let mut ws = FrozenKvWorkspace::new(2, 2);
        ws.freeze_prefix(&[1.0, 2.0]);
        ws.update_action_tail(&[3.0, 4.0]);
        assert_eq!(ws.view(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn zero_clone_prefix_cache_and_rolling_window() {
        let mut cache = ZeroClonePrefixCache::new(2, 4);
        let k1 = PrefixKey::from_bytes(b"pick cup", b"ref_img_a", 16);
        let k2 = PrefixKey::from_bytes(b"place cup", b"ref_img_b", 16);
        let k3 = PrefixKey::from_bytes(b"fold cloth", b"ref_img_c", 16);
        assert!(cache.get(k1).is_none());
        cache.insert(k1, &[1.0, 2.0, 3.0]);
        cache.insert(k2, &[4.0, 5.0]);
        assert_eq!(cache.get(k1).unwrap(), &[1.0, 2.0, 3.0]);
        // k2 is now LRU; inserting k3 evicts k2 while keeping k1.
        cache.insert(k3, &[7.0, 8.0, 9.0, 10.0]);
        assert!(cache.get(k2).is_none());
        assert_eq!(cache.get(k1).unwrap(), &[1.0, 2.0, 3.0]);

        // RollingKvWindow: 1 sink token + 2 window tokens, dim = 2.
        let mut win = RollingKvWindow::new(1, 2, 2);
        win.set_sink(&[99.0, 98.0]);
        win.push_window_token(&[1.0, 2.0]);
        win.push_window_token(&[3.0, 4.0]);
        win.push_window_token(&[5.0, 6.0]); // overwrites [1.0, 2.0], sink untouched.
        assert_eq!(win.active_tokens(), 3);
        assert_eq!(win.sink_view(), &[99.0, 98.0]);
        assert_eq!(win.full_view(), &[99.0, 98.0, 5.0, 6.0, 3.0, 4.0]);
    }
}
