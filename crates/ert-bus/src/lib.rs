//! Zero-copy robot communication bus (`ert-bus`):
//! 1. Same-host `ShmCameraRing` with pre-allocated static frame slots (zero runtime heap alloc)
//!    and `DropOldest` latest-frame overwrite semantics to eliminate head-of-line blocking;
//! 2. Cross-chip structured payload guard (`< 1 MB/s` bandwidth cap for Jetson ↔ External NPU);
//! 3. Declarative Zenoh / Isaac ROS NITROS topic & QoS descriptors.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Transport QoS policy matching EmbodiedRT Spec 04.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropPolicy {
    /// Overwrite oldest unread frame so 50 Hz control never consumes stale observations.
    DropOldest,
    /// Reject new publish when ring is full (used for control-plane audit logs).
    RejectNew,
}

/// Declarative Zenoh / Isaac ROS NITROS topic descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopicSpec {
    pub key_expr: String,
    pub zero_copy_shm: bool,
    pub nitros_negotiated: bool,
    pub drop_policy: DropPolicy,
    pub max_bandwidth_bytes_per_sec: usize,
}

impl TopicSpec {
    /// Canonical same-host multi-camera RGB topic (Zenoh SHM + Isaac ROS NITROS).
    pub fn camera_rgb(camera_id: &str) -> Self {
        Self {
            key_expr: format!("ert/sensors/cam/{camera_id}/rgb_u8"),
            zero_copy_shm: true,
            nitros_negotiated: true,
            drop_policy: DropPolicy::DropOldest,
            max_bandwidth_bytes_per_sec: 120 * 1024 * 1024, // 120 MB/s local SHM
        }
    }

    /// Canonical 50 Hz async RTC action chunk topic.
    pub fn action_chunk() -> Self {
        Self {
            key_expr: "ert/control/action_chunk".to_string(),
            zero_copy_shm: true,
            nitros_negotiated: false,
            drop_policy: DropPolicy::DropOldest,
            max_bandwidth_bytes_per_sec: 2 * 1024 * 1024,
        }
    }

    /// Canonical Jetson ↔ External NPU structured dialog/task topic (enforces `< 1 MB/s` cap).
    pub fn cross_chip_structured(channel: &str) -> Self {
        Self {
            key_expr: format!("ert/npu/{channel}"),
            zero_copy_shm: false,
            nitros_negotiated: false,
            drop_policy: DropPolicy::DropOldest,
            max_bandwidth_bytes_per_sec: 1024 * 1024 - 1, // strictly < 1 MB/s
        }
    }
}

/// Metadata header attached to each zero-copy camera frame slot.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameHeader {
    pub seq: u64,
    pub timestamp_ns: u64,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
}

/// Pre-allocated same-host zero-copy camera ring with `DropOldest` latest-frame overwrite.
/// Guarantees zero heap allocations during the 20–50 Hz camera ingestion and inference loop.
pub struct ShmCameraRing {
    slot_bytes: usize,
    num_slots: usize,
    slots: Vec<Vec<u8>>,
    headers: Vec<FrameHeader>,
    write_idx: AtomicUsize,
    latest_idx: AtomicUsize,
    published_count: AtomicU64,
    dropped_count: AtomicU64,
    last_consumed_seq: AtomicU64,
}

impl ShmCameraRing {
    /// Allocates `num_slots` contiguous frame buffers of `height * width * channels` bytes at startup.
    pub fn new(num_slots: usize, height: usize, width: usize, channels: usize) -> Self {
        assert!(num_slots >= 2, "ShmCameraRing requires at least 2 slots for double buffering");
        let slot_bytes = height * width * channels;
        let mut slots = Vec::with_capacity(num_slots);
        let mut headers = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(vec![0u8; slot_bytes]);
            headers.push(FrameHeader {
                seq: 0,
                timestamp_ns: 0,
                width,
                height,
                channels,
            });
        }
        Self {
            slot_bytes,
            num_slots,
            slots,
            headers,
            write_idx: AtomicUsize::new(0),
            latest_idx: AtomicUsize::new(usize::MAX),
            published_count: AtomicU64::new(0),
            dropped_count: AtomicU64::new(0),
            last_consumed_seq: AtomicU64::new(0),
        }
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Publishes a raw RGB frame in place into the next ring slot (`DropOldest` semantics, zero alloc).
    pub fn publish_frame(&mut self, rgb_hwc: &[u8], timestamp_ns: u64) -> Result<u64, String> {
        if rgb_hwc.len() != self.slot_bytes {
            return Err(format!(
                "frame size mismatch: got {} bytes, expected {}",
                rgb_hwc.len(),
                self.slot_bytes
            ));
        }
        let slot = self.write_idx.fetch_add(1, Ordering::Relaxed) % self.num_slots;
        let seq = self.published_count.fetch_add(1, Ordering::Relaxed) + 1;
        let last_read = self.last_consumed_seq.load(Ordering::Relaxed);
        if seq > last_read + 1 {
            self.dropped_count.fetch_add(1, Ordering::Relaxed);
        }
        self.slots[slot].copy_from_slice(rgb_hwc);
        self.headers[slot].seq = seq;
        self.headers[slot].timestamp_ns = timestamp_ns;
        self.latest_idx.store(slot, Ordering::Release);
        Ok(seq)
    }

    /// Borrows the latest published frame with zero copy and zero allocation.
    pub fn latest_frame(&self) -> Option<(FrameHeader, &[u8])> {
        let idx = self.latest_idx.load(Ordering::Acquire);
        if idx == usize::MAX {
            return None;
        }
        let hdr = self.headers[idx];
        self.last_consumed_seq.store(hdr.seq, Ordering::Relaxed);
        Some((hdr, &self.slots[idx]))
    }

    pub fn published_frames(&self) -> u64 {
        self.published_count.load(Ordering::Relaxed)
    }

    pub fn dropped_stale_frames(&self) -> u64 {
        self.dropped_count.load(Ordering::Relaxed)
    }
}

/// Validates that a cross-chip payload (Jetson ↔ External NPU) strictly obeys the `< 1 MB/s` invariant.
pub fn validate_cross_chip_bandwidth(payload_bytes: usize, publish_hz: f64) -> Result<f64, String> {
    let bps = (payload_bytes as f64) * publish_hz;
    if bps >= 1024.0 * 1024.0 {
        return Err(format!(
            "cross-chip bandwidth {:.2} MB/s exceeds 1.00 MB/s invariant (do not ship raw frames/KV over external NPU link)",
            bps / (1024.0 * 1024.0)
        ));
    }
    Ok(bps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shm_camera_ring_drop_oldest_never_returns_stale_frame() {
        let mut ring = ShmCameraRing::new(3, 4, 4, 3);
        assert!(ring.latest_frame().is_none());

        let f1 = vec![10u8; 4 * 4 * 3];
        let f2 = vec![20u8; 4 * 4 * 3];
        let f3 = vec![30u8; 4 * 4 * 3];
        ring.publish_frame(&f1, 1000).unwrap();
        ring.publish_frame(&f2, 2000).unwrap();
        ring.publish_frame(&f3, 3000).unwrap();

        let (hdr, data) = ring.latest_frame().unwrap();
        assert_eq!(hdr.seq, 3);
        assert_eq!(hdr.timestamp_ns, 3000);
        assert_eq!(data[0], 30);
        assert_eq!(ring.published_frames(), 3);
        assert!(ring.dropped_stale_frames() >= 2);
    }

    #[test]
    fn shm_camera_ring_rejects_wrong_frame_size() {
        let mut ring = ShmCameraRing::new(2, 4, 4, 3);
        assert!(ring.publish_frame(&[0u8; 10], 100).is_err());
    }

    #[test]
    fn cross_chip_bandwidth_guard_enforces_1mb_limit() {
        let spec = TopicSpec::cross_chip_structured("dialog_intent");
        assert!(!spec.zero_copy_shm);
        assert!(spec.max_bandwidth_bytes_per_sec < 1024 * 1024);

        // Structured JSON/pose (512 bytes @ 20 Hz = 10 KB/s) passes
        assert!(validate_cross_chip_bandwidth(512, 20.0).is_ok());
        // Raw RGB image (480*640*3 @ 10 Hz = 9.2 MB/s) is rejected
        assert!(validate_cross_chip_bandwidth(480 * 640 * 3, 10.0).is_err());
    }
}
