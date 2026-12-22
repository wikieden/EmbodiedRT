//! 50 Hz Async RTC Queue (multi-DoF zero-alloc ring buffer), horizon safety budget (H >= d + R + M),
//! three-state watchdog FSM (CloudEdgeNormal <-> LocalFallback -> SafeDampedStop),
//! and zero-allocation TelemetryRing profiler.

pub mod rua_guard;
pub use rua_guard::{
    ExecutionReceipt, GuardThresholds, GuardedSubgoalExecutor, ReceiptStatus, SensorFeedback,
    SubgoalPrimitive,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailoverState {
    CloudEdgeNormal,
    LocalFallback,
    SafeDampedStop,
}

/// Multi-DoF zero-allocation ring buffer for 20-50 Hz async RTC control.
/// Pre-allocates `[max_horizon, action_dim]` at startup; hot-loop push/pop performs 0 heap allocations.
pub struct MultiDofRtcQueue {
    pub max_horizon: usize,
    pub action_dim: usize,
    pub blend_m: usize,
    pub watchdog_ms: f64,
    pub fallback_watchdog_ms: f64,
    pub damping_alpha: f32,
    pub fallback_armed: bool,
    buf: Vec<f32>,
    scratch_old: Vec<f32>,
    last_action: Vec<f32>,
    head: usize,
    len: usize,
    last_primary_ms: f64,
    last_fallback_ms: f64,
    pub state: FailoverState,
}

impl MultiDofRtcQueue {
    pub fn new(
        max_horizon: usize,
        action_dim: usize,
        blend_m: usize,
        watchdog_ms: f64,
        damping_alpha: f32,
        fallback_armed: bool,
    ) -> Self {
        assert!(max_horizon > 0 && action_dim > 0);
        assert!(damping_alpha > 0.0 && damping_alpha < 1.0);
        Self {
            max_horizon,
            action_dim,
            blend_m,
            watchdog_ms,
            fallback_watchdog_ms: watchdog_ms,
            damping_alpha,
            fallback_armed,
            buf: vec![0.0_f32; max_horizon * action_dim],
            scratch_old: vec![0.0_f32; blend_m.min(max_horizon) * action_dim],
            last_action: vec![0.0_f32; action_dim],
            head: 0,
            len: 0,
            last_primary_ms: 0.0,
            last_fallback_ms: 0.0,
            state: FailoverState::CloudEdgeNormal,
        }
    }

    pub fn verify_horizon_budget(
        horizon_h: usize,
        latency_ms: f64,
        hz: f64,
        replan_r: usize,
        blend_m: usize,
    ) -> isize {
        let d = ((latency_ms / 1000.0) * hz).ceil() as usize;
        (horizon_h as isize) - ((d + replan_r + blend_m) as isize)
    }

    /// Zero-allocation chunk ingestion (`chunk` is row-major `[chunk_h, action_dim]`).
    pub fn push_primary_chunk(&mut self, chunk: &[f32], chunk_h: usize, delay_steps: usize, now_ms: f64) {
        self.ingest_chunk_in_place(chunk, chunk_h, delay_steps);
        self.last_primary_ms = now_ms;
        self.last_fallback_ms = now_ms;
        self.state = FailoverState::CloudEdgeNormal;
    }

    /// Zero-allocation fallback chunk ingestion (when primary timed out > 300 ms).
    pub fn push_fallback_chunk(&mut self, chunk: &[f32], chunk_h: usize, delay_steps: usize, now_ms: f64) {
        self.ingest_chunk_in_place(chunk, chunk_h, delay_steps);
        self.last_fallback_ms = now_ms;
        if self.state != FailoverState::CloudEdgeNormal {
            self.state = FailoverState::LocalFallback;
        }
    }

    fn ingest_chunk_in_place(&mut self, chunk: &[f32], chunk_h: usize, delay_steps: usize) {
        assert_eq!(chunk.len(), chunk_h * self.action_dim);
        let fresh_len = chunk_h.saturating_sub(delay_steps).min(self.max_horizon);
        let m = self.blend_m.min(self.len).min(fresh_len);

        // Save first `m` remaining old steps into pre-allocated scratch (zero heap alloc).
        for k in 0..m {
            let old_slot = (self.head + k) % self.max_horizon;
            let old_base = old_slot * self.action_dim;
            let dst_base = k * self.action_dim;
            self.scratch_old[dst_base..dst_base + self.action_dim]
                .copy_from_slice(&self.buf[old_base..old_base + self.action_dim]);
        }

        // Write fresh steps starting at slot 0 with linear seam blending over [0..m).
        for k in 0..fresh_len {
            let src_base = (delay_steps + k) * self.action_dim;
            let dst_base = k * self.action_dim;
            if k < m {
                let w = (k + 1) as f32 / (m + 1) as f32;
                let one_minus_w = 1.0 - w;
                let old_base = k * self.action_dim;
                for j in 0..self.action_dim {
                    self.buf[dst_base + j] =
                        one_minus_w * self.scratch_old[old_base + j] + w * chunk[src_base + j];
                }
            } else {
                self.buf[dst_base..dst_base + self.action_dim]
                    .copy_from_slice(&chunk[src_base..src_base + self.action_dim]);
            }
        }
        self.head = 0;
        self.len = fresh_len;
    }

    /// O(1) zero-allocation pop into `out_action` (`len == action_dim`).
    /// Enforces the 3-state watchdog: CloudEdgeNormal -> LocalFallback -> SafeDampedStop.
    pub fn pop_control_step(&mut self, now_ms: f64, out_action: &mut [f32]) -> FailoverState {
        assert_eq!(out_action.len(), self.action_dim);
        let primary_expired = (now_ms - self.last_primary_ms) > self.watchdog_ms;

        if primary_expired {
            if self.fallback_armed
                && (now_ms - self.last_fallback_ms) <= self.fallback_watchdog_ms
                && self.len > 0
            {
                self.state = FailoverState::LocalFallback;
            } else if self.fallback_armed
                && self.state == FailoverState::CloudEdgeNormal
                && self.len > 0
            {
                // Transition to LocalFallback on first primary timeout while queue still has runway.
                self.state = FailoverState::LocalFallback;
                self.last_fallback_ms = now_ms;
            } else {
                self.state = FailoverState::SafeDampedStop;
            }
        }

        if self.state == FailoverState::SafeDampedStop || self.len == 0 {
            self.state = FailoverState::SafeDampedStop;
            // Smooth damped decay toward zero instead of abrupt torque cut.
            for j in 0..self.action_dim {
                self.last_action[j] *= self.damping_alpha;
                out_action[j] = self.last_action[j];
            }
            return self.state;
        }

        let base = self.head * self.action_dim;
        out_action.copy_from_slice(&self.buf[base..base + self.action_dim]);
        self.last_action.copy_from_slice(out_action);
        self.head = (self.head + 1) % self.max_horizon;
        self.len -= 1;
        self.state
    }

    pub fn remaining_steps(&self) -> usize {
        self.len
    }
}

/// Backward-compatible 1D convenience wrapper (used by Phase 0 CLI demo).
pub struct AsyncRtcQueue {
    inner: MultiDofRtcQueue,
    pub blend_m: usize,
    pub watchdog_ms: f64,
    pub state: FailoverState,
}

impl AsyncRtcQueue {
    pub fn new(blend_m: usize, watchdog_ms: f64) -> Self {
        Self {
            inner: MultiDofRtcQueue::new(128, 1, blend_m, watchdog_ms, 0.9, false),
            blend_m,
            watchdog_ms,
            state: FailoverState::CloudEdgeNormal,
        }
    }

    pub fn verify_horizon_budget(
        horizon_h: usize,
        latency_ms: f64,
        hz: f64,
        replan_r: usize,
        blend_m: usize,
    ) -> isize {
        MultiDofRtcQueue::verify_horizon_budget(horizon_h, latency_ms, hz, replan_r, blend_m)
    }

    pub fn push_chunk(&mut self, chunk: &[f32], delay_steps: usize, now_ms: f64) {
        self.inner.push_primary_chunk(chunk, chunk.len(), delay_steps, now_ms);
        self.state = self.inner.state;
    }

    pub fn pop_control_step(&mut self, now_ms: f64) -> Option<f32> {
        let mut out = [0.0_f32; 1];
        let st = self.inner.pop_control_step(now_ms, &mut out);
        self.state = st;
        if st == FailoverState::SafeDampedStop {
            None
        } else {
            Some(out[0])
        }
    }
}

/// Per-tick POD telemetry record (zero heap allocations in hot loop).
#[derive(Debug, Clone, Copy, Default)]
pub struct TickTelemetry {
    pub tick_id: u64,
    pub preproc_us: u32,
    pub vision_us: u32,
    pub backbone_us: u32,
    pub action_head_us: u32,
    pub total_us: u32,
    pub prefix_cache_hit: bool,
    pub failover_state: u8,
    pub runtime_alloc_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct LatencySummary {
    pub samples: usize,
    pub p50_us: u32,
    pub p95_us: u32,
    pub p99_us: u32,
    pub max_runtime_allocs: u32,
}

/// Pre-allocated fixed-size telemetry ring buffer for p50/p95/p99 and zero-alloc auditing.
pub struct TelemetryRing<const N: usize> {
    buf: [TickTelemetry; N],
    cursor: usize,
    count: usize,
}

impl<const N: usize> TelemetryRing<N> {
    pub fn new() -> Self {
        assert!(N > 0);
        Self { buf: [TickTelemetry::default(); N], cursor: 0, count: 0 }
    }

    #[inline]
    pub fn record(&mut self, tick: TickTelemetry) {
        self.buf[self.cursor] = tick;
        self.cursor = (self.cursor + 1) % N;
        if self.count < N {
            self.count += 1;
        }
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Computes p50/p95/p99 latency and verifies `max_runtime_allocs == 0` offline/on P2 thread.
    pub fn summarize(&self) -> Option<LatencySummary> {
        if self.count == 0 {
            return None;
        }
        let mut totals = Vec::with_capacity(self.count);
        let mut max_allocs = 0u32;
        for i in 0..self.count {
            totals.push(self.buf[i].total_us);
            max_allocs = max_allocs.max(self.buf[i].runtime_alloc_count);
        }
        totals.sort_unstable();
        let idx = |pct: usize| -> u32 { totals[((self.count - 1) * pct) / 100] };
        Some(LatencySummary {
            samples: self.count,
            p50_us: idx(50),
            p95_us: idx(95),
            p99_us: idx(99),
            max_runtime_allocs: max_allocs,
        })
    }
}

impl<const N: usize> Default for TelemetryRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizon_blending_and_watchdog() {
        // H=50, L=160ms @ 50Hz -> d=8, R=25, M=5 -> margin = 12 steps (240 ms)
        assert_eq!(AsyncRtcQueue::verify_horizon_budget(50, 160.0, 50.0, 25, 5), 12);
        let mut q = AsyncRtcQueue::new(3, 300.0);
        q.push_chunk(&[98.0, 100.0, 102.0, 104.0], 0, 0.0);
        q.push_chunk(&[110.0, 112.0, 114.0, 116.0], 0, 20.0);
        // Smooth first step: 0.75 * 98 + 0.25 * 110 = 101.0
        let a0 = q.pop_control_step(40.0).unwrap();
        assert!((a0 - 101.0).abs() < 1e-4);
        assert!(q.pop_control_step(400.0).is_none());
        assert_eq!(q.state, FailoverState::SafeDampedStop);
    }

    #[test]
    fn multi_dof_ring_local_fallback_and_damped_stop() {
        let mut q = MultiDofRtcQueue::new(16, 2, 2, 300.0, 0.9, true);
        // Primary chunk [4, 2]
        q.push_primary_chunk(&[10.0, 20.0, 12.0, 22.0, 14.0, 24.0, 16.0, 26.0], 4, 0, 0.0);
        let mut out = [0.0_f32; 2];
        assert_eq!(q.pop_control_step(20.0, &mut out), FailoverState::CloudEdgeNormal);
        assert_eq!(out, [10.0, 20.0]);

        // Primary times out at 350 ms -> seamlessly transitions to LocalFallback while runway remains.
        assert_eq!(q.pop_control_step(350.0, &mut out), FailoverState::LocalFallback);
        assert_eq!(out, [12.0, 22.0]);

        // Fallback policy pushes a fresh 2-step chunk with seam blending.
        q.push_fallback_chunk(&[20.0, 30.0, 22.0, 32.0], 2, 0, 360.0);
        assert_eq!(q.pop_control_step(380.0, &mut out), FailoverState::LocalFallback);
        // Blend k=0, m=2 -> w=1/3: (2/3)*14 + (1/3)*20 = 16.0
        assert!((out[0] - 16.0).abs() < 1e-4);

        // Fallback also times out at 700 ms -> SafeDampedStop decays last_action by 0.9x (never hard zero).
        let prev = out[0];
        assert_eq!(q.pop_control_step(700.0, &mut out), FailoverState::SafeDampedStop);
        assert!((out[0] - prev * 0.9).abs() < 1e-4);
    }

    #[test]
    fn telemetry_ring_percentiles_and_zero_alloc() {
        let mut ring = TelemetryRing::<64>::new();
        for i in 1..=100u32 {
            ring.record(TickTelemetry {
                tick_id: i as u64,
                total_us: i * 100,
                runtime_alloc_count: 0,
                ..Default::default()
            });
        }
        assert_eq!(ring.len(), 64);
        let sum = ring.summarize().unwrap();
        assert_eq!(sum.max_runtime_allocs, 0);
        assert!(sum.p50_us <= sum.p95_us && sum.p95_us <= sum.p99_us);
    }
}
