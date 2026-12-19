//! 50 Hz Async RTC Queue, horizon safety budget (H >= d + R + M), and 300 ms watchdog FSM.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailoverState {
    CloudEdgeNormal,
    LocalFallback,
    SafeDampedStop,
}

pub struct AsyncRtcQueue {
    pub blend_m: usize,
    pub watchdog_ms: f64,
    queue: Vec<f32>,
    last_update_ms: f64,
    pub state: FailoverState,
}

impl AsyncRtcQueue {
    pub fn new(blend_m: usize, watchdog_ms: f64) -> Self {
        Self {
            blend_m,
            watchdog_ms,
            queue: Vec::new(),
            last_update_ms: 0.0,
            state: FailoverState::CloudEdgeNormal,
        }
    }

    pub fn verify_horizon_budget(horizon_h: usize, latency_ms: f64, hz: f64, replan_r: usize, blend_m: usize) -> isize {
        let d = ((latency_ms / 1000.0) * hz).ceil() as usize;
        (horizon_h as isize) - ((d + replan_r + blend_m) as isize)
    }

    pub fn push_chunk(&mut self, chunk: &[f32], delay_steps: usize, now_ms: f64) {
        let mut fresh = if delay_steps < chunk.len() {
            chunk[delay_steps..].to_vec()
        } else {
            Vec::new()
        };
        let m = self.blend_m.min(self.queue.len()).min(fresh.len());
        for k in 0..m {
            let w = (k + 1) as f32 / (m + 1) as f32;
            fresh[k] = (1.0 - w) * self.queue[k] + w * fresh[k];
        }
        self.queue = fresh;
        self.last_update_ms = now_ms;
        self.state = FailoverState::CloudEdgeNormal;
    }

    pub fn pop_control_step(&mut self, now_ms: f64) -> Option<f32> {
        if (now_ms - self.last_update_ms) > self.watchdog_ms || self.queue.is_empty() {
            self.state = FailoverState::SafeDampedStop;
            return None;
        }
        Some(self.queue.remove(0))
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
}
