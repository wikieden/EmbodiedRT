//! Four Model Paradigm Executors (AR VLA, Flow Action Expert, Video WAM, Edge Small Policy).
use ert_kernels::{rmsnorm_fp32_acc, unified_preprocess_rgb_u8};
use ert_kv::{FrozenKvWorkspace, RadixPrefixCache};

pub struct FlowActionExpertRunner {
    pub horizon: usize,
    pub ode_steps: usize,
    radix: RadixPrefixCache,
    kv_ws: FrozenKvWorkspace,
}

impl FlowActionExpertRunner {
    pub fn new(horizon: usize, ode_steps: usize) -> Self {
        Self {
            horizon,
            ode_steps,
            radix: RadixPrefixCache::default(),
            kv_ws: FrozenKvWorkspace::new(4, horizon),
        }
    }

    /// Runs unified preproc -> Radix prefix cache -> KV freeze -> 4-step FP32 Euler ODE.
    pub fn infer_chunk(&mut self, prompt_key: &str, raw_rgb: &[u8], quant_noise: f32) -> (Vec<f32>, bool) {
        let vis = unified_preprocess_rgb_u8(raw_rgb);
        let vis_norm = rmsnorm_fp32_acc(&vis, 1e-6);
        let vis_mean: f32 = vis_norm.iter().sum::<f32>() / (vis_norm.len().max(1) as f32);

        let (prefix, hit) = self.radix.get_or_compute(prompt_key, || vec![0.25, 0.30, 0.35, 0.40]);
        let frozen: Vec<f32> = prefix.iter().map(|&p| p + 0.5 * vis_mean).collect();
        self.kv_ws.freeze_prefix(&frozen);

        let dt = 1.0_f32 / (self.ode_steps as f32);
        let mut x: Vec<f32> = (0..self.horizon).map(|i| 0.05 * i as f32).collect();
        let kv_bias: f32 = frozen.iter().sum::<f32>() / (frozen.len() as f32);

        for step in 0..self.ode_steps {
            let t = step as f32 * dt;
            self.kv_ws.update_action_tail(&x);
            for (k, xi) in x.iter_mut().enumerate() {
                let v = (kv_bias + 0.1 * k as f32 - *xi) * (1.0 - 0.2 * t) + quant_noise;
                *xi += dt * v;
            }
        }
        (x, hit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_runner_prefix_hit_and_chunk_len() {
        let mut runner = FlowActionExpertRunner::new(16, 4);
        let (c1, hit1) = runner.infer_chunk("pick_cup", &[120, 140, 160, 180], 0.0);
        let (c2, hit2) = runner.infer_chunk("pick_cup", &[120, 140, 160, 180], 0.0);
        assert!(!hit1 && hit2);
        assert_eq!(c1.len(), 16);
        assert_eq!(c1, c2);
    }
}
