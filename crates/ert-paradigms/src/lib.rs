//! Four Model Paradigm Executors, declarative `ModelAdapter` / `EmbodiedOptimizer`,
//! `safetensors 0.8` weight loader, and P0 adapters (`SmolVLA`, `GR00T N1.7`, `pi0.5`).

pub mod adapter;
pub mod adapters;
pub mod weights;

pub use adapter::{
    CompiledExecutionPlan, EmbodiedOptimizer, ExecutionMode, KvMode, ModelAdapter, ModelManifest,
    ObservationFrame, ParadigmKind,
};
pub use adapters::{GrootN17Adapter, Pi05Adapter, SmolVlaAdapter};
pub use weights::{SafetensorsArchive, TensorMeta, WeightError};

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

    #[test]
    fn p0_model_adapters_compile_plans() {
        let smol = SmolVlaAdapter::base().compile_plan(256);
        assert_eq!(smol.model_id, "lerobot/smolvla_base");
        assert!(smol.cuda_graph_ode_eligible);
        assert!(!smol.decoupled_cadence);
        assert!(smol.estimated_kv_bytes > 0);

        let groot = GrootN17Adapter::base_3b().compile_plan(512);
        assert_eq!(groot.model_id, "nvidia/GR00T-N1.7-3B");
        assert!(groot.decoupled_cadence); // 10 Hz VLM + 50 Hz DiT
        assert!(groot.cuda_graph_ode_eligible);

        let pi05 = Pi05Adapter::base_3b().compile_plan(512);
        assert_eq!(pi05.model_id, "openpi/pi0.5-base");
        assert!(pi05.decoupled_cadence); // 20 Hz VLM + 50 Hz Flow
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_flow_ode_graph_capture_and_latency() {
        use crate::adapters::smolvla::cuda_flow::CudaFlowExpertBlock;
        use ert_kernels::CudaKernelContext;
        use ert_tensor::CudaRuntime;

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");

        // SmolVLA-class Flow ODE block: horizon=50, hidden=720, 10 Euler steps captured in ONE CudaGraph!
        let (h, d, steps) = (50, 720, 10);
        let mut block = CudaFlowExpertBlock::new(&rt, &kernels, h, d, steps).expect("CudaGraph capture failed");
        let noise: Vec<f32> = (0..h * d).map(|i| ((i as f32) * 0.03).sin()).collect();

        let out = block.replay_ode_graph(&rt, &noise).expect("graph replay failed");
        assert_eq!(out.len(), h * d);
        assert!(out.iter().all(|v| v.is_finite()));

        // Benchmark 50 replays of the full 10-step ODE CUDA Graph on Jetson Thor.
        let iters = 50;
        let mut us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let _ = block.replay_ode_graph(&rt, &noise).unwrap();
            us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[CUDA GRAPH ODE] H={h}, D={d}, steps={steps}: p50={:.1} us, p99={:.1} us",
            us[iters / 2],
            us[(iters * 99) / 100]
        );
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_smolvla_real_weights_16layer_ode() {
        let Ok(path) = std::env::var("SMOLVLA_SAFETENSORS") else {
            return;
        };
        use crate::adapters::smolvla::cuda_flow::SmolVlaExpertCuda;
        use ert_kernels::CudaKernelContext;
        use ert_tensor::CudaRuntime;

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");

        let archive = SafetensorsArchive::from_file(&path).expect("load smolvla model.safetensors failed");
        let (horizon, prefix_len, ode_steps) = (50, 64, 10);
        let mut expert = SmolVlaExpertCuda::from_safetensors(&archive, &rt, horizon, prefix_len)
            .expect("SmolVlaExpertCuda weight upload failed");

        let init_noise: Vec<f32> = (0..horizon * 32).map(|i| ((i as f32) * 0.01).sin()).collect();
        let frozen_k = rt
            .stream()
            .clone_htod(&vec![0.05_f32; prefix_len * 320])
            .unwrap();
        let frozen_v = rt
            .stream()
            .clone_htod(&vec![-0.05_f32; prefix_len * 320])
            .unwrap();

        // Pre-project frozen VLM KV once outside the 10-step ODE loop, then capture full 16-layer x 10-step CudaGraph!
        expert
            .freeze_vlm_kv(&rt, &kernels, &frozen_k, &frozen_v)
            .expect("freeze_vlm_kv failed");
        let graph_key = expert
            .capture_ode_graph(&rt, &kernels, ode_steps)
            .expect("capture_ode_graph failed");

        // Warmup replay
        let out = expert
            .replay_ode_graph(&rt, &graph_key, &init_noise)
            .expect("SmolVLA CudaGraph replay failed");
        assert_eq!(out.len(), horizon * 32);
        assert!(out.iter().all(|v| v.is_finite()), "SmolVLA output contains NaN/Inf!");

        // Optionally dump binary f32 output for PyTorch BF16 parity comparison on thor57.
        if let Ok(dump_path) = std::env::var("SMOLVLA_DUMP_OUT") {
            let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&dump_path, &bytes).expect("write SMOLVLA_DUMP_OUT failed");
        }

        // Timed runs (50 replays of the full 16-layer x 10-step CudaGraph).
        let iters = 50;
        let mut ms_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let _ = expert.replay_ode_graph(&rt, &graph_key, &init_noise).unwrap();
            ms_samples.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[REAL SmolVLA 16-Layer BF16 + CudaGraph] H={horizon}, prefix={prefix_len}, ode={ode_steps}: p50={:.2} ms, p99={:.2} ms, sample0={:.5}",
            ms_samples[iters / 2],
            ms_samples[(iters * 99) / 100],
            out[0]
        );
    }
}
