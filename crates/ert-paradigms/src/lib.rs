//! Four Model Paradigm Executors, declarative `ModelAdapter` / `EmbodiedOptimizer`,
//! `safetensors 0.8` weight loader, and P0 adapters (`SmolVLA`, `GR00T N1.7`, `pi0.5`).

pub mod adapter;
pub mod adapters;
pub mod config;
pub mod registry;
pub mod weights;

pub use adapter::{
    CompiledExecutionPlan, EmbodiedOptimizer, ExecutionMode, KvMode, ModelAdapter, ModelManifest,
    ObservationFrame, ParadigmKind,
};
pub use adapters::{
    ActEdgeAdapter, ActEdgeFallbackRunner, BimanualActionStep, CameraCalibration,
    CosmosPolicyAdapter, CosmosPolicyStepOutput, CosmosPolicyWamRunner,
    DiffusionFeatureForecaster, DreamZeroAdapter, DreamZeroStepOutput, DreamZeroWamRunner,
    FastRuaAdapter, ForecastMode, GrammarDFlashVerifyResult, GrammarState, Groot2Adapter,
    Groot2Day1Runner, GrootN17Adapter, Motus2Adapter, Motus2ExpertMask, Motus2StepOutput,
    Motus2WamRunner, NativeRuaAdapter, OpenRuaHybridAdapter, OpenVlaOftAdapter, Pi05Adapter,
    Pi0FastAdapter, RuaGrammarFsm, RuaProfile, RuaSpatialWorkspace, SmolVlaAdapter,
    SpeculativeArVlaRunner, SpeculativeDecodeOutput, project_to_support_plane,
    triangulate_two_view, verify_dflash_block_with_grammar,
};
pub use config::{
    ConfigError, ConfigOverrides, JsonValue, ModelCapabilities, ModelSpec, PrecisionDtype,
    QuantPolicy, WeightMap,
};
pub use registry::{ModelRegistration, ModelRegistry, ResolvedModel};
pub use weights::{SafetensorsArchive, ShardedSafetensors, TensorMeta, WeightError};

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

    #[test]
    fn p1_wam_adapters_compile_plans_and_execute_modes() {
        // 1. Cosmos-Policy: Rolling KV + Causal 3D VAE bypass on Policy vs Simulator/Value
        let cosmos_plan = CosmosPolicyAdapter::predict2_2b().compile_plan(256);
        assert_eq!(cosmos_plan.model_id, "nvidia/Cosmos-Policy-Predict2-2B");
        assert_eq!(cosmos_plan.paradigm, ParadigmKind::VideoWam);
        assert_eq!(cosmos_plan.kv_mode, KvMode::Rolling);
        assert!(cosmos_plan.cuda_graph_ode_eligible);
        assert!(cosmos_plan.decoupled_cadence);

        let mut cosmos = CosmosPolicyWamRunner::new(4, 16, 8, 16, 14, 4);
        let rgb = [110_u8, 130, 150, 90, 100, 120];
        let pol = cosmos.step(&rgb, ExecutionMode::Policy, true);
        assert!(pol.vae_bypassed);
        assert!(pol.predicted_video_latent.is_none());
        assert_eq!(pol.dit_cache_hits, 2); // 4 steps -> steps 1 & 3 reuse cached DiT features
        assert_eq!(pol.actions.len(), 16 * 14);

        let sim = cosmos.step(&rgb, ExecutionMode::Simulator, false);
        assert!(!sim.vae_bypassed);
        assert_eq!(sim.predicted_video_latent.as_ref().unwrap().len(), 8);
        assert_eq!(sim.dit_cache_hits, 0);

        let val = cosmos.step(&rgb, ExecutionMode::Value, true);
        assert!(val.value_estimate.unwrap().is_finite());

        // Long-horizon RollingKvWindow stays strictly bounded at sink(4) + window(16) = 20
        for _ in 0..40 {
            let out = cosmos.step(&rgb, ExecutionMode::Policy, true);
            assert!(out.active_kv_tokens <= 20);
        }

        // 2. Motus 2.0: MoT mode masking + tactile validation
        let motus_plan = Motus2Adapter::base().compile_plan(512);
        assert_eq!(motus_plan.model_id, "motus-robotics/Motus-2.0");
        assert_eq!(motus_plan.kv_mode, KvMode::Rolling);
        let mut motus = Motus2WamRunner::new(64, 4, 16, 8, 32, 16, 5);
        let tac_ok = vec![0.1_f32; 64];
        let m_pol = motus.step(&rgb, &tac_ok, ExecutionMode::Policy).unwrap();
        assert!(!m_pol.mask.video_wan && m_pol.mask.action_flow && m_pol.mask.tactile_encoder);
        assert!(m_pol.actions.is_some() && m_pol.video_latent.is_none());

        let m_sim = motus.step(&rgb, &tac_ok, ExecutionMode::Simulator).unwrap();
        assert!(m_sim.mask.video_wan && m_sim.video_latent.is_some());

        let m_val = motus.step(&rgb, &tac_ok, ExecutionMode::Value).unwrap();
        assert!(m_val.mask.value_head && m_val.actions.is_none() && m_val.value_score.is_some());

        // Boundary check: wrong tactile channel count rejected
        assert!(motus.step(&rgb, &[0.1_f32; 8], ExecutionMode::Policy).is_err());

        // 3. GR00T 2 Day-1 Reserve: schema validation + bimanual state-relative actions
        let g2_plan = Groot2Adapter::day1_bimanual().compile_plan(512);
        assert_eq!(g2_plan.model_id, "nvidia/GR00T-2");
        assert!(g2_plan.decoupled_cadence); // 10 Hz VLM + 50 Hz DiT
        assert!(Groot2Adapter::validate_checkpoint_schema(&[
            "backbone.vlm.layers.0.weight",
            "tactile_encoder.proj.weight",
            "action_head.dit.blocks.0.attn.weight",
            "action_head.bimanual_out_proj.weight",
        ])
        .is_ok());
        let missing = Groot2Adapter::validate_checkpoint_schema(&["backbone.vlm.layers.0.weight"]).unwrap_err();
        assert_eq!(missing.len(), 3);

        let mut g2 = Groot2Day1Runner::new(4, 16, 8);
        let tac128 = vec![0.2_f32; 128];
        let state44 = vec![0.5_f32; 44];
        let chunk = g2.step_state_relative(&rgb, &tac128, &state44).unwrap();
        assert_eq!(chunk.len(), 40 * 44);
        let step0 = BimanualActionStep::from_slice(&chunk[0..44]).unwrap();
        assert_eq!(step0.left_arm.len(), 7);
        assert_eq!(step0.right_hand.len(), 12);
        assert_eq!(step0.torso.len(), 6);
        assert!(g2.step_state_relative(&rgb, &tac128, &[0.0_f32; 10]).is_err());
    }

    #[test]
    fn m31b_ar_vla_act_edge_and_dreamzero_paradigms() {
        // 1. AR VLA: OpenVLA-OFT & pi0-FAST
        let oft = OpenVlaOftAdapter::base_7b().compile_plan(256);
        assert_eq!(oft.paradigm, ParadigmKind::AutoregressiveVla);
        assert_eq!(oft.kv_mode, KvMode::Paged);
        assert!(!oft.cuda_graph_ode_eligible);

        let fast = Pi0FastAdapter::base_3b().compile_plan(256);
        assert_eq!(fast.paradigm, ParadigmKind::AutoregressiveVla);
        assert_eq!(fast.kv_mode, KvMode::Radix);

        let mut ar = SpeculativeArVlaRunner::new(64, 16, 4);
        let rgb = [100_u8, 120, 140, 110, 130, 150];
        let r1 = ar.decode_action_tokens(42, &rgb, 0.0);
        let r2 = ar.decode_action_tokens(42, &rgb, 0.0);
        assert!(!r1.prefix_cache_hit && r2.prefix_cache_hit);
        assert_eq!(r1.tokens.len(), 16);
        assert_eq!(r1.accepted_draft_tokens, 16);
        assert_eq!(r1.logits_flat.len(), 16 * 64);

        // 2. Edge Small Fallback: ACT
        let act_plan = ActEdgeAdapter::base().compile_plan(64);
        assert_eq!(act_plan.paradigm, ParadigmKind::EdgeSmall);
        assert!(act_plan.cuda_graph_ode_eligible);
        let act = ActEdgeFallbackRunner::new(16, 14);
        let chunk = act.infer_fallback_chunk(&rgb, &[0.5_f32; 14]).unwrap();
        assert_eq!(chunk.len(), 16 * 14);
        assert!(act.infer_fallback_chunk(&rgb, &[0.5_f32; 7]).is_err());

        // 3. Large WAM: DreamZero 14B Wan-DiT
        let dz_plan = DreamZeroAdapter::wan_14b().compile_plan(512);
        assert_eq!(dz_plan.paradigm, ParadigmKind::VideoWam);
        assert_eq!(dz_plan.kv_mode, KvMode::Rolling);
        let mut dz = DreamZeroWamRunner::new(4, 16, 8);
        let dz_pol = dz.step(&rgb, ExecutionMode::Policy);
        assert!(dz_pol.vae_bypassed);
        assert_eq!(dz_pol.dit_cache_reuses, 2);
        assert_eq!(dz_pol.actions.len(), 24 * 16);
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_act_edge_fallback_sub10ms() {
        use crate::adapters::act_edge::cuda_act::{ACTION_DIM, ActEdgeCuda};
        use ert_kernels::CudaKernelContext;
        use ert_tensor::CudaRuntime;

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");
        let horizon = 16usize;
        let mut act = ActEdgeCuda::new(&rt, horizon).expect("ActEdgeCuda init failed");
        let key = act.capture_graph(&rt, &kernels).expect("ACT CudaGraph capture failed");
        let state: Vec<f32> = (0..horizon * ACTION_DIM).map(|i| ((i as f32) * 0.02).sin()).collect();
        for _ in 0..5 {
            let _ = act.replay(&rt, &key, &state).unwrap();
        }
        let iters = 50;
        let mut ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let out = act.replay(&rt, &key, &state).unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            assert!(out.iter().all(|v| v.is_finite()));
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = ms[iters / 2];
        let p99 = ms[(iters * 99) / 100];
        println!("[M3.1b ACT Edge Fallback 4L BF16 + CudaGraph] H={horizon}, D={ACTION_DIM}: p50={p50:.2} ms, p99={p99:.2} ms ({:.0} Hz)", 1000.0 / p50);
        assert!(p99 <= 10.0, "ACT Edge Fallback p99 {p99:.2} ms exceeded 10.0 ms SLO!");
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_p1_wams_bf16_and_fp8_graph_bench() {
        use crate::adapters::wam_cuda::{WamDitCudaConfig, WamDitCudaEngine};
        use ert_kernels::CudaKernelContext;
        use ert_tensor::CudaRuntime;

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");

        let cases = [
            WamDitCudaConfig::cosmos_policy(false, false),
            WamDitCudaConfig::cosmos_policy(true, false),
            WamDitCudaConfig::cosmos_policy(true, true),
            WamDitCudaConfig::motus2_policy(false),
            WamDitCudaConfig::motus2_policy(true),
            WamDitCudaConfig::groot2_day1(false),
            WamDitCudaConfig::groot2_day1(true),
        ];

        for cfg in cases {
            let mut eng = WamDitCudaEngine::new_synthetic(&rt, cfg).expect("WAM init failed");
            let key = eng.capture_ode_graph(&rt, &kernels).expect("WAM CudaGraph capture failed");
            let n = cfg.horizon * cfg.action_dim;
            let noise: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.01).sin()).collect();
            let out = eng.replay_ode_graph(&rt, &key, &noise).expect("WAM replay failed");
            assert_eq!(out.len(), n);
            assert!(out.iter().all(|v| v.is_finite()), "{} produced NaN/Inf", cfg.name);

            // Warmup 5 replays then time 30 replays
            for _ in 0..5 {
                let _ = eng.replay_ode_graph(&rt, &key, &noise).unwrap();
            }
            let iters = 30;
            let mut ms = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                let _ = eng.replay_ode_graph(&rt, &key, &noise).unwrap();
                ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let prec = if cfg.use_fp8 { "FP8-E4M3" } else { "BF16" };
            let cache_tag = if cfg.dit_step_cache { "+DiTCache" } else { "" };
            println!(
                "[P1 WAM {} | {}{} + CudaGraph] L={}, D={}, H={}, Ad={}, ode={}: p50={:.2} ms, p99={:.2} ms ({:.1} Hz)",
                cfg.name,
                prec,
                cache_tag,
                cfg.layers,
                cfg.hidden,
                cfg.horizon,
                cfg.action_dim,
                cfg.ode_steps,
                ms[iters / 2],
                ms[(iters * 99) / 100],
                1000.0 / ms[iters / 2]
            );
        }
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_cosmos_policy_real_28layer_dit_ode() {
        let Ok(path) = std::env::var("COSMOS_SAFETENSORS") else {
            return;
        };
        use crate::adapters::cosmos_policy::cuda_real::{CosmosPolicyRealDitCuda, IN_DIM, OUT_DIM, TEXT_DIM};
        use ert_kernels::CudaKernelContext;
        use ert_tensor::CudaRuntime;

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");

        let t_load = std::time::Instant::now();
        let archive = SafetensorsArchive::from_file(&path).expect("load cosmos_policy safetensors failed");
        let (seq_len, text_len, ode_steps) = (64usize, 32usize, 5usize);
        let use_fp8 = std::env::var("ERT_USE_FP8").map(|v| v == "1").unwrap_or(false);
        let prec = if use_fp8 { "FP8-E4M3" } else { "BF16" };
        let mut dit = CosmosPolicyRealDitCuda::from_safetensors(&archive, &rt, seq_len, text_len, ode_steps, use_fp8)
            .expect("CosmosPolicyRealDitCuda init failed");
        let load_s = t_load.elapsed().as_secs_f64();

        let text_host: Vec<half::bf16> = (0..text_len * TEXT_DIM)
            .map(|i| half::bf16::from_f32(((i as f32) * 0.007).sin() * 0.25))
            .collect();
        let d_text = rt.stream().clone_htod(&text_host).unwrap();
        dit.freeze_text_tokens(&rt, &kernels, &d_text).expect("freeze_text_tokens failed");

        let key = dit.capture_ode_graph(&rt, &kernels).expect("CosmosPolicy CudaGraph capture failed");
        let init_latent: Vec<f32> = (0..seq_len * IN_DIM).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
        let out = dit.replay_ode_graph(&rt, &key, &init_latent).expect("CosmosPolicy replay failed");
        assert_eq!(out.len(), seq_len * OUT_DIM);
        assert!(out.iter().all(|v| v.is_finite()), "CosmosPolicy output has NaN/Inf!");

        if let Ok(dump_path) = std::env::var("COSMOS_DUMP_OUT") {
            let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&dump_path, &bytes).expect("write COSMOS_DUMP_OUT failed");
        }

        for _ in 0..5 {
            let _ = dit.replay_ode_graph(&rt, &key, &init_latent).unwrap();
        }
        let iters = 30;
        let mut ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let _ = dit.replay_ode_graph(&rt, &key, &init_latent).unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[REAL Cosmos-Policy-LIBERO-Predict2-2B 28L DiT {prec} + CudaGraph] load={:.2}s | S={seq_len}, T={text_len}, ode={ode_steps}: p50={:.2} ms, p99={:.2} ms ({:.1} Hz), sample0={:.5}",
            load_s,
            ms[iters / 2],
            ms[(iters * 99) / 100],
            1000.0 / ms[iters / 2],
            out[0]
        );
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_motubrain2_nano_real_26layer_action_ode() {
        let Ok(path) = std::env::var("MOTUS2_NANO_SAFETENSORS") else {
            return;
        };
        use crate::adapters::motus2::cuda_real::{IN_DIM, Motubrain2NanoRealCuda, OUT_DIM};
        use ert_kernels::CudaKernelContext;
        use ert_tensor::CudaRuntime;

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");

        let t_load = std::time::Instant::now();
        let archive = SafetensorsArchive::from_file(&path).expect("load Motubrain2.0-Nano safetensors failed");
        let horizon = 32usize;
        let ode_steps: usize = std::env::var("MOTUS2_ODE_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
        let use_mxfp8 = std::env::var("ERT_USE_MXFP8").map(|v| v == "1").unwrap_or(false);
        let use_fp8 = std::env::var("ERT_USE_FP8").map(|v| v == "1").unwrap_or(false);
        let prec = if use_mxfp8 {
            "MXFP8-VEC32"
        } else if use_fp8 {
            "FP8-Mixed"
        } else {
            "BF16"
        };
        let mut expert = Motubrain2NanoRealCuda::from_safetensors_mode(&archive, &rt, horizon, ode_steps, use_fp8, use_mxfp8)
            .expect("Motubrain2NanoRealCuda init failed");
        let load_s = t_load.elapsed().as_secs_f64();

        let key = expert.capture_ode_graph(&rt, &kernels).expect("Motubrain2-Nano CudaGraph capture failed");
        let init_in: Vec<f32> = (0..horizon * IN_DIM).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
        let out = expert.replay_ode_graph(&rt, &key, &init_in).expect("Motubrain2-Nano replay failed");
        assert_eq!(out.len(), horizon * OUT_DIM);
        assert!(out.iter().all(|v| v.is_finite()), "Motubrain2-Nano output has NaN/Inf!");

        if let Ok(dump_path) = std::env::var("MOTUS2_DUMP_OUT") {
            let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&dump_path, &bytes).expect("write MOTUS2_DUMP_OUT failed");
        }

        for _ in 0..5 {
            let _ = expert.replay_ode_graph(&rt, &key, &init_in).unwrap();
        }
        let iters = 30;
        let mut ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let _ = expert.replay_ode_graph(&rt, &key, &init_in).unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[REAL Motubrain2.0-Nano 26L Action-Expert {prec} + CudaGraph] load={:.2}s | H={horizon}, D=55, ode={ode_steps}: p50={:.2} ms, p99={:.2} ms ({:.1} Hz), sample0={:.5}",
            load_s,
            ms[iters / 2],
            ms[(iters * 99) / 100],
            1000.0 / ms[iters / 2],
            out[0]
        );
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
        let use_fp8 = std::env::var("ERT_USE_FP8").map(|v| v == "1").unwrap_or(false);
        let prec = if use_fp8 { "FP8-E4M3" } else { "BF16" };
        let mut expert = SmolVlaExpertCuda::from_safetensors_with_precision(&archive, &rt, horizon, prefix_len, use_fp8)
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
            "[REAL SmolVLA 16-Layer {prec} + CudaGraph] H={horizon}, prefix={prefix_len}, ode={ode_steps}: p50={:.2} ms, p99={:.2} ms, sample0={:.5}",
            ms_samples[iters / 2],
            ms_samples[(iters * 99) / 100],
            out[0]
        );
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_smolvla_full_end_to_end_image_to_action() {
        let Ok(path) = std::env::var("SMOLVLA_SAFETENSORS") else {
            return;
        };
        use crate::adapters::smolvla_full::cuda::SmolVlaFullPipelineCuda;
        use ert_kernels::CudaKernelContext;
        use ert_tensor::CudaRuntime;

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");
        let archive = SafetensorsArchive::from_file(&path).expect("load model.safetensors failed");

        let mut pipe = SmolVlaFullPipelineCuda::from_safetensors(&archive, &rt, &kernels, 480, 640)
            .expect("SmolVlaFullPipelineCuda init failed");

        let raw_cam: Vec<u8> = (0..480 * 640 * 3).map(|i| ((i * 17 + 13) % 256) as u8).collect();
        let init_noise: Vec<f32> = (0..50 * 32).map(|i| ((i as f32) * 0.01).sin()).collect();

        // Warmup
        let (actions, _) = pipe
            .infer_image_to_actions(&rt, &kernels, &raw_cam, &init_noise)
            .expect("full e2e warmup failed");
        assert_eq!(actions.len(), 50 * 32);
        assert!(actions.iter().all(|v| v.is_finite()), "Full E2E SmolVLA output has NaN/Inf!");

        // Timed end-to-end runs
        let iters = 15;
        let mut totals = Vec::with_capacity(iters);
        let mut last_t = None;
        for _ in 0..iters {
            let (_, t) = pipe
                .infer_image_to_actions(&rt, &kernels, &raw_cam, &init_noise)
                .unwrap();
            totals.push(t.total_ms);
            last_t = Some(t);
        }
        totals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let lt = last_t.unwrap();
        println!(
            "[FULL E2E SmolVLA 450M Image->Action] total p50={:.2} ms, p99={:.2} ms | breakdown: preproc={:.2} ms, ViT+Conn={:.2} ms, VLM(16L)={:.2} ms, ExpertODE(16Lx10)={:.2} ms | action[0]={:.5}",
            totals[iters / 2],
            totals[iters - 1],
            lt.preproc_ms,
            lt.vit_connector_ms,
            lt.vlm_prefill_ms,
            lt.expert_ode_ms,
            actions[0]
        );
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_groot_n17_real_32layer_dit_ode() {
        let Ok(dir) = std::env::var("GROOT_N17_DIR") else {
            return;
        };
        use crate::adapters::groot_n17::cuda_dit::GrootN17DitCuda;
        use ert_kernels::CudaKernelContext;
        use ert_tensor::CudaRuntime;

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");

        let t_load = std::time::Instant::now();
        let archive = ShardedSafetensors::from_dir(&dir).expect("load GR00T-N1.7-3B sharded safetensors failed");
        let (emb_id, horizon, prefix_len, ode_steps) = (0usize, 40usize, 128usize, 4usize);
        let use_fp8 = std::env::var("ERT_USE_FP8").map(|v| v == "1").unwrap_or(false);
        let prec = if use_fp8 { "FP8-E4M3" } else { "BF16" };
        let mut dit = GrootN17DitCuda::from_sharded_dir_with_precision(&archive, &rt, emb_id, horizon, prefix_len, use_fp8)
            .expect("GrootN17DitCuda init failed");
        let load_s = t_load.elapsed().as_secs_f64();

        let vlm_tokens: Vec<half::bf16> = (0..prefix_len * 2048)
            .map(|i| half::bf16::from_f32(((i as f32) * 0.007).sin() * 0.25))
            .collect();
        let d_vlm = rt.stream().clone_htod(&vlm_tokens).unwrap();
        let init_noise: Vec<f32> = (0..horizon * 132).map(|i| ((i as f32) * 0.01).sin()).collect();

        // Pre-project frozen VLM K/V for all 16 even cross-attention layers once, then capture 32L x 4-step CudaGraph!
        dit.freeze_vlm_tokens(&rt, &kernels, &d_vlm).expect("freeze_vlm_tokens failed");
        let gkey = dit
            .capture_ode_graph(&rt, &kernels, ode_steps)
            .expect("GR00T N1.7 CudaGraph capture failed");

        let out = dit
            .replay_ode_graph(&rt, &gkey, &init_noise)
            .expect("GR00T N1.7 CudaGraph replay failed");
        assert_eq!(out.len(), horizon * 132);
        assert!(out.iter().all(|v| v.is_finite()), "GR00T N1.7 output has NaN/Inf!");

        if let Ok(dump_path) = std::env::var("GROOT_DUMP_OUT") {
            let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&dump_path, &bytes).expect("write GROOT_DUMP_OUT failed");
        }

        let iters = 30;
        let mut ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let _ = dit.replay_ode_graph(&rt, &gkey, &init_noise).unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[REAL GR00T-N1.7-3B 32-Layer DiT {prec} + CudaGraph] load={:.2}s ({} tensors) | H={horizon}, D=132, prefix={prefix_len}, ode={ode_steps}: p50={:.2} ms, p99={:.2} ms, sample0={:.5}",
            load_s,
            archive.num_tensors(),
            ms[iters / 2],
            ms[(iters * 99) / 100],
            out[0]
        );
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_pi05_real_18layer_expert_ode() {
        let Ok(path) = std::env::var("PI05_SAFETENSORS") else {
            return;
        };
        use crate::adapters::pi05::cuda_expert::{Pi05ExpertCuda, KV_DIM, LAYERS};
        use ert_kernels::CudaKernelContext;
        use ert_tensor::CudaRuntime;

        let rt = CudaRuntime::new(0).expect("CUDA init failed");
        let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
            .expect("NVRTC init failed");

        let t_load = std::time::Instant::now();
        let archive = SafetensorsArchive::from_file(&path).expect("load pi05_base safetensors failed");
        let (horizon, prefix_len, ode_steps) = (50usize, 256usize, 10usize);
        let use_fp8 = std::env::var("ERT_USE_FP8").map(|v| v == "1").unwrap_or(false);
        let prec = if use_fp8 { "FP8-E4M3" } else { "BF16" };
        let mut expert = Pi05ExpertCuda::from_safetensors_with_precision(&archive, &rt, horizon, prefix_len, ode_steps, use_fp8)
            .expect("Pi05ExpertCuda init failed");
        let load_s = t_load.elapsed().as_secs_f64();

        // Deterministic frozen PaliGemma VLM KV prefix [prefix_len, 256] per layer
        let mut pk = Vec::with_capacity(LAYERS);
        let mut pv = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let k_host: Vec<f32> = (0..prefix_len * KV_DIM)
                .map(|i| (((i + l * 17) as f32) * 0.005).sin() * 0.25)
                .collect();
            let v_host: Vec<f32> = (0..prefix_len * KV_DIM)
                .map(|i| (((i + l * 31) as f32) * 0.005).cos() * 0.25)
                .collect();
            pk.push(rt.stream().clone_htod(&k_host).unwrap());
            pv.push(rt.stream().clone_htod(&v_host).unwrap());
        }
        expert
            .load_frozen_vlm_kv(&rt, &kernels, &pk, &pv)
            .expect("load_frozen_vlm_kv failed");

        let gkey = expert
            .capture_ode_graph(&rt, &kernels)
            .expect("pi0.5 CudaGraph capture failed");

        let init_noise: Vec<f32> = (0..horizon * 32).map(|i| ((i as f32) * 0.01).sin()).collect();
        let out = expert
            .replay_ode_graph(&rt, &gkey, &init_noise)
            .expect("pi0.5 CudaGraph replay failed");
        assert_eq!(out.len(), horizon * 32);
        assert!(out.iter().all(|v| v.is_finite()), "pi0.5 output has NaN/Inf!");

        if let Ok(dump_path) = std::env::var("PI05_DUMP_OUT") {
            let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&dump_path, &bytes).expect("write PI05_DUMP_OUT failed");
        }

        let iters = 30;
        let mut ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let _ = expert.replay_ode_graph(&rt, &gkey, &init_noise).unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[REAL pi0.5 18-Layer Gemma-300M Expert {prec} + CudaGraph] load={:.2}s | H={horizon}, D=32, prefix={prefix_len}, ode={ode_steps}: p50={:.2} ms, p99={:.2} ms, sample0={:.5}",
            load_s,
            ms[iters / 2],
            ms[(iters * 99) / 100],
            out[0]
        );
    }
}
