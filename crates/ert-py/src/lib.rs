//! Thin PyO3 Python binding for EmbodiedRT (`import embodiedrt as ert`).
//!
//! Hard invariant: `Engine.infer(...)` immediately releases the Python GIL via
//! `py.allow_threads(...)` so Python never introduces jitter into 20-50 Hz control loops.

use std::path::Path;

use ert_kernels::{PreprocessConfig, preprocess_rgb_u8_chw_into};
use ert_paradigms::{
    CameraCalibration, ConfigOverrides, FlowActionExpertRunner, ModelRegistry, RuaProfile,
    RuaSpatialWorkspace,
};
use ert_parity::{
    RlGateThresholds, check_layer_parity, evaluate_gaussian_action_policy_rl_gate,
    evaluate_rl_logprob_trajectory, rl_mismatch_ratio,
};
use ert_realtime::{
    GuardThresholds, GuardedSubgoalExecutor, SensorFeedback, SubgoalPrimitive,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[cfg(feature = "cuda-nvrtc")]
use ert_kernels::CudaKernelContext;
#[cfg(feature = "cuda-nvrtc")]
use ert_paradigms::adapters::{
    groot_n17::cuda_dit::GrootN17DitCuda,
    pi05::cuda_expert::{KV_DIM as PI05_KV_DIM, LAYERS as PI05_LAYERS, Pi05ExpertCuda},
    smolvla::cuda_flow::SmolVlaExpertCuda,
};
#[cfg(feature = "cuda-nvrtc")]
use ert_paradigms::{SafetensorsArchive, ShardedSafetensors};
#[cfg(feature = "cuda-nvrtc")]
use ert_tensor::{CudaRuntime, GraphBucketKey};

const BF16_WHITELIST: &str = include_str!("../../../configs/bf16_whitelist.json");

/// Shared train-infer RGB u8 image preprocessing kernel (zero pixel diff).
/// `raw_hwc` must contain `in_h * in_w * 3` uint8 bytes; returns CHW FP32 flat list `[3 * out_h * out_w]`.
#[pyfunction]
#[pyo3(signature = (raw_hwc, in_h, in_w, out_h=224, out_w=224, preset="imagenet"))]
fn preprocess_rgb_u8(
    raw_hwc: &[u8],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    preset: &str,
) -> PyResult<Vec<f32>> {
    if raw_hwc.len() != in_h * in_w * 3 {
        return Err(PyValueError::new_err(format!(
            "raw_hwc length {} != in_h({in_h}) * in_w({in_w}) * 3",
            raw_hwc.len()
        )));
    }
    let cfg = match preset {
        "imagenet" => PreprocessConfig::imagenet(in_h, in_w, out_h, out_w),
        "siglip" => PreprocessConfig::siglip_minus_one_to_one(in_h, in_w, out_h, out_w),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown preset '{other}', expected 'imagenet' or 'siglip'"
            )));
        }
    };
    let mut out = vec![0.0_f32; 3 * out_h * out_w];
    preprocess_rgb_u8_chw_into(raw_hwc, &cfg, &mut out);
    Ok(out)
}

/// Evaluates layer-wise numerical parity (`SNR >= 30 dB`, `Cosine >= 0.999`) against a reference tensor.
#[pyfunction]
#[pyo3(signature = (reference, candidate, min_snr_db=30.0))]
fn audit_layer_parity<'py>(
    py: Python<'py>,
    reference: Vec<f32>,
    candidate: Vec<f32>,
    min_snr_db: f64,
) -> PyResult<Bound<'py, PyDict>> {
    if reference.len() != candidate.len() {
        return Err(PyValueError::new_err(format!(
            "length mismatch: reference={} vs candidate={}",
            reference.len(),
            candidate.len()
        )));
    }
    let r = check_layer_parity(&reference, &candidate, min_snr_db);
    let dict = PyDict::new(py);
    dict.set_item("snr_db", r.snr_db)?;
    dict.set_item("cosine", r.cosine_sim)?;
    dict.set_item("max_abs_diff", r.max_abs_diff)?;
    dict.set_item("passed", r.passed)?;
    Ok(dict)
}

/// Computes RL sequence importance sampling ratio `exp(seq_len * per_step_dlogp)` for PPO/GRPO clipping gates.
#[pyfunction]
fn audit_rl_mismatch<'py>(
    py: Python<'py>,
    seq_len: usize,
    per_step_dlogp: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let ratio = rl_mismatch_ratio(seq_len, per_step_dlogp);
    let ok = (0.9..=1.15).contains(&ratio);
    let dict = PyDict::new(py);
    dict.set_item("seq_ratio", ratio)?;
    dict.set_item("passed", ok)?;
    Ok(dict)
}

/// Evaluates a full GRPO/PPO rollout-vs-trainer log-prob trajectory against `r in [0.90, 1.15]` and `mean_kl < 1e-3`.
#[pyfunction]
fn audit_rl_trajectory<'py>(
    py: Python<'py>,
    trainer_logps: Vec<f64>,
    rollout_logps: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    if trainer_logps.len() != rollout_logps.len() {
        return Err(PyValueError::new_err(format!(
            "length mismatch: trainer_logps={} vs rollout_logps={}",
            trainer_logps.len(),
            rollout_logps.len()
        )));
    }
    let r = evaluate_rl_logprob_trajectory(&trainer_logps, &rollout_logps, &RlGateThresholds::default());
    let dict = PyDict::new(py);
    dict.set_item("seq_len", r.seq_len)?;
    dict.set_item("seq_ratio", r.seq_importance_ratio)?;
    dict.set_item("mean_step_kl", r.mean_step_kl)?;
    dict.set_item("max_step_kl", r.max_step_kl)?;
    dict.set_item("worst_step_index", r.worst_step_index)?;
    dict.set_item("breaks_ppo_clip", r.breaks_ppo_clip)?;
    dict.set_item("passed", r.passed)?;
    Ok(dict)
}

/// Evaluates a continuous-action VLA policy rollout against trainer action means under Gaussian exploration.
#[pyfunction]
#[pyo3(signature = (trainer_means, rollout_means, action_dim, policy_std=0.5, sampled_actions=None))]
fn audit_rl_action_policy<'py>(
    py: Python<'py>,
    trainer_means: Vec<f32>,
    rollout_means: Vec<f32>,
    action_dim: usize,
    policy_std: f64,
    sampled_actions: Option<Vec<f32>>,
) -> PyResult<Bound<'py, PyDict>> {
    if action_dim == 0 || trainer_means.len() != rollout_means.len() || trainer_means.len() % action_dim != 0 {
        return Err(PyValueError::new_err(
            "trainer_means and rollout_means must have equal length divisible by action_dim > 0",
        ));
    }
    let sampled = sampled_actions.unwrap_or_else(|| trainer_means.clone());
    if sampled.len() != trainer_means.len() {
        return Err(PyValueError::new_err("sampled_actions length mismatch"));
    }
    let r = evaluate_gaussian_action_policy_rl_gate(
        &trainer_means,
        &rollout_means,
        &sampled,
        action_dim,
        policy_std,
        &RlGateThresholds::default(),
    );
    let dict = PyDict::new(py);
    dict.set_item("seq_len", r.seq_len)?;
    dict.set_item("seq_ratio", r.seq_importance_ratio)?;
    dict.set_item("mean_step_kl", r.mean_step_kl)?;
    dict.set_item("max_step_kl", r.max_step_kl)?;
    dict.set_item("worst_step_index", r.worst_step_index)?;
    dict.set_item("breaks_ppo_clip", r.breaks_ppo_clip)?;
    dict.set_item("passed", r.passed)?;
    Ok(dict)
}

/// Returns the canonical `bf16_whitelist.json` string protecting precision-sensitive layers.
#[pyfunction]
fn bf16_whitelist_json() -> &'static str {
    BF16_WHITELIST
}

enum EngineBackend {
    CpuDemo {
        runner: FlowActionExpertRunner,
        horizon: usize,
        action_dim: usize,
    },
    #[cfg(feature = "cuda-nvrtc")]
    CudaSmolVla {
        rt: CudaRuntime,
        expert: SmolVlaExpertCuda,
        graph_key: GraphBucketKey,
    },
    #[cfg(feature = "cuda-nvrtc")]
    CudaGrootN17 {
        rt: CudaRuntime,
        dit: GrootN17DitCuda,
        graph_key: GraphBucketKey,
    },
    #[cfg(feature = "cuda-nvrtc")]
    CudaPi05 {
        rt: CudaRuntime,
        expert: Pi05ExpertCuda,
        graph_key: GraphBucketKey,
    },
}

// Safety: EngineBackend is protected by Python's PyClass borrow checker (exclusive &mut access on infer).
unsafe impl Send for EngineBackend {}
unsafe impl Sync for EngineBackend {}

/// Deterministic EmbodiedRT inference engine (`SmolVLA`, `GR00T N1.7`, `pi0.5`, or CPU reference).
#[pyclass]
struct Engine {
    model_kind: String,
    device: String,
    backend: EngineBackend,
}

#[pymethods]
impl Engine {
    /// Loads a model checkpoint (`model_kind`: `"smolvla" | "groot_n17" | "pi05" | "cpu_demo"`).
    #[staticmethod]
    #[pyo3(signature = (model_path, model_kind="smolvla", device="cuda:0", horizon=50, prefix_len=64, ode_steps=10))]
    fn load(
        model_path: &str,
        model_kind: &str,
        device: &str,
        horizon: usize,
        prefix_len: usize,
        ode_steps: usize,
    ) -> PyResult<Self> {
        if device == "cpu" || model_kind == "cpu_demo" {
            let runner = FlowActionExpertRunner::new(horizon, ode_steps);
            return Ok(Self {
                model_kind: model_kind.to_string(),
                device: "cpu".to_string(),
                backend: EngineBackend::CpuDemo {
                    runner,
                    horizon,
                    action_dim: 32,
                },
            });
        }

        #[cfg(feature = "cuda-nvrtc")]
        {
            let ordinal: usize = device
                .strip_prefix("cuda:")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let rt = CudaRuntime::new(ordinal).map_err(|e| PyValueError::new_err(e.to_string()))?;
            let kernels = CudaKernelContext::with_context_and_stream(rt.context().clone(), rt.stream().clone())
                .map_err(PyValueError::new_err)?;

            match model_kind {
                "smolvla" => {
                    let archive = SafetensorsArchive::from_file(model_path)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    let mut expert = SmolVlaExpertCuda::from_safetensors(&archive, &rt, horizon, prefix_len)
                        .map_err(PyValueError::new_err)?;
                    let k_host = vec![0.0_f32; prefix_len * 320];
                    let v_host = vec![0.0_f32; prefix_len * 320];
                    let dk = rt.stream().clone_htod(&k_host).map_err(|e| PyValueError::new_err(e.to_string()))?;
                    let dv = rt.stream().clone_htod(&v_host).map_err(|e| PyValueError::new_err(e.to_string()))?;
                    expert.freeze_vlm_kv(&rt, &kernels, &dk, &dv).map_err(PyValueError::new_err)?;
                    let graph_key = expert
                        .capture_ode_graph(&rt, &kernels, ode_steps)
                        .map_err(PyValueError::new_err)?;
                    return Ok(Self {
                        model_kind: model_kind.to_string(),
                        device: device.to_string(),
                        backend: EngineBackend::CudaSmolVla {
                            rt,
                            expert,
                            graph_key,
                        },
                    });
                }
                "groot_n17" => {
                    let archive = ShardedSafetensors::from_dir(model_path)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    let mut dit = GrootN17DitCuda::from_sharded_dir(&archive, &rt, 0, horizon, prefix_len)
                        .map_err(PyValueError::new_err)?;
                    let vlm_zeros = vec![half::bf16::from_f32(0.0); prefix_len * 2048];
                    let d_vlm = rt
                        .stream()
                        .clone_htod(&vlm_zeros)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    dit.freeze_vlm_tokens(&rt, &kernels, &d_vlm).map_err(PyValueError::new_err)?;
                    let graph_key = dit
                        .capture_ode_graph(&rt, &kernels, ode_steps)
                        .map_err(PyValueError::new_err)?;
                    return Ok(Self {
                        model_kind: model_kind.to_string(),
                        device: device.to_string(),
                        backend: EngineBackend::CudaGrootN17 {
                            rt,
                            dit,
                            graph_key,
                        },
                    });
                }
                "pi05" => {
                    let archive = SafetensorsArchive::from_file(model_path)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    let mut expert = Pi05ExpertCuda::from_safetensors(&archive, &rt, horizon, prefix_len, ode_steps)
                        .map_err(PyValueError::new_err)?;
                    let zeros = vec![0.0_f32; prefix_len * PI05_KV_DIM];
                    let mut pk = Vec::with_capacity(PI05_LAYERS);
                    let mut pv = Vec::with_capacity(PI05_LAYERS);
                    for _ in 0..PI05_LAYERS {
                        pk.push(rt.stream().clone_htod(&zeros).map_err(|e| PyValueError::new_err(e.to_string()))?);
                        pv.push(rt.stream().clone_htod(&zeros).map_err(|e| PyValueError::new_err(e.to_string()))?);
                    }
                    expert
                        .load_frozen_vlm_kv(&rt, &kernels, &pk, &pv)
                        .map_err(PyValueError::new_err)?;
                    let graph_key = expert
                        .capture_ode_graph(&rt, &kernels)
                        .map_err(PyValueError::new_err)?;
                    return Ok(Self {
                        model_kind: model_kind.to_string(),
                        device: device.to_string(),
                        backend: EngineBackend::CudaPi05 {
                            rt,
                            expert,
                            graph_key,
                        },
                    });
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported model_kind '{other}', expected smolvla | groot_n17 | pi05 | cpu_demo"
                    )));
                }
            }
        }

        #[cfg(not(feature = "cuda-nvrtc"))]
        {
            let _ = (model_path, prefix_len);
            Err(PyValueError::new_err(
                "embodiedrt was built without CUDA; pass device='cpu' or rebuild with --features cuda-nvrtc",
            ))
        }
    }

    /// Runs one deterministic inference step, releasing the Python GIL (`py.allow_threads`).
    fn infer(&mut self, py: Python<'_>, init_noise: Vec<f32>) -> PyResult<Vec<f32>> {
        let backend = &mut self.backend;
        py.allow_threads(move || match backend {
            EngineBackend::CpuDemo {
                runner,
                horizon,
                action_dim,
            } => {
                let expected = *horizon * *action_dim;
                if init_noise.len() != expected {
                    return Err(format!("init_noise len {} != {expected}", init_noise.len()));
                }
                let dummy_img = vec![128u8; 64 * 64 * 3];
                let (actions, _hit) = runner.infer_chunk("default", &dummy_img, 0.0);
                let mut flat = vec![0.0_f32; expected];
                for (i, v) in actions.iter().enumerate() {
                    if i < flat.len() {
                        flat[i] = *v;
                    }
                }
                Ok(flat)
            }
            #[cfg(feature = "cuda-nvrtc")]
            EngineBackend::CudaSmolVla {
                rt,
                expert,
                graph_key,
                ..
            } => expert.replay_ode_graph(rt, graph_key, &init_noise),
            #[cfg(feature = "cuda-nvrtc")]
            EngineBackend::CudaGrootN17 {
                rt,
                dit,
                graph_key,
                ..
            } => dit.replay_ode_graph(rt, graph_key, &init_noise),
            #[cfg(feature = "cuda-nvrtc")]
            EngineBackend::CudaPi05 {
                rt,
                expert,
                graph_key,
                ..
            } => expert.replay_ode_graph(rt, graph_key, &init_noise),
        })
        .map_err(PyValueError::new_err)
    }

    fn info(&self) -> String {
        format!("EmbodiedRT Engine(model={}, device={})", self.model_kind, self.device)
    }
}

/// Resolves a checkpoint directory or architecture alias via `ModelRegistry` with optional `key=val` overrides.
#[pyfunction]
#[pyo3(signature = (target, overrides=None, prefix_bucket=256))]
fn resolve_model<'py>(
    py: Python<'py>,
    target: &str,
    overrides: Option<Vec<String>>,
    prefix_bucket: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let ov = ConfigOverrides::parse_pairs(&overrides.unwrap_or_default())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let reg = ModelRegistry::builtin();
    let p = Path::new(target);
    let resolved = if p.is_dir() {
        reg.resolve_from_dir(p, &ov, prefix_bucket)
    } else {
        reg.resolve_by_name(target, &ov, prefix_bucket)
    }
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item("arch_key", resolved.spec.arch_key)?;
    d.set_item("model_id", resolved.plan.model_id)?;
    d.set_item("paradigm", format!("{:?}", resolved.spec.paradigm))?;
    d.set_item("default_dtype", resolved.spec.quant_policy.default_dtype.as_str())?;
    d.set_item("expert_layers", resolved.spec.expert_layers)?;
    d.set_item("expert_hidden", resolved.spec.expert_hidden)?;
    d.set_item("action_horizon", resolved.spec.action_horizon)?;
    d.set_item("action_dim", resolved.spec.action_dim)?;
    d.set_item("ode_steps", resolved.spec.ode_steps)?;
    d.set_item("estimated_kv_bytes", resolved.plan.estimated_kv_bytes)?;
    Ok(d)
}

/// Deterministic Rust RUA Runtime exposed to Python agents (`Fast-RUA` / `Native-RUA` / `uni-robot-agent`):
/// combines calibrated 2D->3D anchor triangulation, `StateVersionedMemory`, and `GuardedSubgoalExecutor`.
#[pyclass(name = "RuaRuntime")]
struct PyRuaRuntime {
    ws: RuaSpatialWorkspace,
    exec: GuardedSubgoalExecutor,
}

#[pymethods]
impl PyRuaRuntime {
    #[new]
    #[pyo3(signature = (profile="fast_rua", max_reproj_err_px=2.0, max_contact_force_n=25.0, max_slip_mm=3.5, watchdog_timeout_ms=300.0))]
    fn new(
        profile: &str,
        max_reproj_err_px: f32,
        max_contact_force_n: f32,
        max_slip_mm: f32,
        watchdog_timeout_ms: f64,
    ) -> PyResult<Self> {
        let prof = match profile {
            "fast_rua" => RuaProfile::FastRuaTools,
            "native_rua" => RuaProfile::NativeRuaAnchors,
            "openrua_hybrid" => RuaProfile::OpenRuaHybrid,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown RUA profile '{other}', expected fast_rua | native_rua | openrua_hybrid"
                )));
            }
        };
        Ok(Self {
            ws: RuaSpatialWorkspace::new(prof, max_reproj_err_px),
            exec: GuardedSubgoalExecutor::new(GuardThresholds {
                max_contact_force_n,
                max_slip_mm,
                min_grasp_width_mm: 2.0,
                watchdog_timeout_ms,
            }),
        })
    }

    /// Triangulates a 3D object anchor from two calibrated RGB camera views and stores it in `StateVersionedMemory`.
    #[pyo3(signature = (key, cam1_intr, cam1_pos, cam1_rot, uv1, cam2_intr, cam2_pos, cam2_rot, uv2))]
    fn ground_anchor_two_view<'py>(
        &mut self,
        py: Python<'py>,
        key: &str,
        cam1_intr: [f32; 4],
        cam1_pos: [f32; 3],
        cam1_rot: [[f32; 3]; 3],
        uv1: [f32; 2],
        cam2_intr: [f32; 4],
        cam2_pos: [f32; 3],
        cam2_rot: [[f32; 3]; 3],
        uv2: [f32; 2],
    ) -> PyResult<Bound<'py, PyDict>> {
        let c1 = CameraCalibration {
            fx: cam1_intr[0],
            fy: cam1_intr[1],
            cx: cam1_intr[2],
            cy: cam1_intr[3],
            cam_pos_world: cam1_pos,
            r_cam_to_world: cam1_rot,
        };
        let c2 = CameraCalibration {
            fx: cam2_intr[0],
            fy: cam2_intr[1],
            cx: cam2_intr[2],
            cy: cam2_intr[3],
            cam_pos_world: cam2_pos,
            r_cam_to_world: cam2_rot,
        };
        let a = self
            .ws
            .ground_anchor_two_view(key, &c1, uv1, &c2, uv2)
            .map_err(PyValueError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("position_m", a.position_m)?;
        d.set_item("reprojection_err_px", a.reprojection_err_px)?;
        d.set_item("state_version", a.state_version)?;
        Ok(d)
    }

    /// Executes a guarded RUA primitive (`move_relative`, `grasp`, `hold`, `delegate_vla`, `capture_scene`)
    /// and returns a structured `ExecutionReceipt` dict; automatically marks dirty on slip/stall.
    #[pyo3(signature = (kind, anchor_id="", offset_m=[0.0, 0.0, 0.0], target_force_n=12.0, policy_key="SmolVLA", horizon_steps=50, contact_force_n=3.0, slip_mm=0.0, gripper_width_mm=30.0, elapsed_ms=20.0, ee_pos_m=[0.0, 0.0, 0.0]))]
    fn execute_guarded<'py>(
        &mut self,
        py: Python<'py>,
        kind: &str,
        anchor_id: &str,
        offset_m: [f32; 3],
        target_force_n: f32,
        policy_key: &str,
        horizon_steps: usize,
        contact_force_n: f32,
        slip_mm: f32,
        gripper_width_mm: f32,
        elapsed_ms: f64,
        ee_pos_m: [f32; 3],
    ) -> PyResult<Bound<'py, PyDict>> {
        let prim = match kind {
            "capture_scene" => SubgoalPrimitive::CaptureScene,
            "move_relative" => SubgoalPrimitive::MoveRelative {
                anchor_id: anchor_id.to_string(),
                offset_m,
            },
            "grasp" => SubgoalPrimitive::Grasp { target_force_n },
            "hold" => SubgoalPrimitive::Hold { duration_ms: elapsed_ms },
            "delegate_vla" => SubgoalPrimitive::DelegateVla {
                policy_key: policy_key.to_string(),
                horizon_steps,
            },
            "finish" => SubgoalPrimitive::Finish,
            other => return Err(PyValueError::new_err(format!("unknown primitive '{other}'"))),
        };
        let fb = SensorFeedback {
            contact_force_n,
            slip_mm,
            gripper_width_mm,
            elapsed_ms,
            ee_pos_m,
        };
        let r = self.exec.execute(&prim, fb, self.ws.memory.current_version());
        if r.requires_regrounding && !anchor_id.is_empty() {
            self.ws.memory.mark_dirty(anchor_id);
        }
        let d = PyDict::new(py);
        d.set_item("status", format!("{:?}", r.status))?;
        d.set_item("state_version", r.state_version)?;
        d.set_item("failover_state", format!("{:?}", r.failover_state))?;
        d.set_item("requires_regrounding", r.requires_regrounding)?;
        d.set_item("diagnostic", r.diagnostic)?;
        Ok(d)
    }
}

#[pymodule]
fn embodiedrt(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(preprocess_rgb_u8, m)?)?;
    m.add_function(wrap_pyfunction!(audit_layer_parity, m)?)?;
    m.add_function(wrap_pyfunction!(audit_rl_mismatch, m)?)?;
    m.add_function(wrap_pyfunction!(audit_rl_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(audit_rl_action_policy, m)?)?;
    m.add_function(wrap_pyfunction!(bf16_whitelist_json, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_model, m)?)?;
    m.add_class::<Engine>()?;
    m.add_class::<PyRuaRuntime>()?;
    Ok(())
}
