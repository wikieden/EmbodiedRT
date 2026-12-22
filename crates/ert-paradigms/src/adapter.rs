//! Framework & Optimizer contracts (Spec 03 & Spec 05):
//! `ModelManifest`, `ModelAdapter`, `EmbodiedPolicy`, and `EmbodiedOptimizer`.

use ert_kernels::PreprocessConfig;
use ert_tensor::{align_up, CUDA_ALIGN_BYTES};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParadigmKind {
    FlowActionExpert,
    AutoregressiveVla,
    VideoWam,
    EdgeSmall,
    /// 5th Paradigm: Robot-Use Agent (Fast-RUA, Native-RUA, OpenRUA-Hybrid).
    RobotUseAgent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    Paged,
    Radix,
    Frozen,
    Rolling,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Policy,
    Simulator,
    Value,
}

pub struct ObservationFrame<'a> {
    pub rgb_cameras: &'a [&'a [u8]],
    pub tactile_sensors: &'a [&'a [f32]],
    pub joint_state: &'a [f32],
    pub embodiment_id: u32,
    pub instruction_key: u64,
    pub mode: ExecutionMode,
    pub timestamp_ms: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelManifest {
    pub id: &'static str,
    pub paradigm: ParadigmKind,
    pub num_cameras: usize,
    pub tactile_channels: usize,
    pub vlm_hidden: usize,
    pub expert_hidden: usize,
    pub expert_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub action_horizon: usize,
    pub action_dim: usize,
    pub ode_steps: usize,
    pub vlm_hz: u32,
    pub control_hz: u32,
    pub state_relative_actions: bool,
    pub kv_mode: KvMode,
    pub preproc: PreprocessConfig,
}

#[derive(Debug, Clone)]
pub struct CompiledExecutionPlan {
    pub model_id: &'static str,
    pub paradigm: ParadigmKind,
    pub kv_mode: KvMode,
    pub decoupled_cadence: bool,
    pub cuda_graph_ode_eligible: bool,
    pub estimated_kv_bytes: usize,
    pub estimated_scratch_bytes: usize,
    pub protected_fp32_ops: &'static [&'static str],
}

/// Startup-time optimizer implementing the 5-pass planning contract from Spec 05.
pub struct EmbodiedOptimizer;

impl EmbodiedOptimizer {
    pub fn compile(manifest: &ModelManifest, prefix_bucket: usize) -> CompiledExecutionPlan {
        let decoupled_cadence = manifest.vlm_hz < manifest.control_hz;
        let cuda_graph_ode_eligible = matches!(
            manifest.paradigm,
            ParadigmKind::FlowActionExpert | ParadigmKind::EdgeSmall | ParadigmKind::VideoWam
        ) && manifest.ode_steps > 0;

        let head_dim = (manifest.expert_hidden / manifest.num_heads.max(1)).max(1);
        let total_tokens = prefix_bucket + manifest.action_horizon;
        // 2 (K/V) * layers * kv_heads * total_tokens * head_dim * sizeof(f32)
        let raw_kv_bytes =
            2 * manifest.expert_layers * manifest.num_kv_heads * total_tokens * head_dim * 4;
        let estimated_kv_bytes = align_up(raw_kv_bytes, CUDA_ALIGN_BYTES);

        // Scratch high-water: preproc + 4x expert hidden activation slots
        let preproc_bytes = manifest.num_cameras * manifest.preproc.output_elems() * 4;
        let act_bytes = 4 * manifest.action_horizon * manifest.expert_hidden * 4;
        let estimated_scratch_bytes = align_up(preproc_bytes + act_bytes, CUDA_ALIGN_BYTES);

        CompiledExecutionPlan {
            model_id: manifest.id,
            paradigm: manifest.paradigm,
            kv_mode: manifest.kv_mode,
            decoupled_cadence,
            cuda_graph_ode_eligible,
            estimated_kv_bytes,
            estimated_scratch_bytes,
            protected_fp32_ops: &[
                "RMSNorm",
                "LayerNorm",
                "AdaRMSNorm",
                "Softmax",
                "RoPE",
                "FlowOdeState",
                "ActionOutProj",
            ],
        }
    }
}

pub trait ModelAdapter {
    fn manifest(&self) -> &ModelManifest;

    fn compile_plan(&self, prefix_bucket: usize) -> CompiledExecutionPlan {
        EmbodiedOptimizer::compile(self.manifest(), prefix_bucket)
    }
}
