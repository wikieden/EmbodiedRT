//! P0 (2nd) Adapter: NVIDIA `GR00T N1.7` (`nvidia/GR00T-N1.7-3B`, ~3B).
//! Architecture: Frozen Cosmos-Reason2 / Qwen-VL backbone (10 Hz System 2) +
//! 32-layer DiT Cross-Attention Flow Matching Action Head (50 Hz System 1) +
//! per-embodiment state/action projectors & state-relative action outputs.

use ert_kernels::PreprocessConfig;

use crate::adapter::{KvMode, ModelAdapter, ModelManifest, ParadigmKind};

pub struct GrootN17Adapter {
    manifest: ModelManifest,
}

impl GrootN17Adapter {
    /// Canonical `nvidia/GR00T-N1.7-3B` manifest.
    pub fn base_3b() -> Self {
        Self {
            manifest: ModelManifest {
                id: "nvidia/GR00T-N1.7-3B",
                paradigm: ParadigmKind::FlowActionExpert,
                num_cameras: 2,
                tactile_channels: 0,
                vlm_hidden: 2048,
                expert_hidden: 1536,
                expert_layers: 32,
                num_heads: 32,
                num_kv_heads: 8,
                action_horizon: 16,
                action_dim: 32,
                ode_steps: 4,
                vlm_hz: 10,
                control_hz: 50,
                state_relative_actions: true,
                kv_mode: KvMode::Frozen,
                preproc: PreprocessConfig::imagenet(480, 640, 224, 224),
            },
        }
    }
}

impl ModelAdapter for GrootN17Adapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}
