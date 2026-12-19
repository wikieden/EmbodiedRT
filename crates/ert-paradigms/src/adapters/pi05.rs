//! P0 (3rd) Adapter: Physical Intelligence `pi0.5` (`openpi` / `lerobot/pi0_base`, ~3B).
//! Architecture: PaliGemma VLM (SigLIP + Gemma 2B, subtask reasoning) +
//! 0.3B Joint-Attention Flow Action Expert (`FrozenKvWorkspace` + 10-step Euler ODE + RTC).

use ert_kernels::PreprocessConfig;

use crate::adapter::{KvMode, ModelAdapter, ModelManifest, ParadigmKind};

pub struct Pi05Adapter {
    manifest: ModelManifest,
}

impl Pi05Adapter {
    /// Canonical `pi0.5` / `openpi` manifest.
    pub fn base_3b() -> Self {
        Self {
            manifest: ModelManifest {
                id: "openpi/pi0.5-base",
                paradigm: ParadigmKind::FlowActionExpert,
                num_cameras: 3,
                tactile_channels: 0,
                vlm_hidden: 2048,
                expert_hidden: 1024,
                expert_layers: 18,
                num_heads: 8,
                num_kv_heads: 1,
                action_horizon: 50,
                action_dim: 32,
                ode_steps: 10,
                vlm_hz: 20,
                control_hz: 50,
                state_relative_actions: false,
                kv_mode: KvMode::Frozen,
                preproc: PreprocessConfig::siglip_minus_one_to_one(480, 640, 224, 224),
            },
        }
    }
}

impl ModelAdapter for Pi05Adapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}
