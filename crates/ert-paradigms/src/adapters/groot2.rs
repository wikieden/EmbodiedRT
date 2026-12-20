//! Day-1 Reserve WAM Adapter: `NVIDIA GR00T 2` (`nvidia/GR00T-2`).
//!
//! Designed per Spec 05 ("Declarative Model Adapter Contract — Day-1 Onboarding") so that when
//! NVIDIA publishes the `GR00T 2` checkpoint, EmbodiedRT binds it with zero changes to
//! `ert-tensor`, `ert-kv`, `ert-realtime`, or `ert-orchestrator`:
//! - 4 cameras (stereo head + left/right wrist) + 128-channel tactile stream
//! - 32-layer DiT bimanual + dexterous-hand action head (`H=40`, `D=44`, 4-step Flow ODE)
//! - State-relative actions + `RollingKvWindow` + decoupled 10 Hz VLM / 50 Hz DiT cadence.

use crate::adapter::{KvMode, ModelAdapter, ModelManifest, ParadigmKind};
use ert_kernels::{PreprocessConfig, rmsnorm_fp32_acc, unified_preprocess_rgb_u8};
use ert_kv::RollingKvWindow;

pub struct Groot2Adapter {
    manifest: ModelManifest,
}

impl Groot2Adapter {
    /// Day-1 humanoid bimanual + tactile `GR00T 2` manifest.
    pub fn day1_bimanual() -> Self {
        Self {
            manifest: ModelManifest {
                id: "nvidia/GR00T-2",
                paradigm: ParadigmKind::VideoWam,
                num_cameras: 4,
                tactile_channels: 128,
                vlm_hidden: 3584,
                expert_hidden: 2048,
                expert_layers: 32,
                num_heads: 32,
                num_kv_heads: 8,
                action_horizon: 40,
                action_dim: 44, // 7+7 arms + 12+12 dexterous hands + 6 torso/waist
                ode_steps: 4,
                vlm_hz: 10,
                control_hz: 50,
                state_relative_actions: true,
                kv_mode: KvMode::Rolling,
                preproc: PreprocessConfig::siglip_minus_one_to_one(480, 640, 224, 224),
            },
        }
    }

    /// Canonical safetensors prefix families expected on GR00T 2 Day-1 checkpoint drop.
    pub fn expected_weight_prefixes() -> &'static [&'static str] {
        &[
            "backbone.vlm.",
            "tactile_encoder.",
            "action_head.dit.blocks.",
            "action_head.bimanual_out_proj.",
        ]
    }

    /// Validates a checkpoint's tensor key list against the Day-1 GR00T 2 schema, returning any missing prefixes.
    pub fn validate_checkpoint_schema(tensor_keys: &[&str]) -> Result<(), Vec<&'static str>> {
        let missing: Vec<&'static str> = Self::expected_weight_prefixes()
            .iter()
            .copied()
            .filter(|prefix| !tensor_keys.iter().any(|k| k.starts_with(prefix)))
            .collect();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(missing)
        }
    }
}

impl ModelAdapter for Groot2Adapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

/// Structured bimanual + dexterous-hand slice view over one 44-DoF GR00T 2 action step.
#[derive(Debug, Clone, Copy)]
pub struct BimanualActionStep<'a> {
    pub left_arm: &'a [f32],   // 7 DoF
    pub right_arm: &'a [f32],  // 7 DoF
    pub left_hand: &'a [f32],  // 12 DoF
    pub right_hand: &'a [f32], // 12 DoF
    pub torso: &'a [f32],      // 6 DoF
}

impl<'a> BimanualActionStep<'a> {
    pub fn from_slice(step: &'a [f32]) -> Result<Self, String> {
        if step.len() != 44 {
            return Err(format!("GR00T 2 bimanual step expects 44 DoF, got {}", step.len()));
        }
        Ok(Self {
            left_arm: &step[0..7],
            right_arm: &step[7..14],
            left_hand: &step[14..26],
            right_hand: &step[26..38],
            torso: &step[38..44],
        })
    }
}

/// Pure-Rust Day-1 reference runner for `GR00T 2` (tactile + rolling KV + state-relative bimanual output).
pub struct Groot2Day1Runner {
    horizon: usize,
    action_dim: usize,
    tactile_channels: usize,
    ode_steps: usize,
    latent_dim: usize,
    rolling_kv: RollingKvWindow,
    sink_initialized: bool,
}

impl Groot2Day1Runner {
    pub fn new(sink_tokens: usize, window_tokens: usize, latent_dim: usize) -> Self {
        let m = Groot2Adapter::day1_bimanual().manifest;
        Self {
            horizon: m.action_horizon,
            action_dim: m.action_dim,
            tactile_channels: m.tactile_channels,
            ode_steps: m.ode_steps,
            latent_dim,
            rolling_kv: RollingKvWindow::new(sink_tokens, window_tokens, latent_dim),
            sink_initialized: false,
        }
    }

    pub fn active_kv_tokens(&self) -> usize {
        self.rolling_kv.active_tokens()
    }

    /// Produces a state-relative `[horizon * 44]` bimanual action chunk (`target = joint_state + delta`).
    pub fn step_state_relative(
        &mut self,
        raw_rgb: &[u8],
        tactile: &[f32],
        joint_state: &[f32],
    ) -> Result<Vec<f32>, String> {
        if tactile.len() != self.tactile_channels {
            return Err(format!(
                "GR00T 2 tactile len {} != {}",
                tactile.len(),
                self.tactile_channels
            ));
        }
        if joint_state.len() != self.action_dim {
            return Err(format!(
                "GR00T 2 joint_state len {} != {}",
                joint_state.len(),
                self.action_dim
            ));
        }

        let vis = rmsnorm_fp32_acc(&unified_preprocess_rgb_u8(raw_rgb), 1e-6);
        let tac = rmsnorm_fp32_acc(tactile, 1e-6);
        let token: Vec<f32> = (0..self.latent_dim)
            .map(|i| 0.5 * vis[i % vis.len().max(1)] + 0.5 * tac[i % tac.len().max(1)])
            .collect();

        if !self.sink_initialized {
            let sink_buf: Vec<f32> = (0..self.rolling_kv.sink_view().len())
                .map(|i| token[i % self.latent_dim])
                .collect();
            self.rolling_kv.set_sink(&sink_buf);
            self.sink_initialized = true;
        }
        self.rolling_kv.push_window_token(&token);

        let kv = self.rolling_kv.full_view();
        let ctx: f32 = kv.iter().sum::<f32>() / (kv.len().max(1) as f32);
        let dt = 1.0_f32 / (self.ode_steps as f32);
        let mut out = vec![0.0_f32; self.horizon * self.action_dim];
        for h in 0..self.horizon {
            for d in 0..self.action_dim {
                let mut delta = 0.0_f32;
                for s in 0..self.ode_steps {
                    let t = s as f32 * dt;
                    let v = (0.02 * ctx + 0.005 * (h as f32) - delta) * (1.0 - 0.1 * t);
                    delta += dt * v;
                }
                out[h * self.action_dim + d] = joint_state[d] + delta;
            }
        }
        Ok(out)
    }
}
