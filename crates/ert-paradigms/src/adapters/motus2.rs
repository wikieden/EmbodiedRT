//! P1 World Action Model (WAM) Adapter: `Motus 2.0` (`motus-robotics/Motus-2.0`).
//!
//! Architecture highlights:
//! - Mixture-of-Transformers (MoT) unified joint-attention backbone combining 4 experts:
//!   1. `UnderstandingVlm` (Qwen3-VL)
//!   2. `VideoWan` (Wan 2.2 video generation expert)
//!   3. `ActionFlow` (Flow-Matching action expert)
//!   4. `TactileEncoder` (high-frequency tactile stream)
//! - Mode-driven execution masking (`Policy` / `Simulator` / `Value`):
//!   - `Policy`: runs `UnderstandingVlm (cached) + TactileEncoder + ActionFlow` on P0 hard real-time,
//!     completely bypassing `VideoWan` decoding.
//!   - `Simulator`: activates all 4 experts including `VideoWan` on P2 background tier.
//!   - `Value`: runs `UnderstandingVlm + TactileEncoder + ValueHead` on P2 planning tier.

use crate::adapter::{ExecutionMode, KvMode, ModelAdapter, ModelManifest, ParadigmKind};
use ert_kernels::{PreprocessConfig, rmsnorm_fp32_acc, unified_preprocess_rgb_u8};
use ert_kv::RollingKvWindow;

pub struct Motus2Adapter {
    manifest: ModelManifest,
}

impl Motus2Adapter {
    /// Canonical `Motus 2.0` bimanual + tactile MoT WAM configuration.
    pub fn base() -> Self {
        Self {
            manifest: ModelManifest {
                id: "motus-robotics/Motus-2.0",
                paradigm: ParadigmKind::VideoWam,
                num_cameras: 3,
                tactile_channels: 64,
                vlm_hidden: 3584,
                expert_hidden: 1536,
                expert_layers: 28,
                num_heads: 12,
                num_kv_heads: 4,
                action_horizon: 32,
                action_dim: 16,
                ode_steps: 5,
                vlm_hz: 5,
                control_hz: 20,
                state_relative_actions: true,
                kv_mode: KvMode::Rolling,
                preproc: PreprocessConfig::imagenet(480, 640, 224, 224),
            },
        }
    }
}

impl ModelAdapter for Motus2Adapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

/// Active MoT expert mask derived from `ExecutionMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Motus2ExpertMask {
    pub understanding_vlm: bool,
    pub video_wan: bool,
    pub action_flow: bool,
    pub tactile_encoder: bool,
    pub value_head: bool,
}

impl Motus2ExpertMask {
    pub fn for_mode(mode: ExecutionMode) -> Self {
        match mode {
            ExecutionMode::Policy => Self {
                understanding_vlm: true,
                video_wan: false, // Bypassed on P0 control path!
                action_flow: true,
                tactile_encoder: true,
                value_head: false,
            },
            ExecutionMode::Simulator => Self {
                understanding_vlm: true,
                video_wan: true,
                action_flow: true,
                tactile_encoder: true,
                value_head: false,
            },
            ExecutionMode::Value => Self {
                understanding_vlm: true,
                video_wan: false,
                action_flow: false,
                tactile_encoder: true,
                value_head: true,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct Motus2StepOutput {
    pub mask: Motus2ExpertMask,
    pub actions: Option<Vec<f32>>,
    pub video_latent: Option<Vec<f32>>,
    pub value_score: Option<f32>,
    pub active_kv_tokens: usize,
}

/// Pure-Rust MoT runner for `Motus 2.0` with `RollingKvWindow` and tactile-conditioned routing.
pub struct Motus2WamRunner {
    tactile_channels: usize,
    horizon: usize,
    action_dim: usize,
    ode_steps: usize,
    latent_dim: usize,
    rolling_kv: RollingKvWindow,
    sink_initialized: bool,
}

impl Motus2WamRunner {
    pub fn new(
        tactile_channels: usize,
        sink_tokens: usize,
        window_tokens: usize,
        latent_dim: usize,
        horizon: usize,
        action_dim: usize,
        ode_steps: usize,
    ) -> Self {
        Self {
            tactile_channels,
            horizon,
            action_dim,
            ode_steps,
            latent_dim,
            rolling_kv: RollingKvWindow::new(sink_tokens, window_tokens, latent_dim),
            sink_initialized: false,
        }
    }

    pub fn step(
        &mut self,
        raw_rgb: &[u8],
        tactile: &[f32],
        mode: ExecutionMode,
    ) -> Result<Motus2StepOutput, String> {
        if tactile.len() != self.tactile_channels {
            return Err(format!(
                "Motus 2.0 tactile length {} != expected {}",
                tactile.len(),
                self.tactile_channels
            ));
        }

        let mask = Motus2ExpertMask::for_mode(mode);
        let vis = unified_preprocess_rgb_u8(raw_rgb);
        let vis_norm = rmsnorm_fp32_acc(&vis, 1e-6);
        let tac_norm = rmsnorm_fp32_acc(tactile, 1e-6);

        let mut fused_tok = vec![0.0_f32; self.latent_dim];
        for (i, slot) in fused_tok.iter_mut().enumerate() {
            let v = vis_norm[i % vis_norm.len().max(1)];
            let t = tac_norm[i % tac_norm.len().max(1)];
            *slot = 0.7 * v + 0.3 * t;
        }
        if !self.sink_initialized {
            let sink_len = self.rolling_kv.sink_view().len();
            let sink_buf: Vec<f32> = (0..sink_len).map(|i| fused_tok[i % self.latent_dim]).collect();
            self.rolling_kv.set_sink(&sink_buf);
            self.sink_initialized = true;
        }
        self.rolling_kv.push_window_token(&fused_tok);

        let kv = self.rolling_kv.full_view();
        let ctx: f32 = kv.iter().sum::<f32>() / (kv.len().max(1) as f32);

        let actions = if mask.action_flow {
            let n = self.horizon * self.action_dim;
            let mut x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.02).sin() * 0.1).collect();
            let dt = 1.0_f32 / (self.ode_steps.max(1) as f32);
            for step in 0..self.ode_steps {
                let t = step as f32 * dt;
                for (i, xi) in x.iter_mut().enumerate() {
                    let v = (ctx + 0.05 * tac_norm[i % tac_norm.len().max(1)] - *xi) * (1.0 - 0.1 * t);
                    *xi += dt * v;
                }
            }
            Some(x)
        } else {
            None
        };

        let video_latent = if mask.video_wan {
            Some(fused_tok.iter().map(|&v| v * 0.9 + 0.1 * ctx).collect())
        } else {
            None
        };

        let value_score = if mask.value_head {
            let tac_force: f32 = tac_norm.iter().map(|v| v * v).sum::<f32>() / (tac_norm.len().max(1) as f32);
            Some(1.0 / (1.0 + (ctx.abs() + tac_force).exp()))
        } else {
            None
        };

        Ok(Motus2StepOutput {
            mask,
            actions,
            video_latent,
            value_score,
            active_kv_tokens: self.rolling_kv.active_tokens(),
        })
    }
}
