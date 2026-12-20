//! Train-Infer Parity Gate: layer-wise SNR / Cosine & GRPO/PPO RL same-weight rollout gates.
//!
//! Enforces the two EmbodiedRT numerical invariants:
//! 1. Layer-wise parity: `SNR >= 30 dB` and `Cosine >= 0.999` (blocking deployment and
//!    ranking the highest-drift layers on violation).
//! 2. RL post-training same-weight gate (GRPO / PPO):
//!    - Sequence importance ratio `r = exp(sum_t (logp_trainer[t] - logp_rollout[t]))` in `[0.90, 1.15]`
//!      (safely inside standard PPO clip `[0.80, 1.20]`);
//!    - Mean per-step `KL < 1e-3`.

#[derive(Debug, Clone)]
pub struct ParityReport {
    pub snr_db: f64,
    pub cosine_sim: f64,
    pub max_abs_diff: f64,
    pub passed: bool,
}

/// Computes layer-wise SNR (dB), cosine similarity, and max absolute diff against a reference tensor.
pub fn check_layer_parity(ref_act: &[f32], infer_act: &[f32], min_snr_db: f64) -> ParityReport {
    assert_eq!(ref_act.len(), infer_act.len());
    let mut sig = 0.0_f64;
    let mut noise = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_b = 0.0_f64;
    let mut max_diff = 0.0_f64;

    for (&a, &b) in ref_act.iter().zip(infer_act.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return ParityReport {
                snr_db: f64::NEG_INFINITY,
                cosine_sim: 0.0,
                max_abs_diff: f64::INFINITY,
                passed: false,
            };
        }
        let (af, bf) = (a as f64, b as f64);
        let d = (af - bf).abs();
        sig += af * af;
        noise += d * d;
        dot += af * bf;
        norm_b += bf * bf;
        if d > max_diff {
            max_diff = d;
        }
    }
    let (snr_db, cosine_sim) = if noise == 0.0 {
        (f64::INFINITY, 1.0)
    } else if sig == 0.0 || norm_b == 0.0 {
        (f64::NEG_INFINITY, 0.0)
    } else {
        let snr = 10.0 * (sig / noise).log10();
        let cos = dot / (sig.sqrt() * norm_b.sqrt());
        (snr, cos)
    };
    ParityReport {
        snr_db,
        cosine_sim,
        max_abs_diff: max_diff,
        passed: snr_db >= min_snr_db && cosine_sim >= 0.999,
    }
}

/// Checks RL sequence-level importance ratio `r = exp(T * dlogp)` against PPO/GRPO clip threshold.
pub fn rl_mismatch_ratio(seq_len: usize, per_step_dlogp: f64) -> f64 {
    ((seq_len as f64) * per_step_dlogp).exp()
}

/// Thresholds for the GRPO/PPO same-weight rollout-vs-trainer parity gate.
#[derive(Debug, Clone, Copy)]
pub struct RlGateThresholds {
    /// Minimum allowed sequence importance ratio `r` (default: `0.90`).
    pub min_seq_ratio: f64,
    /// Maximum allowed sequence importance ratio `r` (default: `1.15`).
    pub max_seq_ratio: f64,
    /// Maximum allowed mean per-step KL divergence (default: `1e-3`).
    pub max_mean_step_kl: f64,
    /// Standard PPO clip epsilon used for reporting `breaks_ppo_clip` (default: `0.20`).
    pub ppo_clip_eps: f64,
}

impl Default for RlGateThresholds {
    fn default() -> Self {
        Self {
            min_seq_ratio: 0.90,
            max_seq_ratio: 1.15,
            max_mean_step_kl: 1e-3,
            ppo_clip_eps: 0.20,
        }
    }
}

/// Result of auditing a GRPO/PPO rollout trajectory against the trainer's reference log-probs / policy.
#[derive(Debug, Clone)]
pub struct RlTrajectoryReport {
    pub seq_len: usize,
    pub sum_dlogp: f64,
    pub mean_abs_dlogp: f64,
    pub seq_importance_ratio: f64,
    pub mean_step_kl: f64,
    pub max_step_kl: f64,
    pub worst_step_index: usize,
    pub breaks_ppo_clip: bool,
    pub passed: bool,
}

impl RlTrajectoryReport {
    fn failed_non_finite(seq_len: usize) -> Self {
        Self {
            seq_len,
            sum_dlogp: f64::NAN,
            mean_abs_dlogp: f64::INFINITY,
            seq_importance_ratio: f64::INFINITY,
            mean_step_kl: f64::INFINITY,
            max_step_kl: f64::INFINITY,
            worst_step_index: 0,
            breaks_ppo_clip: true,
            passed: false,
        }
    }
}

/// Audits a trajectory of per-step trainer vs. rollout log-probabilities (`log pi_train(a_t|s_t)` vs
/// `log pi_rollout(a_t|s_t)`).
///
/// Uses Schulman's unbiased non-negative k3 KL estimator per step:
/// `kl_t = exp(logp_rollout - logp_trainer) - 1 - (logp_rollout - logp_trainer) >= 0`.
pub fn evaluate_rl_logprob_trajectory(
    trainer_logps: &[f64],
    rollout_logps: &[f64],
    thresholds: &RlGateThresholds,
) -> RlTrajectoryReport {
    assert_eq!(
        trainer_logps.len(),
        rollout_logps.len(),
        "trainer_logps and rollout_logps must have identical length"
    );
    let seq_len = trainer_logps.len();
    if seq_len == 0 {
        return RlTrajectoryReport::failed_non_finite(0);
    }

    let mut sum_dlogp = 0.0_f64;
    let mut sum_abs_dlogp = 0.0_f64;
    let mut sum_kl = 0.0_f64;
    let mut max_kl = -1.0_f64;
    let mut worst_step = 0usize;

    for (t, (&lp_tr, &lp_ro)) in trainer_logps.iter().zip(rollout_logps.iter()).enumerate() {
        if !lp_tr.is_finite() || !lp_ro.is_finite() {
            return RlTrajectoryReport::failed_non_finite(seq_len);
        }
        let dlogp = lp_tr - lp_ro;
        sum_dlogp += dlogp;
        sum_abs_dlogp += dlogp.abs();
        // Schulman k3 estimator: r = exp(lp_ro - lp_tr) = exp(-dlogp); kl = (r - 1) - log(r) = exp(-dlogp) - 1 + dlogp
        let kl_t = ((-dlogp).exp() - 1.0 + dlogp).max(0.0);
        sum_kl += kl_t;
        if kl_t > max_kl {
            max_kl = kl_t;
            worst_step = t;
        }
    }

    let seq_ratio = sum_dlogp.exp();
    let mean_step_kl = sum_kl / (seq_len as f64);
    let mean_abs_dlogp = sum_abs_dlogp / (seq_len as f64);
    let breaks_ppo_clip =
        !seq_ratio.is_finite() || seq_ratio < (1.0 - thresholds.ppo_clip_eps) || seq_ratio > (1.0 + thresholds.ppo_clip_eps);
    let passed = seq_ratio.is_finite()
        && mean_step_kl.is_finite()
        && seq_ratio >= thresholds.min_seq_ratio
        && seq_ratio <= thresholds.max_seq_ratio
        && mean_step_kl < thresholds.max_mean_step_kl;

    RlTrajectoryReport {
        seq_len,
        sum_dlogp,
        mean_abs_dlogp,
        seq_importance_ratio: seq_ratio,
        mean_step_kl,
        max_step_kl: max_kl.max(0.0),
        worst_step_index: worst_step,
        breaks_ppo_clip,
        passed,
    }
}

/// Audits a continuous-action robotic VLA / Flow-Matching policy (`SmolVLA`, `GR00T N1.7`, `pi0.5`)
/// under isotropic Gaussian exploration `N(mu_t, sigma^2 I)` over `H = means.len() / action_dim` steps.
///
/// Computes exact per-step analytical Gaussian KL:
/// `KL(N(mu_train, sigma^2 I) || N(mu_rollout, sigma^2 I)) = ||mu_train - mu_rollout||_2^2 / (2 * sigma^2)`
/// and exact sequence importance ratio on `sampled_actions`.
pub fn evaluate_gaussian_action_policy_rl_gate(
    trainer_means: &[f32],
    rollout_means: &[f32],
    sampled_actions: &[f32],
    action_dim: usize,
    policy_std: f64,
    thresholds: &RlGateThresholds,
) -> RlTrajectoryReport {
    assert!(action_dim > 0, "action_dim must be > 0");
    assert_eq!(trainer_means.len(), rollout_means.len());
    assert_eq!(trainer_means.len(), sampled_actions.len());
    assert_eq!(
        trainer_means.len() % action_dim,
        0,
        "action buffer length must be a multiple of action_dim"
    );

    let seq_len = trainer_means.len() / action_dim;
    if seq_len == 0 || !policy_std.is_finite() || policy_std <= 0.0 {
        return RlTrajectoryReport::failed_non_finite(seq_len);
    }

    let inv_2var = 0.5 / (policy_std * policy_std);
    let mut sum_dlogp = 0.0_f64;
    let mut sum_abs_dlogp = 0.0_f64;
    let mut sum_kl = 0.0_f64;
    let mut max_kl = -1.0_f64;
    let mut worst_step = 0usize;

    for t in 0..seq_len {
        let base = t * action_dim;
        let mut kl_sq = 0.0_f64;
        let mut dlogp_t = 0.0_f64;
        for d in 0..action_dim {
            let mt = trainer_means[base + d] as f64;
            let mr = rollout_means[base + d] as f64;
            let a = sampled_actions[base + d] as f64;
            if !mt.is_finite() || !mr.is_finite() || !a.is_finite() {
                return RlTrajectoryReport::failed_non_finite(seq_len);
            }
            let diff_m = mt - mr;
            kl_sq += diff_m * diff_m;
            // logp_tr - logp_ro = -0.5/var * ((a - mt)^2 - (a - mr)^2)
            let dt = a - mt;
            let dr = a - mr;
            dlogp_t += -inv_2var * (dt * dt - dr * dr);
        }
        let kl_t = kl_sq * inv_2var;
        sum_dlogp += dlogp_t;
        sum_abs_dlogp += dlogp_t.abs();
        sum_kl += kl_t;
        if kl_t > max_kl {
            max_kl = kl_t;
            worst_step = t;
        }
    }

    let seq_ratio = sum_dlogp.exp();
    let mean_step_kl = sum_kl / (seq_len as f64);
    let mean_abs_dlogp = sum_abs_dlogp / (seq_len as f64);
    let breaks_ppo_clip =
        !seq_ratio.is_finite() || seq_ratio < (1.0 - thresholds.ppo_clip_eps) || seq_ratio > (1.0 + thresholds.ppo_clip_eps);
    let passed = seq_ratio.is_finite()
        && mean_step_kl.is_finite()
        && seq_ratio >= thresholds.min_seq_ratio
        && seq_ratio <= thresholds.max_seq_ratio
        && mean_step_kl < thresholds.max_mean_step_kl;

    RlTrajectoryReport {
        seq_len,
        sum_dlogp,
        mean_abs_dlogp,
        seq_importance_ratio: seq_ratio,
        mean_step_kl,
        max_step_kl: max_kl.max(0.0),
        worst_step_index: worst_step,
        breaks_ppo_clip,
        passed,
    }
}

/// Audits a discrete-token AR VLA policy (`OpenVLA-OFT`, `pi0-FAST`) using full FP64 log-softmax
/// over `seq_len * vocab_size` logits and `sampled_tokens[0..seq_len]`.
///
/// Computes exact categorical `KL(p_trainer || p_rollout)` and sampled-token sequence importance ratio.
pub fn evaluate_discrete_logits_rl_gate(
    trainer_logits: &[f32],
    rollout_logits: &[f32],
    vocab_size: usize,
    sampled_tokens: &[usize],
    thresholds: &RlGateThresholds,
) -> RlTrajectoryReport {
    assert!(vocab_size > 0, "vocab_size must be > 0");
    assert_eq!(trainer_logits.len(), rollout_logits.len());
    let seq_len = sampled_tokens.len();
    assert_eq!(trainer_logits.len(), seq_len * vocab_size);
    if seq_len == 0 {
        return RlTrajectoryReport::failed_non_finite(0);
    }

    let mut sum_dlogp = 0.0_f64;
    let mut sum_abs_dlogp = 0.0_f64;
    let mut sum_kl = 0.0_f64;
    let mut max_kl = -1.0_f64;
    let mut worst_step = 0usize;

    for t in 0..seq_len {
        let tok = sampled_tokens[t];
        assert!(tok < vocab_size, "sampled token {tok} >= vocab_size {vocab_size}");
        let tr = &trainer_logits[t * vocab_size..(t + 1) * vocab_size];
        let ro = &rollout_logits[t * vocab_size..(t + 1) * vocab_size];

        let mut max_tr = f64::NEG_INFINITY;
        let mut max_ro = f64::NEG_INFINITY;
        for (&a, &b) in tr.iter().zip(ro.iter()) {
            if !a.is_finite() || !b.is_finite() {
                return RlTrajectoryReport::failed_non_finite(seq_len);
            }
            max_tr = max_tr.max(a as f64);
            max_ro = max_ro.max(b as f64);
        }
        let mut z_tr = 0.0_f64;
        let mut z_ro = 0.0_f64;
        for (&a, &b) in tr.iter().zip(ro.iter()) {
            z_tr += ((a as f64) - max_tr).exp();
            z_ro += ((b as f64) - max_ro).exp();
        }
        let lse_tr = max_tr + z_tr.ln();
        let lse_ro = max_ro + z_ro.ln();

        let mut kl_t = 0.0_f64;
        for (&a, &b) in tr.iter().zip(ro.iter()) {
            let logp_tr = (a as f64) - lse_tr;
            let logp_ro = (b as f64) - lse_ro;
            let p_tr = logp_tr.exp();
            kl_t += p_tr * (logp_tr - logp_ro);
        }
        kl_t = kl_t.max(0.0);

        let dlogp_t = ((tr[tok] as f64) - lse_tr) - ((ro[tok] as f64) - lse_ro);
        sum_dlogp += dlogp_t;
        sum_abs_dlogp += dlogp_t.abs();
        sum_kl += kl_t;
        if kl_t > max_kl {
            max_kl = kl_t;
            worst_step = t;
        }
    }

    let seq_ratio = sum_dlogp.exp();
    let mean_step_kl = sum_kl / (seq_len as f64);
    let mean_abs_dlogp = sum_abs_dlogp / (seq_len as f64);
    let breaks_ppo_clip =
        !seq_ratio.is_finite() || seq_ratio < (1.0 - thresholds.ppo_clip_eps) || seq_ratio > (1.0 + thresholds.ppo_clip_eps);
    let passed = seq_ratio.is_finite()
        && mean_step_kl.is_finite()
        && seq_ratio >= thresholds.min_seq_ratio
        && seq_ratio <= thresholds.max_seq_ratio
        && mean_step_kl < thresholds.max_mean_step_kl;

    RlTrajectoryReport {
        seq_len,
        sum_dlogp,
        mean_abs_dlogp,
        seq_importance_ratio: seq_ratio,
        mean_step_kl,
        max_step_kl: max_kl.max(0.0),
        worst_step_index: worst_step,
        breaks_ppo_clip,
        passed,
    }
}

/// Per-layer diagnostic entry returned by `audit_layer_stack`.
#[derive(Debug, Clone)]
pub struct LayerDriftDiagnostic {
    pub layer_name: String,
    pub report: ParityReport,
}

/// Multi-layer parity audit report that blocks deployment on any violation and surfaces
/// the highest-drift layers sorted worst-SNR first.
#[derive(Debug, Clone)]
pub struct LayerStackAuditReport {
    pub passed: bool,
    pub min_snr_db: f64,
    pub total_layers: usize,
    pub failing_layers: Vec<LayerDriftDiagnostic>,
}

/// Audits a stack of `(layer_name, ref_act, infer_act)` tensors and returns failing layers
/// sorted from lowest (worst) SNR to highest SNR.
pub fn audit_layer_stack(
    layers: &[(&str, &[f32], &[f32])],
    min_snr_db: f64,
) -> LayerStackAuditReport {
    let mut failing = Vec::new();
    let mut worst_snr = f64::INFINITY;

    for &(name, ref_act, infer_act) in layers {
        let report = check_layer_parity(ref_act, infer_act, min_snr_db);
        if report.snr_db < worst_snr {
            worst_snr = report.snr_db;
        }
        if !report.passed {
            failing.push(LayerDriftDiagnostic {
                layer_name: name.to_string(),
                report,
            });
        }
    }

    failing.sort_by(|a, b| {
        a.report
            .snr_db
            .partial_cmp(&b.report.snr_db)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    LayerStackAuditReport {
        passed: failing.is_empty(),
        min_snr_db: worst_snr,
        total_layers: layers.len(),
        failing_layers: failing,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_gate_and_rl_ratio() {
        let r = vec![1.0_f32, 2.0, 3.0, 4.0];
        let good = vec![1.001_f32, 2.002, 2.999, 4.001];
        let bad = vec![1.5_f32, 2.5, 2.0, 3.0];
        assert!(check_layer_parity(&r, &good, 30.0).passed);
        assert!(!check_layer_parity(&r, &bad, 30.0).passed);
        assert!(rl_mismatch_ratio(64, 0.015) > 2.6);
        assert!(rl_mismatch_ratio(64, 0.002) < 1.2);
    }

    #[test]
    fn zero_signal_parity_boundary() {
        let zeros = vec![0.0_f32; 8];
        let exact = check_layer_parity(&zeros, &zeros, 30.0);
        assert!(exact.passed);
        assert!(exact.snr_db.is_infinite() && exact.snr_db.is_sign_positive());
        assert_eq!(exact.cosine_sim, 1.0);

        let drifted = vec![0.0_f32, 1e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let fail = check_layer_parity(&zeros, &drifted, 30.0);
        assert!(!fail.passed);
    }

    #[test]
    fn rl_logprob_gate_passes_aligned_and_blocks_fp8_drift() {
        let th = RlGateThresholds::default();
        let seq_len = 64usize;

        // Aligned BF16 rollout vs trainer: tiny zero-mean / 0.001 drift -> ratio ~ 1.066, KL ~ 5e-7
        let trainer_lp: Vec<f64> = (0..seq_len).map(|t| -2.0 - 0.01 * (t as f64)).collect();
        let aligned_ro: Vec<f64> = trainer_lp.iter().map(|&lp| lp - 0.001).collect();
        let ok = evaluate_rl_logprob_trajectory(&trainer_lp, &aligned_ro, &th);
        assert!(ok.passed, "aligned trajectory should pass: {ok:?}");
        assert!(!ok.breaks_ppo_clip);
        assert!((0.90..=1.15).contains(&ok.seq_importance_ratio));
        assert!(ok.mean_step_kl < 1e-3);

        // Uncalibrated FP8 drift: 0.015 per-step dlogp over T=64 -> ratio ~ 2.61 -> breaks PPO clip!
        let mut drifted_ro: Vec<f64> = trainer_lp.iter().map(|&lp| lp - 0.015).collect();
        drifted_ro[42] -= 0.08; // inject spike at step 42
        let fail = evaluate_rl_logprob_trajectory(&trainer_lp, &drifted_ro, &th);
        assert!(!fail.passed, "drifted trajectory must be blocked: {fail:?}");
        assert!(fail.breaks_ppo_clip);
        assert!(fail.seq_importance_ratio > 2.6);
        assert_eq!(fail.worst_step_index, 42);
    }

    #[test]
    fn rl_gaussian_action_policy_gate_catches_continuous_vla_drift() {
        let th = RlGateThresholds::default();
        let (horizon, action_dim) = (50usize, 32usize);
        let sigma = 0.5_f64;

        let trainer_means: Vec<f32> = (0..horizon * action_dim)
            .map(|i| ((i as f32) * 0.03).sin() * 0.8)
            .collect();
        // Sampled actions slightly perturbed around trainer means (like an on-policy rollout)
        let sampled_actions: Vec<f32> = trainer_means
            .iter()
            .enumerate()
            .map(|(i, &m)| m + (((i * 13) % 7) as f32 - 3.0) * 0.01)
            .collect();

        // BF16-aligned inference (max diff ~ 1e-3): KL ~ 6e-5 < 1e-3, ratio ~ 1.00
        let good_rollout: Vec<f32> = trainer_means
            .iter()
            .enumerate()
            .map(|(i, &m)| m + if i % 2 == 0 { 1e-3 } else { -1e-3 })
            .collect();
        let ok = evaluate_gaussian_action_policy_rl_gate(
            &trainer_means,
            &good_rollout,
            &sampled_actions,
            action_dim,
            sigma,
            &th,
        );
        assert!(ok.passed, "aligned VLA action rollout should pass: {ok:?}");
        assert!(ok.mean_step_kl < 1e-3);

        // Drifted FP8 rollout (e.g., pi0.5 un-whitelisted AdaRMSNorm outlier at step 17)
        let mut bad_rollout = good_rollout.clone();
        for d in 0..action_dim {
            bad_rollout[17 * action_dim + d] += 0.25;
        }
        let fail = evaluate_gaussian_action_policy_rl_gate(
            &trainer_means,
            &bad_rollout,
            &sampled_actions,
            action_dim,
            sigma,
            &th,
        );
        assert!(!fail.passed, "drifted VLA rollout must fail RL gate: {fail:?}");
        assert_eq!(fail.worst_step_index, 17);
        assert!(fail.mean_step_kl > 1e-3);
    }

    #[test]
    fn rl_discrete_logits_gate_catches_ar_vla_drift() {
        let th = RlGateThresholds::default();
        let (seq_len, vocab) = (32usize, 64usize);
        let mut trainer_logits = vec![0.0_f32; seq_len * vocab];
        let mut sampled_tokens = vec![0usize; seq_len];

        for t in 0..seq_len {
            let best = (t * 3) % vocab;
            sampled_tokens[t] = best;
            for v in 0..vocab {
                trainer_logits[t * vocab + v] = if v == best { 4.0 } else { ((v as f32) * 0.1).sin() };
            }
        }

        // Aligned rollout logits
        let good_logits: Vec<f32> = trainer_logits.iter().map(|&x| x + 1e-3).collect();
        let ok = evaluate_discrete_logits_rl_gate(&trainer_logits, &good_logits, vocab, &sampled_tokens, &th);
        assert!(ok.passed, "aligned AR logits should pass: {ok:?}");
        assert!(ok.mean_step_kl < 1e-6);

        // Drifted rollout logits (wrong temperature / quantized lm_head)
        let mut bad_logits = trainer_logits.clone();
        for t in 0..seq_len {
            bad_logits[t * vocab + sampled_tokens[t]] -= 0.4;
        }
        let fail = evaluate_discrete_logits_rl_gate(&trainer_logits, &bad_logits, vocab, &sampled_tokens, &th);
        assert!(!fail.passed, "drifted AR logits must fail RL gate: {fail:?}");
        assert!(fail.breaks_ppo_clip);
        assert!(fail.mean_step_kl > 1e-3);
    }

    #[test]
    fn layer_stack_audit_ranks_highest_drift_layers_first() {
        let ref_a = vec![1.0_f32, -2.0, 3.0, -4.0];
        let good = vec![1.001_f32, -2.001, 3.001, -4.001];
        let mild_bad = vec![1.2_f32, -2.2, 3.2, -4.2];
        let severe_bad = vec![0.0_f32, 0.0, 0.0, 0.0];

        let report = audit_layer_stack(
            &[
                ("layers.0.self_attn.q_proj", &ref_a, &good),
                ("layers.7.mlp.down_proj", &ref_a, &mild_bad),
                ("layers.17.adarms_norm", &ref_a, &severe_bad),
            ],
            30.0,
        );
        assert!(!report.passed);
        assert_eq!(report.total_layers, 3);
        assert_eq!(report.failing_layers.len(), 2);
        assert_eq!(report.failing_layers[0].layer_name, "layers.17.adarms_norm");
        assert_eq!(report.failing_layers[1].layer_name, "layers.7.mlp.down_proj");
    }

    #[test]
    fn non_finite_inputs_are_rejected_by_all_gates() {
        let th = RlGateThresholds::default();
        assert!(!check_layer_parity(&[1.0, f32::NAN], &[1.0, 1.0], 30.0).passed);
        assert!(!evaluate_rl_logprob_trajectory(&[-1.0, f64::NAN], &[-1.0, -1.0], &th).passed);
        assert!(!evaluate_rl_logprob_trajectory(&[], &[], &th).passed);
    }
}
