//! Train-Infer Parity Gate: layer-wise SNR / Cosine & RL importance ratio drift checks.

#[derive(Debug, Clone)]
pub struct ParityReport {
    pub snr_db: f64,
    pub cosine_sim: f64,
    pub max_abs_diff: f64,
    pub passed: bool,
}

pub fn check_layer_parity(ref_act: &[f32], infer_act: &[f32], min_snr_db: f64) -> ParityReport {
    assert_eq!(ref_act.len(), infer_act.len());
    let mut sig = 0.0_f64;
    let mut noise = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_b = 0.0_f64;
    let mut max_diff = 0.0_f64;

    for (&a, &b) in ref_act.iter().zip(infer_act.iter()) {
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

/// Checks RL sequence-level importance ratio r = exp(T * dlogp) against PPO/GRPO clip threshold.
pub fn rl_mismatch_ratio(seq_len: usize, per_step_dlogp: f64) -> f64 {
    ((seq_len as f64) * per_step_dlogp).exp()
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
}
