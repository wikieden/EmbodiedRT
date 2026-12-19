//! Unified train-infer kernels (CPU reference; ready for CubeCL / cutile-rs GPU backends).

/// Train-infer identical RGB u8 -> [-1.0, 1.0] f32 normalization.
pub fn unified_preprocess_rgb_u8(raw: &[u8]) -> Vec<f32> {
    raw.iter().map(|&p| (p as f32 / 255.0 - 0.5) * 2.0).collect()
}

/// RMSNorm with mandatory FP32 accumulator protection (prevents FP16 sum-of-squares overflow).
pub fn rmsnorm_fp32_acc(x: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len().max(1) as f64);
    let inv_rms = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
    x.iter().map(|&v| v * inv_rms).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preproc_and_rmsnorm_no_overflow() {
        let norm = unified_preprocess_rgb_u8(&[0, 128, 255]);
        assert!((norm[0] + 1.0).abs() < 1e-5);
        assert!((norm[2] - 1.0).abs() < 1e-5);

        // Large activations (100.0 x 2048) would overflow FP16 (65504), safe in FP32 acc.
        let large = vec![100.0_f32; 2048];
        let out = rmsnorm_fp32_acc(&large, 1e-6);
        assert!(out[0].is_finite());
        assert!((out[0] - 1.0).abs() < 1e-4);
    }
}
