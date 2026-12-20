//! Blackwell Tile Kernel & Block-Scaled FP8 (`MXFP8` / Group-32) / `NVFP4` (`Group-16`) bridge
//! (`--features cutile`, designed to share `CUstream` with `ert-tensor::CudaRuntime`).
//!
//! Block-scaled quantization eliminates the single-outlier dynamic-range collapse seen in
//! per-tensor FP8 on deep AdaRMSNorm models (`pi0.5`, 180 sequential layers).

/// Blackwell microscaling block format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockScaleFormat {
    /// OCP MXFP8 E4M3 with 32-element blocks (1 FP32/E8M0 scale per 32 elements).
    Mxfp8Group32,
    /// Blackwell NVFP4 E2M1 with 16-element blocks (4x weight bandwidth reduction vs BF16).
    Nvfp4Group16,
}

impl BlockScaleFormat {
    pub const fn block_size(self) -> usize {
        match self {
            BlockScaleFormat::Mxfp8Group32 => 32,
            BlockScaleFormat::Nvfp4Group16 => 16,
        }
    }

    pub const fn max_abs(self) -> f32 {
        match self {
            BlockScaleFormat::Mxfp8Group32 => 448.0,
            BlockScaleFormat::Nvfp4Group16 => 6.0,
        }
    }
}

/// Encodes an FP32 value to IEEE FP8 E4M3 (exact `exp == 15` handling for `[256..448]`).
#[inline]
pub fn encode_fp8_e4m3(val: f32) -> u8 {
    let v = val.clamp(-448.0, 448.0);
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127 + 7;
    let mant = bits & 0x7fffff;
    if exp <= 0 {
        if exp < -3 {
            return sign;
        }
        let m = (0x800000u32 | mant) >> (1 - exp);
        let r = (m + 0x80000u32) >> 20;
        return sign | ((r & 0x7f) as u8);
    }
    if exp > 15 {
        return sign | 0x7e;
    }
    let round_bit = (mant >> 19) & 1;
    let mut m3 = (mant >> 20) + round_bit;
    if m3 == 8 {
        m3 = 0;
        exp += 1;
    }
    if exp > 15 || (exp == 15 && m3 >= 7) {
        return sign | 0x7e;
    }
    sign | (((exp as u8) << 3) | ((m3 & 0x7) as u8))
}

/// Decodes IEEE FP8 E4M3 back to FP32.
#[inline]
pub fn decode_fp8_e4m3(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = ((byte >> 3) & 0x0f) as i32;
    let mant = (byte & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0_f32.powi(-6)
    } else if exp == 15 && (byte & 0x07) == 7 {
        f32::NAN
    } else {
        sign * (1.0 + mant / 8.0) * 2.0_f32.powi(exp - 7)
    }
}

/// Block-scaled MXFP8 (group-32) quantized tensor representation.
#[derive(Debug, Clone)]
pub struct BlockScaledFp8Tensor {
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
    pub block_size: usize,
    pub len: usize,
}

impl BlockScaledFp8Tensor {
    /// Quantizes `src` into `block_size`-element MXFP8 blocks (default `32`).
    pub fn quantize(src: &[f32], block_size: usize) -> Self {
        assert!(block_size > 0);
        let num_blocks = src.len().div_ceil(block_size);
        let mut data = Vec::with_capacity(src.len());
        let mut scales = Vec::with_capacity(num_blocks);
        for chunk in src.chunks(block_size) {
            let amax = chunk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let scale = (amax / 448.0).max(1e-7);
            let inv = 1.0 / scale;
            scales.push(scale);
            for &v in chunk {
                data.push(encode_fp8_e4m3(v * inv));
            }
        }
        Self {
            data,
            scales,
            block_size,
            len: src.len(),
        }
    }

    /// Dequantizes back to FP32 for parity auditing.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for (b_idx, chunk) in self.data.chunks(self.block_size).enumerate() {
            let sc = self.scales[b_idx];
            for &byte in chunk {
                out.push(decode_fp8_e4m3(byte) * sc);
            }
        }
        out
    }
}

/// Blackwell `cutile-rs` Tile launch descriptor binding a shared `CUstream` from `ert-tensor`.
#[derive(Debug, Clone, Copy)]
pub struct CutileLaunchPlan {
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    pub format: BlockScaleFormat,
    pub shared_stream_ptr: usize,
}

impl CutileLaunchPlan {
    pub fn sm110_default(format: BlockScaleFormat, shared_stream_ptr: usize) -> Self {
        Self {
            tile_m: 64,
            tile_n: 128,
            tile_k: match format {
                BlockScaleFormat::Mxfp8Group32 => 64,
                BlockScaleFormat::Nvfp4Group16 => 128,
            },
            format,
            shared_stream_ptr,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ert_parity::check_layer_parity;

    #[test]
    fn block_scaled_mxfp8_preserves_high_snr_under_outliers() {
        // Simulate AdaRMSNorm / SwiGLU outlier channel (100x spike on 1 element)
        let mut x: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        x[17] = 48.0;
        x[513] = -62.5;

        let q = BlockScaledFp8Tensor::quantize(&x, BlockScaleFormat::Mxfp8Group32.block_size());
        let recon = q.dequantize();
        let report = check_layer_parity(&x, &recon, 30.0);
        assert!(
            report.passed && report.snr_db >= 30.0,
            "MXFP8 group-32 failed parity under outliers: snr={:.2} dB, cos={:.6}",
            report.snr_db,
            report.cosine_sim
        );
    }
}
