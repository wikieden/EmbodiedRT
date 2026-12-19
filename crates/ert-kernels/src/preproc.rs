//! Fused train-infer image preprocessing: Bilinear Resize + Normalize + HWC->CHW.
//! CPU reference and CubeCL GPU kernel share the exact same coordinate and normalization math.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreprocessConfig {
    pub in_h: usize,
    pub in_w: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl PreprocessConfig {
    /// SigLIP / pi0 normalization: [0, 255] -> [-1.0, 1.0].
    pub fn siglip_minus_one_to_one(in_h: usize, in_w: usize, out_h: usize, out_w: usize) -> Self {
        Self { in_h, in_w, out_h, out_w, mean: [0.5, 0.5, 0.5], std: [0.5, 0.5, 0.5] }
    }

    /// Standard ImageNet normalization for ViT / SmolVLA encoders.
    pub fn imagenet(in_h: usize, in_w: usize, out_h: usize, out_w: usize) -> Self {
        Self {
            in_h,
            in_w,
            out_h,
            out_w,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    }

    pub fn input_bytes(&self) -> usize {
        self.in_h * self.in_w * 3
    }

    pub fn output_elems(&self) -> usize {
        3 * self.out_h * self.out_w
    }

    pub fn packed_u32_len(&self) -> usize {
        self.input_bytes().div_ceil(4)
    }
}

/// Packs raw RGB u8 bytes into little-endian u32 words (4-byte aligned for WGSL & CUDA).
/// Writes into a pre-allocated slice for zero-allocation hot-loop usage.
pub fn pack_u8_to_u32_into(raw: &[u8], out: &mut [u32]) {
    assert_eq!(out.len(), raw.len().div_ceil(4));
    for (i, dst) in out.iter_mut().enumerate() {
        let base = i * 4;
        let b0 = raw[base] as u32;
        let b1 = raw.get(base + 1).copied().unwrap_or(0) as u32;
        let b2 = raw.get(base + 2).copied().unwrap_or(0) as u32;
        let b3 = raw.get(base + 3).copied().unwrap_or(0) as u32;
        *dst = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

pub fn pack_u8_to_u32(raw: &[u8]) -> Vec<u32> {
    let mut out = vec![0u32; raw.len().div_ceil(4)];
    pack_u8_to_u32_into(raw, &mut out);
    out
}

/// Zero-allocation CPU reference: Bilinear Resize (`align_corners = false`) + Normalize + HWC->CHW.
pub fn preprocess_rgb_u8_chw_into(raw_hwc: &[u8], cfg: &PreprocessConfig, out_chw: &mut [f32]) {
    assert!(cfg.in_h > 0 && cfg.in_w > 0 && cfg.out_h > 0 && cfg.out_w > 0);
    assert_eq!(raw_hwc.len(), cfg.input_bytes());
    assert_eq!(out_chw.len(), cfg.output_elems());

    let scale_y = cfg.in_h as f32 / cfg.out_h as f32;
    let scale_x = cfg.in_w as f32 / cfg.out_w as f32;
    let max_y = (cfg.in_h - 1) as f32;
    let max_x = (cfg.in_w - 1) as f32;
    let plane = cfg.out_h * cfg.out_w;

    for oy in 0..cfg.out_h {
        let src_y = ((oy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = src_y.floor() as usize;
        let y1 = (y0 + 1).min(cfg.in_h - 1);
        let wy = src_y - y0 as f32;

        for ox in 0..cfg.out_w {
            let src_x = ((ox as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = src_x.floor() as usize;
            let x1 = (x0 + 1).min(cfg.in_w - 1);
            let wx = src_x - x0 as f32;

            let i00 = (y0 * cfg.in_w + x0) * 3;
            let i01 = (y0 * cfg.in_w + x1) * 3;
            let i10 = (y1 * cfg.in_w + x0) * 3;
            let i11 = (y1 * cfg.in_w + x1) * 3;

            let w00 = (1.0 - wy) * (1.0 - wx);
            let w01 = (1.0 - wy) * wx;
            let w10 = wy * (1.0 - wx);
            let w11 = wy * wx;

            let out_idx = oy * cfg.out_w + ox;
            for c in 0..3 {
                let p = w00 * raw_hwc[i00 + c] as f32
                    + w01 * raw_hwc[i01 + c] as f32
                    + w10 * raw_hwc[i10 + c] as f32
                    + w11 * raw_hwc[i11 + c] as f32;
                out_chw[c * plane + out_idx] = (p / 255.0 - cfg.mean[c]) / cfg.std[c];
            }
        }
    }
}

/// Convenience allocating CPU reference wrapper.
pub fn preprocess_rgb_u8_chw(raw_hwc: &[u8], cfg: &PreprocessConfig) -> Vec<f32> {
    let mut out = vec![0.0_f32; cfg.output_elems()];
    preprocess_rgb_u8_chw_into(raw_hwc, cfg, &mut out);
    out
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
pub mod gpu {
    use super::*;
    use crate::runtime::CubeClRuntime;
    use cubecl::prelude::*;
    use cubecl::server::Handle;

    const PREPROC_BLOCK: u32 = 256;
    const MAX_GRID_X: u32 = 65535;

    #[cube]
    fn load_u8(packed: &[u32], byte_idx: u32) -> f32 {
        let word = packed[(byte_idx / 4u32) as usize];
        let shift = (byte_idx % 4u32) * 8u32;
        let byte_val = (word >> shift) & 0xFFu32;
        f32::cast_from(byte_val)
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn preprocess_rgb_u8_chw_kernel(
        packed_rgb: &[u32],
        out_chw: &mut [f32],
        in_h: u32,
        in_w: u32,
        out_h: u32,
        out_w: u32,
        mean_r: f32,
        mean_g: f32,
        mean_b: f32,
        std_r: f32,
        std_g: f32,
        std_b: f32,
    ) {
        let total = (out_h * out_w) as usize;
        let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
        let scale_y = f32::cast_from(in_h) / f32::cast_from(out_h);
        let scale_x = f32::cast_from(in_w) / f32::cast_from(out_w);
        let max_y = f32::cast_from(in_h - 1u32);
        let max_x = f32::cast_from(in_w - 1u32);
        let last_y = in_h - 1u32;
        let last_x = in_w - 1u32;

        let mut idx = ABSOLUTE_POS;
        while idx < total {
            let idx_u32 = u32::cast_from(idx);
            let oy = idx_u32 / out_w;
            let ox = idx_u32 % out_w;

            let raw_sy = (f32::cast_from(oy) + 0.5_f32) * scale_y - 0.5_f32;
            let src_y = f32::min(f32::max(raw_sy, 0.0_f32), max_y);
            let y0_f = f32::floor(src_y);
            let y0 = u32::cast_from(y0_f);
            let y1 = u32::min(y0 + 1u32, last_y);
            let wy = src_y - y0_f;

            let raw_sx = (f32::cast_from(ox) + 0.5_f32) * scale_x - 0.5_f32;
            let src_x = f32::min(f32::max(raw_sx, 0.0_f32), max_x);
            let x0_f = f32::floor(src_x);
            let x0 = u32::cast_from(x0_f);
            let x1 = u32::min(x0 + 1u32, last_x);
            let wx = src_x - x0_f;

            let i00 = (y0 * in_w + x0) * 3u32;
            let i01 = (y0 * in_w + x1) * 3u32;
            let i10 = (y1 * in_w + x0) * 3u32;
            let i11 = (y1 * in_w + x1) * 3u32;

            let w00 = (1.0_f32 - wy) * (1.0_f32 - wx);
            let w01 = (1.0_f32 - wy) * wx;
            let w10 = wy * (1.0_f32 - wx);
            let w11 = wy * wx;

            let r = w00 * load_u8(packed_rgb, i00)
                + w01 * load_u8(packed_rgb, i01)
                + w10 * load_u8(packed_rgb, i10)
                + w11 * load_u8(packed_rgb, i11);
            let g = w00 * load_u8(packed_rgb, i00 + 1u32)
                + w01 * load_u8(packed_rgb, i01 + 1u32)
                + w10 * load_u8(packed_rgb, i10 + 1u32)
                + w11 * load_u8(packed_rgb, i11 + 1u32);
            let b = w00 * load_u8(packed_rgb, i00 + 2u32)
                + w01 * load_u8(packed_rgb, i01 + 2u32)
                + w10 * load_u8(packed_rgb, i10 + 2u32)
                + w11 * load_u8(packed_rgb, i11 + 2u32);

            out_chw[idx] = (r / 255.0_f32 - mean_r) / std_r;
            out_chw[total + idx] = (g / 255.0_f32 - mean_g) / std_g;
            out_chw[2usize * total + idx] = (b / 255.0_f32 - mean_b) / std_b;

            idx += stride;
        }
    }

    /// Zero-allocation device launch: operates directly on pre-allocated GPU handles.
    pub fn preprocess_rgb_u8_chw_device(
        rt: &CubeClRuntime,
        packed_rgb: Handle,
        out_chw: Handle,
        cfg: &PreprocessConfig,
    ) {
        assert!(cfg.in_h > 0 && cfg.in_w > 0 && cfg.out_h > 0 && cfg.out_w > 0);
        let total = (cfg.out_h * cfg.out_w) as u32;
        let grid = total.div_ceil(PREPROC_BLOCK).clamp(1, MAX_GRID_X);

        unsafe {
            preprocess_rgb_u8_chw_kernel::launch(
                rt.client(),
                CubeCount::Static(grid, 1, 1),
                CubeDim::new_1d(PREPROC_BLOCK),
                BufferArg::from_raw_parts(packed_rgb, cfg.packed_u32_len()),
                BufferArg::from_raw_parts(out_chw, cfg.output_elems()),
                cfg.in_h as u32,
                cfg.in_w as u32,
                cfg.out_h as u32,
                cfg.out_w as u32,
                cfg.mean[0],
                cfg.mean[1],
                cfg.mean[2],
                cfg.std[0],
                cfg.std[1],
                cfg.std[2],
            );
        }
    }

    /// Host convenience wrapper (uploads packed RGB, runs GPU kernel, downloads CHW f32).
    pub fn preprocess_rgb_u8_chw_gpu(
        rt: &CubeClRuntime,
        raw_hwc: &[u8],
        cfg: &PreprocessConfig,
    ) -> Vec<f32> {
        assert_eq!(raw_hwc.len(), cfg.input_bytes());
        let packed = pack_u8_to_u32(raw_hwc);
        let in_h = rt.upload_u32(&packed);
        let out_h = rt.alloc_f32(cfg.output_elems());
        preprocess_rgb_u8_chw_device(rt, in_h, out_h.clone(), cfg);
        rt.download_f32(out_h)
    }
}
