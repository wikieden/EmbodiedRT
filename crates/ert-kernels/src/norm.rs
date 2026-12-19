//! FP32-accumulated RMSNorm and LayerNorm (protects against FP16 sum-of-squares overflow).
//! Both CPU reference (`*_into`) and CubeCL GPU (`*_device`) support zero-allocation hot loops.

/// Zero-allocation CPU reference RMSNorm with FP64 accumulator.
pub fn rmsnorm_fp32_acc_into(
    x: &[f32],
    gamma: Option<&[f32]>,
    rows: usize,
    hidden: usize,
    eps: f32,
    out: &mut [f32],
) {
    assert!(hidden > 0);
    assert_eq!(x.len(), rows * hidden);
    assert_eq!(out.len(), rows * hidden);
    if let Some(g) = gamma {
        assert_eq!(g.len(), hidden);
    }

    for r in 0..rows {
        let base = r * hidden;
        let row_in = &x[base..base + hidden];
        let row_out = &mut out[base..base + hidden];
        let mean_sq: f64 = row_in.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (hidden as f64);
        let inv_rms = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
        match gamma {
            Some(g) => {
                for c in 0..hidden {
                    row_out[c] = row_in[c] * inv_rms * g[c];
                }
            }
            None => {
                for c in 0..hidden {
                    row_out[c] = row_in[c] * inv_rms;
                }
            }
        }
    }
}

/// Zero-allocation CPU reference LayerNorm with two-pass FP64 accumulator (SigLIP ViT).
pub fn layernorm_fp32_acc_into(
    x: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    rows: usize,
    hidden: usize,
    eps: f32,
    out: &mut [f32],
) {
    assert!(hidden > 0);
    assert_eq!(x.len(), rows * hidden);
    assert_eq!(out.len(), rows * hidden);
    if let Some(g) = gamma {
        assert_eq!(g.len(), hidden);
    }
    if let Some(b) = beta {
        assert_eq!(b.len(), hidden);
    }

    for r in 0..rows {
        let base = r * hidden;
        let row_in = &x[base..base + hidden];
        let row_out = &mut out[base..base + hidden];
        let mean: f64 = row_in.iter().map(|&v| v as f64).sum::<f64>() / (hidden as f64);
        let var: f64 = row_in
            .iter()
            .map(|&v| {
                let d = (v as f64) - mean;
                d * d
            })
            .sum::<f64>()
            / (hidden as f64);
        let inv_std = (1.0 / (var + eps as f64).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for c in 0..hidden {
            let mut y = (row_in[c] - mean_f32) * inv_std;
            if let Some(g) = gamma {
                y *= g[c];
            }
            if let Some(b) = beta {
                y += b[c];
            }
            row_out[c] = y;
        }
    }
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
pub mod gpu {
    use crate::runtime::CubeClRuntime;
    use cubecl::prelude::*;
    use cubecl::server::Handle;

    const NORM_BLOCK: u32 = 256;
    const MAX_ROWS_PER_LAUNCH: usize = 65535;

    #[cube(launch)]
    fn rmsnorm_fp32_kernel(
        x: &[f32],
        gamma: &[f32],
        out: &mut [f32],
        row_offset: u32,
        hidden: u32,
        eps: f32,
        has_gamma: u32,
    ) {
        let row = row_offset + CUBE_POS_X;
        let base = (row * hidden) as usize;
        let t = UNIT_POS_X as usize;

        let mut local_sq = 0.0_f32;
        let mut col = UNIT_POS_X;
        while col < hidden {
            let v = x[base + col as usize];
            local_sq += v * v;
            col += CUBE_DIM_X;
        }

        let mut smem = Shared::<[f32]>::new_slice(NORM_BLOCK as usize);
        smem[t] = local_sq;
        sync_cube();

        // Compile-time unrolled tree reduction satisfies WGSL uniformity validation.
        #[unroll]
        for s in 0..8u32 {
            let stride = (NORM_BLOCK >> (s + 1u32)) as usize;
            if t < stride {
                smem[t] += smem[t + stride];
            }
            sync_cube();
        }

        let inv_rms = 1.0_f32 / f32::sqrt(smem[0] / f32::cast_from(hidden) + eps);
        let mut col2 = UNIT_POS_X;
        while col2 < hidden {
            let ci = col2 as usize;
            let mut y = x[base + ci] * inv_rms;
            if has_gamma != 0u32 {
                y *= gamma[ci];
            }
            out[base + ci] = y;
            col2 += CUBE_DIM_X;
        }
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn layernorm_fp32_kernel(
        x: &[f32],
        gamma: &[f32],
        beta: &[f32],
        out: &mut [f32],
        row_offset: u32,
        hidden: u32,
        eps: f32,
        has_gamma: u32,
        has_beta: u32,
    ) {
        let row = row_offset + CUBE_POS_X;
        let base = (row * hidden) as usize;
        let t = UNIT_POS_X as usize;
        let mut smem = Shared::<[f32]>::new_slice(NORM_BLOCK as usize);

        // Pass 1: FP32 mean reduction.
        let mut local_sum = 0.0_f32;
        let mut col = UNIT_POS_X;
        while col < hidden {
            local_sum += x[base + col as usize];
            col += CUBE_DIM_X;
        }
        smem[t] = local_sum;
        sync_cube();

        #[unroll]
        for s in 0..8u32 {
            let stride = (NORM_BLOCK >> (s + 1u32)) as usize;
            if t < stride {
                smem[t] += smem[t + stride];
            }
            sync_cube();
        }
        let mean = smem[0] / f32::cast_from(hidden);
        sync_cube();

        // Pass 2: FP32 centered variance reduction (avoids catastrophic cancellation).
        let mut local_var = 0.0_f32;
        let mut col_v = UNIT_POS_X;
        while col_v < hidden {
            let d = x[base + col_v as usize] - mean;
            local_var += d * d;
            col_v += CUBE_DIM_X;
        }
        smem[t] = local_var;
        sync_cube();

        #[unroll]
        for s in 0..8u32 {
            let stride = (NORM_BLOCK >> (s + 1u32)) as usize;
            if t < stride {
                smem[t] += smem[t + stride];
            }
            sync_cube();
        }
        let inv_std = 1.0_f32 / f32::sqrt(smem[0] / f32::cast_from(hidden) + eps);

        let mut col_out = UNIT_POS_X;
        while col_out < hidden {
            let ci = col_out as usize;
            let mut y = (x[base + ci] - mean) * inv_std;
            if has_gamma != 0u32 {
                y *= gamma[ci];
            }
            if has_beta != 0u32 {
                y += beta[ci];
            }
            out[base + ci] = y;
            col_out += CUBE_DIM_X;
        }
    }

    /// Zero-allocation device launch for FP32-accumulated RMSNorm.
    pub fn rmsnorm_fp32_device(
        rt: &CubeClRuntime,
        x: Handle,
        gamma: Option<Handle>,
        out: Handle,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) {
        assert!(hidden > 0 && rows > 0);
        let (gamma_h, gamma_len, has_gamma) = match gamma {
            Some(g) => (g, hidden, 1u32),
            None => (rt.alloc_f32(1), 1, 0u32),
        };
        let total = rows * hidden;
        let mut offset = 0usize;
        while offset < rows {
            let chunk = (rows - offset).min(MAX_ROWS_PER_LAUNCH);
            unsafe {
                rmsnorm_fp32_kernel::launch(
                    rt.client(),
                    CubeCount::Static(chunk as u32, 1, 1),
                    CubeDim::new_1d(NORM_BLOCK),
                    BufferArg::from_raw_parts(x.clone(), total),
                    BufferArg::from_raw_parts(gamma_h.clone(), gamma_len),
                    BufferArg::from_raw_parts(out.clone(), total),
                    offset as u32,
                    hidden as u32,
                    eps,
                    has_gamma,
                );
            }
            offset += chunk;
        }
    }

    /// Zero-allocation device launch for FP32-accumulated LayerNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_fp32_device(
        rt: &CubeClRuntime,
        x: Handle,
        gamma: Option<Handle>,
        beta: Option<Handle>,
        out: Handle,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) {
        assert!(hidden > 0 && rows > 0);
        let (gamma_h, gamma_len, has_gamma) = match gamma {
            Some(g) => (g, hidden, 1u32),
            None => (rt.alloc_f32(1), 1, 0u32),
        };
        let (beta_h, beta_len, has_beta) = match beta {
            Some(b) => (b, hidden, 1u32),
            None => (rt.alloc_f32(1), 1, 0u32),
        };
        let total = rows * hidden;
        let mut offset = 0usize;
        while offset < rows {
            let chunk = (rows - offset).min(MAX_ROWS_PER_LAUNCH);
            unsafe {
                layernorm_fp32_kernel::launch(
                    rt.client(),
                    CubeCount::Static(chunk as u32, 1, 1),
                    CubeDim::new_1d(NORM_BLOCK),
                    BufferArg::from_raw_parts(x.clone(), total),
                    BufferArg::from_raw_parts(gamma_h.clone(), gamma_len),
                    BufferArg::from_raw_parts(beta_h.clone(), beta_len),
                    BufferArg::from_raw_parts(out.clone(), total),
                    offset as u32,
                    hidden as u32,
                    eps,
                    has_gamma,
                    has_beta,
                );
            }
            offset += chunk;
        }
    }

    /// Host convenience wrapper for GPU RMSNorm.
    pub fn rmsnorm_fp32_gpu(
        rt: &CubeClRuntime,
        x: &[f32],
        gamma: Option<&[f32]>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Vec<f32> {
        assert_eq!(x.len(), rows * hidden);
        let x_h = rt.upload_f32(x);
        let g_h = gamma.map(|g| {
            assert_eq!(g.len(), hidden);
            rt.upload_f32(g)
        });
        let out_h = rt.alloc_f32(rows * hidden);
        rmsnorm_fp32_device(rt, x_h, g_h, out_h.clone(), rows, hidden, eps);
        rt.download_f32(out_h)
    }

    /// Host convenience wrapper for GPU LayerNorm.
    pub fn layernorm_fp32_gpu(
        rt: &CubeClRuntime,
        x: &[f32],
        gamma: Option<&[f32]>,
        beta: Option<&[f32]>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Vec<f32> {
        assert_eq!(x.len(), rows * hidden);
        let x_h = rt.upload_f32(x);
        let g_h = gamma.map(|g| {
            assert_eq!(g.len(), hidden);
            rt.upload_f32(g)
        });
        let b_h = beta.map(|b| {
            assert_eq!(b.len(), hidden);
            rt.upload_f32(b)
        });
        let out_h = rt.alloc_f32(rows * hidden);
        layernorm_fp32_device(rt, x_h, g_h, b_h, out_h.clone(), rows, hidden, eps);
        rt.download_f32(out_h)
    }
}
