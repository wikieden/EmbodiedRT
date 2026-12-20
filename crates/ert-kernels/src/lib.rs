//! Unified train-infer kernels (CPU reference + CubeCL Metal/wgpu + cudarc NVRTC CUDA backends).
#[cfg(feature = "cuda-nvrtc")]
pub mod cuda_nvrtc;
pub mod cutile_tile;
pub mod norm;
pub mod preproc;
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
pub mod runtime;
pub mod transformer;

#[cfg(feature = "cuda-nvrtc")]
pub use cuda_nvrtc::CudaKernelContext;
pub use norm::{layernorm_fp32_acc_into, rmsnorm_fp32_acc_into};
pub use preproc::{
    PreprocessConfig, pack_u8_to_u32, pack_u8_to_u32_into, preprocess_rgb_u8_chw,
    preprocess_rgb_u8_chw_into,
};
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
pub use runtime::CubeClRuntime;
pub use transformer::{
    ada_rmsnorm_fp32_into, gelu_tanh_fp32_into, rope_fp32_inplace, sdpa_fp32_into, softmax_fp32_into,
    swiglu_fp32_into,
};

/// Train-infer identical RGB u8 -> [-1.0, 1.0] f32 normalization (1D convenience helper).
pub fn unified_preprocess_rgb_u8(raw: &[u8]) -> Vec<f32> {
    raw.iter().map(|&p| (p as f32 / 255.0 - 0.5) * 2.0).collect()
}

/// RMSNorm with mandatory FP32/FP64 accumulator protection (1D convenience helper).
pub fn rmsnorm_fp32_acc(x: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; x.len()];
    rmsnorm_fp32_acc_into(x, None, 1, x.len(), eps, &mut out);
    out
}

/// LayerNorm with mandatory FP32/FP64 accumulator protection (1D convenience helper).
pub fn layernorm_fp32_acc(x: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; x.len()];
    layernorm_fp32_acc_into(x, None, None, 1, x.len(), eps, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda", feature = "cuda-nvrtc"))]
    use ert_parity::check_layer_parity;

    fn synthetic_rgb(h: usize, w: usize) -> Vec<u8> {
        let mut buf = Vec::with_capacity(h * w * 3);
        for y in 0..h {
            for x in 0..w {
                buf.push(((y * 37 + x * 13) % 256) as u8);
                buf.push(((y * 17 + x * 53 + 7) % 256) as u8);
                buf.push(((y * 29 + x * 71 + 19) % 256) as u8);
            }
        }
        buf
    }

    #[test]
    fn preproc_and_rmsnorm_no_overflow() {
        let norm = unified_preprocess_rgb_u8(&[0, 128, 255]);
        assert!((norm[0] + 1.0).abs() < 1e-5);
        assert!((norm[2] - 1.0).abs() < 1e-5);

        // Large activations (100.0 x 2048) would overflow FP16 (65504), safe in FP32/FP64 acc.
        let large = vec![100.0_f32; 2048];
        let out = rmsnorm_fp32_acc(&large, 1e-6);
        assert!(out[0].is_finite());
        assert!((out[0] - 1.0).abs() < 1e-4);

        // LayerNorm on shifted activations avoids catastrophic cancellation.
        let shifted: Vec<f32> = (0..1024).map(|i| 1000.0 + (i as f32 % 4.0)).collect();
        let ln = layernorm_fp32_acc(&shifted, 1e-5);
        assert!(ln.iter().all(|v| v.is_finite()));
        let mean: f32 = ln.iter().sum::<f32>() / ln.len() as f32;
        assert!(mean.abs() < 1e-4);
    }

    #[test]
    fn cpu_preproc_chw_identity_and_resize() {
        // Odd non-4-byte-aligned input (3x3x3 = 27 bytes) with identity size.
        let raw = synthetic_rgb(3, 3);
        let cfg = PreprocessConfig::siglip_minus_one_to_one(3, 3, 3, 3);
        let chw = preprocess_rgb_u8_chw(&raw, &cfg);
        assert_eq!(chw.len(), 27);
        // Pixel (0, 0) R channel matches unified formula exactly.
        let expected_r0 = (raw[0] as f32 / 255.0 - 0.5) / 0.5;
        assert_eq!(chw[0], expected_r0);

        // Downsample 48x64 -> 22x22 with ImageNet stats.
        let img = synthetic_rgb(48, 64);
        let cfg2 = PreprocessConfig::imagenet(48, 64, 22, 22);
        let out = preprocess_rgb_u8_chw(&img, &cfg2);
        assert_eq!(out.len(), 3 * 22 * 22);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cpu_transformer_and_flow_primitives() {
        let mut x = vec![1.0_f32, 0.0, 0.0, 1.0];
        rope_fp32_inplace(&mut x, 1, 1, 4, 0, 10000.0);
        // pos=0 -> angle=0 -> identity
        assert!((x[0] - 1.0).abs() < 1e-6 && (x[3] - 1.0).abs() < 1e-6);

        let mut sm = vec![0.0_f32; 4];
        softmax_fp32_into(&[1.0, 2.0, 3.0, 4.0], 1, 4, &mut sm);
        let sum: f32 = sm.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);

        let mut sdpa_out = vec![0.0_f32; 2 * 2 * 4];
        let q = vec![0.5_f32; 2 * 2 * 4];
        let k = vec![0.5_f32; 1 * 3 * 4];
        let v = vec![1.0_f32; 1 * 3 * 4];
        sdpa_fp32_into(&q, &k, &v, 2, 1, 2, 3, 4, 1, true, &mut sdpa_out);
        assert!(sdpa_out.iter().all(|&val| (val - 1.0).abs() < 1e-5));
    }

    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
    #[test]
    fn cubecl_preproc_parity_against_cpu() {
        let rt = CubeClRuntime::default_device();

        // 1. Exact same size (3x3, 27 bytes non-4-byte-aligned): pixel diff must be 0.0.
        let raw_small = synthetic_rgb(3, 3);
        let cfg_id = PreprocessConfig::siglip_minus_one_to_one(3, 3, 3, 3);
        let cpu_id = preprocess_rgb_u8_chw(&raw_small, &cfg_id);
        let gpu_id = preproc::gpu::preprocess_rgb_u8_chw_gpu(&rt, &raw_small, &cfg_id);
        let rep_id = check_layer_parity(&cpu_id, &gpu_id, 100.0);
        assert!(rep_id.passed && rep_id.max_abs_diff < 1e-6, "identity preproc parity failed: {rep_id:?}");

        // 2. Realistic camera resolution 480x640 -> 224x224 with ImageNet normalization.
        // Metal FMA vs CPU mul-sub can differ by 1 ULP at exact integer sample boundaries (~2e-4),
        // still yielding SNR > 80 dB (far above the 30 dB parity gate).
        let raw_cam = synthetic_rgb(480, 640);
        let cfg_cam = PreprocessConfig::imagenet(480, 640, 224, 224);
        let cpu_cam = preprocess_rgb_u8_chw(&raw_cam, &cfg_cam);
        let gpu_cam = preproc::gpu::preprocess_rgb_u8_chw_gpu(&rt, &raw_cam, &cfg_cam);
        let rep_cam = check_layer_parity(&cpu_cam, &gpu_cam, 80.0);
        assert!(rep_cam.passed && rep_cam.max_abs_diff < 1e-3, "480x640->224x224 parity failed: {rep_cam:?}");
    }

    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
    #[test]
    fn cubecl_rmsnorm_and_layernorm_parity_and_overflow() {
        let rt = CubeClRuntime::default_device();

        // Non-power-of-two hidden dim [7, 1536] with learnable gamma/beta.
        let (rows, hidden) = (7, 1536);
        let x: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i as f32 * 0.137).sin()) * 3.5 + 1.2)
            .collect();
        let gamma: Vec<f32> = (0..hidden).map(|i| 0.5 + (i as f32 / hidden as f32)).collect();
        let beta: Vec<f32> = (0..hidden).map(|i| -0.25 + 0.5 * (i as f32 / hidden as f32)).collect();

        let mut cpu_rms = vec![0.0_f32; rows * hidden];
        rmsnorm_fp32_acc_into(&x, Some(&gamma), rows, hidden, 1e-6, &mut cpu_rms);
        let gpu_rms = norm::gpu::rmsnorm_fp32_gpu(&rt, &x, Some(&gamma), rows, hidden, 1e-6);
        let rep_rms = check_layer_parity(&cpu_rms, &gpu_rms, 90.0);
        assert!(rep_rms.passed, "RMSNorm GPU parity failed: {rep_rms:?}");

        let mut cpu_ln = vec![0.0_f32; rows * hidden];
        layernorm_fp32_acc_into(&x, Some(&gamma), Some(&beta), rows, hidden, 1e-5, &mut cpu_ln);
        let gpu_ln = norm::gpu::layernorm_fp32_gpu(&rt, &x, Some(&gamma), Some(&beta), rows, hidden, 1e-5);
        let rep_ln = check_layer_parity(&cpu_ln, &gpu_ln, 90.0);
        assert!(rep_ln.passed, "LayerNorm GPU parity failed: {rep_ln:?}");

        // FP16 overflow stress test (100.0^2 * 2048 = 2.048e7 >> 65504).
        let large = vec![100.0_f32; 4 * 2048];
        let mut cpu_large = vec![0.0_f32; 4 * 2048];
        rmsnorm_fp32_acc_into(&large, None, 4, 2048, 1e-6, &mut cpu_large);
        let gpu_large = norm::gpu::rmsnorm_fp32_gpu(&rt, &large, None, 4, 2048, 1e-6);
        assert!(gpu_large.iter().all(|v| v.is_finite()));
        let rep_large = check_layer_parity(&cpu_large, &gpu_large, 90.0);
        assert!(rep_large.passed, "RMSNorm overflow stress failed: {rep_large:?}");

        // All-zero input boundary test (must stay finite and match zero-signal parity).
        let zeros = vec![0.0_f32; 2 * 512];
        let mut cpu_z = vec![0.0_f32; 2 * 512];
        rmsnorm_fp32_acc_into(&zeros, None, 2, 512, 1e-6, &mut cpu_z);
        let gpu_z = norm::gpu::rmsnorm_fp32_gpu(&rt, &zeros, None, 2, 512, 1e-6);
        assert!(check_layer_parity(&cpu_z, &gpu_z, 90.0).passed);
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_nvrtc_preproc_parity_and_latency() {
        let cuda = CudaKernelContext::new(0).expect("CUDA device 0 init failed");

        // 1. Identity resolution (3x3x3 = 27 bytes): exact parity.
        let raw_small = synthetic_rgb(3, 3);
        let cfg_id = PreprocessConfig::siglip_minus_one_to_one(3, 3, 3, 3);
        let cpu_id = preprocess_rgb_u8_chw(&raw_small, &cfg_id);
        let gpu_id = cuda.preprocess_rgb_u8_chw_host(&raw_small, &cfg_id).unwrap();
        let rep_id = check_layer_parity(&cpu_id, &gpu_id, 100.0);
        assert!(rep_id.passed && rep_id.max_abs_diff < 1e-6, "CUDA identity preproc failed: {rep_id:?}");

        // 2. Realistic camera frame 480x640 -> 224x224 ImageNet.
        let raw_cam = synthetic_rgb(480, 640);
        let cfg_cam = PreprocessConfig::imagenet(480, 640, 224, 224);
        let cpu_cam = preprocess_rgb_u8_chw(&raw_cam, &cfg_cam);
        let gpu_cam = cuda.preprocess_rgb_u8_chw_host(&raw_cam, &cfg_cam).unwrap();
        let rep_cam = check_layer_parity(&cpu_cam, &gpu_cam, 80.0);
        assert!(rep_cam.passed && rep_cam.max_abs_diff < 1e-3, "CUDA 480x640->224x224 failed: {rep_cam:?}");

        // 3. Hot-loop device-resident latency micro-benchmark (zero runtime malloc).
        let d_in = cuda.stream().clone_htod(&raw_cam).unwrap();
        let mut d_out = cuda.stream().alloc_zeros::<f32>(cfg_cam.output_elems()).unwrap();
        for _ in 0..20 {
            cuda.preprocess_rgb_u8_chw_cuda(&d_in, &mut d_out, &cfg_cam).unwrap();
        }
        cuda.stream().synchronize().unwrap();

        let iters = 200;
        let mut us_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            cuda.preprocess_rgb_u8_chw_cuda(&d_in, &mut d_out, &cfg_cam).unwrap();
            cuda.stream().synchronize().unwrap();
            us_samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        us_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = us_samples[iters / 2];
        let p99 = us_samples[(iters * 99) / 100];
        println!(
            "[CUDA NVRTC] 480x640->224x224 preproc: SNR={:.2} dB, max_diff={:.2e}, p50={:.1} us, p99={:.1} us",
            rep_cam.snr_db, rep_cam.max_abs_diff, p50, p99
        );
        assert!(p99 < 1000.0, "CUDA preproc p99 exceeded 1.0 ms budget: {p99:.1} us");
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_nvrtc_rmsnorm_and_layernorm_parity_and_overflow() {
        let cuda = CudaKernelContext::new(0).expect("CUDA device 0 init failed");

        let (rows, hidden) = (7, 1536);
        let x: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i as f32 * 0.137).sin()) * 3.5 + 1.2)
            .collect();
        let gamma: Vec<f32> = (0..hidden).map(|i| 0.5 + (i as f32 / hidden as f32)).collect();
        let beta: Vec<f32> = (0..hidden).map(|i| -0.25 + 0.5 * (i as f32 / hidden as f32)).collect();

        let mut cpu_rms = vec![0.0_f32; rows * hidden];
        rmsnorm_fp32_acc_into(&x, Some(&gamma), rows, hidden, 1e-6, &mut cpu_rms);
        let gpu_rms = cuda.rmsnorm_fp32_host(&x, Some(&gamma), rows, hidden, 1e-6).unwrap();
        let rep_rms = check_layer_parity(&cpu_rms, &gpu_rms, 90.0);
        assert!(rep_rms.passed, "CUDA RMSNorm parity failed: {rep_rms:?}");

        let mut cpu_ln = vec![0.0_f32; rows * hidden];
        layernorm_fp32_acc_into(&x, Some(&gamma), Some(&beta), rows, hidden, 1e-5, &mut cpu_ln);
        let gpu_ln = cuda.layernorm_fp32_host(&x, Some(&gamma), Some(&beta), rows, hidden, 1e-5).unwrap();
        let rep_ln = check_layer_parity(&cpu_ln, &gpu_ln, 90.0);
        assert!(rep_ln.passed, "CUDA LayerNorm parity failed: {rep_ln:?}");

        // FP16 overflow stress test (100.0^2 * 2048 = 2.048e7 >> 65504).
        let large = vec![100.0_f32; 4 * 2048];
        let mut cpu_large = vec![0.0_f32; 4 * 2048];
        rmsnorm_fp32_acc_into(&large, None, 4, 2048, 1e-6, &mut cpu_large);
        let gpu_large = cuda.rmsnorm_fp32_host(&large, None, 4, 2048, 1e-6).unwrap();
        assert!(gpu_large.iter().all(|v| v.is_finite()));
        let rep_large = check_layer_parity(&cpu_large, &gpu_large, 90.0);
        assert!(rep_large.passed, "CUDA RMSNorm overflow stress failed: {rep_large:?}");

        // All-zero boundary test.
        let zeros = vec![0.0_f32; 2 * 512];
        let mut cpu_z = vec![0.0_f32; 2 * 512];
        rmsnorm_fp32_acc_into(&zeros, None, 2, 512, 1e-6, &mut cpu_z);
        let gpu_z = cuda.rmsnorm_fp32_host(&zeros, None, 2, 512, 1e-6).unwrap();
        assert!(check_layer_parity(&cpu_z, &gpu_z, 90.0).passed);

        println!(
            "[CUDA NVRTC] RMSNorm SNR={:.2} dB | LayerNorm SNR={:.2} dB | Overflow SNR={:.2} dB",
            rep_rms.snr_db, rep_ln.snr_db, rep_large.snr_db
        );
    }

    #[cfg(feature = "cuda-nvrtc")]
    #[test]
    fn cuda_nvrtc_transformer_and_flow_kernels_parity() {
        let cuda = CudaKernelContext::new(0).expect("CUDA device 0 init failed");

        // 1. RoPE (seq=8, heads=4, head_dim=64, pos_offset=12)
        let (sl, nh, hd) = (8, 4, 64);
        let mut cpu_rope: Vec<f32> = (0..sl * nh * hd).map(|i| ((i as f32) * 0.07).sin()).collect();
        let mut d_rope = cuda.stream().clone_htod(&cpu_rope).unwrap();
        rope_fp32_inplace(&mut cpu_rope, sl, nh, hd, 12, 10000.0);
        cuda.rope_fp32_inplace_cuda(&mut d_rope, sl, nh, hd, 12, 10000.0).unwrap();
        let gpu_rope = cuda.stream().clone_dtoh(&d_rope).unwrap();
        let rep_rope = check_layer_parity(&cpu_rope, &gpu_rope, 90.0);
        assert!(rep_rope.passed, "CUDA RoPE parity failed: {rep_rope:?}");

        // 2. Softmax [16, 128]
        let sm_in: Vec<f32> = (0..16 * 128).map(|i| ((i as f32) * 0.19).cos() * 4.0).collect();
        let mut cpu_sm = vec![0.0_f32; sm_in.len()];
        softmax_fp32_into(&sm_in, 16, 128, &mut cpu_sm);
        let d_sm_in = cuda.stream().clone_htod(&sm_in).unwrap();
        let mut d_sm_out = cuda.stream().alloc_zeros::<f32>(sm_in.len()).unwrap();
        cuda.softmax_fp32_cuda(&d_sm_in, &mut d_sm_out, 16, 128).unwrap();
        let gpu_sm = cuda.stream().clone_dtoh(&d_sm_out).unwrap();
        let rep_sm = check_layer_parity(&cpu_sm, &gpu_sm, 90.0);
        assert!(rep_sm.passed, "CUDA Softmax parity failed: {rep_sm:?}");

        // 3. AdaRMSNorm [8, 512]
        let (rows, hidden) = (8, 512);
        let ada_x: Vec<f32> = (0..rows * hidden).map(|i| ((i as f32) * 0.11).sin() * 2.5).collect();
        let scale: Vec<f32> = (0..hidden).map(|i| 0.05 * ((i as f32).cos())).collect();
        let shift: Vec<f32> = (0..hidden).map(|i| -0.02 * ((i as f32).sin())).collect();
        let mut cpu_ada = vec![0.0_f32; rows * hidden];
        ada_rmsnorm_fp32_into(&ada_x, &scale, &shift, rows, hidden, 1e-6, &mut cpu_ada);
        let d_ax = cuda.stream().clone_htod(&ada_x).unwrap();
        let d_sc = cuda.stream().clone_htod(&scale).unwrap();
        let d_sh = cuda.stream().clone_htod(&shift).unwrap();
        let mut d_ao = cuda.stream().alloc_zeros::<f32>(rows * hidden).unwrap();
        cuda.ada_rmsnorm_fp32_cuda(&d_ax, &d_sc, &d_sh, &mut d_ao, rows, hidden, 1e-6).unwrap();
        let gpu_ada = cuda.stream().clone_dtoh(&d_ao).unwrap();
        let rep_ada = check_layer_parity(&cpu_ada, &gpu_ada, 90.0);
        assert!(rep_ada.passed, "CUDA AdaRMSNorm parity failed: {rep_ada:?}");

        // 4. SwiGLU & GELU [2048]
        let gate: Vec<f32> = (0..2048).map(|i| ((i as f32) * 0.05 - 50.0) * 0.1).collect();
        let up: Vec<f32> = (0..2048).map(|i| ((i as f32) * 0.09).cos()).collect();
        let mut cpu_swi = vec![0.0_f32; 2048];
        let mut cpu_gelu = vec![0.0_f32; 2048];
        swiglu_fp32_into(&gate, &up, &mut cpu_swi);
        gelu_tanh_fp32_into(&gate, &mut cpu_gelu);
        let d_g = cuda.stream().clone_htod(&gate).unwrap();
        let d_u = cuda.stream().clone_htod(&up).unwrap();
        let mut d_swi = cuda.stream().alloc_zeros::<f32>(2048).unwrap();
        let mut d_gelu = cuda.stream().alloc_zeros::<f32>(2048).unwrap();
        cuda.swiglu_fp32_cuda(&d_g, &d_u, &mut d_swi, 2048).unwrap();
        cuda.gelu_tanh_fp32_cuda(&d_g, &mut d_gelu, 2048).unwrap();
        let rep_swi = check_layer_parity(&cpu_swi, &cuda.stream().clone_dtoh(&d_swi).unwrap(), 90.0);
        let rep_gelu = check_layer_parity(&cpu_gelu, &cuda.stream().clone_dtoh(&d_gelu).unwrap(), 90.0);
        assert!(rep_swi.passed && rep_gelu.passed, "SwiGLU/GELU parity failed: {rep_swi:?} {rep_gelu:?}");

        // 5. GQA SDPA (num_heads=8, num_kv_heads=2, seq_q=12, seq_k=20, head_dim=64, prefix_len=8, causal=true)
        let (nh_a, nkvh_a, sq, sk, hd_a) = (8, 2, 12, 20, 64);
        let q: Vec<f32> = (0..nh_a * sq * hd_a).map(|i| ((i as f32) * 0.03).sin()).collect();
        let k: Vec<f32> = (0..nkvh_a * sk * hd_a).map(|i| ((i as f32) * 0.05).cos()).collect();
        let v: Vec<f32> = (0..nkvh_a * sk * hd_a).map(|i| ((i as f32) * 0.07).sin()).collect();
        let mut cpu_sdpa = vec![0.0_f32; nh_a * sq * hd_a];
        sdpa_fp32_into(&q, &k, &v, nh_a, nkvh_a, sq, sk, hd_a, 8, true, &mut cpu_sdpa);
        let d_q = cuda.stream().clone_htod(&q).unwrap();
        let d_k = cuda.stream().clone_htod(&k).unwrap();
        let d_v = cuda.stream().clone_htod(&v).unwrap();
        let mut d_sdpa = cuda.stream().alloc_zeros::<f32>(nh_a * sq * hd_a).unwrap();
        cuda.sdpa_fp32_cuda(&d_q, &d_k, &d_v, &mut d_sdpa, nh_a, nkvh_a, sq, sk, hd_a, 8, true)
            .unwrap();
        let rep_sdpa = check_layer_parity(&cpu_sdpa, &cuda.stream().clone_dtoh(&d_sdpa).unwrap(), 90.0);
        assert!(rep_sdpa.passed, "CUDA GQA SDPA parity failed: {rep_sdpa:?}");

        println!(
            "[CUDA NVRTC] RoPE={:.1} dB | Softmax={:.1} dB | AdaRMS={:.1} dB | SwiGLU={:.1} dB | GELU={:.1} dB | GQA-SDPA={:.1} dB",
            rep_rope.snr_db, rep_sm.snr_db, rep_ada.snr_db, rep_swi.snr_db, rep_gelu.snr_db, rep_sdpa.snr_db
        );
    }
}
