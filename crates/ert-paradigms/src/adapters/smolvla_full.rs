//! Complete End-to-End `lerobot/smolvla_base` (450.05M params) CUDA Pipeline:
//! Stage 0: Fused GPU RGB u8 Preproc (`480x640 -> 512x512` CHW)
//! Stage 1: 12-Layer SigLIP ViT (`1024 patches, hidden=768, 12 heads`) + 4x4 PixelShuffle Connector (`-> [64, 960]`)
//! Stage 2: 16-Layer SmolLM2 VLM Prefill (`hidden=960, 15 heads / 5 kv_heads`) -> 8 Frozen Cross-Attn KV Slots
//! Stage 3: 16-Layer Flow Action Expert (`10-step Euler ODE` in ONE `CudaGraph`) -> `[50, 32]` Robot Actions.

#[cfg(feature = "cuda-nvrtc")]
pub mod cuda {
    use cudarc::driver::CudaSlice;
    use ert_kernels::{CudaKernelContext, PreprocessConfig};
    use ert_tensor::{CudaRuntime, GraphBucketKey};

    use crate::adapters::smolvla::cuda_flow::SmolVlaExpertCuda;
    use crate::weights::SafetensorsArchive;

    struct SiglipLayerWeights {
        ln1_w: CudaSlice<f32>,
        ln1_b: CudaSlice<f32>,
        q_w: CudaSlice<half::bf16>,
        q_b: CudaSlice<half::bf16>,
        k_w: CudaSlice<half::bf16>,
        k_b: CudaSlice<half::bf16>,
        v_w: CudaSlice<half::bf16>,
        v_b: CudaSlice<half::bf16>,
        o_w: CudaSlice<half::bf16>,
        o_b: CudaSlice<half::bf16>,
        ln2_w: CudaSlice<f32>,
        ln2_b: CudaSlice<f32>,
        fc1_w: CudaSlice<half::bf16>,
        fc1_b: CudaSlice<half::bf16>,
        fc2_w: CudaSlice<half::bf16>,
        fc2_b: CudaSlice<half::bf16>,
    }

    struct VlmLayerWeights {
        in_norm: CudaSlice<f32>,
        q_w: CudaSlice<half::bf16>,
        k_w: CudaSlice<half::bf16>,
        v_w: CudaSlice<half::bf16>,
        o_w: CudaSlice<half::bf16>,
        post_norm: CudaSlice<f32>,
        gate_w: CudaSlice<half::bf16>,
        up_w: CudaSlice<half::bf16>,
        down_w: CudaSlice<half::bf16>,
    }

    pub struct SmolVlaStageTimingsMs {
        pub preproc_ms: f64,
        pub vit_connector_ms: f64,
        pub vlm_prefill_ms: f64,
        pub expert_ode_ms: f64,
        pub total_ms: f64,
    }

    /// Full 450M `lerobot/smolvla_base` end-to-end CUDA executor (zero runtime `cudaMalloc`).
    pub struct SmolVlaFullPipelineCuda {
        preproc_cfg: PreprocessConfig,
        // Stage 1: SigLIP ViT + Connector
        patch_w: CudaSlice<half::bf16>,
        patch_b: CudaSlice<half::bf16>,
        pos_emb: CudaSlice<f32>,
        vit_layers: Vec<SiglipLayerWeights>,
        vit_post_ln_w: CudaSlice<f32>,
        vit_post_ln_b: CudaSlice<f32>,
        connector_w: CudaSlice<half::bf16>,
        // Stage 2: SmolLM2 VLM (16 layers)
        vlm_layers: Vec<VlmLayerWeights>,
        // Stage 3: 16-layer Action Expert (CudaGraph)
        expert: SmolVlaExpertCuda,
        expert_graph_key: GraphBucketKey,
        // Pre-allocated scratch buffers (zero runtime cudaMalloc)
        raw_img_u8: CudaSlice<u8>,
        chw_f32: CudaSlice<f32>,
        patches_bf16: CudaSlice<half::bf16>,
        vit_h_bf16: CudaSlice<half::bf16>,
        vit_h: CudaSlice<f32>,
        vit_norm_bf16: CudaSlice<half::bf16>,
        vit_q_bf16: CudaSlice<half::bf16>,
        vit_k_bf16: CudaSlice<half::bf16>,
        vit_v_bf16: CudaSlice<half::bf16>,
        vit_q_shd: CudaSlice<f32>,
        vit_k_shd: CudaSlice<f32>,
        vit_v_shd: CudaSlice<f32>,
        vit_q_hsd: CudaSlice<f32>,
        vit_k_hsd: CudaSlice<f32>,
        vit_v_hsd: CudaSlice<f32>,
        vit_attn_hsd: CudaSlice<f32>,
        vit_attn_bf16: CudaSlice<half::bf16>,
        vit_out_bf16: CudaSlice<half::bf16>,
        vit_fc1_bf16: CudaSlice<half::bf16>,
        vit_gelu_bf16: CudaSlice<half::bf16>,
        vit_fc2_bf16: CudaSlice<half::bf16>,
        vit_post_f32: CudaSlice<f32>,
        shuffled_bf16: CudaSlice<half::bf16>,
        vlm_in_bf16: CudaSlice<half::bf16>,
        vlm_h: CudaSlice<f32>,
        vlm_norm_bf16: CudaSlice<half::bf16>,
        vlm_q_bf16: CudaSlice<half::bf16>,
        vlm_k_bf16: CudaSlice<half::bf16>,
        vlm_v_bf16: CudaSlice<half::bf16>,
        vlm_q_shd: CudaSlice<f32>,
        vlm_k_shd: CudaSlice<f32>,
        vlm_v_shd: CudaSlice<f32>,
        vlm_q_hsd: CudaSlice<f32>,
        vlm_k_hsd: CudaSlice<f32>,
        vlm_v_hsd: CudaSlice<f32>,
        vlm_attn_hsd: CudaSlice<f32>,
        vlm_attn_bf16: CudaSlice<half::bf16>,
        vlm_out_bf16: CudaSlice<half::bf16>,
        vlm_gate_bf16: CudaSlice<half::bf16>,
        vlm_up_bf16: CudaSlice<half::bf16>,
        vlm_act_bf16: CudaSlice<half::bf16>,
        vlm_down_bf16: CudaSlice<half::bf16>,
    }

    impl SmolVlaFullPipelineCuda {
        pub fn from_safetensors(
            archive: &SafetensorsArchive,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            in_h: usize,
            in_w: usize,
        ) -> Result<Self, String> {
            let preproc_cfg = PreprocessConfig::siglip_minus_one_to_one(in_h, in_w, 512, 512);
            let up_f32 = |n: &str| archive.upload_f32(n, rt).map(|(_, d)| d).map_err(|e| e.to_string());
            let up_bf16 = |n: &str| archive.upload_bf16(n, rt).map(|(_, d)| d).map_err(|e| e.to_string());

            let vp = "model.vlm_with_expert.vlm.model.vision_model";
            let patch_w = up_bf16(&format!("{vp}.embeddings.patch_embedding.weight"))?;
            let patch_b = up_bf16(&format!("{vp}.embeddings.patch_embedding.bias"))?;
            let pos_emb = up_f32(&format!("{vp}.embeddings.position_embedding.weight"))?;

            let mut vit_layers = Vec::with_capacity(12);
            for l in 0..12 {
                let p = format!("{vp}.encoder.layers.{l}");
                vit_layers.push(SiglipLayerWeights {
                    ln1_w: up_f32(&format!("{p}.layer_norm1.weight"))?,
                    ln1_b: up_f32(&format!("{p}.layer_norm1.bias"))?,
                    q_w: up_bf16(&format!("{p}.self_attn.q_proj.weight"))?,
                    q_b: up_bf16(&format!("{p}.self_attn.q_proj.bias"))?,
                    k_w: up_bf16(&format!("{p}.self_attn.k_proj.weight"))?,
                    k_b: up_bf16(&format!("{p}.self_attn.k_proj.bias"))?,
                    v_w: up_bf16(&format!("{p}.self_attn.v_proj.weight"))?,
                    v_b: up_bf16(&format!("{p}.self_attn.v_proj.bias"))?,
                    o_w: up_bf16(&format!("{p}.self_attn.out_proj.weight"))?,
                    o_b: up_bf16(&format!("{p}.self_attn.out_proj.bias"))?,
                    ln2_w: up_f32(&format!("{p}.layer_norm2.weight"))?,
                    ln2_b: up_f32(&format!("{p}.layer_norm2.bias"))?,
                    fc1_w: up_bf16(&format!("{p}.mlp.fc1.weight"))?,
                    fc1_b: up_bf16(&format!("{p}.mlp.fc1.bias"))?,
                    fc2_w: up_bf16(&format!("{p}.mlp.fc2.weight"))?,
                    fc2_b: up_bf16(&format!("{p}.mlp.fc2.bias"))?,
                });
            }
            let vit_post_ln_w = up_f32(&format!("{vp}.post_layernorm.weight"))?;
            let vit_post_ln_b = up_f32(&format!("{vp}.post_layernorm.bias"))?;
            let connector_w =
                up_bf16("model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight")?;

            let mut vlm_layers = Vec::with_capacity(16);
            for l in 0..16 {
                let p = format!("model.vlm_with_expert.vlm.model.text_model.layers.{l}");
                vlm_layers.push(VlmLayerWeights {
                    in_norm: up_f32(&format!("{p}.input_layernorm.weight"))?,
                    q_w: up_bf16(&format!("{p}.self_attn.q_proj.weight"))?,
                    k_w: up_bf16(&format!("{p}.self_attn.k_proj.weight"))?,
                    v_w: up_bf16(&format!("{p}.self_attn.v_proj.weight"))?,
                    o_w: up_bf16(&format!("{p}.self_attn.o_proj.weight"))?,
                    post_norm: up_f32(&format!("{p}.post_attention_layernorm.weight"))?,
                    gate_w: up_bf16(&format!("{p}.mlp.gate_proj.weight"))?,
                    up_w: up_bf16(&format!("{p}.mlp.up_proj.weight"))?,
                    down_w: up_bf16(&format!("{p}.mlp.down_proj.weight"))?,
                });
            }

            let mut expert = SmolVlaExpertCuda::from_safetensors(archive, rt, 50, 64)?;
            let expert_graph_key = expert.capture_ode_graph(rt, kernels, 10)?;

            let s = rt.stream();
            let af = |n: usize| s.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
            let ab = |n: usize| s.alloc_zeros::<half::bf16>(n).map_err(|e| e.to_string());
            let au = |n: usize| s.alloc_zeros::<u8>(n).map_err(|e| e.to_string());

            Ok(Self {
                preproc_cfg,
                patch_w,
                patch_b,
                pos_emb,
                vit_layers,
                vit_post_ln_w,
                vit_post_ln_b,
                connector_w,
                vlm_layers,
                expert,
                expert_graph_key,
                raw_img_u8: au(preproc_cfg.input_bytes())?,
                chw_f32: af(preproc_cfg.output_elems())?,
                patches_bf16: ab(1024 * 768)?,
                vit_h_bf16: ab(1024 * 768)?,
                vit_h: af(1024 * 768)?,
                vit_norm_bf16: ab(1024 * 768)?,
                vit_q_bf16: ab(1024 * 768)?,
                vit_k_bf16: ab(1024 * 768)?,
                vit_v_bf16: ab(1024 * 768)?,
                vit_q_shd: af(1024 * 768)?,
                vit_k_shd: af(1024 * 768)?,
                vit_v_shd: af(1024 * 768)?,
                vit_q_hsd: af(1024 * 768)?,
                vit_k_hsd: af(1024 * 768)?,
                vit_v_hsd: af(1024 * 768)?,
                vit_attn_hsd: af(1024 * 768)?,
                vit_attn_bf16: ab(1024 * 768)?,
                vit_out_bf16: ab(1024 * 768)?,
                vit_fc1_bf16: ab(1024 * 3072)?,
                vit_gelu_bf16: ab(1024 * 3072)?,
                vit_fc2_bf16: ab(1024 * 768)?,
                vit_post_f32: af(1024 * 768)?,
                shuffled_bf16: ab(64 * 12288)?,
                vlm_in_bf16: ab(64 * 960)?,
                vlm_h: af(64 * 960)?,
                vlm_norm_bf16: ab(64 * 960)?,
                vlm_q_bf16: ab(64 * 960)?,
                vlm_k_bf16: ab(64 * 320)?,
                vlm_v_bf16: ab(64 * 320)?,
                vlm_q_shd: af(64 * 960)?,
                vlm_k_shd: af(64 * 320)?,
                vlm_v_shd: af(64 * 320)?,
                vlm_q_hsd: af(64 * 960)?,
                vlm_k_hsd: af(64 * 320)?,
                vlm_v_hsd: af(64 * 320)?,
                vlm_attn_hsd: af(64 * 960)?,
                vlm_attn_bf16: ab(64 * 960)?,
                vlm_out_bf16: ab(64 * 960)?,
                vlm_gate_bf16: ab(64 * 2560)?,
                vlm_up_bf16: ab(64 * 2560)?,
                vlm_act_bf16: ab(64 * 2560)?,
                vlm_down_bf16: ab(64 * 960)?,
            })
        }

        /// Runs the complete end-to-end 450M `SmolVLA` pipeline from raw RGB `uint8` camera frame
        /// to `[50, 32]` robot action chunk with per-stage millisecond breakdown.
        pub fn infer_image_to_actions(
            &mut self,
            rt: &CudaRuntime,
            kernels: &CudaKernelContext,
            raw_rgb_hwc: &[u8],
            init_noise: &[f32],
        ) -> Result<(Vec<f32>, SmolVlaStageTimingsMs), String> {
            let t_all = std::time::Instant::now();

            // Stage 0: Fused GPU Preproc (480x640 -> 512x512 CHW)
            let t0 = std::time::Instant::now();
            rt.stream()
                .memcpy_htod(raw_rgb_hwc, &mut self.raw_img_u8)
                .map_err(|e| e.to_string())?;
            kernels.preprocess_rgb_u8_chw_cuda(&self.raw_img_u8, &mut self.chw_f32, &self.preproc_cfg)?;
            rt.synchronize().map_err(|e| e.to_string())?;
            let preproc_ms = t0.elapsed().as_secs_f64() * 1e3;

            // Stage 1: 12-Layer SigLIP ViT + 4x4 PixelShuffle Connector
            let t1 = std::time::Instant::now();
            kernels.patch_im2col_16x16_f32_to_bf16_cuda(&self.chw_f32, &mut self.patches_bf16, 512, 512)?;
            rt.linear_bf16(
                &self.patches_bf16,
                &self.patch_w,
                Some(&self.patch_b),
                &mut self.vit_h_bf16,
                1024,
                768,
                768,
            )
            .map_err(|e| e.to_string())?;
            kernels.bf16_to_f32_cuda(&self.vit_h_bf16, &mut self.vit_h, 1024 * 768)?;
            kernels.add_inplace_fp32_cuda(&mut self.vit_h, &self.pos_emb, 1.0, 1024 * 768)?;

            for l in &self.vit_layers {
                kernels.layernorm_f32_to_bf16_cuda(
                    &self.vit_h,
                    &l.ln1_w,
                    &l.ln1_b,
                    &mut self.vit_norm_bf16,
                    1024,
                    768,
                    1e-6,
                )?;
                rt.linear_bf16(&self.vit_norm_bf16, &l.q_w, Some(&l.q_b), &mut self.vit_q_bf16, 1024, 768, 768)
                    .map_err(|e| e.to_string())?;
                rt.linear_bf16(&self.vit_norm_bf16, &l.k_w, Some(&l.k_b), &mut self.vit_k_bf16, 1024, 768, 768)
                    .map_err(|e| e.to_string())?;
                rt.linear_bf16(&self.vit_norm_bf16, &l.v_w, Some(&l.v_b), &mut self.vit_v_bf16, 1024, 768, 768)
                    .map_err(|e| e.to_string())?;
                kernels.bf16_to_f32_cuda(&self.vit_q_bf16, &mut self.vit_q_shd, 1024 * 768)?;
                kernels.bf16_to_f32_cuda(&self.vit_k_bf16, &mut self.vit_k_shd, 1024 * 768)?;
                kernels.bf16_to_f32_cuda(&self.vit_v_bf16, &mut self.vit_v_shd, 1024 * 768)?;
                kernels.transpose_shd_to_hsd_cuda(&self.vit_q_shd, &mut self.vit_q_hsd, 1024, 12, 64)?;
                kernels.transpose_shd_to_hsd_cuda(&self.vit_k_shd, &mut self.vit_k_hsd, 1024, 12, 64)?;
                kernels.transpose_shd_to_hsd_cuda(&self.vit_v_shd, &mut self.vit_v_hsd, 1024, 12, 64)?;
                kernels.sdpa_fp32_cuda(
                    &self.vit_q_hsd,
                    &self.vit_k_hsd,
                    &self.vit_v_hsd,
                    &mut self.vit_attn_hsd,
                    12,
                    12,
                    1024,
                    1024,
                    64,
                    1024,
                    false,
                )?;
                kernels.transpose_hsd_f32_to_shd_bf16_cuda(&self.vit_attn_hsd, &mut self.vit_attn_bf16, 1024, 12, 64)?;
                rt.linear_bf16(&self.vit_attn_bf16, &l.o_w, Some(&l.o_b), &mut self.vit_out_bf16, 1024, 768, 768)
                    .map_err(|e| e.to_string())?;
                kernels.add_bf16_to_f32_inplace_cuda(&mut self.vit_h, &self.vit_out_bf16, 1024 * 768)?;

                kernels.layernorm_f32_to_bf16_cuda(
                    &self.vit_h,
                    &l.ln2_w,
                    &l.ln2_b,
                    &mut self.vit_norm_bf16,
                    1024,
                    768,
                    1e-6,
                )?;
                rt.linear_bf16(&self.vit_norm_bf16, &l.fc1_w, Some(&l.fc1_b), &mut self.vit_fc1_bf16, 1024, 768, 3072)
                    .map_err(|e| e.to_string())?;
                kernels.gelu_bf16_fp32acc_cuda(&self.vit_fc1_bf16, &mut self.vit_gelu_bf16, 1024 * 3072)?;
                rt.linear_bf16(&self.vit_gelu_bf16, &l.fc2_w, Some(&l.fc2_b), &mut self.vit_fc2_bf16, 1024, 3072, 768)
                    .map_err(|e| e.to_string())?;
                kernels.add_bf16_to_f32_inplace_cuda(&mut self.vit_h, &self.vit_fc2_bf16, 1024 * 768)?;
            }

            kernels.layernorm_fp32_cuda(
                &self.vit_h,
                Some(&self.vit_post_ln_w),
                Some(&self.vit_post_ln_b),
                &mut self.vit_post_f32,
                1024,
                768,
                1e-6,
            )?;
            kernels.pixel_shuffle_4x4_f32_to_bf16_cuda(&self.vit_post_f32, &mut self.shuffled_bf16, 32, 32, 768)?;
            rt.linear_bf16(&self.shuffled_bf16, &self.connector_w, None, &mut self.vlm_in_bf16, 64, 12288, 960)
                .map_err(|e| e.to_string())?;
            kernels.bf16_to_f32_cuda(&self.vlm_in_bf16, &mut self.vlm_h, 64 * 960)?;
            rt.synchronize().map_err(|e| e.to_string())?;
            let vit_connector_ms = t1.elapsed().as_secs_f64() * 1e3;

            // Stage 2: 16-Layer SmolLM2 VLM Prefill -> 8 Frozen Cross-Attn KV Slots
            let t2 = std::time::Instant::now();
            for (li, l) in self.vlm_layers.iter().enumerate() {
                kernels.rmsnorm_f32_to_bf16_cuda(&self.vlm_h, &l.in_norm, &mut self.vlm_norm_bf16, 64, 960, 1e-5)?;
                rt.linear_bf16(&self.vlm_norm_bf16, &l.q_w, None, &mut self.vlm_q_bf16, 64, 960, 960)
                    .map_err(|e| e.to_string())?;
                rt.linear_bf16(&self.vlm_norm_bf16, &l.k_w, None, &mut self.vlm_k_bf16, 64, 960, 320)
                    .map_err(|e| e.to_string())?;
                rt.linear_bf16(&self.vlm_norm_bf16, &l.v_w, None, &mut self.vlm_v_bf16, 64, 960, 320)
                    .map_err(|e| e.to_string())?;
                kernels.bf16_to_f32_cuda(&self.vlm_q_bf16, &mut self.vlm_q_shd, 64 * 960)?;
                kernels.bf16_to_f32_cuda(&self.vlm_k_bf16, &mut self.vlm_k_shd, 64 * 320)?;
                kernels.bf16_to_f32_cuda(&self.vlm_v_bf16, &mut self.vlm_v_shd, 64 * 320)?;
                kernels.rope_fp32_inplace_cuda(&mut self.vlm_q_shd, 64, 15, 64, 0, 10000.0)?;
                kernels.rope_fp32_inplace_cuda(&mut self.vlm_k_shd, 64, 5, 64, 0, 10000.0)?;

                // Odd VLM layers feed the 8 frozen cross-attention KV slots of the Action Expert!
                if li % 2 == 1 {
                    self.expert
                        .freeze_vlm_kv_layer(rt, kernels, li / 2, &self.vlm_k_shd, &self.vlm_v_shd)?;
                }

                kernels.transpose_shd_to_hsd_cuda(&self.vlm_q_shd, &mut self.vlm_q_hsd, 64, 15, 64)?;
                kernels.transpose_shd_to_hsd_cuda(&self.vlm_k_shd, &mut self.vlm_k_hsd, 64, 5, 64)?;
                kernels.transpose_shd_to_hsd_cuda(&self.vlm_v_shd, &mut self.vlm_v_hsd, 64, 5, 64)?;
                kernels.sdpa_fp32_cuda(
                    &self.vlm_q_hsd,
                    &self.vlm_k_hsd,
                    &self.vlm_v_hsd,
                    &mut self.vlm_attn_hsd,
                    15,
                    5,
                    64,
                    64,
                    64,
                    64,
                    false,
                )?;
                kernels.transpose_hsd_f32_to_shd_bf16_cuda(&self.vlm_attn_hsd, &mut self.vlm_attn_bf16, 64, 15, 64)?;
                rt.linear_bf16(&self.vlm_attn_bf16, &l.o_w, None, &mut self.vlm_out_bf16, 64, 960, 960)
                    .map_err(|e| e.to_string())?;
                kernels.add_bf16_to_f32_inplace_cuda(&mut self.vlm_h, &self.vlm_out_bf16, 64 * 960)?;

                kernels.rmsnorm_f32_to_bf16_cuda(&self.vlm_h, &l.post_norm, &mut self.vlm_norm_bf16, 64, 960, 1e-5)?;
                rt.linear_bf16(&self.vlm_norm_bf16, &l.gate_w, None, &mut self.vlm_gate_bf16, 64, 960, 2560)
                    .map_err(|e| e.to_string())?;
                rt.linear_bf16(&self.vlm_norm_bf16, &l.up_w, None, &mut self.vlm_up_bf16, 64, 960, 2560)
                    .map_err(|e| e.to_string())?;
                kernels.swiglu_bf16_fp32acc_cuda(&self.vlm_gate_bf16, &self.vlm_up_bf16, &mut self.vlm_act_bf16, 64 * 2560)?;
                rt.linear_bf16(&self.vlm_act_bf16, &l.down_w, None, &mut self.vlm_down_bf16, 64, 2560, 960)
                    .map_err(|e| e.to_string())?;
                kernels.add_bf16_to_f32_inplace_cuda(&mut self.vlm_h, &self.vlm_down_bf16, 64 * 960)?;
            }
            rt.synchronize().map_err(|e| e.to_string())?;
            let vlm_prefill_ms = t2.elapsed().as_secs_f64() * 1e3;

            // Stage 3: Single-CudaGraph Replay of 16-Layer x 10-Step Flow Action Expert
            let t3 = std::time::Instant::now();
            let actions = self.expert.replay_ode_graph(rt, &self.expert_graph_key, init_noise)?;
            let expert_ode_ms = t3.elapsed().as_secs_f64() * 1e3;

            Ok((
                actions,
                SmolVlaStageTimingsMs {
                    preproc_ms,
                    vit_connector_ms,
                    vlm_prefill_ms,
                    expert_ode_ms,
                    total_ms: t_all.elapsed().as_secs_f64() * 1e3,
                },
            ))
        }
    }
}
