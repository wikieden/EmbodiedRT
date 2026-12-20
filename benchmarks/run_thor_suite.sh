#!/usr/bin/env bash
set -euo pipefail

# Reproducible Jetson Thor (CUDA 13.2) benchmark suite for EmbodiedRT v1.0.
# Set checkpoint paths via environment variables or rely on the default /home/robotic/models layout.

export SMOLVLA_SAFETENSORS="${SMOLVLA_SAFETENSORS:-/home/robotic/models/smolvla_base/model.safetensors}"
export GROOT_N17_DIR="${GROOT_N17_DIR:-/home/robotic/Isaac-GR00T/checkpoints/GR00T-N1.7-3B}"
export PI05_SAFETENSORS="${PI05_SAFETENSORS:-/home/robotic/models/pi05_base/pi05_expert_real.safetensors}"
export COSMOS_SAFETENSORS="${COSMOS_SAFETENSORS:-/home/robotic/models/cosmos_policy/cosmos_policy_real.safetensors}"
export MOTUS2_NANO_SAFETENSORS="${MOTUS2_NANO_SAFETENSORS:-/home/robotic/models/motubrain2_nano/model.safetensors}"

echo "=== [1/6] SmolVLA 16L (BF16 & FP8-Mixed) ==="
cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_smolvla_real_weights_16layer_ode -- --nocapture
ERT_USE_FP8=1 cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_smolvla_real_weights_16layer_ode -- --nocapture

echo "=== [2/6] GR00T N1.7-3B 32L DiT (BF16 & FP8-E4M3) ==="
cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_groot_n17_real_32layer_dit_ode -- --nocapture
ERT_USE_FP8=1 cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_groot_n17_real_32layer_dit_ode -- --nocapture

echo "=== [3/6] pi0.5 18L Gemma-300M (BF16) ==="
cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_pi05_real_18layer_expert_ode -- --nocapture

echo "=== [4/6] Cosmos-Policy-LIBERO-Predict2-2B 28L (BF16 & FP8-Mixed) ==="
cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_cosmos_policy_real_28layer_dit_ode -- --nocapture
ERT_USE_FP8=1 cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_cosmos_policy_real_28layer_dit_ode -- --nocapture

echo "=== [5/6] Motubrain 2.0 Nano 26L (BF16 & Blackwell MXFP8-VEC32) ==="
cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_motubrain2_nano_real_26layer_action_ode -- --nocapture
ERT_USE_MXFP8=1 cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_motubrain2_nano_real_26layer_action_ode -- --nocapture

echo "=== [6/6] M3.1b ACT Fallback & M3.2 Co-Located 50 Hz Soak ==="
cargo test --release -p ert-paradigms --features cuda-nvrtc cuda_act_edge_fallback_sub10ms -- --nocapture
cargo test --release -p ert-cli --features cuda-nvrtc cuda_m32_colocated_50hz_p0_vs_p2_gpu_soak -- --nocapture
