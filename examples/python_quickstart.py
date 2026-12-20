"""EmbodiedRT v1.0 6-line Python Quickstart (GIL-free deterministic inference + parity gate).

Build `ert-py` on Jetson Thor:
    cd crates/ert-py && maturin build --release --features cuda-nvrtc
"""

import embodiedrt as ert

# 1. Load checkpoint (or "cpu_demo" on macOS/CPU without CUDA)
engine = ert.Engine.load("cpu_demo", model_kind="cpu_demo", device="cpu", horizon=16, ode_steps=4)

# 2. Run GIL-free inference (`py.allow_threads` inside Rust)
actions = engine.infer([0.01] * (16 * 32))
print(f"{engine.info()} -> {len(actions)} action floats, action[0]={actions[0]:.5f}")

# 3. Run train-infer parity & GRPO/PPO RL gate
parity = ert.audit_layer_parity(actions, actions, min_snr_db=30.0)
rl = ert.audit_rl_trajectory([-2.0] * 64, [-2.001] * 64)
print(f"Parity passed={parity['passed']} (SNR={parity['snr_db']}) | RL gate passed={rl['passed']} (ratio={rl['seq_ratio']:.4f})")
