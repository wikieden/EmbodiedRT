# EmbodiedRT 研发路线图与里程碑（Phase 0 → Phase 3）

> 面向新开 AGY 工程的直接执行清单：每阶段均有可量化的代码交付与验收标准。

---

## Phase 0 · 纯 Rust Workspace 骨架与核心契约（✅ 已完成）

- [x] 初始化独立 Git 仓库 `/Users/wiki/Documents/GitHub/EmbodiedRT` 与 8-crate Cargo Workspace；
- [x] 实现 CPU 参考版 `StaticMemoryPool`、`unified_preprocess_rgb_u8`、`rmsnorm_fp32_acc`、`PagedBlockTable`、`RadixPrefixCache`、`FrozenKvWorkspace`、`ParityGate`、`AsyncRtcQueue`（含 300 ms 看门狗）、`default_thor_groot2_isaac_plan`、`FlowActionExpertRunner` 与 `ert-cli`；
- [x] `cargo test --workspace` 全部通过，`ert-cli demo / audit / plan` 跑通。

---

## Phase 1 · MVP：打穿真实 GPU 推理与第一条标杆模型（第 1–2 月）

**目标**：拿 `SmolVLA` 或 `π0`（3B VLM + 0.3B Flow Expert）跑通端到端真 GPU 闭环，在 RTX 4090 / Jetson 上超越默认 LeRobot PyTorch **2.5× 以上**。

- [ ] **M1.1 · `ert-kernels` 接入 `CubeCL`**：用 `#[cube]` 编写 GPU 融合预处理核（Resize + Normalize + HWC→CHW）与 FP32 累加 `RMSNorm`，在 Mac（Metal）与 Linux（CUDA）双端跑通单测；
- [ ] **M1.2 · `ert-tensor` 接入 `cudarc`**：实现真实 GPU 静态显存池、Pinned Memory 异步 H2D、多 CUDA Stream 与整段 `CUDAGraph` 录制/重放；
- [ ] **M1.3 · `ert-paradigms` 接入真实权重加载（safetensors）**：完成 `SmolVLA` / `π0` 的三段拆分执行（ViT → VLM 冻结 KV → 4–10 步 Flow ODE）；
- [ ] **M1.4 · `ert-py`（PyO3 + maturin）**：暴露 6 行 Python API 与 `embodiedrt audit` 真实 PyTorch 对账脚本，跑通 `SNR > 30 dB` 门禁。

---

## Phase 2 · 精度内核、多服务排班与异构卸载（第 3–4 月）

**目标**：3B VLA 在 Jetson Thor 上 `p99 ≤ 55 ms`，并实现与 NVIDIA Isaac ROS + ASR/TTS 同机零丢帧共存。

- [ ] **M2.1 · NVIDIA 官方 `cutile-rs` 算子加速**：实现 Tile 级 Block Causal FlashAttention 与 Fused W4A16 / FP8 / NVFP4 推理核；
- [ ] **M2.2 · 可选 `--features tensorrt` (`ert-trt-sys`)**：支持加载 TensorRT `.engine` 与 Jetson 片上 DLA 卸载；
- [ ] **M2.3 · `ert-bus` 接入原生 Rust `zenoh` & Isaac ROS NITROS**：实现零拷贝多路相机接入与 50 Hz 异步 RTC 动作下发；
- [ ] **M2.4 · `ert-parity` RL 门禁**：补齐 GRPO/PPO 同权重 Rollout vs Trainer `KL < 1e-3` 自动化回归测试。

---

## Phase 3 · 四大流派全覆盖与 v1.0 开源发布（第 5–6 月）

**目标**：3B VLA 在 Thor 上 `p99 ≤ 28 ms`，补齐 AR VLA / WAM / 外挂副 NPU 异构排班，发布 v1.0 公开基准榜。

- [ ] **M3.1 · 补齐其余三大流派插件**：AR VLA + EAGLE-3 投机解码、WAM 滚动 KV + Causal VAE 分块/旁路、Edge Small Policy 极速模式；
- [ ] **M3.2 · 跨芯片异构排班**：验证 Jetson 主卡 + 外挂 M.2 NPU / 副板分工（跨板 `< 1 MB/s` 结构化 Zenoh 协议）；
- [ ] **M3.3 · 开源发布套件**：完整 Benchmark 对比榜（vs PyTorch Eager / LeRobot）、Docker/Jetson 镜像、CI GPU 门禁与 4 个真机/仿真 Example。
