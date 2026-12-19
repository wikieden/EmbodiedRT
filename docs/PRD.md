# EmbodiedRT 产品需求文档（PRD v1.0）

> 项目定位：**Rust-First 具身智能确定性运行时（Embodied Runtime）**
> 核心边界：**不重造底层图编译器与通用 GEMM 轮子**——把 TensorRT / `cutile-rs` / FlashInfer / ONNX Runtime 作为可插拔计算后端，专注做好具身机器人独有的**确定性控制面、异构三段图编排、多服务 GPU+NPU 排班、50 Hz RTC 异步动作闭环与训推一致性门禁**。
> 目标仓库：`/Users/wiki/Documents/GitHub/EmbodiedRT`（拟开源协议：Apache-2.0）
> 文档用途：作为新开 AGY 工程的核心需求基线，指导 Phase 1 MVP → Phase 3 v1.0 的研发、测试与验收。

---

## 1. 背景与痛点

当前具身智能（VLA / WAM / 多模态机器人）在从实验室走向真机量产时，现有推理工具存在三大不可调和的生态断层：

1. **云端 LLM 引擎（vLLM / SGLang）水土不服**：围绕多请求高吞吐（`tokens/s`）优化，缺少原生 GPU 相机零拷贝预处理、VLM KV 冻结 + 动作专家多步 ODE 整段 CUDA Graph，以及 50 Hz 异步 RTC 动作队列与断网看门狗。
2. **静态图编译器（TensorRT）缺少具身语义**：单图极致快，但缺少多轮 Radix Prefix Cache、四大模型流派统一插件抽象，以及 **RL 后训练（GRPO/PPO）与部署的训推一致性门禁**。
3. **科研胶水栈（LeRobot / PyTorch Eager）尾延迟失控**：受困于 Python GIL、周期 GC、CPU `PIL` 预处理（9.6 ms）与多进程 CUDA Context 显存黑洞（8 进程白烧 5.6 GB），当与 NVIDIA Isaac ROS（cuVSLAM / nvblox）及 ASR/TTS 同机共存时，p99 尾延迟直接飙升 2 倍以上，导致机械臂抽搐丢帧。

---

## 2. 核心设计目标与非功能性指标（SLO）

| 维度 | 目标指标（验收红线） | 对应约束 |
|---|---|---|
| **确定性尾延迟（p99）** | 3B Flow VLA（π0 / GR00T 级）在 Jetson Thor 120 W 上 `p99 ≤ 55 ms`（Phase 2）、`≤ 28 ms`（Phase 3）；端侧小模型（SmolVLA/ACT）`p99 ≤ 10 ms` | 运行时 `cudaMalloc = 0`、核心路径零 Python GIL / 零 GC |
| **训推数值一致性（Parity）** | 逐层激活 `SNR ≥ 30 dB`、`Cosine ≥ 0.999`；预处理像素误差 `0`（训推同核）；RL 同权重 64 步 `ratio ∈ [0.9, 1.15]`（单步 `KL < 1e-3`） | 任何编译/量化变更必须过自动化 CI 门禁才允许上线 |
| **多流派覆盖** | 一套统一引擎原生支持四大模型流派：① 纯自回归/Thinking VLA、② VLM + 扩散/Flow 动作专家、③ 视频世界模型 WAM、④ 端侧小模型/隐空间策略 | 流派按独立插件 crate 扩展，核心调度零侵入 |
| **多服务共存与异构卸载** | 与 Isaac ROS（cuVSLAM + nvblox）+ ASR/TTS 同机共存时，主控 P0 进程 p99 波动 `< 10%`；支持卸载 2D 检测至片上 DLA、语音至 CPU/外挂 NPU | 跨芯片（GPU ↔ 副 NPU）通信带宽 `< 1 MB/s` |
| **安全兜底** | 异步视野严格校验 $H \ge d + R + M$；云端/边缘心跳超时 `300 ms` 自动无缝降级本地小模型或进入安全阻尼停机 | 任何网络丢包或单帧超时绝不引发机械臂硬切抽搐或砸落 |

---

## 3. 核心功能需求清单（FR）

### FR-1 · 零拷贝传感与训推同核预处理（`ert-kernels`）
- 支持从 Pinned Memory、V4L2 与 NVIDIA Isaac ROS NITROS 零拷贝接收原始 `uint8` 多路相机帧；
- 用 **CubeCL**（Rust 编写，同时编译到 CUDA 与 Mac Metal）实现融合预处理核（Resize + Normalize + HWC→CHW），并导出 PyTorch/Python 绑定供训练数据管线直接复用，实现**100% 训推同核**；
- 内置后台流式 ViT 预取环形缓冲，将历史帧视觉编码移出关键路径。

### FR-2 · 异构三段图与多模式 KV 管理（`ert-kv` / `ert-paradigms`）
- 将多模态模型显式拆分为 `Encoder`、`Backbone`、`ActionHead` 三段独立执行图；
- 支持四种 KV 策略按流派切换：
  - `PagedBlockTable`（16 Token/块，碎片 `< 2%`）；
  - `RadixPrefixCache`（静态指令+参考图在前、动态帧在后，多模态内容指纹防碰撞）；
  - `FrozenKvWorkspace`（预分配静态槽位，前段冻结、末尾原地覆盖动作 Token，零 `torch.cat`）；
  - `RollingKvWindow`（第 0 帧 Attention Sink + 滑动窗口环形覆写，供 WAM 长程 $O(1)$ 运行）。

### FR-3 · 精度治理与训推一致性门禁（`ert-parity`）
- 强制精度保护表：`RMSNorm / LayerNorm / Softmax / RoPE / MoE Router / Action ODE 积分状态` 锁死 FP32/BF16 累加；
- 提供 `embodiedrt audit` 命令：吃进真实机器人观测样本，自动跑逐层 SNR / MaxDiff / RL 同权重 KL 扫描，自动输出“可 FP8/W4 层清单 + 必须保 BF16 保护白名单”。

### FR-4 · 确定性运行时与异构硬件排班（`ert-tensor` / `ert-orchestrator`）
- 启动期一次性分配 `StaticMemoryPool`，闭环期间严格零 `malloc`；
- 基于 `cudarc` 管理多 CUDA Stream 重叠与**整段 ODE 展开的单张 CUDA Graph 池**（支持静态分桶）；
- 提供多服务排班器：下发 P0/P1/P2 优先级与 CUDA MPS SM 配额，支持将辅助模型卸载到 Jetson 片上 DLA / VIC / NVENC、独立 CPU 核或外挂副 NPU。

### FR-5 · 异步 RTC 执行器与双流看门狗（`ert-realtime` / `ert-bus`）
- 实现 50 Hz 异步动作队列：过期 $d$ 步自动跳过 + $M$ 步线性平滑 / RTC 软遮罩接缝过渡；
- 内置 `300 ms` 断网看门狗状态机（`CloudEdgeNormal ↔ LocalFallback → SafeDampedStop`）；
- 原生集成纯 Rust **Zenoh** 零拷贝总线与 gRPC，向上提供极简 Python（PyO3）API。

---

## 4. 首发验收场景（MVP Acceptance Criteria）

1. **Mac 本机（无 CUDA）**：`cargo test --workspace` 全过；`CubeCL`（Metal）跑通统一预处理与 Flow 动作专家闭环；`embodiedrt audit` 准确拦截人为注入的量化漂移与 RL ratio 爆炸。
2. **NVIDIA GPU（RTX 4090/5090 或 Jetson Orin/Thor）**：加载 `SmolVLA` 或 `π0` 权重，对比默认 `LeRobot PyTorch Eager`：
   - 端到端 p99 延迟下降 **≥ 2.5×**；
   - 与 PyTorch BF16 参考输出逐层 `SNR > 30 dB`；
   - 50 Hz 异步闭环连续运行 10 分钟零丢帧、零运行时显存增长。
