# 2026 具身智能、多模态与 Robot-Use Agent (RUA) 推理需求及主流框架调研报告

- **日期**: 2026-12-26
- **分支**: `rua`（未合并至 `main`）
- **关联架构设计**: [RFC-0002: 下一代具身-多模态-RUA 统一确定性推理系统](../../rfcs/0002-next-gen-embodied-multimodal-rua-engine.md)

---

## 1. 2026 五大收敛工作负载分类与瓶颈矩阵

2025–2026 年，机器人端侧模型、多模态/全模态大模型与 Agent 工作流正快速收敛为五类异构负载。它们共享同一批视觉/音频/本体传感器输入，但在 **计算-带宽特征、状态数据结构、延迟 SLO 与精度敏感度** 上存在根本差异：

| 工作负载类别 | 代表开源模型 | 核心结构与执行特征 | 状态 / 缓存形态 | 主瓶颈 | 目标频率 / SLO | 数值精度敏感区 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 双系统 Flow / DiT VLA** | `SmolVLA`、`π0.5` / `π0`、`GR00T N1.7`、`X-VLA` | ViT + 冻结/低频 VLM + 4–10 步 Flow Matching / DiT Action Head | 静态指令前缀 + 单帧只读冻结 KV + 原地覆写动作尾（`FrozenKvWorkspace`） | `B=1` 显存带宽 + 小核 launch 开销 + ODE 步数放大 | **20–50 Hz**（`p99 ≤ 10–45 ms`） | Norm / Softmax / RoPE / ODE 积分态 $x_t$ / 末层动作投影 |
| **2. 视频与 MoT 世界动作模型 (WAM)** | `Cosmos-Policy-2B`、`Motus 2.0`、`DreamZero-14B`、预留 `GR00T 2` | 联合注意力 MoT（VLM + Wan 视频 + Action + Tactile）、长时序去噪、多模式掩码（`Policy` / `Simulator` / `Value`） | 滑窗 + 首帧锚点（`RollingKvWindow`）+ DiT 时步/特征缓存 | 视频 token 膨胀 + 大规模时空注意力 + 多步去噪算力 | **10–30 Hz**（Policy P0）；Simulator/Value 可下放 P2 | 首尾 MoT 块、跨模态投影、VAE 解码（P0 可旁路） |
| **3. 多模态与全模态基座 (MLLM / Omni)** | `Qwen3.5/Qwen4-VL`、`Qwen-Omni`（Thinker–Talker–Code2Wav）、`Falcon-H1`、`Nemotron-H` | ViT/Audio 编码 + **混合注意力（Gated DeltaNet / Mamba 线性注意力 + Full GQA）** + 下游语音/视频生成头 | 编码器特征缓存（`EncoderCache`）+ **Paged KV（Full GQA）+ 固定大小递推态（GDN/SSM）** | 多模态干扰（重 ViT 阻塞文本 TTFT）、异构状态管理、长上下文 KV 显存膨胀 | TTFT `< 200 ms`，交互解码 `≥ 50–150 tok/s` | Attention `q/k/v/o`、GDN 递推态、MoE 路由器 |
| **4. 机器人操作智能体 (Robot-Use Agent, RUA)** | `Fast-RUA`（4B/9B/27B/Qwen4-35B-A3B）、`Native-RUA-9B`、`OpenRUA-Hybrid` | 多轮 VLM 推理 + 2D→3D 几何锚点 + 工具调用（JSON/代码）+ 执行回执与故障重规划 | 多轮对话 Prefix KV + **版本化 3D 场景锚点记忆（`StateVersionedMemory`）** | 稠密 27B 解码带宽受限；细粒度 MoE 微专家 launch 爆炸；工具 JSON 校验失败导致重试 | 单轮决策 **`< 0.25–1.0 s`**（`1–8 Hz`），下层保护 `50 Hz` | 浅层草稿模型（如 6L DFlash）、Attention、MoE 路由器、首尾 2 层 |
| **5. 边缘安全与兜底策略** | `ACT`、`VLA-JEPA`、2D DLA 安全检测 | 轻量单图策略，常驻显存/片上加速器 | 无或极小固定状态 | 尾延迟抖动与确定性隔离 | **`p99 ≤ 10 ms`**（实测 `ACT 0.41 ms`） | 输出关节指令末层 |

### 关键趋势洞察
1. **混合注意力成为主流**：以 `Qwen3.5/Qwen4` 为代表的新一代多模态/RUA 底座普遍采用 `3:1` 的 **线性注意力（Gated DeltaNet / Mamba）+ Full GQA** 混合层设计。这对推理引擎提出了前所未有的 **异构状态协同与投机回滚** 要求。
2. **细粒度 MoE 与稠密大模型分化明显**：
   - **Dense 27B** 在 `B=1` 下每步实打实读取 27B 权重，黑盒算力闲置严重，是 **DFlash 并行块投机解码** 的绝佳目标；
   - **细粒度 MoE（如 35B-A3B, 256 选 8 ≈ 3B 活跃）** 每步只读极少权重，单步瓶颈转向 **微专家发射开销**（可通过 Grouped Mega-MLP 消除），而不适合大块投机验证（16 token 并行验证会导致专家并集暴涨）。
3. **Agent 工作流要求“结构化输出 + 状态版本化”**：RUA 不需要无限长自由文本，而是高频吐出强 Schema 约束的工具调用与子目标原语；同时必须避免把每轮未变化的场景几何重复塞进 KV 上下文。

---

## 2. 主流推理框架架构深度对比

本节拆解 2025–2026 年最具代表性的六类推理技术栈，提炼可直接吸收进 `EmbodiedRT` 的系统设计思想：

| 框架 / 技术栈 | 核心架构突破 | 解决的核心痛点 | 对具身 / 端侧部署的局限 |
| :--- | :--- | :--- | :--- |
| **vLLM V1 & vLLM-Omni** | **EPD / EPDG 四级分离**（Encoder–Prefill–Decode–Generate）；**Encoder Cache (EC)**；统一连接器（本地 SHM / **NIXL** / **Mooncake-RDMA**）；**Hybrid KV Cache Manager**（Paged KV + GDN/Mamba 状态检查点）；声明式 `ModelRegistry` | 消除重型 ViT/Audio 对文本 TTFT 的干扰；Thinker–Talker–DiT 异构阶段弹性扩缩容；多模型统一接入 | Python/Ray 调度栈重、GIL/GC 抖动大；无 50 Hz RTC 动作队列与硬件看门狗；混合注意力状态回滚边界 case 易损坏 |
| **SGLang** | **RadixAttention** 自动前缀树缓存；**HiCache** 分层 KV 卸载（GPU → Host RAM → 3FS/分布式）；`sgl-router` 缓存感知路由；EPD 分离；默认集成 `XGrammar 2` | 多轮 Agent 共享系统提示词与历史前缀，显著压降 TTFT；长会话防显存溢出 | 同样面向云端吞吐（请求级 QPS），缺乏零拷贝相机预处理核、单流全 ODE `CudaGraph` 与训推 RL `KL` 门禁 |
| **TensorRT-LLM / Edge-LLM** | Blackwell 原生 **NVFP4** 两级微缩放（`VEC16_UE4M3`）；**NVFP4 MLA** KV 压缩；**EAGLE-3 动态树** & **DFlash 块扩散草稿**；Paged KV 安全回滚快照；Jetson DLA 卸载 | 榨干 Blackwell Tensor Core 极限吞吐；极低稳态解码延迟 | 静态图离线编译慢（40–66s）；跨范式动态前缀/多模式编排僵硬；闭源黑盒不利于训推逐层 SNR 审计 |
| **FlashInfer & Modular MAX** | FlashInfer 可组合 JIT 核（FlashAttention-3、Paged/Ragged KV、Grouped MoE）；MAX 全图编译（含批量 VAE、TMA `im2col`）与异构硬件统一运行时 | 消除手写 kernel 碎片化；在 BF16/FP8 下最大化访存与计算重叠 | 专注算子/图编译器层，不拥有机器人控制环语义、故障降级 FSM 与多服务 MPS 隔离 |
| **TeaCache / TaylorSeer** | **TeaCache**：时步嵌入感知的特征复用（2–4× 无训练加速）；**TaylorSeer**：截断泰勒级数**特征预测**替代简单复用（~5× 近无损加速） | 打破视频/世界模型 DiT 多步去噪的算力墙，显著降低长间隔复用累积误差 | 仅覆盖去噪调度层算法，需与 `CudaGraph` 和 VAE 旁路结合才能进入实时控制区 |
| **XGrammar 2 / llguidance** | 将 JSON Schema / EBNF 编译为极速字节码/位掩码（`~40–50 µs/tok`）；**TagDispatch** 支持思考文本↔工具调用动态切换；**语法感知投机解码** | 杜绝 Agent 工具调用幻觉与格式错误；避免草稿 token 破坏语法掩码导致接受率雪崩 | 独立库，需深度耦合进草稿-验证循环与零分配热路径 |

### 核心架构启示汇总
1. **分阶段解耦 + 特征缓存（来自 vLLM-Omni / SGLang）**：将 `Encoder`（视觉/触觉/音频）、`Prefill/Decode`（VLM/RUA/混合注意力）与 `Generate`（Flow ODE / 视频 WAM / 语音 Talker）物理或逻辑解耦，通过统一的 **零拷贝连接器（本机 SHM / 远端 RDMA）** 和 **内容指纹 `EncoderCache`** 消除跨阶段干扰。
2. **异构状态一等公民（来自 vLLM Hybrid KV + SGLang）**：必须把 **Paged Radix KV**、**固定大小递推态（GDN/Mamba）** 与 **版本化 3D 锚点（`StateVersionedMemory`）** 纳入统一生命周期管理器，并为投机解码提供**原子快照/回滚**。
3. **分层缓存卸载（来自 SGLang HiCache）**：在 Jetson Thor（122 GiB 统一内存）或长周期 RUA 任务中，通过 `GPU VRAM → Host Pinned → NVMe` 维持 $O(1)$ 稳态显存与跨轮次高前缀命中率。
4. **语法感知 + 硬件感知投机解码（来自 XGrammar 2 / TRT-LLM DFlash）**：将极速 FSM 掩码前移到草稿/验证两阶段，并严格依据模型拓扑（Dense vs MoE）与层深（浅层草稿防 4-bit 崩溃）启用投机策略。
5. **去噪预测代替单纯复用（来自 TaylorSeer / TeaCache）**：对 `Cosmos-Policy` / `Motus 2.0` / `DreamZero` 引入二阶有限差分特征预测，把 14B 级 WAM 推入闭环实时区。

---

## 3. 现有云端/静态框架在物理机器人上的空白（The Unfilled Gap）

尽管 `vLLM`、`SGLang` 与 `TensorRT-LLM` 在云端指标（`tokens/s`、`TTFT`）上极为强大，但直接用于具身物理机器人仍存在五道结构性鸿沟：

1. **缺乏零 GIL / 零 GC / 零分配的 50 Hz 确定性**：云端框架允许毫秒级 GC 与 Python 调度抖动；机器人关节控制与 `Isaac ROS`（`cuVSLAM` / `nvblox`）混部时要求 P0 `p99` 抖动 `< 10%`、运行时 `cudaMalloc = 0`。
2. **缺乏“训推同核 + RL 同权重门禁”**：现有框架不校验视觉预处理像素差（如 CPU PIL vs GPU 双线性插值），也没有内置 **GRPO/PPO 同权重 `ratio ∈ [0.9, 1.15]`、`KL < 1e-3`** 与逐层 `SNR ≥ 30 dB` 自动化门禁，静默量化漂移会直接摧毁真机成功率或 RL 训练稳定性。
3. **缺乏物理安全实时原语**：云端引擎没有异步动作块视野守恒 $H \ge d + R + M$、没有 `300 ms` 心跳超时三态降级（`CloudEdgeNormal ↔ LocalFallback → SafeDampedStop`），也没有接触卡死/抓取打滑/空抓的 `ExecutionReceipt` 回执语义。
4. **混合注意力投机回滚尚未彻底工程化**：`vLLM` / `SGLang` 社区在 `Qwen3.5/GDN` 等混合模型上多次暴露非块对齐投机拒绝导致的状态失步（乱码/崩溃），需要从底层设计显式状态槽位与原子回滚。
5. **缺乏跨端/云 SM 感知的算子-精度自适应路由**：同一套 4-bit `NVFP4` 权重，在独立显卡（RTX PRO 6000 `188 SM` / RTX 5090 `170 SM`）上 `M=1` 走纯寄存器 W4A16 GEMV 可同时提速且 `+2.9 dB` 提质；但在端侧 `Jetson Thor`（`20 SM`）上标量解包会打满 ALU 反而变慢 `2.66×`，必须自动切回 `cuBLASLt` FP4 Tensor Core。

---

## 4. 下一步引用
本文调研结论与五道鸿沟的完整系统化工程方案，详见 [RFC-0002: 下一代具身-多模态-RUA 统一确定性推理系统](../../rfcs/0002-next-gen-embodied-multimodal-rua-engine.md)。
