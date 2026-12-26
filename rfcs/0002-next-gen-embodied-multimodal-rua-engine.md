# RFC-0002: 下一代具身-多模态-RUA 统一确定性推理系统设计

- **Status**: Proposed
- **Date**: 2026-12-26
- **Builds On**: [RFC-0001: EmbodiedRT Core Architecture](0001-core-architecture.md)
- **Research Basis**: [2026 具身、多模态与 RUA 调研报告](../docs/research/2026-embodied-multimodal-rua-landscape.md)
- **Branch Context**: `rua`（未合并至 `main`）

---

## 1. 设计哲学与核心不变量

在 [RFC-0001](0001-core-architecture.md) 的纯 Rust 确定性内核基础上，RFC-0002 吸收 `vLLM V1 / vLLM-Omni`、`SGLang`、`TensorRT-LLM`、`FlashInfer / MAX`、`XGrammar 2` 与 `TeaCache / TaylorSeer` 的前沿系统设计，将 `EmbodiedRT` 演进为面向 **具身 VLA/WAM + 全模态 MLLM/Omni + Robot-Use Agent (RUA)** 的统一推理平台。

必须严格守住五条不可妥协的架构不变量：
1. **无环 Crate DAG**：保持 `ert-tensor` → (`ert-kernels`, `ert-kv`, `ert-parity`, `ert-bus`) → (`ert-paradigms`, `ert-realtime`, `ert-orchestrator`) → (`ert-cli`, `ert-py`) 严格向下依赖。新模型家族始终作为 `ert-paradigms` 下的隔离模块/插件接入。
2. **热路径零分配**：启动期完成静态内存池、KV/GDN 状态槽、FSM 掩码缓冲与 `CudaGraph` 预分配/捕获；20–50 Hz 闭环运行期 `malloc = 0`、`cudaMalloc = 0`。
3. **默认纯 Rust 零外部编译链**：无 CMake/C++/LLVM 即可离线通过 `cargo test --workspace`；CUDA/NVRTC、`cutile-rs`、`CubeCL`、`TensorRT` 与远端 RDMA 连接器全部通过 Cargo feature 门控。
4. **训推一致性与 RL 门禁一等公民**：任何内核、量化或投机策略上线前，必须通过 `ert-parity` 自动门禁（逐层 `SNR ≥ 30 dB`、`Cosine ≥ 0.999`；RL 同权重 `ratio ∈ [0.9, 1.15]`、单步 `KL < 1e-3`）。
5. **跨平台显式验证隔离**：macOS Metal/CPU、`thor57`（Jetson Thor `sm_110a` CUDA 13.2）、`AIDev5090-gu`（RTX 5090 `sm_120` CUDA 12.8）与 `RTXPro3-168`（RTX PRO 6000 Blackwell 96 GB `sm_120` CUDA 12.8）的结果严格独立标注，互不推断。

---

## 2. 端到端八层系统架构

```mermaid
flowchart TD
    S["Sensors & Robot Bus (RGB / Depth / Tactile / Audio / Joint State)"] --> ING["L1 · Ingestion & Unified Connector (ShmCameraRing / Zenoh SHM / NITROS / NIXL-RDMA)"]
    ING --> ENC["L2 · Disaggregated Encoder Tier (Shared GPU Preproc + ViT/Audio + Content-Fingerprinted EncoderCache)"]

    ENC --> PD["L3 · Hybrid Prefill / Decode Tier (Paged Radix KV + GDN/SSM Snapshot + Tiered HiCache)"]
    PD <--> MEM["L4 · StateVersionedMemory (3D Scene Anchors & Dirty Invalidation)"]
    PD --> SPEC["L5 · Grammar-Aware Speculative Engine (XGrammar-style FSM + DFlash/EAGLE-3/MTP)"]

    SPEC -->|"Macro Subgoals / Tool Calls (1-8 Hz, P1)"| GUARD["L7 · GuardedSubgoalExecutor & Watchdog (300 ms FSM / SafeDampedStop)"]
    ENC -->|"Dynamic Embeddings"| GEN["L6 · Generate / Action Tier (Flow ODE CudaGraph / WAM TeaCache-TaylorSeer / Omni Talker)"]
    PD -->|"Frozen Prefix KV / Conditioning"| GEN

    GEN -->|"Action Chunk [H, D] (20-50 Hz, P0)"| RTC["L7 · MultiDofRtcQueue (H >= d + R + M, Seam Blend)"]
    GUARD -->|"DelegateVla Handoff"| RTC
    RTC --> ACT["Robot Actuators / Sim"]

    PAR["L8 · Hardware-Aware Backend & Parity Gate (SM Dispatch / W4A16 / cuBLASLt / Grouped MoE / ert-parity CI)"] -.-> ENC
    PAR -.-> PD
    PAR -.-> GEN
```

---

## 3. 核心子系统详细设计

### 3.1 多模态接入与统一连接器（`ert-bus`, `ert-kernels`）
- **同机零拷贝路径**：沿用 `ShmCameraRing`（`DropOldest` 防队头阻塞）+ Zenoh SHM / Isaac ROS NITROS 描述符，直接将 `uint8` 帧送入 `ert-kernels` 融合预处理核（训推同核、零像素差）。扩展到 Depth / Tactile / Audio 多模态张量统一描述符。
- **跨机 EPDG 连接器（云边协同）**：抽象 `StageConnector` trait，使本地共享内存与远端 RDMA/TCP（兼容 **NIXL / Mooncake** 协议思想）解耦，支持“端侧 Thor 跑 Encoder + P0 50 Hz 控制、云端 PRO 6000 / 5090 跑 27B/35B-A3B Prefill/Decode”的异步重叠传输。

```rust
pub enum ConnectorTransport {
    LocalShm,
    ZenohZeroCopy,
    RdmaNixl { peer_uri: String },
}

pub trait StageConnector {
    fn send_embeddings(&self, key: u128, payload: &[u8]) -> Result<(), BusError>;
    fn recv_embeddings(&self, key: u128, dst: &mut [u8]) -> Result<(), BusError>;
}
```

### 3.2 EPDG 分阶段解耦与 `EncoderCache`（`ert-orchestrator`, `ert-kv`, `ert-paradigms`）
借鉴 **vLLM V1 / vLLM-Omni** 的 EPDG（Encoder–Prefill–Decode–Generate）设计，按计算特性拆分为可独立调度的 4 个阶段，消除重型视觉编码对文本 TTFT 和 50 Hz 动作循环的干扰：
- **`EncoderCache`**：以 128-bit 内容指纹 `MediaFingerprint { modality, camera_id, content_hash }` 索引 ViT/Audio 输出嵌入，静态背景/参考图/重复帧直接命中缓存跳过 ViT 前向。
- **解耦节奏**：P1 `1–10 Hz` 运行 RUA/Omni/WAM 认知与世界推演，P0 `50 Hz` 独立运行 Flow Action Expert（`SmolVLA` / `GR00T N1.7`）或边缘兜底 `ACT`，通过固定设备指针或 `StageConnector` 传递条件特征。

### 3.3 混合状态与分层内存管理器（`ert-kv`, `ert-tensor`）
针对 `Qwen3.5/Qwen4` 等 **Gated DeltaNet / Mamba 线性注意力 + Full GQA** 混合模型，解决 `vLLM` / `SGLang` 社区出现的“投机拒绝导致递推态损坏”问题：
- **双轨异构状态池**：
  - Full GQA 层使用 `PagedBlockTable`（`BLOCK_SIZE = 16`）+ `ZeroClonePrefixCache`（Radix 前缀树）；
  - Linear Attention / GDN / SSM 层使用预分配固定槽位 `RecurrentStatePool`；
- **原子快照与回滚（Speculative Rollback Safety）**：在每次投机验证前，对活跃请求的递推态执行 **双缓冲 Ping-Pong 槽位或块边界快照**；仅提交被接受前缀对应的精确状态，拒绝部分零成本丢弃回滚，从结构上杜绝状态失步。
- **五种 KV 策略 + 三级分层 `HiCache`**：在现有 `Paged` / `Radix` / `Frozen` / `Rolling` / `StateVersionedMemory` 基础上，为长周期 RUA 会话规划 `GPU VRAM → Host Pinned / Thor Unified RAM → NVMe` 的异步分级卸载（借鉴 SGLang `HiCache`），控制端侧稳态显存增长为 $O(1)$。

```rust
pub struct HybridSeqState {
    pub paged_kv_blocks: BlockSpan,        // Full GQA 层 PagedBlockTable
    pub recurrent_active_slot: usize,      // GDN/Mamba 当前提交态
    pub recurrent_draft_slot: usize,       // 投机验证隔离态，接受后再 swap 提交
    pub state_version: u64,                // 与 StateVersionedMemory 3D 锚点对齐
}

impl HybridSeqState {
    pub fn commit_accepted(&mut self, accepted_tokens: usize, is_exact_block: bool) {
        if is_exact_block {
            core::mem::swap(&mut self.recurrent_active_slot, &mut self.recurrent_draft_slot);
        } else {
            // 非整块接受时触发确定性回放或边界重算，拒绝原地覆写损坏 active_slot
            let _ = accepted_tokens;
        }
    }
}
```

### 3.4 语法感知投机解码（`ert-paradigms`）
结合 **XGrammar 2（`TagDispatch`）** 与我们已经落地的 **DFlash（`block=16`）**：
- **零分配 Rust FSM 掩码器**：将 RUA 工具调用 JSON Schema / 子目标原语预编译为紧凑状态转移表；在草稿与验证两阶段同步施加 logit mask，确保草稿 token 永远不会破坏工具 Schema（消除格式错误导致的整块拒绝与重试）。
- **模型拓扑与精度双护栏（基于实测规律固化）**：
  1. **浅层草稿精度保护**：实测 6 层 `z-lab/Qwen3.5-27B-DFlash` 在 4-bit `NVFP4` 下坍塌至 `2.34 dB`（`Cos 0.7085`），因此草稿模型自动锁定在 `BF16`（`3.11 ms`）或 `MXFP8-MLP/BF16-Attn`（`2.39 ms`, `Cos 0.999248`）。
  2. **Dense vs MoE 自动开关**：**Dense 27B** 并行验证 16 token 几乎零额外开销（`21.39 ms` vs `21.62 ms`），默认启用 `DFlash (block=16)`；**细粒度 MoE（如 `35B-A3B`，仅 ~3B 活跃）** 因 16 token 验证会放大专家并集且草稿占比过大，默认关闭 DFlash（或限制 `block_size <= 4`）。
- **预留多算法接口**：统一 `SpeculativeStrategy::{None, DFlash { block_size }, Eagle3, Mtp}`，支持按 `ModelRegistry` 声明自动匹配。

### 3.5 扩散 / 世界动作模型（WAM）加速（`ert-paradigms`）
- **单 `CudaGraph` FP32 Euler ODE**：`FrozenKvWorkspace` 固定地址 + 4–10 步 ODE 全循环录成一张 `CudaGraph`，消除 CPU launch 开销。
- **训练无关特征预测（TeaCache / TaylorSeer）**：在现有 DiT step cache 基础上升级为支持二阶有限差分预测的 `DiffusionFeatureForecaster` trait，对 `Cosmos-Policy`、`Motus 2.0` 与 `DreamZero-14B` 在去噪步间预测特征，目标无训练提速 `2–5×`（严格受 `ert-parity` `SNR ≥ 30 dB` 约束）。
- **多模式 MoT 掩码与 VAE 旁路**：`Motus 2.0` / `GR00T 2` 的 `Policy + Tactile` 路径常驻 P0，`Simulator / Value` 旁路至 P2；P0 闭环直接跳过像素级 3D VAE 解码。

### 3.6 硬件感知算子与帕累托精度编译器（`ert-kernels`, `ert-tensor`, `ert-parity`）
- **帕累托混合精度定律**：Attention 投影、MoE 路由器（`mlp.gate`）与首尾各 2 层锁定 `BF16`；占 70%–75% 权重与带宽的 SwiGLU MLP / MoE 专家量化至 `NVFP4`（`VEC16_UE4M3`）或 `MXFP8`（`VEC32_UE8M0`）。
- **SM 数与 Batch 规模自动分派**（`CudaRuntime::sm_count()`）：
  - `sm_count() >= 64 && M == 1`（RTX 5090 `170 SM` / RTX PRO 6000 `188 SM`）：路由至纯寄存器 `nvfp4_w4a16_gemv_bf16_kernel`（后续演进至 Blackwell 原生 PTX `cvt.rn.f16x2.e2m1x2` + FP16x2 FMA）；
  - `sm_count() < 64 || M >= 2`（Jetson Thor `20 SM` 及 DFlash 16-tok 验证 / Prefill）：路由至 `cuBLASLt` / `cutile-rs` FP4/MXFP8 Tensor Core；
  - 细粒度 MoE 活跃专家：采用 **Grouped Mega-MLP**（合并 1 共享 + Top-8 路由为单次 GEMM 对，消除 9× launch 开销），长远对接 Persistent Grouped GEMM。
- **强制 `ert-parity` 门禁**：逐层 `SNR ≥ 30 dB`、`Cosine ≥ 0.999`；GRPO/PPO RL 同权重 `ratio ∈ [0.9, 1.15]`、`KL < 1e-3`；不通过自动生成 `bf16_whitelist.json` 回退。

### 3.7 实时安全、多服务混部与看门狗（`ert-realtime`, `ert-orchestrator`）
- **硬实时不变量**：强制 $H \ge d + R + M$（过期跳过 $d$ 步 + 接缝平滑 $M$ 步），`300 ms` 心跳超时按 `CloudEdgeNormal ↔ LocalFallback (ACT 0.41 ms) → SafeDampedStop` 逐级平滑降级。
- **RUA 安全执行回执**：`GuardedSubgoalExecutor` 监测接触卡死、抓取打滑与空抓，触发 `StateVersionedMemory::mark_dirty()` 并支持无缝移交至 P0 `50 Hz` VLA 精细操作。
- **单芯片混部与跨芯片带宽守卫**：CUDA MPS SM 配额校验 `sum ≤ 100%`（如 `default_thor_fast_rua_hybrid_plan()`）；2D 安全检测卸载至 Jetson 片上 DLA；外部 NPU 语音/对话链路强制 `< 1 MB/s`。

### 3.8 声明式模型接入与服务接口（`ert-paradigms`, `ert-cli`, `ert-py`）
- 保持 `v0.2.1` 建立的 vLLM/SGLang 风格分层：`config.json` + `ConfigOverrides` → `ModelRegistry`（支持外部插件 `register()`）→ `QuantPolicy` → `WeightMap`。
- 对外提供双接口：
  1. 无 GIL 的 `ert-py`（供 Python 训练/RL/RUA 框架零拷贝复用预处理核与推理引擎）；
  2. 可选轻量级 OpenAI 兼容 HTTP/gRPC 多模态与工具调用端点（`embodiedrt serve`），便于无缝替换现有 `vLLM`/`SGLang` 评测脚本。

---

## 4. 已验证基线与下一代工程目标

> 下表严格区分 **`[实测]`**（来自 [CHANGELOG.md](../CHANGELOG.md) 最新实测数据）与 **`[目标 / 折算]`**（RFC-0002 工程目标，尚未实测验证）。

| 模型 / 场景 | 硬件平台与精度 | 当前基线 **`[实测]`** | RFC-0002 目标 **`[目标 / 折算]`** |
| :--- | :--- | :--- | :--- |
| `GR00T N1.7-3B` 32L DiT | `thor57` (CUDA 13.2) · `FP8-E4M3` | `25.35 ms`, `+477 MB`, `1.00 Hz/W` | `NVFP4` 全模型 `< 18 ms`, `SNR ≥ 30 dB` |
| `SmolVLA` 16L 混部 50 Hz | `thor57` (CUDA 13.2) · `FP8-Mixed` | `12.74 ms`, 混部 `p99` 抖动 `+1.6%` | 接实机 Zenoh/NITROS `< 13 ms`, 0 丢帧 |
| `Cosmos-Policy-2B` / `Motubrain 2.0 Nano` | `thor57` (CUDA 13.2) · `FP8/MXFP8-Mix` | `54.47 ms` / `73.05 ms` | 接入 **TaylorSeer** 后 `≥ 25–30 Hz` |
| `Fast-RUA-4B / 9B`（主干） | `AIDev5090-gu` (RTX 5090) · `NVFP4-MLP/BF16-Attn` | `4.41 ms` (`226.9 tok/s`) / `7.33 ms` (`136.4 tok/s`) | 补齐 tokenizer + `lm_head` + KV 端到端 `< 200 ms`/轮 |
| `Fast-RUA-27B-RL`（主干） | `RTXPro3-168` (PRO 6000) · `NVFP4-MLP/BF16-Attn` | W4A16 `M=1`: **`20.56 ms`** (`48.6 tok/s`, `35.93 dB`)；`NVFP4-Mix`: **`15.26 ms`** (`65.5 tok/s`) | 换 PTX `cvt.rn.f16x2.e2m1x2` 后目标 `10–11 ms` (`90+ tok/s`) |
| `Fast-RUA-27B-RL + DFlash` | `RTXPro3-168` (PRO 6000) · `NVFP4-MLP + DFlash MXFP8/BF16` | Verify-16 `21.39 ms` + Draft `2.39–3.11 ms` → `Cycle 23.8–24.5 ms` | **`[折算]`** τ=6–8 时 **`245–336 tok/s`**；需实测 Fast-RUA 轨迹真实 τ |
| `Fast-RUA-Qwen4-35B-A3B` MoE | `RTXPro3-168` (PRO 6000) · `BF16` / `MXFP8-MLP/BF16-Attn` | **`4.02 ms`** (`248.9 tok/s`) / **`4.12 ms`** (`242.8 tok/s`, `33.11 dB`) | 补齐完整 KV-Cache + 工具调用端到端闭环 `~150 ms`/轮 |
| `Fast-RUA-Qwen4-35B-A3B` MoE | `thor57` (CUDA 13.2) · `MXFP8-MLP/BF16-Attn` | **`22.20 ms`** (`45.0 tok/s`, `32.88 dB`)；`NVFP4-Mix`: `10.80 ms` | 端到端亚秒级本地闭环，与 `50 Hz` VLA 混部零掉帧 |

---

## 5. 分阶段演进路线（v0.3 → v1.0）

| 阶段 | 核心交付 | 涉及 Crate | 验收门禁（Pass/Fail） |
| :--- | :--- | :--- | :--- |
| **Phase A · 完整生成闭环（v0.3.0）** | 接入真实 tokenizer、`lm_head`、多步 KV-Cache + **`HybridSeqState` 原子快照/回滚**；在 Fast-RUA 轨迹上实测真实 DFlash 接受率 τ | `ert-kv`, `ert-paradigms`, `ert-cli` | 27B/35B 端到端输出合法 JSON 工具调用；混合注意力拒绝回滚 0 乱码；产出实测 τ 与端到端延迟 |
| **Phase B · 极限算子与语法约束（v0.3.x）** | Blackwell PTX **`cvt.rn.f16x2.e2m1x2`** W4A16 GEMV；零分配 Rust **`XGrammar` 风格 FSM** 与 DFlash 联动；`vLLM`/`SGLang` 同机同权重对比 | `ert-kernels`, `ert-paradigms`, `benchmarks/` | PRO 6000 27B 单步 4-bit 压进 `~10–12 ms`；工具调用 Schema 合法率 `100%`；同机公平对比数据发布 |
| **Phase C · EPDG 解耦与 WAM 预测加速（v0.4.0）** | `EncoderCache` + `StageConnector`（SHM / Zenoh / 可选 RDMA）；`HiCache` 三级卸载；`TeaCache / TaylorSeer` WAM 加速；`GR00T 2` Day-1 适配 | `ert-bus`, `ert-kv`, `ert-orchestrator`, `ert-paradigms` | ViT 重复帧命中跳过率 `> 50%`；WAM 无训练提速 `≥ 2×` 且 `SNR ≥ 30 dB`；跨芯片 `< 1 MB/s` |
| **Phase D · 生态与持续真机 CI（v1.0.0）** | `embodiedrt serve` OpenAI 兼容端点；`crates.io` / `pip` 轮子（`aarch64` Thor / `x86_64` CUDA / macOS）；Thor + PRO 6000 + Mac 持续回归 CI | `ert-cli`, `ert-py`, `.github/` | 每个 PR 自动卡口 `p99`、`SNR ≥ 30 dB`、RL `KL < 1e-3` 与 `Perf/Watt` |
