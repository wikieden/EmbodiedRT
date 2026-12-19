# EmbodiedRT 系统架构与技术方案文档（v1.0）

> 对应需求：[docs/PRD.md](PRD.md) · 核心提案：[rfcs/0001-core-architecture.md](../rfcs/0001-core-architecture.md)

---

## 1. 总体技术栈：95%+ 纯 Rust + 官方 CUDA Rust

| 层次 | 选用技术 | 作用与选型理由 |
|---|---|---|
| **核心调度 / 异步实时** | Pure Rust (`std` + `tokio` / 无锁环形缓冲) | 零 GIL、零 GC、编译期内存与并发安全，适合 50 Hz 硬实时控制 |
| **GPU Host 运行时** | `cudarc`（Driver / Stream / Event / CUDA Graph / cuBLASLt） | Rust CUDA 生态最稳定的 Host 运行时（`candle`、`CubeCL` 底层均采用） |
| **跨平台自定义算子** | `CubeCL`（`#[cube]` Rust DSL → CUDA / Metal / WGPU） | 同一份 Rust 源码在 Mac Apple Silicon（Metal）和 Jetson（CUDA）直接运行，用于训推同核预处理与通用融合核 |
| **NVIDIA 稠密高性能核** | NVIDIA 官方 `cutile-rs`（Stable Rust Tile IR）+ `cuda-oxide`（Blackwell `tcgen05`） | `cutile-rs` 已支持 Tile GEMM / FlashAttention / NVFP4 / CUDA Graphs；`cuda-oxide` 对 Jetson Thor（Blackwell）原生完整支持 |
| **闭源加速可选插槽** | 可选 feature `--features tensorrt`（极薄 `ert-trt-sys` C ABI） | 需要极致压榨 Jetson 片上 DLA 或 TensorRT 现成 `.engine` 时一键开启，默认构建零 C++ 依赖 |
| **机器人通信总线** | 纯 Rust `zenoh` + `tonic` (gRPC) | Zenoh 原生 Rust 编写，同机共享内存零拷贝、跨机防 TCP 队头阻塞 |
| **Python 薄封装** | `PyO3` + `maturin`（仅 ~200 行） | 供算法侧 5 行代码接入 `LeRobot` / `openpi` / `GR00T 2` 权重与校准 |

---

## 2. Crate 分层依赖图（严格无环）

```text
                        ┌──────────────────────┐
                        │  ert-cli / ert-py    │  CLI (demo/audit/serve/bench) & PyO3 薄绑定
                        └──────────┬───────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          ▼                        ▼                        ▼
┌──────────────────┐    ┌────────────────────┐    ┌────────────────────┐
│  ert-paradigms   │    │    ert-realtime    │    │  ert-orchestrator  │
│ AR/Flow/WAM/Edge │    │ AsyncRTC + 看门狗  │    │ MPS / DLA / 副NPU  │
└────────┬─────────┘    └──────────┬─────────┘    └─────────┬──────────┘
         │                         │                        │
         ├──────────────┬──────────┴─────────┐              │
         ▼              ▼                    ▼              ▼
  ┌────────────┐  ┌───────────┐       ┌────────────┐  ┌───────────┐
  │   ert-kv   │  │ert-kernels│       │ ert-parity │  │  ert-bus  │
  │Paged/Radix │  │CubeCL/Tile│       │ SNR/RL-KL  │  │Zenoh/gRPC │
  │Frozen/Roll │  │FP32-Norm  │       │ 白名单门禁 │  │  NITROS   │
  └─────┬──────┘  └─────┬─────┘       └────────────┘  └───────────┘
        └───────┬───────┘
                ▼
         ┌─────────────┐
         │ ert-tensor  │  StaticMemoryPool（零运行时 malloc）+ cudarc/Metal 句柄
         └─────────────┘
```

---

## 3. 核心数据结构与关键执行流

### 3.1 静态显存池与零拷贝三段执行（Flow 动作专家为例）
1. **启动期（Startup）**：
   - `StaticMemoryPool` 按分桶上限（如 `N = 1024`）一次性向 GPU 申请整块显存；
   - `FrozenKvWorkspace` 预分配 `[0..prefix_len]`（只读冻结区）与 `[prefix_len..prefix_len+H]`（动作尾插区）；
   - 对 4 步 ODE 动作专家整段展开录制单张 `CUDAGraph`（按分桶缓存）。
2. **热循环（Hot Loop，50 Hz 异步）**：
   - 相机线程将原始 `uint8` 帧写入 Pinned Memory / NITROS 句柄；
   - `ert-kernels::preproc` 融合核 0.63 ms 完成缩放归一化，输出直接落入 ViT 静态输入槽；
   - `ert-kv::RadixPrefixCache` 命中固定指令 + 静态参考图，仅对动态当前帧跑 VLM Prefill 并写入 `FrozenKvWorkspace`；
   - `CUDAGraph::replay()` 1 次 CPU 发令（25 μs）跑完 4 步 FP32 欧拉积分，吐出 50 步动作块；
   - `AsyncRtcQueue::push_chunk()` 跳过过期 $d$ 步、执行 $M$ 步平滑/RTC 接缝混合，供 50 Hz 控制线程无锁弹出。

### 3.2 训推一致性门禁（Parity Gate Pipeline）
1. **预处理核一致性**：Python 训练侧通过 `ert-py` 直接调用 Rust `ert-kernels` 预处理，像素 diff 严格为 `0`；
2. **逐层激活对账**：输入 32 帧真实机器人观测，分别抓取 Reference（PyTorch BF16）与编译/量化后引擎的每层输出，计算 `SNR (dB)`、`Cosine`、`MaxAbsDiff`；
3. **自动白名单回退**：任何 `SNR < 30 dB` 的层自动写入 `bf16_whitelist.json` 并重新编译该层为 BF16；
4. **RL 后训练同权重门禁**：对 GRPO/PPO Rollout 轨迹计算同权重下的 `ratio = exp(sum(dlogp))`，强制 `ratio ∈ [0.9, 1.15]`。

### 3.3 多服务共存与异构算力（Isaac ROS + GR00T 2 + ASR/TTS）
- **单卡治理**：Isaac ROS 节点通过 NITROS 同进程零拷贝接入 `ert-bus`；`ert-orchestrator` 为 P0（GR00T 2 + cuVSLAM）锁定 60% CUDA MPS SM 配额，把 2D 检测通过 `ert-trt-sys` 卸载至片上 DLA Core 0，将 ASR/TTS 绑定到隔离 CPU 核；
- **外挂副 NPU/GPU**：当主卡触顶时，将交互/理解域（ASR/TTS/7B 对话 VLM）物理迁至副 NPU/副板，跨板通过 Zenoh 仅传 `< 1 MB/s` 的结构化文本/6D 位姿消息。
