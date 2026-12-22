# EmbodiedRT

[English](README.md) | **简体中文**

> **Rust-First 通用具身智能确定性推理框架、运行时与优化器（VLA / WAM / GR00T / Motus 2.0）**

<p align="center">
  <img src="benchmarks/embodiedrt_v010_benchmark_cn.png" alt="EmbodiedRT v0.1.0 Jetson Thor 实测对比海报" width="760" />
</p>

**核心定位 —— 具身原生推理框架 / 运行时 / 优化器，而非重复造通用 GEMM 轮子：**
- **EmbodiedRT 是什么**：一个模型无关的通用**具身智能推理框架、确定性运行时与图/算子/精度优化器**（零拷贝视觉/触觉/KV/动作闭环编排、多服务 GPU+NPU 调度、50 Hz 异步 RTC 动作执行器与看门狗、训推一致性与 RL 门禁），内置最新开源 VLA（`SmolVLA`、`π0.5`、`OpenVLA-OFT`、`π0-FAST`）、世界动作模型 WAM（`Cosmos-Policy`、`Motubrain 2.0 Nano` / `Motus 2.0`、`DreamZero`）、NVIDIA `GR00T N1.7` 适配器，并为即将开源的 `GR00T 2` 预留 Day-1 接口。
- **EmbodiedRT 不是什么**：我们**不**从零重写通用图编译器或底层 GEMM 库去和 `TensorRT`、`cuBLAS`、`FlashInfer` 硬碰硬；相反，`EmbodiedRT` 将它们（以及 NVIDIA `cutile-rs` / `CubeCL`）作为**可插拔执行后端**，专注于它们均未提供的具身原生实时运行时层。

`EmbodiedRT` 旨在填补云端 LLM 推理引擎（`vLLM` / `SGLang`）、静态单图编译器（`TensorRT`）与 Python 研究栈（`LeRobot`）之间的生态空白。

---

## 为什么选择 EmbodiedRT？（五大核心优势）

1. **更快，且性能功耗比（Perf/Watt）领先 TensorRT `1.48×–1.88×`（`sm_110a` 真机实测）**
   - 在 **Jetson Thor（CUDA 13.2）** 上对比 NVIDIA TensorRT `10.16.2`（`FP16`）：`GR00T N1.7-3B` 快 **14%**（`25.35 vs 29.43 ms`，**1.88× Perf/W**）、`π0.5` 快 **1.41×**（`40.08 vs 56.34 ms`，**1.56× Perf/W**）、`SmolVLA` 追平反超（`12.74 vs 12.75 ms`，**1.48× Perf/W**），同时单次推理能耗降低 **33%–46%**（整板 `41–47 W` vs `53–70 W`），直接延长人形与移动机器人续航。
   - 无需 `40–66s` 离线引擎编译；5 个真实开源权重模型同精度 `BF16` 全部快于 PyTorch `2.11` 手动 `CUDAGraph`（而 `torch.compile` 在 Thor `sm_110a` 上直接崩溃）。
2. **真机级确定性（零 GIL、零 GC、零运行时分配）**
   - 纯 Rust 静态显存池 + 单流 `CudaGraphPool` + 50 Hz `MultiDofRtcQueue` + `300 ms` 看门狗三态机（`CloudEdgeNormal ↔ LocalFallback → SafeDampedStop`，边缘兜底 `ACT` 仅 **`0.41 ms` / `2440 Hz`**）。
   - 在 Jetson Thor 上与后台 `44,209` 次 P2 GPU GEMM 同机混部时，P0 `SmolVLA` 的 `p99` 抖动仅 **`+1.6%`**，0 丢帧，0 运行时分配。
3. **训推一致性与 RL 门禁是一等公民**
   - 图像预处理训推同核（零像素差），Norm / Softmax / RoPE / Flow ODE 状态强制 FP32 累加。
   - 内置自动化分层漂移审计（`SNR ≥ 30 dB`、`Cosine ≥ 0.999`）与 **GRPO/PPO 同权重 `KL < 1e-3` 门禁**（`ert-parity`、`ert-cli audit`、`ert-py`），在真机上线或 RL Rollout 前自动拦截精度掉点。
4. **一套纯 Rust 运行时覆盖全部 4 大具身范式**
   - 原生插件化支持 **Flow Action Expert**（`SmolVLA`、`GR00T N1.7`、`π0.5`）、**Video WAM**（`Cosmos-Policy-2B`、`Motubrain 2.0 Nano`、`DreamZero`、`GR00T 2` Day-1 预留）、**AR VLA**（`OpenVLA-OFT`、`π0-FAST`）与 **Edge 小模型**（`ACT`）。
5. **默认纯 Rust 零依赖，可插拔硬件加速栈**
   - 默认构建**零 CMake、零 C++、零 LLVM、零 Python**，在 macOS Apple Silicon 与 Linux 上离线即编即测。
   - 按需启用 `CubeCL`（Mac Metal）、`cudarc` + NVRTC + Blackwell `cublasLt` `FP8` / 原生 Group-32 **`MXFP8` (`VEC32_UE8M0`)**、可选 `--features tensorrt`（TensorRT 10 + Jetson DLA）及无 GIL 的 Python 接口（`ert-py`）。

---

## 工作区架构

```text
EmbodiedRT/
├── Cargo.toml                    # 纯 Rust 2024 Workspace（默认零 CMake！）
├── rfcs/0001-core-architecture.md
├── benchmarks/                   # Jetson Thor 实测总表、一键压测与功耗采集脚本
├── docker/                       # Jetson Thor (CUDA 13.2) 部署镜像
├── examples/                     # Python 6 行快速上手示例
└── crates/
    ├── ert-tensor/               # 静态显存池、单流 CudaGraphPool、cublasLt BF16/FP8/MXFP8
    ├── ert-kernels/              # 训推同核预处理、FP32 累加 Norm/RoPE/Attention/ReGLU、--features cutile
    ├── ert-kv/                   # PagedBlockTable、ZeroClonePrefixCache、FrozenKvWorkspace、RollingKvWindow
    ├── ert-parity/               # 分层 SNR/Cosine 门禁与 GRPO/PPO 同权重 RL KL 门禁
    ├── ert-bus/                  # 零拷贝 ShmCameraRing (DropOldest)、Zenoh/NITROS 描述符与跨芯片 <1MB/s 守卫
    ├── ert-trt-sys/              # 可选 --features tensorrt (TensorRT 10 enqueueV3 + Jetson DLA)
    ├── ert-realtime/             # 50 Hz MultiDofRtcQueue、H >= d + R + M 预算校验、300 ms 看门狗与 TelemetryRing
    ├── ert-orchestrator/         # P0–P2 优先级调度、CUDA MPS 配额与 DLA/NPU 异构排班
    ├── ert-paradigms/            # 4 大范式执行器与 8+ 开源模型适配器
    ├── ert-cli/                  # `embodiedrt` CLI (demo | audit | plan | soak | inspect)
    └── ert-py/                   # 无 GIL PyO3 Python 绑定（不参与默认纯 Rust workspace 构建）
```

---

## 快速开始（Mac / Linux 离线即跑，或直接拉取 Docker 镜像）

```bash
# 纯 Rust 原生运行（零 CMake / C++ / CUDA）
cargo test --workspace
cargo run -p ert-cli -- demo
cargo run -p ert-cli -- audit
cargo run -p ert-cli -- plan
cargo run -p ert-cli -- models
cargo run -p ert-cli -- resolve gr00t_n1_7 --override precision=nvfp4 --override boundary_bf16=2
cargo run -p ert-cli -- soak 200

# 或直接从 GHCR 拉取预构建多架构镜像（amd64 & arm64）
docker run --rm ghcr.io/wikieden/embodiedrt:0.2.0 demo
docker run --rm ghcr.io/wikieden/embodiedrt:0.2.0 audit
```

### Jetson Thor 容器（ARM64，CUDA 13.2）

在 Jetson Thor（Linux ARM64）上，使用兼容 CUDA 13.2 的 JetPack / 驱动，并在 Docker 中配置 NVIDIA 容器运行时。Thor 专用标签是 `0.2.0-thor-cuda13.2`。上面的 `0.2.0` 仅用于 CPU（amd64/arm64），`0.2.0-cuda13.2` 仅支持 x86-64。

```bash
img=ghcr.io/wikieden/embodiedrt:0.2.0-thor-cuda13.2
docker pull "$img"
docker run --rm --network none --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  --entrypoint /usr/local/libexec/embodiedrt-cuda-smoke "$img" \
  cuda_arena_alignment_and_graph_capture_replay --nocapture
```

预期输出 `1 passed`。测试覆盖 CUDA Graph 回放和 cuBLASLt，不会向机器人下发动作。默认 `demo` 只跑 CPU，不能验证 GPU。镜像不内含模型权重。

---

## Jetson Thor（`sm_110a`, CUDA 13.2）真实开源权重实测总表

所有数据均在 **NVIDIA Jetson Thor**（`aarch64`, CUDA `13.2`, 120W）上使用**真实开源权重**实测采集，功耗与资源占用由 `tegrastats` + `nvidia-smi` 实时采样，**不同引擎的数值精度均已显式标注**：

### 1. 延迟与训推精度对比

| 模型（真实开源权重） | **EmbodiedRT 纯 Rust（过门禁最优）** | **EmbodiedRT 纯 Rust (`BF16`)** | **NVIDIA TensorRT `10.16.2` (`FP16`)** | **PyTorch `2.11` CUDAGraph (`BF16`)** | **PyTorch `2.11` Eager (`BF16`)** | **单次能耗（对比 TRT）** |
|---|---|---|---|---|---|---|
| **SmolVLA 16L** (`lerobot/smolvla_base`, `H=50, ode=10`) | **`12.74 ms`** (`FP8-Mixed`, SNR `30.01 dB`) | **`18.48 ms`** (SNR `55.34 dB`) | `12.75 ms` (编译 39s) | `21.86 ms` | `40.00 ms` | **`524 mJ`** vs `778 mJ` (**-33%**) |
| **GR00T N1.7-3B 32L DiT** (`nvidia/GR00T-N1.7-3B`, `H=40, ode=4`) | **`25.35 ms`** / `p99 25.81 ms` (`FP8-E4M3`, SNR `38.27 dB`) | **`34.09 ms`** (SNR `58.10 dB`) | `29.43 ms` (编译 66s) | `35.05 ms` | `50.22 ms` | **`1,115 mJ`** vs `2,066 mJ` (**-46%**) |
| **π0.5 18L Gemma-300M** (`lerobot/pi05_base`, `H=50, ode=10`) | **`40.08 ms`** (`BF16`, SNR `37.54 dB`) | **`40.08 ms`** (SNR `37.54 dB`) | `56.34 ms` (编译 44s) | `45.17 ms` | `61.48 ms` | **`1,884 mJ`** vs `2,969 mJ` (**-37%**) |
| **Cosmos-Policy 28L DiT** (`Cosmos-Policy-LIBERO-Predict2-2B`, `ode=5`) | **`54.47 ms`** (`FP8-Mixed`, SNR `30.00 dB`, `18.4 Hz`) | **`79.78 ms`** (SNR `47.93 dB`) | — | `90.69 ms` | `91.55 ms` | `3,236 mJ` (`59.4 W`) |
| **Motubrain 2.0 Nano 26L** (`Motubrain2.0-Nano-Base`, `streams.1`, `ode=5`) | **`73.05 ms`** (`MXFP8-VEC32`, Cos `0.9990`, `13.7 Hz`) | **`87.67 ms`** (SNR `43.01 dB`) | — | `93.17 ms` | `95.53 ms` | `4,595 mJ` (`62.9 W`) |

### 2. CPU / GPU / 统一内存 / 功耗与性能功耗比（`tegrastats` + `nvidia-smi`，空载 `VIN ≈ 20.1 W`）

**性能功耗比 `Perf / Watt (Hz/W)`** = `(1000 / p50_ms) / 整板功耗 VIN(W)`（每瓦支撑的控制频率，越高越好）。

| 引擎与模型 | 精度 | CPU 均值 (单核峰值) | GPU 利用率 | 统一内存 Δ (`v0.2` 流式加载) | `VDD_GPU` | 整板 `VIN` | 单次能耗 | **性能功耗比 (`Hz/W`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **EmbodiedRT SmolVLA 16L** | `FP8-Mixed` | `2.5%` (`56%`) | `56.4%` | **`+518 MB`** (`-2.7×`) | **`15.4 W`** | **`41.6 W`** | **`530 mJ`** (`-32%`) | **`1.89 Hz/W`** (**1.47×**) |
| **TensorRT 10.16.2 SmolVLA 16L** | `FP16` | `1.4%` (`53%`) | `95.7%` | `+225 MB` | `24.4 W` | `61.0 W` | `778 mJ` | `1.29 Hz/W` |
| **EmbodiedRT GR00T N1.7 32L** | `FP8-E4M3` | `4.8%` (`100%`) | `49.7%` | **`+477 MB`** (`-14.7×`，比 TRT 小 `2.6×`) | **`10.6 W`** | **`39.3 W`** | **`996 mJ`** (`-52%`) | **`1.00 Hz/W`** (**2.08×**) |
| **TensorRT 10.16.2 GR00T N1.7 32L** | `FP16` | `2.7%` (`100%`) | `86.4%` | `+1,243 MB` | `28.1 W` | `70.2 W` | `2,066 mJ` | `0.48 Hz/W` |
| **EmbodiedRT π0.5 18L** | `BF16` | `4.3%` (`100%`) | `61.0%` | **`+662 MB`** (`-3.4×`) | **`14.0 W`** | **`48.7 W`** | **`1,952 mJ`** (`-34%`) | **`0.51 Hz/W`** (**1.50×**) |
| **TensorRT 10.16.2 π0.5 18L** | `FP16` | `1.3%` (`46%`) | `89.4%` | `+235 MB` | `21.3 W` | `52.7 W` | `2,969 mJ` | `0.34 Hz/W` |
| **PyTorch 2.11 π0.5 18L** | `BF16` Eager | `10.0%` (`100%`) | **`3.3%`** | `+2,787 MB` | `6.6 W` | `29.4 W` | `1,808 mJ` (GPU 饥饿) | `0.55 Hz/W` (未达 20 Hz) |
| **EmbodiedRT Cosmos-Policy 28L** | `FP8-Mixed` | `4.0%` (`100%`) | `85.9%` | **`+471 MB`** (`-8.5×`) | `17.2 W` | `55.3 W` | `3,012 mJ` | **`0.33 Hz/W`** |
| **EmbodiedRT Motubrain 2.0 Nano 26L** | `MXFP8-Mix` | `3.7%` (`100%`) | `88.1%` | **`+511 MB`** (`-31.5×`) | `18.9 W` | `64.4 W` | `4,911 mJ` | **`0.20 Hz/W`** |

> - **`v0.2.0` 流式 `SafetensorsArchive`**：5 个真实模型稳态统一内存 Δ 全部暴降 **2.7×–31.5×**（`GR00T N1.7` 仅 `+477 MB`，**比 TensorRT 还小 2.6×**，性能功耗比升至 **`1.00 Hz/W`**，领先 TensorRT **2.08×**；`Motubrain 2.0 Nano` 从 `+16,073 MB` 降至 `+511 MB`）。
> - **`v0.2.0` 原生 Blackwell 4-Bit `NVFP4`（`VEC16_UE4M3`）**：已在 `thor57` `cublasLt`（`CUDA_R_4F_E2M1`）实测打通，128 次大矩阵 GEMM 较 `BF16` 提速 **`2.25×`**（`1.00 ms` vs `2.25 ms`）。
> - `torch.compile` 在 Jetson Thor Blackwell `sm_110a` 上对 5 个模型均报错崩溃。
### 3. EmbodiedRT Async RTC vs. Hugging Face LeRobot Async（`PolicyServer ↔ RobotClient`，`thor57` 同机实测）

| 维度 | **EmbodiedRT 纯 Rust Async RTC** | **LeRobot Async（`PolicyServer ↔ RobotClient`）** | 差异与收益 |
|---|---|---|---|
| **同机传输 + 图像预处理**（`480×640→224×224`） | **`0.05 ms`**（`p99 0.06 ms`，零拷贝 `ShmCameraRing` + NVRTC GPU 融合核） | `2.01 ms`（`p99 2.90 ms`，本机 TCP/pickle + PyTorch CPU resize/H2D） | **快 38×**，零序列化拷贝 |
| **`SmolVLA 16L` 异步单步 RTT** | **`12.79 ms`**（`FP8-Mixed`）/ **`18.53 ms`**（`BF16`） | `~42.0 ms`（`BF16` PyTorch Eager + 2.01 ms RPC/预处理） | **快 3.28×**（`FP8-Mixed`）/ **2.27×**（`BF16`） |
| **`π0.5 18L` 异步单步 RTT** | **`40.13 ms`**（`BF16`, SNR `37.54 dB`） | `~63.5 ms`（`BF16` PyTorch Eager + 2.01 ms RPC/预处理） | **快 1.58×**（同精度 `BF16`） |
| **控制循环运行时** | 纯 Rust，零 GIL/GC/运行时分配（混部 `p99` 抖动 `+1.6%`） | Python `threading.Thread` + `Queue`（GIL/GC 抖动，`π0.5` GPU 利用率仅 `3.3%`） | 真机 50 Hz 确定性 |
| **超时兜底与视野安全** | 形式化 `H >= d + R + M` + `300 ms` 看门狗（`0.41 ms ACT` 本地兜底 → 阻尼急停） | 仅队列长度阈值（`chunk_size_threshold`），无本地兜底策略与急停 FSM | 断链/超时安全降级 |
| **训推与 RL 门禁** | 共享 GPU 预处理核 + `SNR ≥ 30 dB` + GRPO/PPO `KL < 1e-3` 门禁 | 无内置门禁 | 自动拦截掉点 |

> - **多服务 50 Hz 混部**：P0 `SmolVLA` 与后台 `44,209` 次 P2 GPU GEMM 并发执行，`p99` 抖动仅 **`+1.6%`**，0 丢帧，0 运行时分配；`ACT` 边缘兜底仅 **`0.41 ms` (`2440 Hz`)**。
> - 完整瓶颈根因分析、GRPO/PPO RL 门禁数据与复现脚本见 [benchmarks/README.md](benchmarks/README.md)。

---

## 文档与工程规范

- **产品需求文档（PRD）**：[docs/PRD.md](docs/PRD.md)
- **系统架构设计**：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **分 Crate 工程 Spec**：[docs/spec/README.md](docs/spec/README.md)
- **里程碑路线图（Phase 0 → Phase 3）**：[docs/ROADMAP.md](docs/ROADMAP.md)
- **核心架构 RFC**：[rfcs/0001-core-architecture.md](rfcs/0001-core-architecture.md)
- **发布日志**：[CHANGELOG.md](CHANGELOG.md)

---

## 当前状态（`v0.2.1` — Phase 0 → Phase 3 + 流式权重、Blackwell `NVFP4` 与多模型 `ModelRegistry`）

- **Phase 0–3（`v0.1.0`，已完成）**：纯 Rust 零依赖工作区、`CubeCL` Metal + `cudarc` NVRTC 后端、`CudaGraphPool`、Blackwell 原生 `FP8` 与 Group-32 `MXFP8`、可选 `ert-trt-sys`（TensorRT 10 + DLA）、`ert-bus` 零拷贝 SHM 环、GRPO/PPO RL KL 门禁，以及真权重 `SmolVLA`、`GR00T N1.7-3B`、`π0.5`、`Cosmos-Policy-2B`、`Motubrain 2.0 Nano`、AR VLA（`OpenVLA-OFT`、`π0-FAST`）、`ACT` 边缘兜底（`0.41 ms`）、`DreamZero` 与 Thor 50 Hz 混部压测。
- **`v0.2.0`（已完成）**：
  - **流式 `SafetensorsArchive`（`ert-paradigms`）**：零依赖流式 Header 解析 + 按 tensor seek/read 直传，统一内存 Δ 降低 **2.7×–31.5×**（`GR00T N1.7` `+477 MB`，比 TensorRT 小 `2.6×`，性能功耗比达 `2.08×`；`Motubrain 2.0 Nano` `+16.1 GB → +511 MB`）。
  - **原生 Blackwell 4-Bit `NVFP4`（`ert-tensor`）**：打通硬件 `CUDA_R_4F_E2M1` + `VEC16_UE4M3` 128×4 swizzled 块缩放 GEMM，`thor57` 实测较 `BF16` 快 **`2.25×`**。
  - **边界层保护 `MXFP8-Mixed`（`Motubrain 2.0 Nano`）**：首尾各 2 个 MoT Action Expert 块保 `BF16`（`76.26 ms`，`Cos 0.9992`，`SNR 28.01 dB`）。
- **`v0.2.1`（已完成）**：
  - **对标 vLLM/SGLang 的多模型 `ModelRegistry` 与声明式配置体系（`ert-paradigms`）**：零依赖 `config.json` 自动解析与 10 大具身架构注册（支持外部插件 `register()`）、运行时 `--override key=val` 覆盖（`ConfigOverrides`）、按前缀逐层生效的 `QuantPolicy`（`BF16`/`FP8`/`MXFP8`/`NVFP4` + 首尾层保护 + 排除列表）、`WeightMap`（前缀重命名 + `packed_modules` 融合映射）以及 `embodiedrt models` / `embodiedrt resolve` 命令。

---

## 后续演进计划（Post-v0.2.0）

- **`v0.2.x` · 全模型 `NVFP4` 量化适配器与自动化 `MXFP8` 敏感度调优**
  - 将 `linear_nvfp4_vec16` 端到端接入 `GR00T N1.7-3B`（目标 `< 18 ms`）与 `Cosmos-Policy-2B`（目标 `< 35 ms`），并结合边界层 `BF16` 保护守住 `SNR ≥ 30 dB`。
  - 自动化逐层 `MXFP8`/`NVFP4` 敏感度搜索，进一步优化 `π0.5` 与 `Motubrain 2.0 Nano`。
- **`v0.3` · `GR00T 2` Day-1 真权重、真机 Zenoh/NITROS 闭环与硬件示例**
  - **NVIDIA `GR00T 2` Day-1 接入**：官方权重开源当天直接通过 `Groot2Adapter` 绑定并发布 Thor 真机性能与精度报告。
  - **真机通信与硬件示例**：端到端 `zenoh` SHM + Isaac ROS NITROS 零拷贝相机/关节接入，提供 LeRobot SO-100/101、ALOHA、Astribot S1、Unitree G1 真机闭环示例。
  - **AR 与 14B WAM 真权重评测**：补齐 `OpenVLA-OFT`、`π0-FAST`（投机解码）与 `DreamZero`（14B Wan-DiT）真权重实测。
- **`v1.0` · 生产级分发与持续真机硬件 CI**
  - 发布 `crates.io` 包与 `pip install embodiedrt` 预编译轮子（Jetson Thor `aarch64` / `x86_64` CUDA / macOS Apple Silicon）。
  - 建立 Jetson Thor + Apple Silicon 真机持续回归门禁 CI，每个 PR 自动卡口 `p99`、`SNR ≥ 30 dB`、GRPO/PPO `KL < 1e-3` 与 `Perf/Watt`。

### 远期展望

AMD Radeon 的 Linux GPU 推理与 Mac M 系列的原生 Metal 端到端推理属于[远期目标](docs/ROADMAP.md#long-term-outlook)，不列入近期版本；未承诺版本或日期。
