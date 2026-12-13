<div align="center">

# ComfyUI-XLA

**面向最新版 ComfyUI 的多 GPU / 多 TPU 单图并行计算与 PyTorch/XLA 优化适配**

[English](README.md) | **简体中文**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiaoxiaomi1145/ComfyUI-XLA/blob/master/notebooks/comfyui_xla_colab.ipynb)

</div>

## 核心特性与优化

- **同步最新上游 ComfyUI**：完整适配最新版 ComfyUI 架构、节点系统、`/system_stats`、多设备管理接口及 `comfy/model_management.py`。
- **多 GPU / 多 TPU 同时计算单张图**：
  - **多 TPU 单图并行（XLA GSPMD 张量并行 / 混合并行 / FSDPv2）**：启动 `--xla-spmd` 时自动构建最优 2D Mesh（`--xla-spmd-mode auto|tp|fsdp|hybrid`），对 `Linear`/`Conv` 权重自动应用 Megatron 风格列/行张量并行切分（`xs.mark_sharding`），让**所有 TPU 芯片同时计算同一张图像**，数学等价且无拼缝。
  - **多 GPU / 多 XLA 单图并行（`--parallel-devices`）**：支持在多张 GPU（CUDA/ROCm/XPU/NPU）或多个非 SPMD XLA 设备上自动并行计算同一张图：优先进行 **CFG 并行**（正/负提示词分支分布到不同设备），当设备数多于条件分支数时（例如 Flux 等 `CFG=1` 模型，或 4/8 卡生成单张大图），自动或显式启用**重叠空间分条并行**（`--parallel-mode auto|cfg|spatial`）并进行平滑羽化融合，同时修正了跨设备异步传输同步。
- **大幅减少生图时的无用 XLA 重复编译**：
  - 将初始潜空间非零检查（`count_nonzero`）提前至 CPU 执行，消除每次生图前触发的一次性垃圾 HLO 图编译。
  - 将 `Latent2RGB` 实时预览投影移至 CPU 执行，避免预览算子污染或拆散扩散主干 HLO 图。
  - 去重每步 `step_sync()` 同步点，避免单步被拆分成多个碎片图；默认关闭昂贵的 IR/HLO 调试栈信息（`XLA_IR_DEBUG=0`、`XLA_HLO_DEBUG=0`）；默认启用持久化 HLO 编译缓存（`--xla-cache-dir`），并提供 `--xla-compile-model` 减少逐帧 Python 追踪。
  - 对 XLA / `tpu-info` 显存查询增加短时 TTL 缓存，防止采样过程中 HBM 瞬时波动导致批大小（batch size）中途切换而触发重编译。
- **去除无用算力调配，减少无效算力与停顿占用**：
  - 修复 XLA 下 `get_free_memory` 的 `mem_free_torch` 返回值，消除每次 `free_memory()` 都误触发 `soft_empty_cache()` 全设备阻塞同步与 Python GC 的严重卡顿。
  - 在 XLA 模式下对空缓冲区的 `reset_cast_buffers()` 直接短路跳过，避免推理结束后重复全设备同步。
  - 在模型能够完整放入 HBM 时保持常驻，避免 `NORMAL_VRAM` 下逐层 CPU↔XLA 权重来回搬运造成的算力浪费与图缓存失效。
  - 在 XLA 模式下自动跳过 CUDA 专用机制（`DynamicVRAM`/`comfy-aimdo`、`cudaMallocAsync`、Pinned Memory、CUDA 异步流、CUDA `SDPAParams` 以及非 CUDA 工作线程上的 `malloc_graph` 清理）。
  - 默认在 XLA 上启用原生 PyTorch SDPA 注意力与 `bfloat16` 文本编码器，避免回退到慢速分块注意力或 CPU 文本编码。
- **非 XLA 环境零开销**：所有 `torch_xla` 导入均延迟封装在 `comfy/xla.py` 中，普通 GPU/CPU 用户无需安装 `torch_xla`。

## 快速使用

### 1. 多 TPU 单图并行（推荐：XLA SPMD）

```bash
# 自动模式：2–4 芯使用纯张量并行 (1xN)，8 芯及以上使用混合并行 (2 x N/2)
python3 main.py --xla-spmd

# 强制纯张量并行（单图 batch=1 / CFG=1 时将算力铺满全部 TPU 芯片）
python3 main.py --xla-spmd --xla-spmd-mode tp

# 强制 FSDPv2 权重分片（适合超大模型显存受限场景）
python3 main.py --xla-spmd --xla-spmd-mode fsdp

# 开启扩散模型编译，进一步减少每步追踪开销
python3 main.py --xla-spmd --xla-compile-model
```

### 2. 多 GPU / 多 XLA 单图并行

```bash
# 自动调用全部可见 GPU 并行计算同一张图（auto：优先 CFG 并行，空闲卡自动参与空间分条并行）
python3 main.py --parallel-devices

# 指定使用 4 张 GPU，显式开启 CFG + 空间分条单图并行（潜空间重叠宽度 8，对应像素 64px）
python3 main.py --parallel-devices 4 --parallel-mode spatial --parallel-spatial-overlap 8

# 仅使用精确 CFG 并行（不做空间切分），适合 2 张 GPU
python3 main.py --parallel-devices 2 --parallel-mode cfg

# 非 SPMD 模式下多 XLA 设备并行
python3 main.py --xla --parallel-devices
```

也可以在 ComfyUI 工作流节点中直接使用 **MultiGPU CFG Split**（`MultiGPU_WorkUnits`）节点，按工作流单独配置 `parallel_mode`（`auto` / `cfg` / `spatial`）与 `spatial_overlap`。

### 3. 单设备 XLA 与 Eager 模式

```bash
# 单设备 XLA 标准模式
python3 main.py --xla

# 实验性 Eager 模式（适合调试或频繁变化分辨率的场景）
python3 main.py --xla --xla-eager

# Eager + 扩散模型编译模式
python3 main.py --xla --xla-eager-compile
```

### 启动参数一览

| 参数 | 兼容别名 | 说明 |
| :--- | :--- | :--- |
| `--xla` | — | 启用 PyTorch/XLA 设备后端。 |
| `--xla-spmd` | `--xla_spmd` | 启用多 TPU XLA SPMD 单图并行模式。 |
| `--xla-spmd-mode MODE` | — | SPMD 并行策略：`auto`（默认）、`tp`（张量并行）、`fsdp`（FSDPv2）、`hybrid`（2D 混合并行）。 |
| `--xla-compile-model` | `--xla_compile_model` | 使用 `torch_xla.compile` / `openxla` 编译扩散模型，减少逐帧追踪和重复编译。 |
| `--xla-eager` | `--xla_eager` | 启用实验性 XLA Eager 模式（需配合 `--xla` 或 `--xla-spmd`）。 |
| `--xla-eager-compile` | `--xla_eager_compile` | 启用 Eager 模式并编译扩散模型（自动开启 `--xla-eager` 与 `--xla-compile-model`）。 |
| `--xla-cache-dir PATH` | — | 持久化 HLO 编译缓存目录（默认读取 `$XLA_CACHE_DIR` 或 `<temp>/comfyui_xla_cache`，传 `none` 可关闭）。 |
| `--xla-spmd-memory-fraction F` | — | 手动指定 SPMD 模式可用 HBM 比例 `(0..1]`（默认按 TPU 芯片代际自动推断）。 |
| `--xla-memory-limit GB` | — | 手动指定 XLA 设备显存上限（单位 GB）。 |
| `--parallel-devices [N]` | — | 自动启用多 GPU / 多 XLA 单图并行，最多使用 `N` 张设备（省略或填 `0` 表示全部可用设备）。 |
| `--parallel-mode MODE` | — | 多设备单图并行策略：`auto`（默认）、`cfg`（仅 CFG 分支并行）、`spatial`（单图左右/上下重叠半幅分条并行）。 |
| `--parallel-spatial-overlap PX` | — | 空间分条并行的潜空间重叠边缘宽度（默认 `8`）。 |
| `--parallel-spatial-start-percent R` | — | 前段全图布局预热步数比例（`0.0..1.0`，默认 `0.2`），先锁定全局构图再切分为左右/上下半幅并行；设为 `0.0` 则从第 0 步起直接切分。 |
| `--supports-fp8-compute` | — | 在支持原生 FP8 的硬件（如 TPU v5p/v6e、H100）上显式开启 FP8 计算。 |

## 环境安装

首先安装最新版 ComfyUI 基础依赖：

```bash
pip install -r requirements.txt
```

### Cloud TPU 安装

安装与你的 Python 和 TPU VM 匹配的 PyTorch 与 `torch_xla[tpu]`（支持 PyTorch/XLA 2.4 – 2.9+）：

```bash
# 以 PyTorch/XLA 2.8 为例（最新 wheel 请参考 https://github.com/pytorch/xla/releases）
pip install torch~=2.8.0 'torch_xla[tpu]~=2.8.0' -f https://storage.googleapis.com/libtpu-releases/index.html
```

### 可选：TPU 显存监控（`tpu-info`）

在 Cloud TPU 上使用 `--xla-spmd` 时，推荐安装 [tpu-info](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/tree/main/tpu_info) 获取精确 HBM 占用：

```bash
pip install tpu-info
watch -n0 tpu-info
```

> `tpu-info` 为可选依赖。若未安装或运行在非 TPU 后端，ComfyUI-XLA 会自动平滑回退到 `xm.get_memory_info`、CUDA 显存查询、`--xla-memory-limit` 或主机内存统计，不会导致启动失败。

## 路线图

- [x] 基础 TPU / XLA 设备支持
- [x] 安装与依赖文档（含中文文档）
- [x] 持久化 XLA HLO 图编译缓存（`--xla-cache-dir`）
- [x] SPMD / FSDPv2 与多 TPU 张量并行（`--xla-spmd`、`--xla-spmd-mode`）
- [x] 多 GPU / 多 TPU 单图并行生图（`--parallel-devices`、`--parallel-mode`）
- [x] Eager 与模型编译模式（`--xla-eager`、`--xla-eager-compile`、`--xla-compile-model`）
- [x] 移植至最新版 ComfyUI 并增强设备、精度与注意力适配性
- [x] 面向 ComfyUI 工作流的 XLA 编译优化与无用算力开销消除
