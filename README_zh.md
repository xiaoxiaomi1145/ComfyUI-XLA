<div align="center">

# ComfyUI-XLA

**面向最新版 ComfyUI 的原生 TorchTPU（`torch_tpu`）、PyTorch/XLA（`torch_xla`）与多 GPU / 多 TPU 单图并行计算适配**

[English](README.md) | **简体中文**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiaoxiaomi1145/ComfyUI-XLA/blob/master/notebooks/comfyui_xla_colab.ipynb)

</div>

## 核心特性与优化

- **原生支持双 TPU 后端（`TorchTPU` + 旧版 `PyTorch/XLA`）**：
  - **TorchTPU（`torch_tpu`，推荐用于 PyTorch >= 2.11 与 Google Colab TPU 镜像）**：完整支持原生 `torch.device("tpu")` 与稳定版 `torch.accelerator` 接口；在 `import torch` 之前自动配置 Tier-3 磁盘持久编译缓存（`TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`）与三种 Eager 模式（`strict` / `defer_and_fuse` / `debug`）；支持 `torch.compile(..., backend="tpu", dynamic=False)`，推理步间无强制阻塞同步，并支持无参数自动识别 TPU。
  - **PyTorch/XLA（`torch_xla`，兼容 PyTorch 2.4–2.9）**：保留完整 `xla` 设备支持、HLO 持久缓存、Eager/编译模式与 GSPMD 多芯张量并行 / 混合并行 / FSDPv2。
- **同步最新上游 ComfyUI**：完整适配最新版 ComfyUI 架构、节点系统、`/system_stats`、多设备管理接口及 `comfy/model_management.py`。
- **多 GPU / 多 TPU 同时计算单张图**：
  - **多 TPU 单图并行（XLA GSPMD 张量并行 / 混合并行 / FSDPv2）**：启动 `--xla-spmd` 时自动构建最优 2D Mesh（`--xla-spmd-mode auto|tp|fsdp|hybrid`），对 `Linear`/`Conv` 权重自动应用 Megatron 风格列/行张量并行切分（`xs.mark_sharding`），让**所有 TPU 芯片同时计算同一张图像**，数学等价且无拼缝。
  - **多 GPU / 多 XLA 单图并行（`--parallel-devices`）**：支持在多张 GPU（CUDA/ROCm/XPU/NPU）或多个非 SPMD XLA 设备上并行计算同一张图，支持 **CFG 并行** 与 **重叠空间半幅/分条并行**（`--parallel-mode auto|cfg|spatial`、`--parallel-spatial-start-percent` 前段全图构图预热 + 羽化融合）。
- **大幅减少无用重复编译与无效算力停顿**：
  - 将初始潜空间非零检查（`count_nonzero`）提前至 CPU 执行，并将 `Latent2RGB` 实时预览投影移至 CPU 执行。
  - TorchTPU 模式下步间异步流水下发（不强制每步阻塞同步）；PyTorch/XLA 模式下对 `step_sync()` 去重并默认关闭 IR/HLO 调试栈；显存查询采用短时 TTL 缓存。
  - 修复 TPU/XLA 下 `get_free_memory` 的 `mem_free_torch` 返回值，消除 `free_memory()` 误触发 `soft_empty_cache()` 阻塞与 GC 卡顿；对空缓冲区的 `reset_cast_buffers()` 直接短路跳过；在模型可完整放入 HBM 时保持常驻；自动跳过 CUDA 专用机制（`DynamicVRAM`/`comfy-aimdo`、`cudaMallocAsync`、Pinned Memory、CUDA 异步流、CUDA `SDPAParams`）。
  - 默认在 TPU/XLA 上启用原生 PyTorch SDPA 注意力与 `bfloat16` 文本编码器，并为不支持设备级 `torch.Generator` 的后端提供 CPU 随机数回退。
- **非 TPU/XLA 环境零开销**：后端导入均延迟封装在 `comfy/xla.py` 中，普通 GPU/CPU 用户无需安装 `torch_tpu` 或 `torch_xla`。

## 快速使用

### 1. Google Colab TPU 与 Cloud TPU（TorchTPU — PyTorch >= 2.11）

```bash
# 自动优先使用原生 TorchTPU（未安装时自动回退至 torch_xla）；--tpu 与 --xla 等价
python3 main.py --tpu

# 开启优化融合 Eager 模式（无需整图编译即可显著加速，启动快）
python3 main.py --tpu --tpu-eager-mode defer_and_fuse

# 开启 torch.compile(backend="tpu", dynamic=False) + Tier-3 持久化编译缓存
python3 main.py --tpu --xla-compile-model --xla-cache-dir /path/to/tpu_cache
```

> 在预装 `torch_tpu` 且无 CUDA/XPU/NPU 的环境（例如 Google Colab TPU v5e-1）中，直接运行 `python3 main.py` 也会自动启用 TorchTPU（除非显式传入 `--cpu`）。

### 2. 多 TPU 单图并行（PyTorch/XLA SPMD）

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

### 3. 多 GPU / 多 XLA 单图并行

```bash
# 自动调用全部可见 GPU 并行计算同一张图（auto：优先 CFG 并行，空闲卡自动参与空间分条并行）
python3 main.py --parallel-devices

# 双卡显式左右半幅单图并行（前 20% 步全图构图预热 + 8 潜像素平滑羽化重叠）
python3 main.py --parallel-devices 2 --parallel-mode spatial --parallel-spatial-overlap 8 --parallel-spatial-start-percent 0.2

# 仅使用精确 CFG 并行（不做空间切分），适合 2 张 GPU
python3 main.py --parallel-devices 2 --parallel-mode cfg

# 非 SPMD 模式下多 XLA 设备并行
python3 main.py --xla --parallel-devices
```

也可以在 ComfyUI 工作流节点中直接使用 **MultiGPU CFG Split**（`MultiGPU_WorkUnits`）节点，按工作流单独配置 `parallel_mode`、`spatial_overlap` 与 `spatial_start_percent`。

### 启动参数一览

| 参数 | 兼容别名 | 说明 |
| :--- | :--- | :--- |
| `--tpu` | `--xla` | 启用 TPU/XLA 后端（默认自动优先选择 TorchTPU `torch_tpu`，否则回退 `torch_xla`）。 |
| `--xla-backend BACKEND` | — | 手动指定后端：`auto`（默认）、`torch_tpu` 或 `torch_xla`。 |
| `--tpu-eager-mode MODE` | — | TorchTPU Eager 模式（在 `import torch` 前生效）：`strict`（默认）、`defer_and_fuse` 或 `debug`。 |
| `--xla-spmd` | `--xla_spmd` | 启用多 TPU PyTorch/XLA SPMD 单图并行模式。 |
| `--xla-spmd-mode MODE` | — | SPMD 并行策略：`auto`（默认）、`tp`、`fsdp`、`hybrid`。 |
| `--xla-compile-model` | `--xla_compile_model` | 编译扩散模型（TorchTPU 使用 `torch.compile(backend="tpu", dynamic=False)`，PyTorch/XLA 使用 `torch_xla.compile`/`openxla`）。 |
| `--xla-eager` | `--xla_eager` | 启用实验性 PyTorch/XLA Eager 模式（需配合 `--xla`/`--tpu` 或 `--xla-spmd`）。 |
| `--xla-eager-compile` | `--xla_eager_compile` | 启用 PyTorch/XLA Eager 模式并编译扩散模型。 |
| `--xla-cache-dir PATH` | — | 持久化编译缓存目录（TorchTPU 为 Tier-3 PJRT 缓存，PyTorch/XLA 为 HLO 缓存；传 `none` 可关闭）。 |
| `--xla-spmd-memory-fraction F` | — | 手动指定 SPMD 模式可用 HBM 比例 `(0..1]`（默认按 TPU 芯片代际自动推断）。 |
| `--xla-memory-limit GB` | — | 手动指定 TPU/XLA 设备显存上限（单位 GB）。 |
| `--parallel-devices [N]` | — | 自动启用多 GPU / 多 XLA 单图并行，最多使用 `N` 张设备（省略或填 `0` 表示全部可用设备）。 |
| `--parallel-mode MODE` | — | 多设备单图并行策略：`auto`（默认）、`cfg` 或 `spatial`。 |
| `--parallel-spatial-overlap PX` | — | 空间分条并行的潜空间重叠边缘宽度（默认 `8`）。 |
| `--parallel-spatial-start-percent R` | — | 前段全图布局预热步数比例（`0.0..1.0`，默认 `0.2`），先锁定全局构图再切分并行；设为 `0.0` 则从第 0 步起直接切分。 |
| `--supports-fp8-compute` | — | 在支持原生 FP8 的硬件（如 TPU v5p/v6e、H100）上显式开启 FP8 计算。 |

## 环境安装

首先安装最新版 ComfyUI 基础依赖：

```bash
pip install -r requirements.txt
```

### Cloud TPU / Google Colab TPU（推荐：TorchTPU，PyTorch >= 2.11）

Google Colab TPU 镜像已默认预装 `torch+cpu` + `torch_tpu` + `libtpu`。若在独立 Cloud TPU VM 上全新安装：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch_tpu
```

### 旧版 Cloud TPU（PyTorch/XLA 2.4 – 2.9）

```bash
# 以 PyTorch/XLA 2.8 为例（最新 wheel 请参考 https://github.com/pytorch/xla/releases）
pip install torch~=2.8.0 'torch_xla[tpu]~=2.8.0' -f https://storage.googleapis.com/libtpu-releases/index.html
```

### 可选：TPU 显存监控（`tpu-info`）

如需在终端实时查看 Cloud TPU HBM 占用，可安装 [tpu-info](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/tree/main/tpu_info)：

```bash
pip install tpu-info
watch -n0 tpu-info
```

> `tpu-info` 为可选依赖。TorchTPU 直接通过 `torch.accelerator.get_memory_info` 读取 HBM，旧版 PyTorch/XLA 也会自动回退到 `xm.get_memory_info`、`--xla-memory-limit` 或主机内存统计。

## 路线图

- [x] 基础 TPU / XLA 设备支持
- [x] 原生 TorchTPU（`torch_tpu`，PyTorch 2.11+ / Google Colab TPU）支持
- [x] 安装与依赖文档（含中文文档）
- [x] 持久化 TPU / XLA 编译缓存（`--xla-cache-dir`）
- [x] SPMD / FSDPv2 与多 TPU 张量并行（`--xla-spmd`、`--xla-spmd-mode`）
- [x] 多 GPU / 多 TPU 单图并行生图（`--parallel-devices`、`--parallel-mode`）
- [x] Eager 与模型编译模式（`--tpu-eager-mode`、`--xla-eager`、`--xla-eager-compile`、`--xla-compile-model`）
- [x] 移植至最新版 ComfyUI 并增强设备、精度与注意力适配性
- [x] 面向 ComfyUI 工作流的 XLA 编译优化与无用算力开销消除
