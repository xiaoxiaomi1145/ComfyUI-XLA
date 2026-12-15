<div align="center">

# ComfyUI-XLA

**Native TorchTPU (`torch_tpu`), PyTorch/XLA (`torch_xla`), & Multi-GPU/Multi-TPU Single-Image Parallelism for Latest ComfyUI**

**English** | [简体中文](README_zh.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiaoxiaomi1145/ComfyUI-XLA/blob/master/notebooks/comfyui_xla_colab.ipynb)

</div>

## Highlights & Optimizations

- **Dual TPU Backend Support (`TorchTPU` + Legacy `PyTorch/XLA`)**:
  - **TorchTPU (`torch_tpu`, recommended for PyTorch >= 2.11 & Google Colab TPUs)**: Native PyTorch `torch.device("tpu")` backend using stable `torch.accelerator` APIs, pre-`import torch` Tier-3 persistent compilation caching (`TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`), configurable eager modes (`strict` / `defer_and_fuse` / `debug`), `torch.compile(..., backend="tpu", dynamic=False)`, zero per-step host sync stalls, and automatic TPU detection.
  - **PyTorch/XLA (`torch_xla`, PyTorch 2.4–2.9)**: Full compatibility with legacy `xla` devices, persistent HLO cache, eager/compile modes, and GSPMD Tensor Parallel / Hybrid / FSDPv2 multi-TPU sharding.
- **Synced with latest upstream ComfyUI**: Compatible with modern ComfyUI features, nodes, `/system_stats`, multi-device APIs, and `comfy/model_management.py`.
- **Multi-GPU & Multi-TPU Single-Image Parallel Generation**:
  - **Multi-TPU (XLA GSPMD Tensor Parallel / Hybrid / FSDPv2)**: Automatically builds an optimal 2D mesh (`--xla-spmd-mode auto|tp|fsdp|hybrid`) and applies Megatron-style column/row Tensor Parallel sharding (`xs.mark_sharding`) across large `Linear`/`Conv` weights so **all TPU chips compute a single image simultaneously** with exact math and zero seams.
  - **Multi-GPU & Multi-XLA (`--parallel-devices`)**: Automatically parallelizes single-image sampling across multiple GPUs (CUDA/ROCm/XPU/NPU) or non-SPMD XLA devices via **CFG Parallelism** (splitting positive/negative branches) + **Overlapped Spatial Strip Parallelism** (`--parallel-mode auto|cfg|spatial`, `--parallel-spatial-start-percent`) when extra devices remain idle, with smooth feathered blending and synchronized cross-device transfers.
- **Reduced Recompilations & Eliminated Wasted Compute Overhead**:
  - Evaluates empty-latent checks (`count_nonzero`) on CPU before moving latents to TPU/XLA and keeps `Latent2RGB` preview projection on CPU.
  - Uses async non-blocking step dispatch on TorchTPU (no forced per-step syncs) and deduplicated `step_sync()` on PyTorch/XLA, plus TTL-cached memory queries.
  - Reports `mem_free_torch = 0` for TPU/XLA to prevent spurious `soft_empty_cache()` stalls on every `free_memory()` call, short-circuits empty `reset_cast_buffers()`, keeps fitting models resident in HBM, and skips CUDA-only machinery (`DynamicVRAM`/`comfy-aimdo`, `cudaMallocAsync`, pinned memory, async CUDA streams, CUDA `SDPAParams`).
  - Enables native PyTorch SDPA attention and `bfloat16` text encoders on TPU/XLA by default.
- **Zero-Overhead Non-TPU/XLA Mode**: Backend imports live lazily in `comfy/xla.py`; GPU/CPU users do not need `torch_tpu` or `torch_xla` installed.

## Usage

### Google Colab TPU & Cloud TPU (TorchTPU — PyTorch >= 2.11)

```bash
# Auto-selects TorchTPU when installed (or legacy torch_xla otherwise); --tpu and --xla are equivalent
python3 main.py --tpu

# Optimized eager mode (fuses eager ops for ~30-50% speedup with fast startup)
python3 main.py --tpu --tpu-eager-mode defer_and_fuse

# Compile diffusion models with torch.compile(backend="tpu", dynamic=False) + persistent Tier-3 cache
python3 main.py --tpu --xla-compile-model --xla-cache-dir /path/to/tpu_cache
```

> On environments with `torch_tpu` preinstalled (such as Google Colab TPU v5e-1) and no CUDA/XPU/NPU GPU, `python3 main.py` also auto-detects TorchTPU automatically unless `--cpu` is passed.

### Single-Image Multi-TPU Parallelism (PyTorch/XLA SPMD)

```bash
# Auto mode: Tensor Parallel (1xN) on 2–4 chips, Hybrid (2 x N/2) on 8+ chips
python3 main.py --xla-spmd

# Force pure Tensor Parallel across all TPU chips for single-image (batch=1 / CFG=1) speed
python3 main.py --xla-spmd --xla-spmd-mode tp

# Force FSDPv2 weight sharding for very large models
python3 main.py --xla-spmd --xla-spmd-mode fsdp

# Enable compiled diffusion model forward pass to further reduce tracing overhead
python3 main.py --xla-spmd --xla-compile-model
```

### Single-Image Multi-GPU / Multi-XLA Parallelism

```bash
# Automatically use all visible GPUs to compute a single image in parallel (CFG + Spatial auto)
python3 main.py --parallel-devices

# Use 2–4 GPUs with explicit spatial half/strip splitting, 8-latent-pixel overlap, and 20% full-frame warmup
python3 main.py --parallel-devices 2 --parallel-mode spatial --parallel-spatial-overlap 8 --parallel-spatial-start-percent 0.2

# CFG-only exact split (no spatial tiling) across 2 GPUs
python3 main.py --parallel-devices 2 --parallel-mode cfg

# Non-SPMD multi-XLA devices in parallel
python3 main.py --xla --parallel-devices
```

You can also configure per-workflow parallel mode, overlap, and spatial start percent directly in the ComfyUI node graph via the **MultiGPU CFG Split** (`MultiGPU_WorkUnits`) node.

### CLI Options Reference

| Flag | Alias | Description |
| :--- | :--- | :--- |
| `--tpu` | `--xla` | Enable TPU/XLA backend (auto-selects TorchTPU `torch_tpu` or legacy PyTorch/XLA `torch_xla`). |
| `--xla-backend BACKEND` | — | Backend selection: `auto` (default, prefers TorchTPU), `torch_tpu`, or `torch_xla`. |
| `--tpu-eager-mode MODE` | — | TorchTPU eager mode (configured before `import torch`): `strict` (default), `defer_and_fuse`, or `debug`. |
| `--xla-spmd` | `--xla_spmd` | Enable multi-TPU PyTorch/XLA SPMD single-image parallelism. |
| `--xla-spmd-mode MODE` | — | SPMD parallel strategy: `auto` (default), `tp`, `fsdp`, or `hybrid`. |
| `--xla-compile-model` | `--xla_compile_model` | Compile diffusion models (`torch.compile(backend="tpu", dynamic=False)` on TorchTPU, or `torch_xla.compile`/`openxla` on PyTorch/XLA). |
| `--xla-eager` | `--xla_eager` | Enable experimental PyTorch/XLA eager mode (requires `--xla`/`--tpu` or `--xla-spmd`). |
| `--xla-eager-compile` | `--xla_eager_compile` | Enable PyTorch/XLA eager mode + model compilation (implies `--xla-eager` + `--xla-compile-model`). |
| `--xla-cache-dir PATH` | — | Persistent compilation cache directory (Tier-3 PJRT cache on TorchTPU, HLO cache on PyTorch/XLA; pass `none` to disable). |
| `--xla-spmd-memory-fraction F` | — | Override usable HBM fraction `(0..1]` in SPMD mode (auto-inferred by TPU chip type if omitted). |
| `--xla-memory-limit GB` | — | Explicitly set reported TPU/XLA device memory limit in GB. |
| `--parallel-devices [N]` | — | Auto-parallelize single-image generation across up to `N` GPUs or XLA devices (`0` or omitted = all devices). |
| `--parallel-mode MODE` | — | Multi-device single-image strategy: `auto` (default), `cfg`, or `spatial`. |
| `--parallel-spatial-overlap PX` | — | Latent-space overlap border width for spatial strip blending (default: `8`). |
| `--parallel-spatial-start-percent R` | — | Initial fraction of steps (`0.0..1.0`, default `0.2`) run full-frame for global composition coherence before spatial splitting (`0.0` splits from step 0). |
| `--supports-fp8-compute` | — | Opt in to FP8 compute on FP8-capable hardware (e.g., TPU v5p/v6e or H100). |

## Requirements & Installation

First install the ComfyUI dependencies:

```bash
pip install -r requirements.txt
```

### Cloud TPU / Colab TPU (Recommended: TorchTPU for PyTorch >= 2.11)

Google Colab TPU runtimes ship with `torch+cpu` + `torch_tpu` + `libtpu` preinstalled. On a standalone Cloud TPU VM:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch_tpu
```

### Legacy Cloud TPU (PyTorch/XLA 2.4 – 2.9)

```bash
# Example for PyTorch/XLA 2.8 (check https://github.com/pytorch/xla/releases for matching wheels)
pip install torch~=2.8.0 'torch_xla[tpu]~=2.8.0' -f https://storage.googleapis.com/libtpu-releases/index.html
```

### Optional: TPU Memory Monitoring (`tpu-info`)

For HBM diagnostics and fallback reporting on Cloud TPUs, install [tpu-info](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/tree/main/tpu_info):

```bash
pip install tpu-info
watch -n0 tpu-info
```

> `tpu-info` is optional. TorchTPU queries HBM directly via `torch.accelerator.get_memory_info`, and legacy PyTorch/XLA falls back cleanly to `xm.get_memory_info`, `--xla-memory-limit`, or host RAM.

## Roadmap

- [x] Bare Minimum TPUs/XLA devices support
- [x] Native TorchTPU (`torch_tpu`, PyTorch 2.11+ / Google Colab TPU) support
- [x] Install & Requirements Docs
- [x] Persistent TPU/XLA Compilation Cache (`--xla-cache-dir`)
- [x] SPMD/FSDPv2 & Multi-TPU Tensor Parallelism (`--xla-spmd`, `--xla-spmd-mode`)
- [x] Multi-GPU & Multi-TPU Single-Image Parallel Generation (`--parallel-devices`, `--parallel-mode`)
- [x] Eager & Eager+Compile modes (`--tpu-eager-mode`, `--xla-eager`, `--xla-eager-compile`, `--xla-compile-model`)
- [x] Port to latest ComfyUI & enhanced device/precision/attention compatibility
- [x] Further XLA kernel & graph-compilation optimizations for ComfyUI workflows
