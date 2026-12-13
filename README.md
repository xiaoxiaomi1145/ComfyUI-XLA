<div align="center">

# ComfyUI-XLA

**Multi-GPU / Multi-TPU Single-Image Parallelism & PyTorch/XLA Support for Latest ComfyUI**

**English** | [简体中文](README_zh.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiaoxiaomi1145/ComfyUI-XLA/blob/master/notebooks/comfyui_xla_colab.ipynb)

</div>

## Highlights & Optimizations

- **Synced with latest upstream ComfyUI**: Compatible with modern ComfyUI features, nodes, `/system_stats`, multi-device APIs, and `comfy/model_management.py`.
- **Multi-GPU & Multi-TPU Single-Image Parallel Generation**:
  - **Multi-TPU (GSPMD Tensor Parallel / Hybrid / FSDPv2)**: Automatically builds an optimal 2D mesh (`--xla-spmd-mode auto|tp|fsdp|hybrid`) and applies Megatron-style column/row Tensor Parallel sharding (`xs.mark_sharding`) across large `Linear`/`Conv` weights so **all TPU chips compute a single image simultaneously** with exact math and zero seams.
  - **Multi-GPU & Multi-XLA (`--parallel-devices`)**: Automatically parallelizes single-image sampling across multiple GPUs (CUDA/ROCm/XPU/NPU) or non-SPMD XLA devices via **CFG Parallelism** (splitting positive/negative branches) + **Overlapped Spatial Strip Parallelism** (`--parallel-mode auto|cfg|spatial`) when extra devices remain idle (such as CFG=1 models like Flux or 4–8 GPU setups), with smooth feathered blending and synchronized cross-device transfers.
- **Reduced XLA Recompilations**:
  - Evaluates empty-latent checks (`count_nonzero`) on CPU before moving latents to XLA (eliminating throwaway HLO graphs).
  - Keeps `Latent2RGB` preview projection on CPU so previews never pollute or split the diffusion HLO graph.
  - Deduplicates per-step `step_sync()` calls, disables debug IR/HLO frame metadata (`XLA_IR_DEBUG=0`, `XLA_HLO_DEBUG=0`), enables persistent HLO caching by default (`--xla-cache-dir`), and supports `--xla-compile-model`.
  - Uses TTL-cached XLA memory queries so transient HBM fluctuations do not flip batching sizes mid-sampling.
- **Eliminated Wasted Compute & Scheduling Overhead**:
  - Reports `mem_free_torch = 0` for XLA to eliminate spurious `soft_empty_cache()` full-device sync + GC stalls on every `free_memory()` call.
  - Short-circuits empty `reset_cast_buffers()` calls on XLA, keeps fitting models fully resident in HBM (preventing layer-by-layer CPU↔XLA thrashing), and skips CUDA-only machinery (`DynamicVRAM`/`comfy-aimdo`, `cudaMallocAsync`, pinned memory, async CUDA streams, CUDA `SDPAParams`, and CUDA `malloc_graph` cleanup on non-CUDA worker threads).
  - Enables native PyTorch SDPA attention and `bfloat16` text encoders on XLA by default.
- **Zero-Overhead Non-XLA Mode**: All `torch_xla` imports live lazily in `comfy/xla.py`; non-XLA users do not need `torch_xla` installed.

## Usage

### Single-Image Multi-TPU Parallelism (XLA SPMD)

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

# Use 4 GPUs with explicit spatial + CFG single-image splitting and 8-latent-pixel overlap
python3 main.py --parallel-devices 4 --parallel-mode spatial --parallel-spatial-overlap 8

# CFG-only exact split (no spatial tiling) across 2 GPUs
python3 main.py --parallel-devices 2 --parallel-mode cfg

# Non-SPMD multi-XLA devices in parallel
python3 main.py --xla --parallel-devices
```

You can also configure per-workflow parallel mode and overlap directly in the ComfyUI node graph via the **MultiGPU CFG Split** (`MultiGPU_WorkUnits`) node.

### Standard Single-Device XLA & Eager Modes

```bash
# Standard single-device XLA
python3 main.py --xla

# Experimental eager mode (useful for prototyping / dynamic shapes)
python3 main.py --xla --xla-eager

# Eager mode + compiled diffusion model
python3 main.py --xla --xla-eager-compile
```

### CLI Options Reference

| Flag | Alias | Description |
| :--- | :--- | :--- |
| `--xla` | — | Enable PyTorch/XLA device backend. |
| `--xla-spmd` | `--xla_spmd` | Enable multi-TPU XLA SPMD single-image parallelism. |
| `--xla-spmd-mode MODE` | — | SPMD parallel strategy: `auto` (default), `tp`, `fsdp`, or `hybrid`. |
| `--xla-compile-model` | `--xla_compile_model` | Compile diffusion models via `torch_xla.compile` / `openxla`. |
| `--xla-eager` | `--xla_eager` | Enable experimental PyTorch/XLA eager mode (requires `--xla` or `--xla-spmd`). |
| `--xla-eager-compile` | `--xla_eager_compile` | Enable eager mode and compile diffusion models (implies `--xla-eager` + `--xla-compile-model`). |
| `--xla-cache-dir PATH` | — | Persistent HLO compilation cache directory (defaults to `$XLA_CACHE_DIR` or `<temp>/comfyui_xla_cache`; pass `none` to disable). |
| `--xla-spmd-memory-fraction F` | — | Override usable HBM fraction `(0..1]` in SPMD mode (auto-inferred by TPU chip type if omitted). |
| `--xla-memory-limit GB` | — | Explicitly set reported XLA device memory limit in GB. |
| `--parallel-devices [N]` | — | Auto-parallelize single-image generation across up to `N` GPUs or XLA devices (`0` or omitted = all devices). |
| `--parallel-mode MODE` | — | Multi-device single-image strategy: `auto` (default), `cfg`, or `spatial`. |
| `--parallel-spatial-overlap PX` | — | Latent-space overlap border width for spatial strip blending (default: `8`). |
| `--parallel-spatial-start-percent R` | — | Initial fraction of steps (`0.0..1.0`, default `0.2`) run full-frame for global composition coherence before spatial half/strip splitting (`0.0` splits from step 0). |
| `--supports-fp8-compute` | — | Opt in to FP8 compute on FP8-capable hardware (e.g., TPU v5p/v6e or H100). |

## Requirements & Installation

First install the ComfyUI dependencies:

```bash
pip install -r requirements.txt
```

### Cloud TPU

Install PyTorch and `torch_xla[tpu]` matching your Python & TPU VM environment (PyTorch/XLA 2.4 – 2.9+ supported):

```bash
# Example for PyTorch/XLA 2.8 (check https://github.com/pytorch/xla/releases for matching wheels)
pip install torch~=2.8.0 'torch_xla[tpu]~=2.8.0' -f https://storage.googleapis.com/libtpu-releases/index.html
```

### Optional: TPU Memory Monitoring (`tpu-info`)

For accurate HBM reporting under `--xla-spmd` on Cloud TPUs, install [tpu-info](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/tree/main/tpu_info):

```bash
pip install tpu-info
watch -n0 tpu-info
```

> `tpu-info` is optional. If unavailable (or on non-TPU PJRT backends), ComfyUI-XLA falls back gracefully to `xm.get_memory_info`, CUDA memory stats, `--xla-memory-limit`, or host RAM.

## Roadmap

- [x] Bare Minimum TPUs/XLA devices support
- [x] Install & Requirements Docs
- [x] Persistent XLA HLO Graph Cache (`--xla-cache-dir`)
- [x] SPMD/FSDPv2 & Multi-TPU Tensor Parallelism (`--xla-spmd`, `--xla-spmd-mode`)
- [x] Multi-GPU & Multi-TPU Single-Image Parallel Generation (`--parallel-devices`, `--parallel-mode`)
- [x] Eager & Eager+Compile modes (`--xla-eager`, `--xla-eager-compile`, `--xla-compile-model`)
- [x] Port to latest ComfyUI & enhanced device/precision/attention compatibility
- [x] Further XLA kernel & graph-compilation optimizations for ComfyUI workflows
