<div align="center">

# ComfyUI-XLA

**XLA devices (TPUs / XLA GPUs / XLA CPUs) support for the latest ComfyUI**

</div>

## Highlights & Compatibility Enhancements

- **Synced with latest upstream ComfyUI**: Full compatibility with modern ComfyUI features, nodes, `/system_stats`, multi-device APIs, and `comfy/model_management.py`.
- **Modular XLA backend (`comfy/xla.py`)**: All `torch_xla` imports are lazy — running ComfyUI without `--xla` / `--xla-spmd` has zero overhead and does not require `torch_xla` to be installed.
- **Broad PyTorch/XLA version compatibility (2.4 – 2.9+)**: Automatically adapts between newer APIs (`torch_xla.device`, `torch_xla.sync`, `torch_xla.compile`) and legacy APIs (`xm.xla_device`, `xm.mark_step`, `torch_xla.experimental.compile`).
- **Native PyTorch SDPA & BF16 by default**: Enables PyTorch SDPA attention on XLA (avoiding slow sub-quadratic Python loops), runs text encoders on XLA in `bfloat16`, and guards CUDA-only paths (`DynamicVRAM`/`comfy-aimdo`, `cudaMallocAsync`, CUDA `SDPAParams`, INT8/FP64 kernels).
- **Resilient SPMD & Memory Introspection**: Supports `tpu-info` with TPU-generation-aware HBM scaling (v2/v3 vs v4/v5/v6+), configurable overrides (`--xla-spmd-memory-fraction`, `--xla-memory-limit`), and graceful fallbacks when `tpu-info` is unavailable.
- **Sampler-agnostic step synchronization**: Per-step XLA graph flushing and SPMD/compile preparation work across both standard (`KSampler`, `SamplerCustom`) and custom samplers (even when `callback=None`).

## Usage

### Standard XLA Mode

```bash
python3 main.py --xla
```

### Multi-Device SPMD / FSDPv2 Mode

```bash
python3 main.py --xla-spmd
# Legacy alias --xla_spmd is also supported
```

### Eager & Eager+Compile Modes (Experimental)

```bash
# Pure eager mode (reduces graph recompilation during prototyping)
python3 main.py --xla --xla-eager

# Eager mode with compiled diffusion model forward pass
python3 main.py --xla --xla-eager-compile
```

### All XLA CLI Options

| Flag | Alias | Description |
| :--- | :--- | :--- |
| `--xla` | — | Enable PyTorch/XLA device backend. |
| `--xla-spmd` | `--xla_spmd` | Enable XLA with SPMD/FSDPv2 multi-device sharding. |
| `--xla-eager` | `--xla_eager` | Enable experimental PyTorch/XLA eager mode (requires `--xla` or `--xla-spmd`). |
| `--xla-eager-compile` | `--xla_eager_compile` | Enable eager mode and compile diffusion models via `torch_xla.compile` / `openxla`. |
| `--xla-cache-dir PATH` | — | Persistent HLO compilation cache directory (defaults to `$XLA_CACHE_DIR` or `<temp>/comfyui_xla_cache`; pass `none` to disable). |
| `--xla-spmd-memory-fraction F` | — | Override usable HBM fraction `(0..1]` reported in SPMD mode (auto-inferred by TPU chip type if omitted). |
| `--xla-memory-limit GB` | — | Explicitly set reported XLA device memory limit in GB (useful when device memory query is unavailable). |
| `--supports-fp8-compute` | — | Opt in to FP8 compute on FP8-capable XLA hardware (e.g., TPU v5p/v6e or H100 XLA). |

## Requirements & Installation

First install the ComfyUI dependencies:

```bash
pip install -r requirements.txt
```

### Cloud TPU

Install PyTorch and `torch_xla[tpu]` matching your Python & TPU VM environment (PyTorch/XLA 2.5 – 2.9 supported):

```bash
# Example for PyTorch/XLA 2.8 (check https://github.com/pytorch/xla/releases for latest wheels)
pip install torch~=2.8.0 'torch_xla[tpu]~=2.8.0' -f https://storage.googleapis.com/libtpu-releases/index.html
```

### Optional: TPU Memory Monitoring (`tpu-info`)

For accurate HBM reporting under `--xla-spmd` on Cloud TPUs, install [tpu-info](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/tree/main/tpu_info):

```bash
pip install tpu-info
```

Monitor TPU utilization live with:

```bash
watch -n0 tpu-info
```

> Note: `tpu-info` is optional. If it is not installed (or when running on non-TPU PJRT backends), ComfyUI-XLA automatically falls back to `xm.get_memory_info`, CUDA memory stats (for XLA:GPU), `--xla-memory-limit`, or host RAM stats.

## Roadmap

- [x] Bare Minimum TPUs/XLA devices support
- [x] Install & Requirements Docs
- [x] Persistent XLA HLO Graph Cache (`--xla-cache-dir`)
- [x] SPMD/FSDPv2 mode (`--xla-spmd`)
- [x] Eager & Eager+Compile modes (`--xla-eager`, `--xla-eager-compile`)
- [x] Port to latest ComfyUI & enhanced device/precision/attention compatibility
- [ ] Further XLA kernel & graph-compilation optimizations for ComfyUI workflows
