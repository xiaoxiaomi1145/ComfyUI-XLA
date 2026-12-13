"""
PyTorch/XLA runtime integration and compatibility layer for ComfyUI.

All `torch_xla` imports are deferred until `initialize()` is called so non-XLA
deployments have zero runtime overhead and do not require `torch_xla` to be
installed.
"""

from __future__ import annotations

import gc
import inspect
import logging
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Optional

import psutil
import torch

_XLA_OOM_MARKERS = (
    "resource_exhausted",
    "out of memory",
    "hbm",
    "failed to allocate",
)

# Empirical usable HBM ratios in SPMD mode by TPU generation when not explicitly overridden.
# TPU v2/v3 report significantly lower usable per-host HBM under SPMD (~1/3 on v3-8),
# whereas TPU v4/v5/v6 have unified HBM with higher usable capacity.
_DEFAULT_SPMD_MEMORY_FRACTION_LEGACY_TPU = 1.0 / 3.0
_DEFAULT_SPMD_MEMORY_FRACTION_MODERN_TPU = 0.85


@dataclass
class XLAState:
    initialized: bool = False
    spmd: bool = False
    eager: bool = False
    eager_compile: bool = False
    device_type: str = "UNKNOWN"
    num_devices: int = 1
    cache_dir: Optional[str] = None
    spmd_memory_fraction: Optional[float] = None
    memory_limit_bytes: Optional[int] = None
    xla_mod: Any = None
    xm_mod: Any = None
    xr_mod: Any = None
    xs_mod: Any = None
    tpu_info_device: Any = None
    tpu_info_metrics: Any = None
    _warned_memory_fallback: bool = False


_state = XLAState()


def reset_state() -> None:
    """Reset module state (primarily for unit tests)."""
    global _state
    _state = XLAState()


def is_initialized() -> bool:
    return _state.initialized


def is_spmd_enabled() -> bool:
    return _state.initialized and _state.spmd


def is_eager_enabled() -> bool:
    return _state.initialized and _state.eager


def is_eager_compile_enabled() -> bool:
    return _state.initialized and _state.eager_compile


def get_device_type() -> str:
    return _state.device_type


def _resolve_cache_dir(cache_dir: Optional[str]) -> Optional[str]:
    if cache_dir is None:
        cache_dir = os.environ.get("XLA_CACHE_DIR")
    if cache_dir is None:
        return os.path.join(tempfile.gettempdir(), "comfyui_xla_cache")
    stripped = cache_dir.strip()
    if not stripped or stripped.lower() in ("none", "false", "0", "off"):
        return None
    return os.path.abspath(os.path.expanduser(stripped))


def _init_persistent_cache(xr_mod: Any, cache_dir: Optional[str]) -> Optional[str]:
    if cache_dir is None:
        logging.info("XLA persistent compilation cache disabled.")
        return None

    init_cache = getattr(xr_mod, "initialize_cache", None)
    if init_cache is None:
        logging.debug("torch_xla.runtime.initialize_cache not available in this version.")
        return None

    try:
        os.makedirs(cache_dir, exist_ok=True)
        try:
            sig = inspect.signature(init_cache)
            if "readonly" in sig.parameters:
                init_cache(cache_dir, readonly=False)
            else:
                init_cache(cache_dir)
        except (TypeError, ValueError):
            init_cache(cache_dir)
        logging.info("Initialized XLA compilation cache at: %s", cache_dir)
        return cache_dir
    except Exception as exc:
        logging.warning("Failed to initialize XLA cache at %s: %s", cache_dir, exc)
        return None


def _detect_device_type(xr_mod: Any, xm_mod: Any) -> str:
    device_type_fn = getattr(xr_mod, "device_type", None)
    if callable(device_type_fn):
        try:
            dtype = device_type_fn()
            if dtype:
                return str(dtype).upper()
        except Exception:
            pass

    pjrt_device = os.environ.get("PJRT_DEVICE")
    if pjrt_device:
        return pjrt_device.strip().upper()

    hw_fn = getattr(xm_mod, "xla_device_hw", None)
    if callable(hw_fn):
        try:
            hw = hw_fn(get_device())
            if hw:
                return str(hw).upper()
        except Exception:
            pass

    return "XLA"


def _get_runtime_device_count(xr_mod: Any, xm_mod: Any) -> int:
    for attr in ("global_runtime_device_count", "world_size"):
        fn = getattr(xr_mod, attr, None)
        if callable(fn):
            try:
                count = int(fn())
                if count > 0:
                    return count
            except Exception:
                pass

    supported_fn = getattr(xm_mod, "get_xla_supported_devices", None)
    if callable(supported_fn):
        try:
            devs = supported_fn()
            if devs:
                return len(devs)
        except Exception:
            pass

    return 1


def initialize(
    spmd: bool = False,
    eager: bool = False,
    eager_compile: bool = False,
    cache_dir: Optional[str] = None,
    spmd_memory_fraction: Optional[float] = None,
    memory_limit_gb: Optional[float] = None,
) -> XLAState:
    """Initialize PyTorch/XLA runtime, optional persistent cache, SPMD mesh, and eager mode."""
    if _state.initialized:
        return _state

    try:
        import torch_xla as xla
        import torch_xla.core.xla_model as xm
        from torch_xla import runtime as xr
    except ImportError as exc:
        raise ImportError(
            "PyTorch/XLA (`torch_xla`) is required when running with --xla or --xla-spmd. "
            "See README.md for installation instructions."
        ) from exc

    resolved_cache_dir = _init_persistent_cache(xr, _resolve_cache_dir(cache_dir))

    xs_mod = None
    tpu_info_device = None
    tpu_info_metrics = None
    num_devices = 1

    if spmd:
        import numpy as np

        try:
            import torch_xla.distributed.spmd as xs
        except ImportError:
            import torch_xla.experimental.xla_sharding as xs

        xr.use_spmd()
        num_devices = _get_runtime_device_count(xr, xm)
        mesh_shape = (num_devices, 1)
        device_ids = np.arange(num_devices)
        # Mesh must include the 'fsdp' axis for FSDPv2 weight/activation sharding.
        mesh = xs.Mesh(device_ids, mesh_shape, ("fsdp", "model"))
        xs.set_global_mesh(mesh)
        xs_mod = xs
        logging.info("Using XLA SPMD with %d device(s), mesh shape %s", num_devices, mesh_shape)

        try:
            from tpu_info import device as tpu_dev
            from tpu_info import metrics as tpu_metrics

            tpu_info_device = tpu_dev
            tpu_info_metrics = tpu_metrics
        except ImportError:
            logging.warning(
                "Optional package `tpu-info` is not installed. SPMD TPU memory tracking will use "
                "fallback estimates. Install it with `pip install tpu-info` for accurate TPU HBM reporting."
            )
    else:
        num_devices = _get_runtime_device_count(xr, xm)
        logging.info("Using XLA (%d device(s) visible)", num_devices)

    use_eager = bool(eager or eager_compile)
    if use_eager:
        experimental = getattr(xla, "experimental", None)
        eager_fn = getattr(experimental, "eager_mode", None) if experimental is not None else None
        if callable(eager_fn):
            eager_fn(True)
            logging.info("Using XLA eager mode%s", " with compile" if eager_compile else "")
        else:
            logging.warning(
                "Installed torch_xla does not expose `torch_xla.experimental.eager_mode`; "
                "continuing in standard lazy graph mode."
            )
            use_eager = False
            eager_compile = False

    if spmd_memory_fraction is not None and not (0.0 < spmd_memory_fraction <= 1.0):
        raise ValueError(f"--xla-spmd-memory-fraction must be in (0, 1], got {spmd_memory_fraction}")

    memory_limit_bytes: Optional[int] = None
    if memory_limit_gb is not None:
        if memory_limit_gb <= 0:
            raise ValueError(f"--xla-memory-limit must be positive, got {memory_limit_gb}")
        memory_limit_bytes = int(memory_limit_gb * (1024 ** 3))

    _state.xla_mod = xla
    _state.xm_mod = xm
    _state.xr_mod = xr
    _state.xs_mod = xs_mod
    _state.tpu_info_device = tpu_info_device
    _state.tpu_info_metrics = tpu_info_metrics
    _state.spmd = bool(spmd)
    _state.eager = use_eager
    _state.eager_compile = bool(eager_compile)
    _state.num_devices = num_devices
    _state.cache_dir = resolved_cache_dir
    _state.spmd_memory_fraction = spmd_memory_fraction
    _state.memory_limit_bytes = memory_limit_bytes
    _state.initialized = True
    _state.device_type = _detect_device_type(xr, xm)

    return _state


def get_device(index: Optional[int] = None) -> torch.device:
    """Return the active XLA `torch.device` (compatible across PyTorch/XLA 2.4–2.9+)."""
    if not _state.initialized:
        raise RuntimeError("XLA runtime has not been initialized.")

    device_fn = getattr(_state.xla_mod, "device", None)
    if callable(device_fn):
        if index is not None and not _state.spmd:
            try:
                return device_fn(index)
            except TypeError:
                pass
        return device_fn()

    if index is not None and not _state.spmd:
        return _state.xm_mod.xla_device(n=index)
    return _state.xm_mod.xla_device()


def get_all_devices() -> list[torch.device]:
    """Return all addressable XLA devices (single virtual device in SPMD mode)."""
    if not _state.initialized:
        return []

    if _state.spmd:
        return [get_device()]

    supported_fn = getattr(_state.xm_mod, "get_xla_supported_devices", None)
    if callable(supported_fn):
        try:
            raw_devices = supported_fn()
            if raw_devices:
                devices = []
                for idx, d in enumerate(raw_devices):
                    if isinstance(d, torch.device) or hasattr(d, "type"):
                        devices.append(d)
                    else:
                        try:
                            devices.append(torch.device(d))
                        except Exception:
                            devices.append(get_device(idx))
                return devices
        except Exception:
            pass

    return [get_device()]


def get_device_name(device: Any = None) -> str:
    if not _state.initialized:
        return str(device) if device is not None else "xla"

    dev_str = str(device) if device is not None else str(get_device())
    details = [_state.device_type]
    if _state.spmd:
        details.append(f"SPMD x{_state.num_devices}")
    if _state.eager_compile:
        details.append("eager+compile")
    elif _state.eager:
        details.append("eager")
    return f"{dev_str} ({', '.join(details)})"


def _infer_spmd_memory_fraction(chip_type: Any) -> float:
    if _state.spmd_memory_fraction is not None:
        return _state.spmd_memory_fraction
    chip_name = str(chip_type).lower()
    if "v2" in chip_name or "v3" in chip_name:
        return _DEFAULT_SPMD_MEMORY_FRACTION_LEGACY_TPU
    return _DEFAULT_SPMD_MEMORY_FRACTION_MODERN_TPU


def _query_xm_memory_info(dev: Any) -> Optional[tuple[int, int]]:
    get_mem = getattr(_state.xm_mod, "get_memory_info", None)
    if not callable(get_mem):
        return None
    try:
        info = get_mem(dev)
        if not isinstance(info, dict):
            return None
        mem_used = int(info.get("bytes_used", 0))
        mem_total = int(info.get("bytes_limit", 0))
        if mem_total > 0:
            return (max(0, min(mem_used, mem_total)), mem_total)
    except Exception:
        return None
    return None


def _query_spmd_tpu_memory_info() -> Optional[tuple[int, int]]:
    if _state.tpu_info_device is None or _state.tpu_info_metrics is None:
        return None
    try:
        chip_type, count = _state.tpu_info_device.get_local_chips()
        if not chip_type or not count:
            return None
        device_usage = _state.tpu_info_metrics.get_chip_usage(chip_type)
        mem_used = 0
        mem_total = 0
        for chip in device_usage:
            mem_used += int(chip.memory_usage)
            mem_total += int(chip.total_memory)
        if mem_total <= 0:
            return None
        fraction = _infer_spmd_memory_fraction(chip_type)
        scaled_total = max(1, int(mem_total * fraction))
        scaled_used = max(0, min(int(mem_used * fraction), scaled_total))
        return (scaled_used, scaled_total)
    except Exception as exc:
        logging.debug("tpu-info memory query failed: %s", exc)
        return None


def _query_cuda_fallback_memory_info() -> Optional[tuple[int, int]]:
    if _state.device_type not in ("CUDA", "GPU"):
        return None
    try:
        if torch.cuda.is_available():
            mem_used = 0
            mem_total = 0
            dev_count = torch.cuda.device_count() if _state.spmd else 1
            for i in range(dev_count):
                free_b, total_b = torch.cuda.mem_get_info(i)
                mem_total += int(total_b)
                mem_used += int(total_b - free_b)
            if mem_total > 0:
                return (max(0, min(mem_used, mem_total)), mem_total)
    except Exception:
        return None
    return None


def get_memory_info(dev: Any = None) -> tuple[int, int]:
    """Return `(mem_used_bytes, mem_total_bytes)` for an XLA device with safe fallbacks."""
    if not _state.initialized:
        vm = psutil.virtual_memory()
        return (int(vm.used), int(vm.total))

    if dev is None:
        dev = get_device()

    result: Optional[tuple[int, int]] = None

    if _state.spmd:
        result = _query_spmd_tpu_memory_info()
        if result is None:
            result = _query_xm_memory_info(dev)
        if result is None:
            result = _query_cuda_fallback_memory_info()
    else:
        result = _query_xm_memory_info(dev)
        if result is None:
            result = _query_cuda_fallback_memory_info()

    if _state.memory_limit_bytes is not None:
        used = result[0] if result is not None else 0
        total = _state.memory_limit_bytes
        return (max(0, min(int(used), total)), total)

    if result is not None:
        return result

    if not _state._warned_memory_fallback:
        _state._warned_memory_fallback = True
        logging.warning(
            "Could not query XLA device memory directly; falling back to host RAM stats. "
            "You can set --xla-memory-limit <GB> to specify device memory explicitly."
        )
    vm = psutil.virtual_memory()
    return (int(vm.used), int(vm.total))


def sync(wait: bool = False) -> None:
    """Flush XLA lazy graph execution; optionally wait for device ops to complete."""
    if not _state.initialized:
        return

    sync_fn = getattr(_state.xla_mod, "sync", None)
    if callable(sync_fn):
        try:
            sync_fn(wait=wait)
            return
        except TypeError:
            sync_fn()
            if wait:
                wait_ops = getattr(_state.xm_mod, "wait_device_ops", None)
                if callable(wait_ops):
                    wait_ops()
            return

    mark_step = getattr(_state.xm_mod, "mark_step", None)
    if callable(mark_step):
        mark_step()
    if wait:
        wait_ops = getattr(_state.xm_mod, "wait_device_ops", None)
        if callable(wait_ops):
            wait_ops()


def step_sync() -> None:
    """Step-boundary sync for diffusion sampling loops."""
    if not _state.initialized:
        return
    # Pure eager mode dispatches ops immediately; only sync in lazy or eager+compile modes.
    if _state.eager and not _state.eager_compile:
        return
    sync(wait=False)


def soft_empty_cache() -> None:
    """Synchronize pending XLA work and trigger Python GC to release dead device buffers."""
    if not _state.initialized:
        return
    sync(wait=True)
    gc.collect()


def is_xla_oom(exc: BaseException) -> bool:
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    return any(marker in msg for marker in _XLA_OOM_MARKERS)


def debug_memory_summary() -> str:
    if not _state.initialized:
        return ""
    used, total = get_memory_info()
    return (
        f"XLA ({_state.device_type}, spmd={_state.spmd}): "
        f"used={used / (1024 ** 2):.1f} MB / total={total / (1024 ** 2):.1f} MB"
    )


def maybe_wrap_spmd(model_patcher: Any) -> bool:
    """Idempotently wrap a ComfyUI ModelPatcher's diffusion_model with FSDPv2 when SPMD is enabled."""
    if not is_spmd_enabled():
        return False

    base_model = getattr(model_patcher, "model", None)
    diffusion_model = getattr(base_model, "diffusion_model", None)
    if diffusion_model is None:
        return False

    try:
        from torch_xla.experimental.spmd_fully_sharded_data_parallel import (
            SpmdFullyShardedDataParallel as FSDPv2,
        )
    except ImportError as exc:
        logging.warning("FSDPv2 is not available in this torch_xla installation: %s", exc)
        return False

    if isinstance(diffusion_model, FSDPv2):
        return False

    try:
        base_model.diffusion_model = FSDPv2(diffusion_model)
        logging.info("Wrapped %s with XLA FSDPv2 for SPMD execution.", diffusion_model.__class__.__name__)
        return True
    except Exception as exc:
        logging.warning(
            "Could not wrap %s with XLA FSDPv2 (%s); continuing without FSDPv2 wrapper.",
            diffusion_model.__class__.__name__,
            exc,
        )
        return False


def maybe_compile_model(model_patcher: Any) -> bool:
    """Optionally compile a diffusion model for XLA when --xla-eager-compile is enabled."""
    if not is_eager_compile_enabled():
        return False

    base_model = getattr(model_patcher, "model", None)
    diffusion_model = getattr(base_model, "diffusion_model", None)
    if diffusion_model is None or getattr(diffusion_model, "_comfy_xla_compiled", False):
        return False

    compile_fn = getattr(_state.xla_mod, "compile", None)
    if not callable(compile_fn):
        experimental = getattr(_state.xla_mod, "experimental", None)
        compile_fn = getattr(experimental, "compile", None) if experimental is not None else None

    try:
        if callable(compile_fn):
            compiled = compile_fn(diffusion_model)
        else:
            compiled = torch.compile(diffusion_model, backend="openxla")
        try:
            setattr(compiled, "_comfy_xla_compiled", True)
        except Exception:
            pass
        base_model.diffusion_model = compiled
        logging.info("Compiled %s for XLA execution.", diffusion_model.__class__.__name__)
        return True
    except Exception as exc:
        logging.warning(
            "Could not compile %s for XLA (%s); continuing uncompiled.",
            diffusion_model.__class__.__name__,
            exc,
        )
        return False


def prepare_model_for_sampling(model_patcher: Any) -> None:
    """Prepare a ModelPatcher for XLA sampling (SPMD FSDPv2 wrapping and optional compilation)."""
    if not _state.initialized:
        return
    maybe_wrap_spmd(model_patcher)
    maybe_compile_model(model_patcher)
