"""
TPU / XLA runtime integration for ComfyUI supporting both:
- TorchTPU (`torch_tpu`, native `torch.device("tpu")` PrivateUse1 backend for PyTorch >= 2.11 / Colab TPUs)
- PyTorch/XLA (`torch_xla`, legacy `torch.device("xla")` backend with GSPMD/FSDPv2 for PyTorch 2.4–2.9)

All backend imports are deferred until `initialize()` (or explicit availability checks) so non-TPU/XLA
deployments have zero runtime overhead and do not require `torch_tpu` or `torch_xla` to be installed.
"""

from __future__ import annotations

import gc
import importlib.util
import inspect
import logging
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Optional

import psutil
import torch

_XLA_OOM_MARKERS = (
    "resource_exhausted",
    "out of memory",
    "hbm",
    "failed to allocate",
    "insufficient memory",
)

# Empirical usable HBM ratios in SPMD mode by TPU generation when not explicitly overridden.
# TPU v2/v3 report significantly lower usable per-host HBM under SPMD (~1/3 on v3-8),
# whereas TPU v4/v5/v6 have unified HBM with higher usable capacity.
_DEFAULT_SPMD_MEMORY_FRACTION_LEGACY_TPU = 1.0 / 3.0
_DEFAULT_SPMD_MEMORY_FRACTION_MODERN_TPU = 0.85

# Short TTL for TPU/XLA memory queries to avoid repeated gRPC/runtime calls and
# mid-sampling batch-size flips that cause unnecessary recompilations.
_MEMORY_CACHE_TTL_SEC = 1.0

# Minimum channel/feature dimension to shard in Megatron-style Tensor Parallelism.
# Keeping small projections replicated avoids collective overhead on tiny layers.
_TP_MIN_SHARD_DIM = 256

# Module suffixes typically used as row-parallel second projections in Attention/MLP blocks.
_TP_ROW_PARALLEL_SUFFIXES = (
    "to_out",
    "to_out.0",
    "proj_out",
    "out_proj",
    "c_proj",
    "fc2",
    "w2",
    "down_proj",
    "o_proj",
    "wo",
    "proj",
    "net.2",
    "mlp.2",
)


@dataclass
class XLAState:
    initialized: bool = False
    backend: str = "none"  # "torch_tpu" | "torch_xla" | "none"
    spmd: bool = False
    spmd_mode: str = "auto"
    dp_size: int = 1
    tp_size: int = 1
    eager: bool = False
    eager_compile: bool = False
    compile_model: bool = False
    tpu_eager_mode: str = "strict"
    device_type: str = "UNKNOWN"
    device_name: str = ""
    device_index: int = 0
    hbm_bytes_per_device: Optional[int] = None
    num_devices: int = 1
    cache_dir: Optional[str] = None
    spmd_memory_fraction: Optional[float] = None
    memory_limit_bytes: Optional[int] = None
    mesh: Any = None
    xla_mod: Any = None
    xm_mod: Any = None
    xr_mod: Any = None
    xs_mod: Any = None
    tpu_info_device: Any = None
    tpu_info_metrics: Any = None
    _warned_memory_fallback: bool = False
    _cached_memory_info: Optional[tuple[int, int]] = None
    _cached_memory_time: float = 0.0


_state = XLAState()


def reset_state() -> None:
    """Reset module state (primarily for unit tests)."""
    global _state
    _state = XLAState()


def is_initialized() -> bool:
    return _state.initialized


def get_backend() -> str:
    return _state.backend


def is_torch_tpu() -> bool:
    return _state.initialized and _state.backend == "torch_tpu"


def is_torch_xla() -> bool:
    return _state.initialized and _state.backend == "torch_xla"


def is_spmd_enabled() -> bool:
    return _state.initialized and _state.spmd


def is_eager_enabled() -> bool:
    return _state.initialized and _state.eager


def is_eager_compile_enabled() -> bool:
    return _state.initialized and _state.eager_compile


def is_compile_model_enabled() -> bool:
    return _state.initialized and (_state.compile_model or _state.eager_compile)


def get_device_type() -> str:
    return _state.device_type


def invalidate_memory_cache() -> None:
    _state._cached_memory_info = None
    _state._cached_memory_time = 0.0


def is_torchtpu_available() -> bool:
    """Return True if native TorchTPU (`torch_tpu`) is registered and available.

    Uses the stable `torch.accelerator` API; calling `torch.tpu.is_available()`
    directly raises RuntimeError in PyTorch 2.11+ as internal-only.
    """
    accel = getattr(torch, "accelerator", None)
    if accel is None:
        return False

    def _accel_type() -> Optional[str]:
        try:
            if not accel.is_available():
                return None
            cur = accel.current_accelerator()
            return getattr(cur, "type", None)
        except Exception:
            return None

    active_type = _accel_type()
    if active_type == "tpu":
        return True
    if active_type is not None:
        return False

    # Fallback when backend autoloading was disabled via TORCH_DEVICE_BACKEND_AUTOLOAD=0.
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        return False
    return _accel_type() == "tpu"


def _can_import_torch_xla() -> bool:
    if "torch_xla" in sys.modules:
        return sys.modules["torch_xla"] is not None
    try:
        return importlib.util.find_spec("torch_xla") is not None
    except (ImportError, ValueError):
        return False


def _resolve_cache_dir(cache_dir: Optional[str]) -> Optional[str]:
    if cache_dir is None:
        cache_dir = os.environ.get("XLA_CACHE_DIR")
    if cache_dir is None:
        return os.path.join(tempfile.gettempdir(), "comfyui_xla_cache")
    stripped = cache_dir.strip()
    if not stripped or stripped.lower() in ("none", "false", "0", "off"):
        return None
    return os.path.abspath(os.path.expanduser(stripped))


def _configure_compiler_env() -> None:
    # Disable expensive IR/HLO Python frame debug annotations unless user opted in.
    os.environ.setdefault("XLA_IR_DEBUG", "0")
    os.environ.setdefault("XLA_HLO_DEBUG", "0")


def _resolve_spmd_mesh_shape(num_devices: int, spmd_mode: str) -> tuple[int, int]:
    """Compute `(dp_size, tp_size)` mesh dimensions for single-image multi-TPU execution."""
    if num_devices <= 1:
        return (1, 1)

    mode = (spmd_mode or "auto").lower()
    if mode == "fsdp":
        return (num_devices, 1)
    if mode == "tp":
        return (1, num_devices)
    if mode == "hybrid":
        if num_devices >= 4 and num_devices % 2 == 0:
            return (2, num_devices // 2)
        return (1, num_devices)

    # auto: Tensor Parallel for 2..4 chips (maximum single-image speedup even at CFG=1);
    # Hybrid 2 x (N/2) for 8+ chips (CFG pos/neg data-parallel + N/2-way TP per branch).
    if num_devices >= 8 and num_devices % 2 == 0:
        return (2, num_devices // 2)
    return (1, num_devices)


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


def _try_import_tpu_info() -> tuple[Any, Any]:
    try:
        from tpu_info import device as tpu_dev
        from tpu_info import metrics as tpu_metrics

        return tpu_dev, tpu_metrics
    except ImportError:
        return None, None


def _initialize_torch_tpu(
    *,
    spmd: bool,
    compile_model: bool,
    eager_compile: bool,
    cache_dir: Optional[str],
    memory_limit_bytes: Optional[int],
    tpu_eager_mode: str,
) -> XLAState:
    if not is_torchtpu_available():
        raise ImportError(
            "TorchTPU (`torch_tpu`) backend was requested but no TPU accelerator is available. "
            "Install `torch_tpu` on a Cloud TPU / Colab TPU runtime, or pass --xla-backend torch_xla "
            "if using legacy PyTorch/XLA."
        )

    accel = torch.accelerator
    try:
        num_devices = max(1, int(accel.device_count()))
    except Exception:
        num_devices = 1

    try:
        device_index = int(accel.current_device_index())
    except Exception:
        device_index = 0

    hw_name = "TPU"
    hbm_bytes_per_device: Optional[int] = None
    tpu_ns = getattr(torch, "tpu", None)
    get_props = getattr(tpu_ns, "get_device_properties", None) if tpu_ns is not None else None
    if callable(get_props):
        try:
            props = get_props()
            prop_name = getattr(props, "name", None)
            if prop_name:
                hw_name = str(prop_name)
            hbm_val = getattr(props, "hbm_bytes_per_device", None)
            if hbm_val is not None and int(hbm_val) > 0:
                hbm_bytes_per_device = int(hbm_val)
        except Exception as exc:
            logging.debug("torch.tpu.get_device_properties() unavailable: %s", exc)

    if os.environ.get("TORCH_TPU_LAUNCH_BLOCKING", "").lower() in ("1", "true"):
        effective_eager_mode = "debug"
    elif os.environ.get("TORCH_TPU_DEFER_AND_FUSE", "").lower() in ("1", "true"):
        effective_eager_mode = "defer_and_fuse"
    else:
        effective_eager_mode = (tpu_eager_mode or "strict").lower()
        if effective_eager_mode == "defer_and_fuse":
            logging.info(
                "Requested TorchTPU defer_and_fuse mode after torch import; set TORCH_TPU_DEFER_AND_FUSE=1 "
                "before importing torch (main.py sets this automatically)."
            )
        elif effective_eager_mode == "debug":
            logging.info(
                "Requested TorchTPU debug mode after torch import; set TORCH_TPU_LAUNCH_BLOCKING=1 "
                "before importing torch (main.py sets this automatically)."
            )

    if spmd:
        logging.warning(
            "TorchTPU uses native PyTorch single-device-per-process execution rather than legacy "
            "torch_xla SPMD; continuing on tpu:%d (for multi-chip TorchTPU use torchrun with tpu_dist).",
            device_index,
        )

    resolved_cache_dir = os.environ.get("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT")
    if resolved_cache_dir:
        logging.info("Using TorchTPU Tier-3 compilation cache at: %s", resolved_cache_dir)
    elif cache_dir is not None and cache_dir.strip().lower() not in ("", "none", "false", "0", "off"):
        logging.debug(
            "TorchTPU reads TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT before `import torch`; "
            "cache_dir=%s was not set prior to import.",
            cache_dir,
        )

    tpu_info_device, tpu_info_metrics = _try_import_tpu_info()
    use_compile = bool(compile_model or eager_compile)

    _state.backend = "torch_tpu"
    _state.spmd = False
    _state.spmd_mode = "auto"
    _state.dp_size = 1
    _state.tp_size = 1
    _state.eager = True
    _state.eager_compile = bool(eager_compile)
    _state.compile_model = use_compile
    _state.tpu_eager_mode = effective_eager_mode
    _state.device_type = "TPU"
    _state.device_name = hw_name
    _state.device_index = device_index
    _state.hbm_bytes_per_device = hbm_bytes_per_device
    _state.num_devices = num_devices
    _state.cache_dir = resolved_cache_dir
    _state.spmd_memory_fraction = None
    _state.memory_limit_bytes = memory_limit_bytes
    _state.tpu_info_device = tpu_info_device
    _state.tpu_info_metrics = tpu_info_metrics
    _state.initialized = True

    logging.info(
        "Using TorchTPU backend (%s, device=tpu:%d, eager_mode=%s, compile_model=%s, host_tpu_count=%d)",
        hw_name,
        device_index,
        effective_eager_mode,
        use_compile,
        num_devices,
    )
    return _state


def _initialize_torch_xla(
    *,
    spmd: bool,
    spmd_mode: str,
    eager: bool,
    eager_compile: bool,
    compile_model: bool,
    cache_dir: Optional[str],
    spmd_memory_fraction: Optional[float],
    memory_limit_bytes: Optional[int],
) -> XLAState:
    _configure_compiler_env()

    try:
        import torch_xla as xla
        import torch_xla.core.xla_model as xm
        from torch_xla import runtime as xr
    except ImportError as exc:
        raise ImportError(
            "PyTorch/XLA (`torch_xla`) is not installed. On PyTorch >= 2.11 / Google Colab TPUs, "
            "use TorchTPU (`pip install torch_tpu`) with `--xla` / `--tpu` (--xla-backend auto), "
            "or install legacy `torch_xla` for PyTorch <= 2.9."
        ) from exc

    resolved_cache_dir = _init_persistent_cache(xr, _resolve_cache_dir(cache_dir))

    xs_mod = None
    mesh = None
    tpu_info_device = None
    tpu_info_metrics = None
    num_devices = 1
    dp_size = 1
    tp_size = 1

    if spmd:
        import numpy as np

        try:
            import torch_xla.distributed.spmd as xs
        except ImportError:
            import torch_xla.experimental.xla_sharding as xs

        xr.use_spmd()
        num_devices = _get_runtime_device_count(xr, xm)
        dp_size, tp_size = _resolve_spmd_mesh_shape(num_devices, spmd_mode)
        mesh_shape = (dp_size, tp_size)
        device_ids = np.arange(num_devices)
        # Mesh retains 'fsdp' (data/FSDP) and 'model' (Tensor Parallel) axes.
        mesh = xs.Mesh(device_ids, mesh_shape, ("fsdp", "model"))
        xs.set_global_mesh(mesh)
        xs_mod = xs
        logging.info(
            "Using XLA SPMD (%s) with %d device(s), mesh shape %s (fsdp=%d, model/tp=%d)",
            spmd_mode,
            num_devices,
            mesh_shape,
            dp_size,
            tp_size,
        )

        tpu_info_device, tpu_info_metrics = _try_import_tpu_info()
        if tpu_info_device is None:
            logging.warning(
                "Optional package `tpu-info` is not installed. SPMD TPU memory tracking will use "
                "fallback estimates. Install it with `pip install tpu-info` for accurate TPU HBM reporting."
            )
    else:
        num_devices = _get_runtime_device_count(xr, xm)
        logging.info("Using PyTorch/XLA (%d device(s) visible)", num_devices)

    use_eager = bool(eager or eager_compile)
    use_compile = bool(compile_model or eager_compile)
    if use_eager:
        experimental = getattr(xla, "experimental", None)
        eager_fn = getattr(experimental, "eager_mode", None) if experimental is not None else None
        if callable(eager_fn):
            eager_fn(True)
            logging.info("Using XLA eager mode%s", " with compile" if use_compile else "")
        else:
            logging.warning(
                "Installed torch_xla does not expose `torch_xla.experimental.eager_mode`; "
                "continuing in standard lazy graph mode."
            )
            use_eager = False
            eager_compile = False

    _state.backend = "torch_xla"
    _state.xla_mod = xla
    _state.xm_mod = xm
    _state.xr_mod = xr
    _state.xs_mod = xs_mod
    _state.mesh = mesh
    _state.tpu_info_device = tpu_info_device
    _state.tpu_info_metrics = tpu_info_metrics
    _state.spmd = bool(spmd)
    _state.spmd_mode = spmd_mode
    _state.dp_size = dp_size
    _state.tp_size = tp_size
    _state.eager = use_eager
    _state.eager_compile = bool(eager_compile)
    _state.compile_model = use_compile
    _state.num_devices = num_devices
    _state.cache_dir = resolved_cache_dir
    _state.spmd_memory_fraction = spmd_memory_fraction
    _state.memory_limit_bytes = memory_limit_bytes
    _state.initialized = True
    _state.device_type = _detect_device_type(xr, xm)

    return _state


def initialize(
    spmd: bool = False,
    spmd_mode: str = "auto",
    eager: bool = False,
    eager_compile: bool = False,
    compile_model: bool = False,
    cache_dir: Optional[str] = None,
    spmd_memory_fraction: Optional[float] = None,
    memory_limit_gb: Optional[float] = None,
    backend: str = "auto",
    tpu_eager_mode: str = "strict",
) -> XLAState:
    """Initialize TPU/XLA runtime (TorchTPU or PyTorch/XLA), caching, SPMD mesh, and compile mode."""
    if _state.initialized:
        return _state

    if spmd_memory_fraction is not None and not (0.0 < spmd_memory_fraction <= 1.0):
        raise ValueError(f"--xla-spmd-memory-fraction must be in (0, 1], got {spmd_memory_fraction}")

    memory_limit_bytes: Optional[int] = None
    if memory_limit_gb is not None:
        if memory_limit_gb <= 0:
            raise ValueError(f"--xla-memory-limit must be positive, got {memory_limit_gb}")
        memory_limit_bytes = int(memory_limit_gb * (1024 ** 3))

    chosen_backend = (backend or "auto").lower()
    if chosen_backend not in ("auto", "torch_tpu", "torch_xla"):
        raise ValueError(f"--xla-backend must be 'auto', 'torch_tpu', or 'torch_xla', got {backend!r}")

    if chosen_backend == "auto":
        if spmd and _can_import_torch_xla():
            chosen_backend = "torch_xla"
        elif is_torchtpu_available():
            chosen_backend = "torch_tpu"
        elif _can_import_torch_xla():
            chosen_backend = "torch_xla"
        else:
            raise ImportError(
                "No TPU/XLA backend is available. Install TorchTPU (`pip install torch_tpu`, "
                "recommended for PyTorch >= 2.11 and Google Colab TPUs) or legacy PyTorch/XLA "
                "(`torch_xla`, for PyTorch <= 2.9)."
            )

    if chosen_backend == "torch_tpu":
        return _initialize_torch_tpu(
            spmd=spmd,
            compile_model=compile_model,
            eager_compile=eager_compile,
            cache_dir=cache_dir,
            memory_limit_bytes=memory_limit_bytes,
            tpu_eager_mode=tpu_eager_mode,
        )

    return _initialize_torch_xla(
        spmd=spmd,
        spmd_mode=spmd_mode,
        eager=eager,
        eager_compile=eager_compile,
        compile_model=compile_model,
        cache_dir=cache_dir,
        spmd_memory_fraction=spmd_memory_fraction,
        memory_limit_bytes=memory_limit_bytes,
    )


def _make_tpu_device(index: int) -> Any:
    try:
        return torch.device("tpu", index)
    except RuntimeError:
        accel = getattr(torch, "accelerator", None)
        if accel is not None:
            cur = accel.current_accelerator()
            if cur is not None:
                return cur
        raise


def get_device(index: Optional[int] = None) -> torch.device:
    """Return the active TPU/XLA `torch.device`."""
    if not _state.initialized:
        raise RuntimeError("TPU/XLA runtime has not been initialized.")

    if _state.backend == "torch_tpu":
        # TorchTPU binds one TPU chip per process; changing the device index within a process
        # is unsupported (torch_tpu#4164), so always target the process-bound device index.
        if index is not None and index != _state.device_index:
            logging.debug(
                "TorchTPU process is bound to tpu:%d; ignoring requested device index %d.",
                _state.device_index,
                index,
            )
        return _make_tpu_device(_state.device_index)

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


def set_device(device: Any) -> None:
    """Best-effort device switch for TPU/XLA devices without crashing single-chip TorchTPU."""
    if not _state.initialized or _state.backend != "torch_tpu":
        return
    idx = getattr(device, "index", None)
    if idx is None or idx == _state.device_index:
        return
    set_idx = getattr(getattr(torch, "accelerator", None), "set_device_index", None)
    if callable(set_idx):
        try:
            set_idx(idx)
        except (ValueError, RuntimeError) as exc:
            logging.debug("TorchTPU cannot switch active device index to %s: %s", idx, exc)


def get_all_devices() -> list[torch.device]:
    """Return addressable TPU/XLA devices (single process-bound device on TorchTPU or XLA SPMD)."""
    if not _state.initialized:
        return []

    if _state.backend == "torch_tpu" or _state.spmd:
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
    if _state.backend == "torch_tpu":
        details = [_state.device_name or "TPU", "TorchTPU"]
        if _state.compile_model:
            details.append("compiled")
        else:
            details.append(_state.tpu_eager_mode)
        return f"{dev_str} ({', '.join(details)})"

    details = [_state.device_type]
    if _state.spmd:
        details.append(f"SPMD {_state.dp_size}x{_state.tp_size}")
    if _state.eager and _state.compile_model:
        details.append("eager+compile")
    elif _state.compile_model:
        details.append("compiled")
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


def _query_torchtpu_memory_info(dev: Any) -> Optional[tuple[int, int]]:
    accel = getattr(torch, "accelerator", None)
    dev_idx = getattr(dev, "index", None)
    if dev_idx is None:
        dev_idx = _state.device_index

    if accel is not None:
        get_mem = getattr(accel, "get_memory_info", None)
        if not callable(get_mem):
            mem_ns = getattr(accel, "memory", None)
            get_mem = getattr(mem_ns, "get_memory_info", None) if mem_ns is not None else None
        if callable(get_mem):
            try:
                try:
                    free_b, total_b = get_mem(dev_idx)
                except TypeError:
                    free_b, total_b = get_mem()
                mem_total = int(total_b)
                if mem_total > 0:
                    mem_used = max(0, min(mem_total - int(free_b), mem_total))
                    return (mem_used, mem_total)
            except Exception as exc:
                logging.debug("torch.accelerator.get_memory_info failed: %s", exc)

        if _state.hbm_bytes_per_device:
            mem_stats_fn = getattr(accel, "memory_stats", None)
            if not callable(mem_stats_fn):
                mem_ns = getattr(accel, "memory", None)
                mem_stats_fn = getattr(mem_ns, "memory_stats", None) if mem_ns is not None else None
            if callable(mem_stats_fn):
                try:
                    try:
                        stats = mem_stats_fn(dev_idx)
                    except TypeError:
                        stats = mem_stats_fn()
                    if isinstance(stats, dict):
                        used_b = int(
                            stats.get("reserved_bytes.all.current")
                            or stats.get("allocated_bytes.all.current")
                            or stats.get("active_bytes.all.current")
                            or 0
                        )
                        mem_total = _state.hbm_bytes_per_device
                        return (max(0, min(used_b, mem_total)), mem_total)
                except Exception as exc:
                    logging.debug("torch.accelerator.memory_stats failed: %s", exc)

    tpu_info_res = _query_tpu_info_memory_info(aggregate_spmd=False, device_index=dev_idx)
    if tpu_info_res is not None:
        return tpu_info_res

    if _state.hbm_bytes_per_device:
        return (0, _state.hbm_bytes_per_device)

    return None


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


def _query_tpu_info_memory_info(*, aggregate_spmd: bool = True, device_index: int = 0) -> Optional[tuple[int, int]]:
    if _state.tpu_info_device is None or _state.tpu_info_metrics is None:
        return None
    try:
        chip_type, count = _state.tpu_info_device.get_local_chips()
        if not chip_type or not count:
            return None
        device_usage = list(_state.tpu_info_metrics.get_chip_usage(chip_type))
        if not device_usage:
            return None
        if not aggregate_spmd:
            chip = device_usage[device_index] if 0 <= device_index < len(device_usage) else device_usage[0]
            mem_total = int(chip.total_memory)
            if mem_total <= 0:
                return None
            mem_used = max(0, min(int(chip.memory_usage), mem_total))
            return (mem_used, mem_total)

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


def get_memory_info(dev: Any = None, *, bypass_cache: bool = False) -> tuple[int, int]:
    """Return `(mem_used_bytes, mem_total_bytes)` for a TPU/XLA device with short TTL caching."""
    if not _state.initialized:
        vm = psutil.virtual_memory()
        return (int(vm.used), int(vm.total))

    now = time.monotonic()
    if (
        not bypass_cache
        and _state._cached_memory_info is not None
        and (now - _state._cached_memory_time) < _MEMORY_CACHE_TTL_SEC
    ):
        return _state._cached_memory_info

    if dev is None:
        dev = get_device()

    result: Optional[tuple[int, int]] = None

    if _state.backend == "torch_tpu":
        result = _query_torchtpu_memory_info(dev)
    elif _state.spmd:
        result = _query_tpu_info_memory_info(aggregate_spmd=True)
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
        final = (max(0, min(int(used), total)), total)
    elif result is not None:
        final = result
    else:
        if not _state._warned_memory_fallback:
            _state._warned_memory_fallback = True
            logging.warning(
                "Could not query TPU/XLA device memory directly; falling back to host RAM stats. "
                "You can set --xla-memory-limit <GB> to specify device memory explicitly."
            )
        vm = psutil.virtual_memory()
        final = (int(vm.used), int(vm.total))

    _state._cached_memory_info = final
    _state._cached_memory_time = now
    return final


def sync(wait: bool = False) -> None:
    """Flush lazy graph execution (PyTorch/XLA) or wait for device ops (TorchTPU & PyTorch/XLA)."""
    if not _state.initialized:
        return

    if _state.backend == "torch_tpu":
        if wait:
            sync_fn = getattr(getattr(torch, "accelerator", None), "synchronize", None)
            if callable(sync_fn):
                sync_fn()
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
    """Step-boundary sync for diffusion sampling loops.

    No-op on TorchTPU (async eager / compiled PjRt dispatch does not need per-step barriers)
    and on PyTorch/XLA pure eager mode.
    """
    if not _state.initialized:
        return
    if _state.backend == "torch_tpu":
        return
    if _state.eager and not _state.compile_model:
        return
    sync(wait=False)


def soft_empty_cache() -> None:
    """Synchronize pending TPU/XLA work, release unused buffers, and refresh memory cache."""
    if not _state.initialized:
        return
    invalidate_memory_cache()
    sync(wait=True)
    if _state.backend == "torch_tpu":
        empty_cache = getattr(getattr(torch, "accelerator", None), "empty_cache", None)
        if callable(empty_cache):
            try:
                empty_cache()
            except Exception as exc:
                logging.debug("torch.accelerator.empty_cache() failed: %s", exc)
    gc.collect()


def is_xla_oom(exc: BaseException) -> bool:
    if not isinstance(exc, (RuntimeError, MemoryError)):
        return False
    msg = str(exc).lower()
    return any(marker in msg for marker in _XLA_OOM_MARKERS)


def debug_memory_summary() -> str:
    if not _state.initialized:
        return ""
    used, total = get_memory_info(bypass_cache=True)
    if _state.backend == "torch_tpu":
        return (
            f"TorchTPU ({_state.device_name or 'TPU'}, eager={_state.tpu_eager_mode}, compile={_state.compile_model}): "
            f"used={used / (1024 ** 2):.1f} MB / total={total / (1024 ** 2):.1f} MB"
        )
    return (
        f"XLA ({_state.device_type}, spmd={_state.spmd}, mesh={_state.dp_size}x{_state.tp_size}): "
        f"used={used / (1024 ** 2):.1f} MB / total={total / (1024 ** 2):.1f} MB"
    )


def _is_row_parallel_module(name: str) -> bool:
    lower = name.lower()
    return any(lower == suffix or lower.endswith("." + suffix) for suffix in _TP_ROW_PARALLEL_SUFFIXES)


def maybe_shard_tensor_parallel(model_patcher: Any) -> int:
    """Annotate large Linear/Conv weights with GSPMD Tensor Parallelism on the 'model' mesh axis.

    Allows all TPU chips on the 'model' axis to compute a single image (batch_size=1)
    simultaneously with Megatron-style column/row sharding and zero spatial seams.
    Returns the number of sharded weight tensors.
    """
    if not is_spmd_enabled() or _state.tp_size <= 1 or _state.mesh is None:
        return 0

    mark_sharding = getattr(_state.xs_mod, "mark_sharding", None)
    if not callable(mark_sharding):
        return 0

    base_model = getattr(model_patcher, "model", None)
    diffusion_model = getattr(base_model, "diffusion_model", None)
    if diffusion_model is None or getattr(diffusion_model, "_comfy_xla_tp_sharded", False):
        return 0

    tp_size = _state.tp_size
    sharded_count = 0

    for mod_name, module in diffusion_model.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or not isinstance(weight, torch.Tensor):
            continue

        spec = None
        if weight.ndim == 2:
            out_f, in_f = weight.shape
            if _is_row_parallel_module(mod_name) and in_f >= _TP_MIN_SHARD_DIM and in_f % tp_size == 0:
                spec = (None, "model")
            elif out_f >= _TP_MIN_SHARD_DIM and out_f % tp_size == 0:
                spec = ("model", None)
            elif in_f >= _TP_MIN_SHARD_DIM and in_f % tp_size == 0:
                spec = (None, "model")
        elif weight.ndim == 4:
            out_c = weight.shape[0]
            if out_c >= _TP_MIN_SHARD_DIM and out_c % tp_size == 0:
                spec = ("model", None, None, None)

        if spec is None:
            continue

        try:
            mark_sharding(weight, _state.mesh, spec)
            sharded_count += 1
        except Exception as exc:
            logging.debug("Skipping TP sharding for %s: %s", mod_name, exc)

    try:
        setattr(diffusion_model, "_comfy_xla_tp_sharded", True)
    except Exception:
        pass

    if sharded_count > 0:
        logging.info(
            "Applied XLA GSPMD Tensor Parallelism (tp=%d) to %d weight tensors in %s.",
            tp_size,
            sharded_count,
            diffusion_model.__class__.__name__,
        )
    return sharded_count


def maybe_wrap_spmd(model_patcher: Any) -> bool:
    """Idempotently apply SPMD parallelism (Tensor Parallel and/or FSDPv2) to a diffusion model."""
    if not is_spmd_enabled():
        return False

    base_model = getattr(model_patcher, "model", None)
    diffusion_model = getattr(base_model, "diffusion_model", None)
    if diffusion_model is None:
        return False

    applied = False

    if _state.tp_size > 1:
        if maybe_shard_tensor_parallel(model_patcher) > 0:
            applied = True

    if _state.dp_size > 1:
        try:
            from torch_xla.experimental.spmd_fully_sharded_data_parallel import (
                SpmdFullyShardedDataParallel as FSDPv2,
            )
        except ImportError as exc:
            logging.warning("FSDPv2 is not available in this torch_xla installation: %s", exc)
            return applied

        if not isinstance(diffusion_model, FSDPv2):
            try:
                base_model.diffusion_model = FSDPv2(diffusion_model)
                logging.info(
                    "Wrapped %s with XLA FSDPv2 (dp=%d, tp=%d).",
                    diffusion_model.__class__.__name__,
                    _state.dp_size,
                    _state.tp_size,
                )
                applied = True
            except Exception as exc:
                logging.warning(
                    "Could not wrap %s with XLA FSDPv2 (%s); continuing without FSDPv2 wrapper.",
                    diffusion_model.__class__.__name__,
                    exc,
                )

    return applied


def maybe_compile_model(model_patcher: Any) -> bool:
    """Compile diffusion_model once when --xla-compile-model or --xla-eager-compile is set."""
    if not is_compile_model_enabled():
        return False

    base_model = getattr(model_patcher, "model", None)
    diffusion_model = getattr(base_model, "diffusion_model", None)
    if diffusion_model is None or getattr(diffusion_model, "_comfy_xla_compiled", False):
        return False

    try:
        if _state.backend == "torch_tpu":
            compiled = torch.compile(diffusion_model, backend="tpu", dynamic=False)
            backend_label = "TorchTPU (backend='tpu')"
        else:
            compile_fn = getattr(_state.xla_mod, "compile", None)
            if not callable(compile_fn):
                experimental = getattr(_state.xla_mod, "experimental", None)
                compile_fn = getattr(experimental, "compile", None) if experimental is not None else None
            if callable(compile_fn):
                compiled = compile_fn(diffusion_model)
            else:
                compiled = torch.compile(diffusion_model, backend="openxla")
            backend_label = "XLA"
        try:
            setattr(compiled, "_comfy_xla_compiled", True)
        except Exception:
            pass
        base_model.diffusion_model = compiled
        logging.info("Compiled %s for %s execution.", diffusion_model.__class__.__name__, backend_label)
        return True
    except Exception as exc:
        logging.warning(
            "Could not compile %s for TPU/XLA (%s); continuing uncompiled.",
            diffusion_model.__class__.__name__,
            exc,
        )
        return False


def prepare_model_for_sampling(model_patcher: Any) -> None:
    """Prepare a ModelPatcher for TPU/XLA sampling (SPMD sharding + optional compilation)."""
    if not _state.initialized:
        return
    maybe_wrap_spmd(model_patcher)
    maybe_compile_model(model_patcher)
