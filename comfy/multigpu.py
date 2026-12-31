from __future__ import annotations
import queue
import threading
import torch
import logging

from collections import namedtuple
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from comfy.model_patcher import ModelPatcher
import comfy.utils
import comfy.patcher_extension
import comfy.model_management
import comfy.model_prefetch
import comfy.xla


class MultiGPUThreadPool:
    """Persistent thread pool for multi-GPU work distribution.

    Maintains one worker thread per extra GPU device. Each thread calls
    set_torch_device() once at startup so that compiled kernel caches
    (inductor/triton) stay warm across diffusion steps.
    """

    def __init__(self, devices: list[torch.device]):
        self._workers: list[threading.Thread] = []
        self._work_queues: dict[torch.device, queue.Queue] = {}
        self._result_queues: dict[torch.device, queue.Queue] = {}

        for device in devices:
            wq = queue.Queue()
            rq = queue.Queue()
            self._work_queues[device] = wq
            self._result_queues[device] = rq
            t = threading.Thread(target=self._worker_loop, args=(device, wq, rq), daemon=True)
            t.start()
            self._workers.append(t)

    def _worker_loop(self, device: torch.device, work_q: queue.Queue, result_q: queue.Queue):
        try:
            comfy.model_management.set_torch_device(device)
        except Exception as e:
            logging.error(f"MultiGPUThreadPool: failed to set device {device}: {e}")
            while True:
                item = work_q.get()
                if item is None:
                    return
                result_q.put((None, e))
            return
        try:
            while True:
                item = work_q.get()
                if item is None:
                    break
                fn, args, kwargs = item
                try:
                    result = fn(*args, **kwargs)
                    result_q.put((result, None))
                except comfy.model_management.InterruptProcessingException as e:
                    result_q.put((None, e))
                except Exception as e:
                    result_q.put((None, e))
        finally:
            if comfy.model_management.is_device_cuda(device):
                comfy.model_prefetch.cleanup_malloc_graph()

    def submit(self, device: torch.device, fn, *args, **kwargs):
        self._work_queues[device].put((fn, args, kwargs))

    def get_result(self, device: torch.device):
        return self._result_queues[device].get()

    @property
    def devices(self) -> list[torch.device]:
        return list(self._work_queues.keys())

    def shutdown(self):
        for wq in self._work_queues.values():
            wq.put(None)  # sentinel
        for t in self._workers:
            t.join(timeout=5.0)


class GPUOptions:
    def __init__(self, device_index: int, relative_speed: float):
        self.device_index = device_index
        self.relative_speed = relative_speed

    def clone(self):
        return GPUOptions(self.device_index, self.relative_speed)

    def create_dict(self):
        return {
            "relative_speed": self.relative_speed
        }

class GPUOptionsGroup:
    def __init__(self):
        self.options: dict[int, GPUOptions] = {}

    def add(self, info: GPUOptions):
        self.options[info.device_index] = info

    def clone(self):
        c = GPUOptionsGroup()
        for opt in self.options.values():
            c.add(opt)
        return c

    def register(self, model: ModelPatcher):
        opts_dict = {}
        # get devices that are valid for this model
        devices: list[torch.device] = [model.load_device]
        for extra_model in model.get_additional_models_with_key("multigpu"):
            extra_model: ModelPatcher
            devices.append(extra_model.load_device)
        # create dictionary with actual device mapped to its GPUOptions
        device_opts_list: list[GPUOptions] = []
        for device in devices:
            device_opts = self.options.get(device.index, GPUOptions(device_index=device.index, relative_speed=1.0))
            opts_dict[device] = device_opts.create_dict()
            device_opts_list.append(device_opts)
        # make relative_speed relative to 1.0
        min_speed = min([x.relative_speed for x in device_opts_list])
        for value in opts_dict.values():
            value['relative_speed'] /= min_speed
        model.model_options['multigpu_options'] = opts_dict


def create_multigpu_deepclones(model: ModelPatcher, max_gpus: int, gpu_options: GPUOptionsGroup=None, reuse_loaded=False):
    'Prepare ModelPatcher to contain deepclones of its BaseModel and related properties.'
    model = model.clone()
    # check if multigpu is already prepared - get the load devices from them if possible to exclude
    skip_devices = set()
    multigpu_models = model.get_additional_models_with_key("multigpu")
    if len(multigpu_models) > 0:
        for mm in multigpu_models:
            skip_devices.add(mm.load_device)
    skip_devices = list(skip_devices)

    # Exclude the primary model's actual device, not the global current device:
    # after SelectModelDevice(gpu:N) the primary may not live on the process's
    # current CUDA device, and excluding the wrong device picks bad extras.
    all_devices = comfy.model_management.get_all_torch_devices(exclude_current=False)
    full_extra_devices = [d for d in all_devices if d != model.load_device]
    limit_extra_devices = full_extra_devices[:max_gpus-1]
    extra_devices = limit_extra_devices.copy()
    # exclude skipped devices
    for skip in skip_devices:
        if skip in extra_devices:
            extra_devices.remove(skip)
    # create new deepclones
    if len(extra_devices) > 0:
        for device in extra_devices:
            device_patcher = None
            if reuse_loaded:
                # Only reuse a previously-loaded MultiGPU clone. A SelectModelDevice
                # patcher on the same device shares clone_base_uuid but has
                # is_multigpu_base_clone=False, which would later be filtered out by
                # prepare_model_patcher_multigpu_clones() and silently shrink the
                # work split back to one GPU.
                loaded_models: list[ModelPatcher] = comfy.model_management.loaded_models()
                for lm in loaded_models:
                    if lm.model is None:
                        continue
                    if lm.load_device != device:
                        continue
                    if lm.clone_base_uuid != model.clone_base_uuid:
                        continue
                    if not getattr(lm, "is_multigpu_base_clone", False):
                        continue
                    device_patcher = lm.clone()
                    logging.info(f"Reusing loaded multigpu deepclone of {device_patcher.model.__class__.__name__} for {device}")
                    break
            if device_patcher is None:
                device_patcher = model.deepclone_multigpu(new_load_device=device)
            # Always flag the clone; whether reused or freshly deepcloned, it must
            # advertise itself as a MultiGPU base clone so the cond scheduler picks
            # it up in prepare_model_patcher_multigpu_clones().
            device_patcher.is_multigpu_base_clone = True
            multigpu_models = model.get_additional_models_with_key("multigpu")
            multigpu_models.append(device_patcher)
            model.set_additional_models("multigpu", multigpu_models)
        model.match_multigpu_clones()
        if gpu_options is None:
            gpu_options = GPUOptionsGroup()
        gpu_options.register(model)
    else:
        logging.info("No extra torch devices need initialization, skipping initializing MultiGPU Work Units.")
    # only keep model clones that don't go 'past' the intended max_gpu count;
    # this prunes any inherited multigpu clones whose load_device is no longer allowed
    # when max_gpus is lowered between runs.
    allowed_devices = set(limit_extra_devices)
    allowed_devices.add(model.load_device)
    multigpu_models = model.get_additional_models_with_key("multigpu")
    new_multigpu_models = [m for m in multigpu_models if m.load_device in allowed_devices]
    if len(new_multigpu_models) != len(multigpu_models):
        model.set_additional_models("multigpu", new_multigpu_models)
        model.match_multigpu_clones()
    return model


LoadBalance = namedtuple('LoadBalance', ['work_per_device', 'idle_time'])
def load_balance_devices(model_options: dict[str], total_work: int, return_idle_time=False, work_normalized: int=None):
    'Optimize work assigned to different devices, accounting for their relative speeds and splittable work.'
    opts_dict = model_options['multigpu_options']
    devices = list(model_options['multigpu_clones'].keys())
    speed_per_device = []
    work_per_device = []
    # get sum of each device's relative_speed
    total_speed = 0.0
    for opts in opts_dict.values():
        total_speed += opts['relative_speed']
    # get relative work for each device;
    # obtained by w = (W*r)/R
    for device in devices:
        relative_speed = opts_dict[device]['relative_speed']
        relative_work = (total_work*relative_speed) / total_speed
        speed_per_device.append(relative_speed)
        work_per_device.append(relative_work)
    # relative work must be expressed in whole numbers, but likely is a decimal;
    # perform rounding while maintaining total sum equal to total work (sum of relative works)
    work_per_device = round_preserved(work_per_device)
    dict_work_per_device = {}
    for device, relative_work in zip(devices, work_per_device):
        dict_work_per_device[device] = relative_work
    if not return_idle_time:
        return LoadBalance(dict_work_per_device, None)
    # divide relative work by relative speed to get estimated completion time of said work by each device;
    # time here is relative and does not correspond to real-world units
    completion_time = [w/r for w,r in zip(work_per_device, speed_per_device)]
    # calculate relative time spent by the devices waiting on each other after their work is completed
    idle_time = abs(min(completion_time) - max(completion_time))
    # if need to compare work idle time, need to normalize to a common total work
    if work_normalized:
        idle_time *= (work_normalized/total_work)

    return LoadBalance(dict_work_per_device, idle_time)

def round_preserved(values: list[float]):
    'Round all values in a list, preserving the combined sum of values.'
    # get floor of values; casting to int does it too
    floored = [int(x) for x in values]
    total_floored = sum(floored)
    # get remainder to distribute
    remainder = round(sum(values)) - total_floored
    # pair values with fractional portions
    fractional = [(i, x-floored[i]) for i, x in enumerate(values)]
    # sort by fractional part in descending order
    fractional.sort(key=lambda x: x[1], reverse=True)
    # distribute the remainder
    for i in range(remainder):
        index = fractional[i][0]
        floored[index] += 1
    return floored


def synchronize_device(device: torch.device) -> None:
    """Ensure pending device work completes before cross-device aggregation."""
    if comfy.model_management.is_device_cuda(device):
        torch.cuda.synchronize(device)
    elif comfy.model_management.is_device_xpu(device):
        torch.xpu.synchronize(device)
    elif comfy.model_management.is_device_npu(device):
        torch.npu.synchronize(device)
    elif comfy.model_management.is_device_xla(device):
        comfy.xla.step_sync()
    elif comfy.model_management.is_device_tpu(device):
        comfy.xla.sync(wait=True)


def compute_spatial_tiles(length: int, num_tiles: int, overlap: int = 8, align: int = 8) -> list[tuple[int, int]]:
    """Split a spatial dimension `length` into `num_tiles` overlapped `[start, end)` intervals.

    Boundaries are snapped toward `align` multiples where possible so UNet/DiT
    patchification stays aligned and avoids shape-change recompilations.
    """
    if num_tiles <= 1 or length <= 0:
        return [(0, length)]

    overlap = max(0, int(overlap))
    align = max(1, int(align))
    half_ov = overlap // 2

    # Compute base partition points
    cuts = [0]
    for i in range(1, num_tiles):
        raw = round(length * i / num_tiles)
        snapped = round(raw / align) * align if align > 1 else raw
        snapped = max(cuts[-1] + align, min(length - align * (num_tiles - i), snapped))
        cuts.append(snapped)
    cuts.append(length)

    tiles: list[tuple[int, int]] = []
    for i in range(num_tiles):
        s = cuts[i]
        e = cuts[i + 1]
        if i > 0 and half_ov > 0:
            s = max(0, s - half_ov)
            if align > 1:
                s = (s // align) * align
        if i < num_tiles - 1 and half_ov > 0:
            e = min(length, e + half_ov)
            if align > 1:
                e = min(length, ((e + align - 1) // align) * align)
        if e <= s:
            return [(0, length)]
        tiles.append((s, e))

    return tiles


def build_tile_blend_weights(
    tiles: list[tuple[int, int]],
    axis: int,
    ndim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Create broadcastable smooth linear feather weights for overlapped spatial tiles."""
    weights: list[torch.Tensor] = []
    num_tiles = len(tiles)
    for idx, (start, end) in enumerate(tiles):
        tile_len = end - start
        w = torch.ones(tile_len, device=device, dtype=dtype)
        if idx > 0:
            left_ov = min(tile_len, max(0, tiles[idx - 1][1] - start))
            if left_ov > 0:
                ramp = torch.linspace(0.0, 1.0, left_ov + 2, device=device, dtype=dtype)[1:-1]
                w[:left_ov] *= ramp
        if idx < num_tiles - 1:
            right_ov = min(tile_len, max(0, end - tiles[idx + 1][0]))
            if right_ov > 0:
                ramp = torch.linspace(1.0, 0.0, right_ov + 2, device=device, dtype=dtype)[1:-1]
                w[tile_len - right_ov:] *= ramp
        shape = [1] * ndim
        shape[axis] = tile_len
        weights.append(w.view(*shape))
    return weights


def auto_attach_parallel_devices(model: ModelPatcher, max_devices: int | None) -> ModelPatcher:
    """Attach multigpu clones automatically when `--parallel-devices` is configured.

    Skips when XLA SPMD is active (SPMD already shards single-image compute across all
    XLA chips inside one logical device) or when fewer than 2 devices are visible.
    """
    if max_devices is None:
        return model
    if comfy.model_management.xla_mode() and comfy.xla.is_spmd_enabled():
        return model
    if len(model.get_additional_models_with_key("multigpu")) > 0:
        return model

    all_devices = comfy.model_management.get_all_torch_devices(exclude_current=False)
    if len(all_devices) <= 1:
        return model

    target_count = len(all_devices) if max_devices <= 0 else min(max_devices, len(all_devices))
    if target_count <= 1:
        return model

    if model.cached_patcher_init is None:
        logging.warning(
            "Skipping --parallel-devices for %s: loader did not register cached_patcher_init.",
            model.model.__class__.__name__,
        )
        return model

    logging.info("Auto-enabling single-image parallel execution across %d devices.", target_count)
    return create_multigpu_deepclones(model, target_count, reuse_loaded=True)

