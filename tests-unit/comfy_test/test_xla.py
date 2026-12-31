import sys
import types
from unittest.mock import Mock

import pytest
import torch

import comfy.cli_args as cli_args
import comfy.model_management as model_management
import comfy.multigpu as comfy_multigpu
import comfy.xla as comfy_xla


class FakeXLADevice:
    def __init__(self, index=0):
        self.type = "xla"
        self.index = index

    def __str__(self):
        return f"xla:{self.index}"

    def __repr__(self):
        return f"device(type='xla', index={self.index})"

    def __eq__(self, other):
        return isinstance(other, FakeXLADevice) and self.index == other.index

    def __hash__(self):
        return hash(("xla", self.index))


def _install_fake_torch_xla(
    monkeypatch,
    *,
    modern_api=True,
    device_type="TPU",
    num_devices=4,
    memory_info=None,
    supports_readonly_cache=True,
    supports_eager=True,
    with_tpu_info=False,
    chip_type="v5e",
    chip_usages=None,
):
    xla_mod = types.ModuleType("torch_xla")
    core_mod = types.ModuleType("torch_xla.core")
    xm_mod = types.ModuleType("torch_xla.core.xla_model")
    xr_mod = types.ModuleType("torch_xla.runtime")
    dist_mod = types.ModuleType("torch_xla.distributed")
    spmd_mod = types.ModuleType("torch_xla.distributed.spmd")
    exp_mod = types.ModuleType("torch_xla.experimental")
    fsdp_mod = types.ModuleType("torch_xla.experimental.spmd_fully_sharded_data_parallel")

    calls = {
        "cache": [],
        "use_spmd": 0,
        "global_mesh": None,
        "mark_sharding": [],
        "eager_mode": [],
        "sync": [],
        "mark_step": 0,
        "wait_device_ops": 0,
        "compiled": [],
        "tpu_info_queries": 0,
    }

    if supports_readonly_cache:
        def initialize_cache(path, readonly=False):
            calls["cache"].append((path, readonly))
    else:
        def initialize_cache(path):
            calls["cache"].append((path, None))

    xr_mod.initialize_cache = initialize_cache
    xr_mod.device_type = lambda: device_type
    xr_mod.global_runtime_device_count = lambda: num_devices

    def use_spmd():
        calls["use_spmd"] += 1

    xr_mod.use_spmd = use_spmd

    class FakeMesh:
        def __init__(self, device_ids, mesh_shape, axis_names):
            self.device_ids = device_ids
            self.mesh_shape = mesh_shape
            self.axis_names = axis_names

    spmd_mod.Mesh = FakeMesh

    def set_global_mesh(mesh):
        calls["global_mesh"] = mesh

    def mark_sharding(tensor, mesh, spec):
        calls["mark_sharding"].append((tuple(tensor.shape), spec))
        return tensor

    spmd_mod.set_global_mesh = set_global_mesh
    spmd_mod.mark_sharding = mark_sharding

    if supports_eager:
        def eager_mode(enable):
            calls["eager_mode"].append(enable)

        exp_mod.eager_mode = eager_mode

    class FakeFSDPv2:
        def __init__(self, module):
            self.module = module

    fsdp_mod.SpmdFullyShardedDataParallel = FakeFSDPv2

    if modern_api:
        def xla_device_fn(index=None):
            return FakeXLADevice(0 if index is None else index)

        def xla_sync_fn(wait=False):
            calls["sync"].append(wait)

        def xla_compile_fn(module):
            calls["compiled"].append(module)
            return module

        xla_mod.device = xla_device_fn
        xla_mod.sync = xla_sync_fn
        xla_mod.compile = xla_compile_fn

    xm_mod.xla_device = lambda n=None: FakeXLADevice(0 if n is None else n)
    xm_mod.get_xla_supported_devices = lambda: [FakeXLADevice(i) for i in range(num_devices)]
    xm_mod.get_memory_info = (
        memory_info
        if callable(memory_info)
        else (lambda dev: memory_info or {"bytes_used": 2 * 1024**3, "bytes_limit": 16 * 1024**3})
    )

    def mark_step():
        calls["mark_step"] += 1

    def wait_device_ops():
        calls["wait_device_ops"] += 1

    xm_mod.mark_step = mark_step
    xm_mod.wait_device_ops = wait_device_ops

    xla_mod.core = core_mod
    core_mod.xla_model = xm_mod
    xla_mod.runtime = xr_mod
    xla_mod.distributed = dist_mod
    dist_mod.spmd = spmd_mod
    xla_mod.experimental = exp_mod

    modules = {
        "torch_xla": xla_mod,
        "torch_xla.core": core_mod,
        "torch_xla.core.xla_model": xm_mod,
        "torch_xla.runtime": xr_mod,
        "torch_xla.distributed": dist_mod,
        "torch_xla.distributed.spmd": spmd_mod,
        "torch_xla.experimental": exp_mod,
        "torch_xla.experimental.spmd_fully_sharded_data_parallel": fsdp_mod,
    }

    if with_tpu_info:
        tpu_pkg = types.ModuleType("tpu_info")
        tpu_dev = types.ModuleType("tpu_info.device")
        tpu_metrics = types.ModuleType("tpu_info.metrics")

        def get_local_chips():
            calls["tpu_info_queries"] += 1
            return (chip_type, num_devices)

        tpu_dev.get_local_chips = get_local_chips
        usages = chip_usages or [
            types.SimpleNamespace(memory_usage=2 * 1024**3, total_memory=16 * 1024**3)
            for _ in range(num_devices)
        ]
        tpu_metrics.get_chip_usage = lambda ct: usages
        tpu_pkg.device = tpu_dev
        tpu_pkg.metrics = tpu_metrics
        modules["tpu_info"] = tpu_pkg
        modules["tpu_info.device"] = tpu_dev
        modules["tpu_info.metrics"] = tpu_metrics
    else:
        monkeypatch.setitem(sys.modules, "tpu_info", None)
        monkeypatch.setitem(sys.modules, "tpu_info.device", None)
        monkeypatch.setitem(sys.modules, "tpu_info.metrics", None)

    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    return calls, FakeFSDPv2


@pytest.fixture(autouse=True)
def _reset_xla_state():
    comfy_xla.reset_state()
    yield
    comfy_xla.reset_state()


def test_cli_args_xla_and_parallel_parsing():
    parsed = cli_args.parser.parse_args([
        "--xla",
        "--xla-compile-model",
        "--xla-cache-dir", "/tmp/my_xla",
        "--xla-memory-limit", "32",
        "--parallel-devices", "4",
        "--parallel-mode", "spatial",
        "--parallel-spatial-overlap", "12",
    ])
    assert parsed.xla is True
    assert parsed.xla_spmd is False
    assert parsed.xla_compile_model is True
    assert parsed.xla_cache_dir == "/tmp/my_xla"
    assert parsed.xla_memory_limit == 32.0
    assert parsed.parallel_devices == 4
    assert parsed.parallel_mode == "spatial"
    assert parsed.parallel_spatial_overlap == 12

    # Bare --parallel-devices sets const=0 (use all visible devices)
    parsed_all = cli_args.parser.parse_args(["--parallel-devices"])
    assert parsed_all.parallel_devices == 0

    # Legacy underscore aliases and spmd modes remain supported
    parsed_legacy = cli_args.parser.parse_args([
        "--xla_spmd", "--xla-spmd-mode", "hybrid", "--xla_eager", "--xla_eager_compile"
    ])
    assert parsed_legacy.xla is False
    assert parsed_legacy.xla_spmd is True
    assert parsed_legacy.xla_spmd_mode == "hybrid"
    assert parsed_legacy.xla_eager is True
    assert parsed_legacy.xla_eager_compile is True

    # --xla and --xla-spmd are mutually exclusive
    with pytest.raises(SystemExit):
        cli_args.parser.parse_args(["--xla", "--xla-spmd"])


def test_enables_dynamic_vram_disabled_in_xla_mode(monkeypatch):
    monkeypatch.setattr(cli_args.args, "xla", True)
    monkeypatch.setattr(cli_args.args, "xla_spmd", False)
    monkeypatch.setattr(cli_args.args, "enable_dynamic_vram", True)
    assert cli_args.enables_dynamic_vram() is False

    monkeypatch.setattr(cli_args.args, "xla", False)
    monkeypatch.setattr(cli_args.args, "xla_spmd", True)
    assert cli_args.enables_dynamic_vram() is False


def test_xla_initialize_modern_and_legacy_apis(monkeypatch, tmp_path):
    cache_path = str(tmp_path / "hlo_cache")
    calls, _ = _install_fake_torch_xla(monkeypatch, modern_api=True, num_devices=2)

    state = comfy_xla.initialize(cache_dir=cache_path)
    assert state.initialized is True
    assert state.device_type == "TPU"
    assert calls["cache"] == [(cache_path, False)]
    assert comfy_xla.get_device() == FakeXLADevice(0)
    assert comfy_xla.get_device(1) == FakeXLADevice(1)
    assert len(comfy_xla.get_all_devices()) == 2
    assert "TPU" in comfy_xla.get_device_name(FakeXLADevice(0))

    comfy_xla.sync(wait=True)
    assert calls["sync"] == [True]
    comfy_xla.step_sync()
    assert calls["sync"] == [True, False]

    # Legacy torch_xla 2.4 fallback (no xla.device / xla.sync, 1-arg initialize_cache)
    comfy_xla.reset_state()
    calls_legacy, _ = _install_fake_torch_xla(
        monkeypatch, modern_api=False, supports_readonly_cache=False, num_devices=1
    )
    comfy_xla.initialize(cache_dir="none")
    assert calls_legacy["cache"] == []
    assert comfy_xla.get_device() == FakeXLADevice(0)
    comfy_xla.sync(wait=True)
    assert calls_legacy["mark_step"] == 1
    assert calls_legacy["wait_device_ops"] == 1


def test_xla_spmd_tensor_parallel_fsdp_and_hybrid_modes(monkeypatch):
    class ToyDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = torch.nn.Linear(512, 512)
            self.to_out = torch.nn.Linear(512, 512)
            self.fc1 = torch.nn.Linear(512, 1024)
            self.fc2 = torch.nn.Linear(1024, 512)
            self.tiny_proj = torch.nn.Linear(16, 16)  # below min dim -> not sharded

    # 4 chips auto -> TP (1, 4) for maximum single-image speed
    calls, FakeFSDPv2 = _install_fake_torch_xla(
        monkeypatch, num_devices=4, with_tpu_info=True, chip_type="v5e"
    )
    comfy_xla.initialize(spmd=True, spmd_mode="auto", cache_dir="none")
    assert calls["global_mesh"].mesh_shape == (1, 4)
    assert calls["global_mesh"].axis_names == ("fsdp", "model")
    assert len(comfy_xla.get_all_devices()) == 1

    patcher_tp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=ToyDiT()))
    assert comfy_xla.maybe_wrap_spmd(patcher_tp) is True
    # Column-parallel for to_q/fc1, row-parallel for to_out/fc2, tiny_proj untouched
    assert calls["mark_sharding"] == [
        ((512, 512), ("model", None)),
        ((512, 512), (None, "model")),
        ((1024, 512), ("model", None)),
        ((512, 1024), (None, "model")),
    ]
    # Idempotent on second call
    assert comfy_xla.maybe_wrap_spmd(patcher_tp) is False
    assert len(calls["mark_sharding"]) == 4

    # 8 chips auto -> Hybrid (2, 4) combining FSDPv2 + 4-way TP
    comfy_xla.reset_state()
    calls8, FakeFSDPv2_8 = _install_fake_torch_xla(
        monkeypatch, num_devices=8, with_tpu_info=True, chip_type="v5e"
    )
    comfy_xla.initialize(spmd=True, spmd_mode="auto", cache_dir="none")
    assert calls8["global_mesh"].mesh_shape == (2, 4)
    patcher_hyb = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=ToyDiT()))
    assert comfy_xla.maybe_wrap_spmd(patcher_hyb) is True
    assert len(calls8["mark_sharding"]) == 4
    assert isinstance(patcher_hyb.model.diffusion_model, FakeFSDPv2_8)

    # Explicit fsdp mode -> (4, 1) + FSDPv2 only
    comfy_xla.reset_state()
    calls_fsdp, FakeFSDPv2_f = _install_fake_torch_xla(
        monkeypatch, num_devices=4, with_tpu_info=True, chip_type="v5e"
    )
    comfy_xla.initialize(spmd=True, spmd_mode="fsdp", cache_dir="none")
    assert calls_fsdp["global_mesh"].mesh_shape == (4, 1)
    patcher_fsdp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=ToyDiT()))
    assert comfy_xla.maybe_wrap_spmd(patcher_fsdp) is True
    assert calls_fsdp["mark_sharding"] == []
    assert isinstance(patcher_fsdp.model.diffusion_model, FakeFSDPv2_f)


def test_xla_spmd_memory_reporting_ttl_cache_and_fallback(monkeypatch):
    # Modern TPU v5e uses 0.85 default fraction under SPMD and caches memory queries briefly
    calls, _ = _install_fake_torch_xla(
        monkeypatch, num_devices=4, with_tpu_info=True, chip_type="v5e"
    )
    comfy_xla.initialize(spmd=True, cache_dir="none")

    used, total = comfy_xla.get_memory_info()
    used2, total2 = comfy_xla.get_memory_info()
    assert isinstance(used, int) and isinstance(total, int)
    assert total == int(4 * 16 * 1024**3 * 0.85)
    assert used == int(4 * 2 * 1024**3 * 0.85)
    assert (used, total) == (used2, total2)
    # Second call served from TTL cache without hitting tpu-info again
    assert calls["tpu_info_queries"] == 1

    # soft_empty_cache invalidates memory cache
    comfy_xla.soft_empty_cache()
    comfy_xla.get_memory_info()
    assert calls["tpu_info_queries"] == 2

    # Legacy TPU v3 uses 1/3 fraction unless overridden
    comfy_xla.reset_state()
    _install_fake_torch_xla(monkeypatch, num_devices=8, with_tpu_info=True, chip_type="v3")
    comfy_xla.initialize(spmd=True, cache_dir="none")
    _, total_v3 = comfy_xla.get_memory_info()
    assert total_v3 == int(8 * 16 * 1024**3 * (1.0 / 3.0))

    # Missing tpu-info does NOT crash; falls back cleanly to --xla-memory-limit
    comfy_xla.reset_state()
    _install_fake_torch_xla(
        monkeypatch,
        num_devices=4,
        with_tpu_info=False,
        memory_info=lambda dev: (_ for _ in ()).throw(RuntimeError("SPMD unsupported")),
    )
    comfy_xla.initialize(spmd=True, cache_dir="none", memory_limit_gb=64.0)
    used_fb, total_fb = comfy_xla.get_memory_info()
    assert total_fb == 64 * 1024**3
    assert used_fb == 0


def test_xla_eager_and_compile_modes(monkeypatch):
    calls, _ = _install_fake_torch_xla(monkeypatch, modern_api=True, supports_eager=True)
    comfy_xla.initialize(eager=True, eager_compile=False, cache_dir="none")
    assert calls["eager_mode"] == [True]
    # Pure eager mode skips redundant step_sync
    comfy_xla.step_sync()
    assert calls["sync"] == []

    # --xla-compile-model works even without eager mode
    comfy_xla.reset_state()
    calls2, _ = _install_fake_torch_xla(monkeypatch, modern_api=True, supports_eager=True)
    comfy_xla.initialize(eager=False, compile_model=True, cache_dir="none")
    mod = torch.nn.Linear(4, 4)
    patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=mod))
    comfy_xla.prepare_model_for_sampling(patcher)
    assert calls2["compiled"] == [mod]
    # Idempotent on second call
    comfy_xla.prepare_model_for_sampling(patcher)
    assert len(calls2["compiled"]) == 1
    comfy_xla.step_sync()
    assert calls2["sync"] == [False]


def test_model_management_xla_integration_and_no_wasted_stalls(monkeypatch):
    calls, _ = _install_fake_torch_xla(monkeypatch, modern_api=True, num_devices=2)
    comfy_xla.initialize(cache_dir="none")

    dev = FakeXLADevice(0)
    monkeypatch.setattr(model_management, "cpu_state", model_management.CPUState.XLA)
    monkeypatch.setattr(model_management, "vram_state", model_management.VRAMState.NORMAL_VRAM)
    monkeypatch.setattr(model_management, "FORCE_FP32", False)
    monkeypatch.setattr(model_management, "SUPPORT_FP8_OPS", False)
    monkeypatch.setattr(model_management, "ENABLE_PYTORCH_ATTENTION", True)
    monkeypatch.setattr(model_management.args, "force_fp16", False)
    monkeypatch.setattr(model_management.args, "force_non_blocking", False)
    monkeypatch.setattr(model_management.args, "fp16_text_enc", False)
    monkeypatch.setattr(model_management.args, "bf16_text_enc", False)
    monkeypatch.setattr(model_management.args, "fp32_text_enc", False)
    monkeypatch.setattr(model_management.args, "fp8_e4m3fn_text_enc", False)
    monkeypatch.setattr(model_management.args, "fp8_e5m2_text_enc", False)

    assert model_management.xla_mode() is True
    assert model_management.is_device_xla(dev) is True
    assert model_management.get_torch_device() == FakeXLADevice(0)
    assert len(model_management.get_all_torch_devices()) == 2
    assert "TPU" in model_management.get_torch_device_name(dev)

    total, torch_total = model_management.get_total_memory(dev, torch_total_too=True)
    free, torch_free = model_management.get_free_memory(dev, torch_free_too=True)
    assert total == 16 * 1024**3
    assert torch_total == 2 * 1024**3
    assert free == 14 * 1024**3
    # torch_free is 0 on XLA so free_memory() never triggers spurious soft_empty_cache stalls
    assert torch_free == 0

    # reset_cast_buffers short-circuits on XLA with zero sync calls when buffers are empty
    monkeypatch.setattr(model_management, "STREAM_CAST_BUFFERS", {})
    monkeypatch.setattr(model_management, "STREAM_AIMDO_CAST_BUFFERS", {})
    monkeypatch.setattr(model_management, "DIRTY_MMAPS", set())
    model_management.reset_cast_buffers()
    assert calls["sync"] == []

    assert model_management.should_use_fp16(dev) is False
    assert model_management.should_use_bf16(dev) is True
    assert model_management.supports_fp64(dev) is False
    assert model_management.supports_int8_compute(dev) is False
    assert model_management.supports_fp8_compute(dev) is False
    monkeypatch.setattr(model_management, "SUPPORT_FP8_OPS", True)
    assert model_management.supports_fp8_compute(dev) is True

    assert model_management.text_encoder_device() == FakeXLADevice(0)
    assert model_management.text_encoder_dtype(dev) == torch.bfloat16
    assert model_management.device_supports_non_blocking(dev) is False
    assert model_management.xformers_enabled() is False
    assert model_management.pytorch_attention_flash_attention() is True

    assert model_management.is_oom(RuntimeError("RESOURCE_EXHAUSTED: Out of memory allocating HBM")) is True
    assert model_management.is_oom(RuntimeError("unrelated error")) is False

    model_management.synchronize()
    model_management.soft_empty_cache()
    assert calls["sync"] == [True, True]
    assert "XLA" in model_management.debug_memory_summary()

    # cast_to uses weight.to(...) directly for XLA devices
    fake_weight = Mock()
    fake_weight.device = torch.device("cpu")
    expected_result = object()
    fake_weight.to.return_value = expected_result
    out = model_management.cast_to(fake_weight, dtype=torch.bfloat16, device=dev)
    assert out is expected_result
    fake_weight.to.assert_called_once_with(device=dev, dtype=torch.bfloat16, non_blocking=False, copy=False)


def test_latent_preview_prepare_callback_xla_and_non_xla(monkeypatch):
    import latent_preview

    calls, FakeFSDPv2 = _install_fake_torch_xla(monkeypatch, modern_api=True, num_devices=2)
    comfy_xla.initialize(spmd=True, spmd_mode="fsdp", cache_dir="none")

    latent_fmt = types.SimpleNamespace(
        taesd_decoder_name=None,
        latent_rgb_factors=None,
        latent_rgb_factors_bias=None,
        latent_rgb_factors_reshape=None,
    )
    diff_model = torch.nn.Linear(4, 4)
    fake_model = types.SimpleNamespace(
        load_device=FakeXLADevice(0),
        model=types.SimpleNamespace(latent_format=latent_fmt, diffusion_model=diff_model),
    )

    # Non-XLA mode must not wrap or sync
    monkeypatch.setattr(model_management, "cpu_state", model_management.CPUState.CPU)
    cb_cpu = latent_preview.prepare_callback(fake_model, steps=2)
    cb_cpu(0, torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4, 4), 2)
    assert fake_model.model.diffusion_model is diff_model
    assert calls["sync"] == []

    # XLA SPMD mode wraps diffusion_model and syncs on each step
    monkeypatch.setattr(model_management, "cpu_state", model_management.CPUState.XLA)
    cb_xla = latent_preview.prepare_callback(fake_model, steps=2)
    assert getattr(cb_xla, "_comfy_xla_syncs", False) is True
    assert isinstance(fake_model.model.diffusion_model, FakeFSDPv2)
    cb_xla(0, torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4, 4), 2)
    cb_xla(1, torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4, 4), 2)
    assert calls["sync"] == [False, False]


def test_ops_sdpa_runs_cleanly_in_xla_mode(monkeypatch):
    import comfy.ops as comfy_ops

    monkeypatch.setattr(model_management, "cpu_state", model_management.CPUState.XLA)
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    out = comfy_ops.scaled_dot_product_attention(q, k, v)
    assert out.shape == q.shape


def test_samplers_outer_sample_dedup_sync_and_cpu_nonzero(monkeypatch):
    import comfy.samplers as comfy_samplers

    calls, FakeFSDPv2 = _install_fake_torch_xla(monkeypatch, modern_api=True, num_devices=2)
    comfy_xla.initialize(spmd=True, spmd_mode="fsdp", cache_dir="none")
    monkeypatch.setattr(model_management, "cpu_state", model_management.CPUState.XLA)

    dev = FakeXLADevice(0)
    diff_model = torch.nn.Linear(4, 4)
    patcher = Mock()
    patcher.load_device = dev
    patcher.model = types.SimpleNamespace(diffusion_model=diff_model)
    patcher.model_dtype.return_value = torch.bfloat16

    guider = comfy_samplers.CFGGuider.__new__(comfy_samplers.CFGGuider)
    guider.model_patcher = patcher
    guider.conds = {}
    guider.model_options = {}

    monkeypatch.setattr(
        comfy_samplers.comfy.sampler_helpers,
        "prepare_sampling",
        lambda mp, shape, conds, opts: (Mock(), conds, []),
    )
    monkeypatch.setattr(
        comfy_samplers.comfy.sampler_helpers,
        "prepare_model_patcher_multigpu_clones",
        lambda mp, loaded, opts: [],
    )
    monkeypatch.setattr(
        comfy_samplers.comfy.sampler_helpers,
        "cleanup_models",
        lambda conds, loaded: None,
    )
    monkeypatch.setattr(comfy_samplers, "cast_to_load_options", lambda *a, **kw: None)

    seen_nonzero = []

    def fake_inner_sample(noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        seen_nonzero.append(guider._latent_is_nonzero)
        assert callback is not None
        callback(0, latent_image, latent_image, 2)
        callback(1, latent_image, latent_image, 2)
        return latent_image

    guider.inner_sample = fake_inner_sample

    cpu_latent = torch.zeros(1, 4, 8, 8)
    fake_tensor = Mock()
    fake_tensor.shape = (1, 4, 8, 8)
    fake_tensor.to.return_value = fake_tensor

    # Pass a real CPU tensor for latent_image (patched .to so no real XLA device needed)
    class TrackedCPUZeroLatent(torch.Tensor):
        @staticmethod
        def __new__(cls):
            return torch.Tensor._make_subclass(cls, torch.zeros(1, 4, 8, 8))

        def to(self, *args, **kwargs):
            return fake_tensor

    out = guider.outer_sample(fake_tensor, TrackedCPUZeroLatent(), Mock(), fake_tensor, callback=None)
    assert out is fake_tensor
    assert seen_nonzero == [False]
    assert isinstance(patcher.model.diffusion_model, FakeFSDPv2)
    # 2 step syncs from injected callback + 1 post-sampling sync
    assert calls["sync"] == [False, False, False]

    # When callback already has _comfy_xla_syncs=True, outer_sample does NOT wrap/double-sync
    calls["sync"].clear()
    cb_already_syncing = Mock()
    cb_already_syncing._comfy_xla_syncs = True
    guider.outer_sample(fake_tensor, cpu_latent if False else TrackedCPUZeroLatent(), Mock(), fake_tensor, callback=cb_already_syncing)
    assert cb_already_syncing.call_count == 2
    # Only the 1 post-sampling sync from outer_sample (no extra per-step sync wrapper)
    assert calls["sync"] == [False]


def test_single_image_spatial_parallel_tiles_and_multigpu_execution(monkeypatch):
    import comfy.samplers as comfy_samplers

    tiles = comfy_multigpu.compute_spatial_tiles(length=64, num_tiles=2, overlap=8, align=8)
    assert tiles == [(0, 40), (24, 64)]

    weights = comfy_multigpu.build_tile_blend_weights(tiles, axis=3, ndim=4, device=torch.device("cpu"), dtype=torch.float32)
    acc = torch.zeros(1, 4, 64, 64)
    for (s, e), w in zip(tiles, weights):
        acc[:, :, :, s:e] += w
    assert torch.all(acc > 0)

    # End-to-end single-image (CFG=1) spatial split across 2 devices in _calc_cond_batch_multigpu
    dev0 = torch.device("cpu")

    class FakeSecondDevice:
        type = "cpu"
        index = 1

    dev1 = FakeSecondDevice()

    executed_devices = []

    class IdentityBaseModel:
        def __init__(self, tag):
            self.tag = tag
            self.current_patcher = Mock()
            self.current_patcher.apply_hooks.return_value = {}

        def memory_required(self, input_shape, cond_shapes=None):
            return 1024

        def apply_model(self, input_x, timestep, **c):
            executed_devices.append((self.tag, tuple(input_x.shape)))
            # Linear elementwise op: tile output equals exact slice of full image * 2.0 + 1.0
            return input_x * 2.0 + 1.0

    m0 = IdentityBaseModel("dev0")
    m1 = IdentityBaseModel("dev1")

    x_in = torch.randn(1, 4, 64, 64)
    timestep = torch.tensor([1.0])
    cond_entry = {
        "model_conds": {},
        "uuid": "u1",
    }
    model_options = {
        "multigpu_clones": {
            dev0: types.SimpleNamespace(model=m0),
            dev1: types.SimpleNamespace(model=m1),
        },
        "transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.0])},
        "parallel_mode": "spatial",
        "parallel_spatial_overlap": 8,
    }

    # Patch tensor.to so FakeSecondDevice stays on CPU in this unit test
    orig_to = torch.Tensor.to

    def fake_to(self, *args, **kwargs):
        if args and args[0] is dev1:
            return orig_to(self, torch.device("cpu"), *args[1:], **kwargs)
        if kwargs.get("device") is dev1:
            kwargs = dict(kwargs, device=torch.device("cpu"))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    monkeypatch.setattr(model_management, "get_free_memory", lambda d=None: 16 * 1024**3)

    outputs = comfy_samplers._calc_cond_batch_multigpu(m0, [[cond_entry]], x_in, timestep, model_options)
    # Both devices ran concurrently on spatial strips of the SAME single image!
    assert {tag for tag, _ in executed_devices} == {"dev0", "dev1"}
    assert all(shape == (1, 4, 64, 40) for _, shape in executed_devices)
    # Feathered recombination matches exact full-image linear transform within floating precision
    assert torch.allclose(outputs[0], x_in * 2.0 + 1.0, atol=1e-5)

    # Explicit spatial mode with 2 GPUs + CFG (pos + neg) splits Left half on dev0 and Right half on dev1
    # while respecting global-layout warmup (`spatial_start_percent=0.2`).
    cond_pos = {"model_conds": {}, "uuid": "pos"}
    cond_neg = {"model_conds": {}, "uuid": "neg"}

    # Step 0 / 10 (progress=0.0 < 0.2): runs full-frame CFG-parallel to lock global composition
    executed_devices.clear()
    model_options["parallel_spatial_start_percent"] = 0.2
    step_state = comfy_samplers._ParallelStepState(10)
    model_options["_parallel_step_state"] = step_state
    outputs_warmup = comfy_samplers._calc_cond_batch_multigpu(
        m0, [[cond_pos], [cond_neg]], x_in, timestep, model_options
    )
    assert {tag for tag, _ in executed_devices} == {"dev0", "dev1"}
    assert all(shape == (1, 4, 64, 64) for _, shape in executed_devices)
    assert torch.allclose(outputs_warmup[0], x_in * 2.0 + 1.0, atol=1e-5)
    assert torch.allclose(outputs_warmup[1], x_in * 2.0 + 1.0, atol=1e-5)

    # Step 2 / 10 (progress=0.2 >= 0.2): switches to Left/Right half-split with [pos, neg] batched per GPU!
    executed_devices.clear()
    step_state.step = 2
    outputs_split = comfy_samplers._calc_cond_batch_multigpu(
        m0, [[cond_pos], [cond_neg]], x_in, timestep, model_options
    )
    assert {tag for tag, _ in executed_devices} == {"dev0", "dev1"}
    assert all(shape == (2, 4, 64, 40) for _, shape in executed_devices)
    assert torch.allclose(outputs_split[0], x_in * 2.0 + 1.0, atol=1e-5)
    assert torch.allclose(outputs_split[1], x_in * 2.0 + 1.0, atol=1e-5)

    # Auto mode splits 48x48 (768x768 16x-VAE) latents when CFG=1 leaves GPU 1 idle
    executed_devices.clear()
    model_options["parallel_mode"] = "auto"
    x_small = torch.randn(1, 4, 48, 48)
    outputs_auto = comfy_samplers._calc_cond_batch_multigpu(
        m0, [[cond_entry]], x_small, timestep, model_options
    )
    assert {tag for tag, _ in executed_devices} == {"dev0", "dev1"}
    assert all(shape == (1, 4, 48, 32) for _, shape in executed_devices)
    assert torch.allclose(outputs_auto[0], x_small * 2.0 + 1.0, atol=1e-5)

    # Reference-latent conditioning (I2I / editing) skips spatial split so RoPE centering stays aligned
    import comfy.conds as comfy_conds
    executed_devices.clear()
    model_options["parallel_mode"] = "spatial"
    cond_i2i = {
        "model_conds": {"ref_latents": comfy_conds.CONDList([torch.randn(1, 4, 64, 64)])},
        "uuid": "i2i",
    }
    outputs_i2i = comfy_samplers._calc_cond_batch_multigpu(
        m0, [[cond_i2i]], x_in, timestep, model_options
    )
    assert executed_devices == [("dev0", (1, 4, 64, 64))]
    assert torch.allclose(outputs_i2i[0], x_in * 2.0 + 1.0, atol=1e-5)


class FakeTPUDevice:
    def __init__(self, index=0):
        self.type = "tpu"
        self.index = index

    def __str__(self):
        return f"tpu:{self.index}"

    def __repr__(self):
        return f"device(type='tpu', index={self.index})"

    def __eq__(self, other):
        return isinstance(other, FakeTPUDevice) and self.index == other.index

    def __hash__(self):
        return hash(("tpu", self.index))


def _install_fake_torchtpu(
    monkeypatch,
    *,
    num_devices=1,
    device_index=0,
    hw_name="TPU v5e",
    hbm_bytes=16 * 1024**3,
    free_bytes=14 * 1024**3,
    mem_info_raises=False,
    mem_stats=None,
    block_torch_xla=True,
):
    if block_torch_xla:
        monkeypatch.setitem(sys.modules, "torch_xla", None)
        monkeypatch.setitem(sys.modules, "torch_xla.core", None)
        monkeypatch.setitem(sys.modules, "torch_xla.core.xla_model", None)
        monkeypatch.setitem(sys.modules, "torch_xla.runtime", None)
    monkeypatch.setitem(sys.modules, "tpu_info", None)
    monkeypatch.setitem(sys.modules, "tpu_info.device", None)
    monkeypatch.setitem(sys.modules, "tpu_info.metrics", None)

    calls = {
        "sync": 0,
        "empty_cache": 0,
        "get_memory_info": 0,
        "set_device_index": [],
    }

    def _get_memory_info(dev_idx=None, /):
        calls["get_memory_info"] += 1
        if mem_info_raises:
            raise RuntimeError("get_memory_info unavailable")
        return (free_bytes, hbm_bytes)

    def _memory_stats(dev_idx=None, /):
        if callable(mem_stats):
            return mem_stats(dev_idx)
        return mem_stats if mem_stats is not None else {"reserved_bytes.all.current": hbm_bytes - free_bytes}

    def _synchronize(device=None, /):
        calls["sync"] += 1

    def _empty_cache():
        calls["empty_cache"] += 1

    def _set_device_index(idx, /):
        calls["set_device_index"].append(idx)
        if idx != device_index:
            raise ValueError(
                f"Cannot set TPU device to index {idx}, current process is bound to device index {device_index}."
            )

    fake_accel = types.SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: FakeTPUDevice(device_index),
        device_count=lambda: num_devices,
        current_device_index=lambda: device_index,
        set_device_index=_set_device_index,
        get_memory_info=_get_memory_info,
        memory_stats=_memory_stats,
        synchronize=_synchronize,
        empty_cache=_empty_cache,
    )
    monkeypatch.setattr(torch, "accelerator", fake_accel, raising=False)

    # Guard against calling TorchTPU internal-only torch.tpu.* helpers directly (PyTorch 2.11+).
    def _forbidden_internal(*args, **kwargs):
        raise RuntimeError("Internal to TorchTPU; use torch.accelerator.* instead.")

    fake_tpu_ns = types.SimpleNamespace(
        get_device_properties=lambda: types.SimpleNamespace(
            name=hw_name,
            hbm_bytes_per_device=hbm_bytes,
        ),
        is_available=_forbidden_internal,
        device_count=_forbidden_internal,
        synchronize=_forbidden_internal,
        set_device=_forbidden_internal,
    )
    monkeypatch.setattr(torch, "tpu", fake_tpu_ns, raising=False)
    return calls


def test_cli_args_tpu_alias_and_backend_flags():
    parsed = cli_args.parser.parse_args([
        "--tpu",
        "--xla-backend", "torch_tpu",
        "--tpu-eager-mode", "defer_and_fuse",
        "--xla-compile-model",
        "--xla-cache-dir", "/tmp/tpu_cache",
    ])
    assert parsed.xla is True
    assert parsed.xla_spmd is False
    assert parsed.xla_backend == "torch_tpu"
    assert parsed.tpu_eager_mode == "defer_and_fuse"
    assert parsed.xla_compile_model is True
    assert parsed.xla_cache_dir == "/tmp/tpu_cache"

    # --tpu and --xla-spmd remain mutually exclusive
    with pytest.raises(SystemExit):
        cli_args.parser.parse_args(["--tpu", "--xla-spmd"])


def test_torchtpu_auto_selected_without_torch_xla(monkeypatch):
    calls = _install_fake_torchtpu(monkeypatch, num_devices=4, device_index=0, hw_name="TPU v5e")
    monkeypatch.setenv("TORCH_TPU_DEFER_AND_FUSE", "1")
    monkeypatch.setenv("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", "/tmp/tpu_tier3_cache")

    assert comfy_xla.is_torchtpu_available() is True
    state = comfy_xla.initialize(cache_dir="/tmp/tpu_tier3_cache", compile_model=True)
    assert state.initialized is True
    assert comfy_xla.get_backend() == "torch_tpu"
    assert comfy_xla.is_torch_tpu() is True
    assert comfy_xla.is_torch_xla() is False
    assert state.tpu_eager_mode == "defer_and_fuse"
    assert state.cache_dir == "/tmp/tpu_tier3_cache"

    # Single-device-per-process semantics (torch_tpu#4164): always returns bound tpu:0
    assert comfy_xla.get_device() == FakeTPUDevice(0)
    assert comfy_xla.get_device(3) == FakeTPUDevice(0)
    assert comfy_xla.get_all_devices() == [FakeTPUDevice(0)]
    assert "TPU v5e" in comfy_xla.get_device_name(FakeTPUDevice(0))
    assert "TorchTPU" in comfy_xla.get_device_name(FakeTPUDevice(0))

    # step_sync and sync(wait=False) are non-blocking no-ops on TorchTPU
    comfy_xla.step_sync()
    comfy_xla.sync(wait=False)
    assert calls["sync"] == 0

    # sync(wait=True) calls torch.accelerator.synchronize()
    comfy_xla.sync(wait=True)
    assert calls["sync"] == 1

    # Memory queries use positional-only torch.accelerator.get_memory_info with TTL caching
    used, total = comfy_xla.get_memory_info()
    used2, total2 = comfy_xla.get_memory_info()
    assert (used, total) == (2 * 1024**3, 16 * 1024**3)
    assert (used2, total2) == (used, total)
    assert calls["get_memory_info"] == 1

    # soft_empty_cache synchronizes, empties accelerator cache, and invalidates memory cache
    comfy_xla.soft_empty_cache()
    assert calls["sync"] == 2
    assert calls["empty_cache"] == 1
    comfy_xla.get_memory_info()
    assert calls["get_memory_info"] == 2

    # torch.compile uses backend="tpu" and dynamic=False on TorchTPU
    compile_calls = []

    def fake_compile(mod, **kwargs):
        compile_calls.append((mod, kwargs))
        return mod

    monkeypatch.setattr(torch, "compile", fake_compile)
    mod = torch.nn.Linear(4, 4)
    patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=mod))
    comfy_xla.prepare_model_for_sampling(patcher)
    assert compile_calls == [(mod, {"backend": "tpu", "dynamic": False})]

    # Passing spmd=True on TorchTPU degrades gracefully without crashing when torch_xla is absent
    comfy_xla.reset_state()
    state_spmd = comfy_xla.initialize(spmd=True)
    assert state_spmd.backend == "torch_tpu"
    assert state_spmd.spmd is False


def test_torchtpu_memory_fallbacks_and_model_management_integration(monkeypatch):
    import latent_preview

    calls = _install_fake_torchtpu(
        monkeypatch,
        num_devices=1,
        hw_name="TPU v5e",
        hbm_bytes=16 * 1024**3,
        free_bytes=12 * 1024**3,
        mem_info_raises=True,
        mem_stats={"reserved_bytes.all.current": 3 * 1024**3},
    )
    comfy_xla.initialize()

    # Fallback from get_memory_info -> memory_stats + hbm_bytes_per_device
    used, total = comfy_xla.get_memory_info(bypass_cache=True)
    assert (used, total) == (3 * 1024**3, 16 * 1024**3)

    dev = FakeTPUDevice(0)
    monkeypatch.setattr(model_management, "cpu_state", model_management.CPUState.XLA)
    monkeypatch.setattr(model_management, "vram_state", model_management.VRAMState.NORMAL_VRAM)
    monkeypatch.setattr(model_management, "FORCE_FP32", False)
    monkeypatch.setattr(model_management, "ENABLE_PYTORCH_ATTENTION", True)
    monkeypatch.setattr(model_management.args, "force_fp16", False)
    monkeypatch.setattr(model_management.args, "force_non_blocking", False)
    monkeypatch.setattr(model_management.args, "fp16_text_enc", False)
    monkeypatch.setattr(model_management.args, "bf16_text_enc", False)
    monkeypatch.setattr(model_management.args, "fp32_text_enc", False)
    monkeypatch.setattr(model_management.args, "fp8_e4m3fn_text_enc", False)
    monkeypatch.setattr(model_management.args, "fp8_e5m2_text_enc", False)

    assert model_management.is_device_tpu(dev) is True
    assert model_management.is_device_xla(dev) is False
    assert model_management.get_torch_device() == FakeTPUDevice(0)
    assert model_management.get_all_torch_devices() == [FakeTPUDevice(0)]
    assert "TorchTPU" in model_management.get_torch_device_name(dev)

    total_m, torch_total_m = model_management.get_total_memory(dev, torch_total_too=True)
    free_m, torch_free_m = model_management.get_free_memory(dev, torch_free_too=True)
    assert (total_m, torch_total_m) == (16 * 1024**3, 3 * 1024**3)
    assert (free_m, torch_free_m) == (13 * 1024**3, 0)

    assert model_management.should_use_fp16(dev) is False
    assert model_management.should_use_bf16(dev) is True
    assert model_management.supports_fp64(dev) is False
    assert model_management.supports_int8_compute(dev) is False
    assert model_management.text_encoder_dtype(dev) == torch.bfloat16
    assert model_management.device_supports_non_blocking(dev) is False

    # set_torch_device safely handles single-process TorchTPU without raising ValueError
    model_management.set_torch_device(FakeTPUDevice(0))
    model_management.set_torch_device(FakeTPUDevice(2))
    assert calls["set_device_index"] == [2]

    # cast_to uses weight.to(...) directly for TPU devices
    fake_weight = Mock()
    fake_weight.device = torch.device("cpu")
    expected_result = object()
    fake_weight.to.return_value = expected_result
    assert model_management.cast_to(fake_weight, dtype=torch.bfloat16, device=dev) is expected_result
    fake_weight.to.assert_called_once_with(device=dev, dtype=torch.bfloat16, non_blocking=False, copy=False)

    assert "TorchTPU" in model_management.debug_memory_summary()

    # Latent2RGBPreviewer moves TPU tensors to CPU before linear RGB projection
    previewer = latent_preview.Latent2RGBPreviewer([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    moved_calls = []

    class FakeTPULatent:
        ndim = 4
        device = dev
        dtype = torch.bfloat16

        def __getitem__(self, idx):
            return self

        def to(self, **kwargs):
            moved_calls.append(kwargs)
            return torch.zeros(4, 4, 4, dtype=torch.float32)

    img = previewer.decode_latent_to_preview(FakeTPULatent())
    assert moved_calls == [{"device": "cpu", "dtype": torch.float32}]
    assert img.size == (4, 4)


def test_default_noise_sampler_cpu_generator_fallback(monkeypatch):
    from comfy.k_diffusion import sampling as k_sampling

    orig_gen = torch.Generator

    def fake_generator(device="cpu"):
        if str(device) != "cpu":
            raise RuntimeError(f"Device type {device} is not supported for torch.Generator")
        return orig_gen(device="cpu")

    monkeypatch.setattr(torch, "Generator", fake_generator)
    x = torch.zeros(1, 4, 4, 4)

    class FakeNonCPUTensor:
        device = FakeTPUDevice(0)
        dtype = torch.float32
        layout = torch.strided

        def size(self):
            return x.size()

    orig_to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a, **kw: orig_to(self, device="cpu") if kw.get("device") == FakeTPUDevice(0) else orig_to(self, *a, **kw),
    )

    sampler = k_sampling.default_noise_sampler(FakeNonCPUTensor(), seed=123)
    out = sampler(1.0, 0.5)
    assert out.shape == (1, 4, 4, 4)


def test_colab_notebook_valid_and_torchtpu_launch_cmd(monkeypatch, tmp_path):
    import ast
    import importlib.util
    import json
    from pathlib import Path

    nb_path = Path(__file__).resolve().parents[2] / "notebooks" / "comfyui_xla_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for src in code_cells:
        ast.parse(src)

    # Load Cell 5 helper functions cleanly via importlib (no exec) under a mocked TorchTPU-only Colab environment
    cell5_src = code_cells[4]
    prefix = cell5_src.split("comfy_cmd, comfy_env = build_comfy_cmd_and_env()")[0]
    mod_file = tmp_path / "cell5_helper.py"
    mod_file.write_text(
        f"HW_TYPE = 'TPU'\nGPU_COUNT = 0\nPERSIST_ROOT = {str(tmp_path)!r}\n" + prefix,
        encoding="utf-8",
    )
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "torch_tpu" else None,
    )
    spec = importlib.util.spec_from_file_location("colab_cell5_helper", mod_file)
    cell5_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cell5_mod)
    cell5_mod.TPU_EAGER_MODE = "defer_and_fuse"
    cell5_mod.XLA_COMPILE_MODEL = True
    cmd, env = cell5_mod.build_comfy_cmd_and_env()
    assert "--tpu" in cmd
    assert "--enable-cors-header" in cmd
    assert "--xla-spmd" not in cmd
    assert "--tpu-eager-mode" in cmd and "defer_and_fuse" in cmd
    assert "--xla-compile-model" in cmd
    assert "--xla-cache-dir" in cmd
    assert env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] == str(tmp_path / "xla_cache")
    assert env["TORCH_TPU_DEFER_AND_FUSE"] == "1"

    # Cell 2 must detect preinstalled torch_tpu and skip torch/torchvision/torchaudio from requirements.txt
    cell2_src = code_cells[1]
    assert 'find_spec("torch_tpu")' in cell2_src
    assert 'skip_pkgs.add("torchvision")' in cell2_src
    assert "torch_xla[tpu]" in cell2_src  # kept only for legacy PyTorch <= 2.9 fallback

    # Cell 5 must download cloudflared via aria2c, use HTTP/2 protocol, and offer colab-proxy fallback
    assert "ensure_cloudflared" in cell5_src
    assert '"aria2c"' in cell5_src
    assert '"-x", "16"' in cell5_src
    assert 'CF_PROTOCOL = "http2"' in cell5_src
    assert "get_colab_proxy_url" in cell5_src


def test_cfg_guider_multigpu_spatial_e2e_step_progression(monkeypatch):
    """End-to-end CFGGuider.sample -> outer_sample -> inner_sample -> KSAMPLER -> _calc_cond_batch_multigpu.

    Verifies that create_model_options_clone in inner_sample does NOT detach step tracking,
    that multigpu_options from auto_attach_parallel_devices survives into model_options,
    and that device 1 actually receives spatial tiles on steps >= spatial_start_percent.
    """
    import contextlib
    import comfy.model_sampling as model_sampling
    import comfy.samplers as comfy_samplers

    dev0 = torch.device("cpu")

    class FakeSecondDevice:
        type = "cpu"
        index = 1

        def __str__(self):
            return "fake:1"

    dev1 = FakeSecondDevice()
    calls = []
    context_devices = []

    class _FlowSampling(model_sampling.ModelSamplingDiscreteFlow, model_sampling.CONST):
        pass

    class FakeBaseModel:
        def __init__(self, tag):
            self.tag = tag
            self.model_sampling = _FlowSampling()
            self.current_patcher = None
            self.latent_shapes = None

        def memory_required(self, input_shape, cond_shapes=None):
            return 1024

        def extra_conds(self, **kwargs):
            return {}

        def extra_conds_shapes(self, **kwargs):
            return {}

        def process_latent_in(self, latent):
            return latent

        def process_latent_out(self, latent):
            return latent

        def get_writable_model(self, conds, noise_shape, model_options, device):
            return None

        def apply_model(self, input_x, timestep, **c):
            calls.append((self.tag, tuple(input_x.shape)))
            return input_x * 0.5

    class FakePatcher:
        def __init__(self, model, load_device, is_multigpu_base_clone=False):
            self.model = model
            self.model.current_patcher = self
            self.load_device = load_device
            self.offload_device = torch.device("cpu")
            self.is_multigpu_base_clone = is_multigpu_base_clone
            self.model_options = {"transformer_options": {}}
            self.wrappers = {}
            self.callbacks = {}
            self.hook_patches = {}
            self.hook_mode = comfy_samplers.comfy.hooks.EnumHookMode.MinVram
            self._additional_models = {}

        def model_dtype(self):
            return torch.float32

        def is_dynamic(self):
            return False

        def get_additional_models_with_key(self, key):
            return list(self._additional_models.get(key, []))

        def register_all_hook_patches(self, *args, **kwargs):
            pass

        def prepare_state(self, timestep, model_options):
            pass

        def apply_hooks(self, hooks=None):
            return {}

        def pre_run(self):
            pass

        def cleanup(self):
            pass

        def restore_hook_patches(self):
            pass

    m0 = FakeBaseModel("dev0")
    m1 = FakeBaseModel("dev1")
    p0 = FakePatcher(m0, dev0, is_multigpu_base_clone=False)
    p1 = FakePatcher(m1, dev1, is_multigpu_base_clone=True)
    p0_attached = FakePatcher(m0, dev0, is_multigpu_base_clone=False)
    p0_attached._additional_models["multigpu"] = [p1]
    p0_attached.model_options["multigpu_options"] = {
        dev0: {"relative_speed": 1.0},
        dev1: {"relative_speed": 1.0},
    }

    orig_to = torch.Tensor.to

    def fake_to(self, *args, **kwargs):
        if args and args[0] is dev1:
            return orig_to(self, torch.device("cpu"), *args[1:], **kwargs)
        if kwargs.get("device") is dev1:
            kwargs = dict(kwargs, device=torch.device("cpu"))
        return orig_to(self, *args, **kwargs)

    @contextlib.contextmanager
    def record_device_ctx(dev):
        context_devices.append(dev)
        yield

    seen_multigpu_options = []

    def fake_prepare_sampling(mp, shape, conds, opts):
        seen_multigpu_options.append("multigpu_options" in opts)
        return mp.model, conds, [p1]

    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    monkeypatch.setattr(model_management, "cuda_device_context", record_device_ctx)
    monkeypatch.setattr(model_management, "get_free_memory", lambda d=None: 16 * 1024**3)
    monkeypatch.setattr(model_management.args, "parallel_devices", 2)
    monkeypatch.setattr(model_management.args, "parallel_mode", "spatial")
    monkeypatch.setattr(model_management.args, "parallel_spatial_overlap", 8)
    monkeypatch.setattr(model_management.args, "parallel_spatial_start_percent", 0.2)
    monkeypatch.setattr(comfy_multigpu, "auto_attach_parallel_devices", lambda mp, n: p0_attached)
    monkeypatch.setattr(comfy_samplers.comfy.sampler_helpers, "prepare_sampling", fake_prepare_sampling)
    monkeypatch.setattr(comfy_samplers.comfy.sampler_helpers, "cleanup_models", lambda conds, loaded: None)

    guider = comfy_samplers.CFGGuider(p0)
    guider.set_conds([[torch.zeros(1, 1), {}]], [[torch.zeros(1, 1), {}]])
    guider.set_cfg(1.0)

    noise = torch.randn(1, 4, 64, 64)
    latent = torch.zeros(1, 4, 64, 64)
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float32)
    sampler = comfy_samplers.ksampler("euler")

    out = guider.sample(noise, latent, sampler, sigmas, disable_pbar=True, seed=42)
    assert out.shape == (1, 4, 64, 64)
    # multigpu_options attached during sample() was propagated into guider.model_options
    assert seen_multigpu_options == [True]
    # pre_run and cleanup for dev1 both ran inside cuda_device_context(dev1)
    assert dev1 in context_devices

    # 4 steps total with spatial_start_percent=0.2:
    # - Step 0 (0/4 = 0.0 < 0.2): full-frame warmup on dev0 only
    # - Steps 1, 2, 3 (0.25, 0.50, 0.75 >= 0.2): split into 2 tiles across dev0 + dev1!
    full_calls = [(tag, shape) for tag, shape in calls if shape == (1, 4, 64, 64)]
    tile_calls = [(tag, shape) for tag, shape in calls if shape == (1, 4, 64, 40)]
    assert full_calls == [("dev0", (1, 4, 64, 64))]
    assert len(tile_calls) == 6
    assert sum(1 for tag, _ in tile_calls if tag == "dev0") == 3
    assert sum(1 for tag, _ in tile_calls if tag == "dev1") == 3


def test_bypass_hook_device_and_auto_attach_without_cached_init(monkeypatch):
    from comfy.weight_adapter.bypass import BypassForwardHook

    class FakeDevice:
        def __init__(self, dev_type, index):
            self.type = dev_type
            self.index = index

    fake_gpu1 = FakeDevice("cuda", 1)
    fake_gpu0 = FakeDevice("cuda", 0)
    moved_to = []

    fake_module = types.SimpleNamespace(
        weight=types.SimpleNamespace(device=fake_gpu1, dtype=torch.float16),
        forward=lambda x: x,
    )
    hook = BypassForwardHook(fake_module, adapter=types.SimpleNamespace())
    monkeypatch.setattr(model_management, "get_torch_device", lambda: fake_gpu0)
    monkeypatch.setattr(hook, "_move_adapter_weights_to_device", lambda dev, dtype=None: moved_to.append((dev, dtype)))

    hook.inject()
    # Resident weight on cuda:1 must NOT fall back to cuda:0
    assert moved_to == [(fake_gpu1, torch.float16)]

    # auto_attach_parallel_devices warns and returns model when cached_patcher_init is missing
    fake_model = types.SimpleNamespace(
        cached_patcher_init=None,
        model=types.SimpleNamespace(__class__=type("CustomGGUF", (), {})),
        get_additional_models_with_key=lambda k: [],
    )
    monkeypatch.setattr(model_management, "xla_mode", lambda: False)
    monkeypatch.setattr(
        model_management,
        "get_all_torch_devices",
        lambda exclude_current=False: [torch.device("cpu"), fake_gpu1],
    )
    assert comfy_multigpu.auto_attach_parallel_devices(fake_model, 2) is fake_model






