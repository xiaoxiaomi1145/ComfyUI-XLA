import sys
import types
from unittest.mock import Mock

import pytest
import torch

import comfy.cli_args as cli_args
import comfy.model_management as model_management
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
        "eager_mode": [],
        "sync": [],
        "mark_step": 0,
        "wait_device_ops": 0,
        "compiled": [],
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

    spmd_mod.set_global_mesh = set_global_mesh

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

        tpu_dev.get_local_chips = lambda: (chip_type, num_devices)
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


def test_cli_args_xla_parsing_and_aliases():
    parsed = cli_args.parser.parse_args(["--xla", "--xla-cache-dir", "/tmp/my_xla", "--xla-memory-limit", "32"])
    assert parsed.xla is True
    assert parsed.xla_spmd is False
    assert parsed.xla_cache_dir == "/tmp/my_xla"
    assert parsed.xla_memory_limit == 32.0

    # Legacy underscore aliases remain supported
    parsed_legacy = cli_args.parser.parse_args(["--xla_spmd", "--xla_eager", "--xla_eager_compile"])
    assert parsed_legacy.xla is False
    assert parsed_legacy.xla_spmd is True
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


def test_xla_spmd_memory_reporting_and_fallback(monkeypatch):
    # Modern TPU v5e uses 0.85 default fraction under SPMD
    calls, FakeFSDPv2 = _install_fake_torch_xla(
        monkeypatch, num_devices=4, with_tpu_info=True, chip_type="v5e"
    )
    comfy_xla.initialize(spmd=True, cache_dir="none")
    assert calls["use_spmd"] == 1
    assert calls["global_mesh"].mesh_shape == (4, 1)
    assert calls["global_mesh"].axis_names == ("fsdp", "model")
    assert len(comfy_xla.get_all_devices()) == 1

    used, total = comfy_xla.get_memory_info()
    assert isinstance(used, int) and isinstance(total, int)
    assert total == int(4 * 16 * 1024**3 * 0.85)
    assert used == int(4 * 2 * 1024**3 * 0.85)

    # FSDPv2 wrapping is idempotent
    patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=torch.nn.Linear(4, 4)))
    assert comfy_xla.maybe_wrap_spmd(patcher) is True
    assert isinstance(patcher.model.diffusion_model, FakeFSDPv2)
    assert comfy_xla.maybe_wrap_spmd(patcher) is False

    # Legacy TPU v3 uses 1/3 fraction unless overridden
    comfy_xla.reset_state()
    _install_fake_torch_xla(monkeypatch, num_devices=8, with_tpu_info=True, chip_type="v3")
    comfy_xla.initialize(spmd=True, cache_dir="none")
    _, total_v3 = comfy_xla.get_memory_info()
    assert total_v3 == int(8 * 16 * 1024**3 * (1.0 / 3.0))

    # Missing tpu-info does NOT crash; falls back cleanly to --xla-memory-limit or xm/RAM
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

    comfy_xla.reset_state()
    calls2, _ = _install_fake_torch_xla(monkeypatch, modern_api=True, supports_eager=True)
    comfy_xla.initialize(eager=True, eager_compile=True, cache_dir="none")
    mod = torch.nn.Linear(4, 4)
    patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=mod))
    comfy_xla.prepare_model_for_sampling(patcher)
    assert calls2["compiled"] == [mod]
    # Idempotent on second call
    comfy_xla.prepare_model_for_sampling(patcher)
    assert len(calls2["compiled"]) == 1
    # Eager+compile still performs step_sync
    comfy_xla.step_sync()
    assert calls2["sync"] == [False]


def test_model_management_xla_integration(monkeypatch):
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
    assert torch_free == 14 * 1024**3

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
    comfy_xla.initialize(spmd=True, cache_dir="none")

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


def test_samplers_outer_sample_prepares_xla_and_injects_sync_callback(monkeypatch):
    import comfy.samplers as comfy_samplers

    calls, FakeFSDPv2 = _install_fake_torch_xla(monkeypatch, modern_api=True, num_devices=2)
    comfy_xla.initialize(spmd=True, cache_dir="none")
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

    def fake_inner_sample(noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        assert callback is not None
        callback(0, latent_image, latent_image, 2)
        callback(1, latent_image, latent_image, 2)
        return latent_image

    guider.inner_sample = fake_inner_sample

    fake_tensor = Mock()
    fake_tensor.shape = (1, 4, 8, 8)
    fake_tensor.to.return_value = fake_tensor

    out = guider.outer_sample(fake_tensor, fake_tensor, Mock(), fake_tensor, callback=None)
    assert out is fake_tensor
    assert isinstance(patcher.model.diffusion_model, FakeFSDPv2)
    # 2 step syncs from injected callback + 1 post-sampling sync
    assert calls["sync"] == [False, False, False]


