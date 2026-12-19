from contextlib import nullcontext

import pytest
import torch

from g05.models.g05.model.modules import get_safe_dtype
from g05.utils.common.device import (
    RuntimeDevicePolicy,
    coerce_supported_dtype,
    process_memory_bytes,
    resolve_runtime_device,
    synchronize_device,
)


def test_cpu_auto_uses_fp32_without_autocast():
    runtime = resolve_runtime_device("cpu", "auto")

    assert runtime.device == torch.device("cpu")
    assert runtime.precision == "fp32"
    assert runtime.model_dtype == torch.float32
    assert runtime.autocast_dtype is None
    assert isinstance(runtime.autocast(), type(nullcontext()))


def test_mps_auto_uses_explicit_fp16_without_autocast(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    runtime = resolve_runtime_device("mps", "auto")

    assert runtime.precision == "fp16"
    assert runtime.model_dtype == torch.float16
    assert runtime.autocast_dtype is None
    assert isinstance(runtime.autocast(), type(nullcontext()))


def test_cuda_auto_preserves_bf16_autocast(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = []
    monkeypatch.setattr(
        torch,
        "autocast",
        lambda device_type, dtype: calls.append((device_type, dtype)) or nullcontext(),
    )
    runtime = resolve_runtime_device("cuda", "auto")

    assert runtime.precision == "bf16"
    assert runtime.model_dtype is None
    with runtime.autocast():
        pass
    assert calls == [("cuda", torch.bfloat16)]


def test_requested_unavailable_accelerator_fails(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS was requested"):
        resolve_runtime_device("mps", "fp16")


def test_synchronize_uses_target_device(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(("cuda", device)))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append(("mps", None)))

    synchronize_device("cpu")
    synchronize_device("cuda:2")
    synchronize_device("mps")

    assert calls == [("cuda", torch.device("cuda:2")), ("mps", None)]


def test_runtime_policy_rejects_unknown_precision():
    with pytest.raises(ValueError, match="Unsupported precision"):
        resolve_runtime_device("cpu", "int8")


def test_mps_coerces_float64_inputs_only():
    fp64 = torch.tensor([1.0], dtype=torch.float64)
    fp32 = torch.tensor([1.0], dtype=torch.float32)
    integer = torch.tensor([1], dtype=torch.int64)

    assert coerce_supported_dtype(fp64, "mps").dtype == torch.float32
    assert coerce_supported_dtype(fp64, "cpu").dtype == torch.float64
    assert coerce_supported_dtype(fp32, "mps") is fp32
    assert coerce_supported_dtype(integer, "mps") is integer


def test_explicit_runtime_policy_context_is_reusable():
    runtime = RuntimeDevicePolicy(
        device=torch.device("cpu"),
        precision="fp32",
        model_dtype=torch.float32,
        autocast_dtype=None,
    )
    with runtime.autocast():
        assert True


def test_mps_sinusoidal_dtype_avoids_unsupported_float64():
    assert get_safe_dtype(torch.float64, "mps") == torch.float32
    assert get_safe_dtype(torch.float64, "cpu") == torch.float64
    assert get_safe_dtype(torch.float64, "cuda") == torch.float64


def test_process_memory_reports_positive_peak_rss():
    memory = process_memory_bytes()

    assert memory["peak_rss"] > 0
    if "rss" in memory:
        assert memory["rss"] > 0
