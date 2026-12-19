"""Runtime device and precision policy shared by inference entry points."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import resource
import sys
from typing import ContextManager

import torch


PRECISION_CHOICES = ("auto", "fp16", "bf16", "fp32")


@dataclass(frozen=True)
class RuntimeDevicePolicy:
    device: torch.device
    precision: str
    model_dtype: torch.dtype | None
    autocast_dtype: torch.dtype | None

    def autocast(self) -> ContextManager:
        """Use autocast only on CUDA; MPS runs its explicitly-cast mixed model."""
        if self.device.type == "cuda" and self.autocast_dtype is not None:
            return torch.autocast("cuda", dtype=self.autocast_dtype)
        return nullcontext()


def resolve_runtime_device(
    device: str | torch.device, precision: str = "auto"
) -> RuntimeDevicePolicy:
    resolved = torch.device(device)
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA was requested ({resolved}) but is not available")
    elif resolved.type == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but torch.backends.mps.is_available() is false")
    elif resolved.type != "cpu":
        raise ValueError(f"Unsupported inference device: {resolved}")

    if precision not in PRECISION_CHOICES:
        raise ValueError(f"Unsupported precision {precision!r}; choose from {PRECISION_CHOICES}")

    effective = precision
    if effective == "auto":
        effective = {"cuda": "bf16", "mps": "fp16", "cpu": "fp32"}[resolved.type]

    dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[effective]
    autocast_dtype = dtype if resolved.type == "cuda" and effective != "fp32" else None
    model_dtype = dtype if resolved.type != "cuda" or precision != "auto" else None
    return RuntimeDevicePolicy(
        device=resolved,
        precision=effective,
        model_dtype=model_dtype,
        autocast_dtype=autocast_dtype,
    )


def synchronize_device(device: str | torch.device) -> None:
    resolved = torch.device(device)
    if resolved.type == "cuda":
        torch.cuda.synchronize(resolved)
    elif resolved.type == "mps":
        torch.mps.synchronize()


def coerce_supported_dtype(
    tensor: torch.Tensor, device: str | torch.device
) -> torch.Tensor:
    """Cast host dtypes that the target accelerator cannot represent."""
    resolved = torch.device(device)
    if resolved.type == "mps" and tensor.dtype == torch.float64:
        return tensor.to(torch.float32)
    return tensor


def device_memory_bytes(device: str | torch.device) -> dict[str, int]:
    resolved = torch.device(device)
    if resolved.type == "cuda":
        return {
            "allocated": int(torch.cuda.memory_allocated(resolved)),
            "reserved": int(torch.cuda.memory_reserved(resolved)),
        }
    if resolved.type == "mps":
        memory = {"allocated": int(torch.mps.current_allocated_memory())}
        driver_allocated = getattr(torch.mps, "driver_allocated_memory", None)
        if driver_allocated is not None:
            memory["driver"] = int(driver_allocated())
        return memory
    return {}


def process_memory_bytes() -> dict[str, int]:
    """Return current and peak resident memory for the policy process."""
    memory: dict[str, int] = {}
    try:
        import psutil

        process = psutil.Process()
        memory["rss"] = int(process.memory_info().rss)
        try:
            memory["uss"] = int(process.memory_full_info().uss)
        except (AttributeError, OSError, psutil.Error):
            pass
    except (ImportError, OSError):
        pass

    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux and most other Unix platforms report KiB.
    if sys.platform != "darwin":
        peak_rss *= 1024
    memory["peak_rss"] = peak_rss
    return memory


def parameter_dtype_distribution(model: torch.nn.Module) -> dict[str, int]:
    """Return parameter element counts grouped by dtype."""
    counts: dict[str, int] = {}
    for parameter in model.parameters():
        key = str(parameter.dtype).removeprefix("torch.")
        counts[key] = counts.get(key, 0) + parameter.numel()
    return counts


def format_memory(memory: dict[str, int]) -> str:
    if not memory:
        return "n/a"
    return ", ".join(f"{key}={value / (1024**3):.2f} GiB" for key, value in memory.items())
