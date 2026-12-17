"""Multi-layer pre-hook lifecycle, early stopping, and safe in-place weight helpers for MEMIT."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch

from src.common.hooks import hidden_from_output, replace_hidden, temporary_hooks


class EarlyStopForward(RuntimeError):
    """Stop a forward pass immediately after capturing the deepest required layer."""


@contextmanager
def temporary_pre_hooks(hooks: Iterable[tuple[torch.nn.Module, Any]]) -> Iterator[None]:
    """Register forward pre-hooks and guarantee removal even on exception or early stop."""
    handles = []
    try:
        for module, hook in hooks:
            handles.append(module.register_forward_pre_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def module_device(handler: Any, module_name: str) -> torch.device:
    """Resolve the execution device for ``module_name`` (supports multi-GPU device maps)."""
    getter = getattr(handler, "get_module_device", None)
    if callable(getter):
        return torch.device(getter(module_name))
    module = handler._get_module(module_name)
    for param in module.parameters():
        return param.device
    for buf in module.buffers():
        return buf.device
    return torch.device("cpu")


@contextmanager
def restore_requires_grad(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily freeze model parameters and restore every ``requires_grad`` flag on exit."""
    saved = [(param, bool(param.requires_grad)) for param in model.parameters()]
    try:
        for param, _ in saved:
            param.requires_grad_(False)
        yield
    finally:
        for param, flag in saved:
            param.requires_grad_(flag)


def copy_weight_in_place(module: torch.nn.Module, new_weight: torch.Tensor) -> None:
    """Overwrite ``module.weight`` in place without replacing the Parameter or allocating extra GPU copy."""
    weight = getattr(module, "weight", None)
    if weight is None:
        raise RuntimeError(f"Target module {type(module).__name__} has no weight parameter")
    if tuple(new_weight.shape) != tuple(weight.shape):
        raise ValueError(
            f"Weight shape mismatch during in-place copy: expected {tuple(weight.shape)}, got {tuple(new_weight.shape)}"
        )
    if not torch.isfinite(new_weight).all():
        raise ValueError("Refusing to write non-finite values into module.weight")
    with torch.no_grad():
        # Tensor.copy_ handles CPU->GPU transfer and dtype cast directly into the existing buffer.
        weight.copy_(new_weight)


def restore_weights_in_place(handler: Any, orig_weights: Mapping[str, torch.Tensor]) -> None:
    """Attempt in-place restoration of EVERY module in ``orig_weights``; surface any failure."""
    failures: list[tuple[str, Exception]] = []
    for module_name, orig_w in orig_weights.items():
        try:
            copy_weight_in_place(handler._get_module(module_name), orig_w)
        except Exception as exc:
            failures.append((module_name, exc))
    if failures:
        if len(failures) == 1:
            raise failures[0][1]
        detail = "; ".join(f"{name}: {exc}" for name, exc in failures)
        raise RuntimeError(f"Failed to restore {len(failures)} MEMIT weights: {detail}") from failures[0][1]


__all__ = [
    "EarlyStopForward",
    "copy_weight_in_place",
    "hidden_from_output",
    "module_device",
    "replace_hidden",
    "restore_requires_grad",
    "restore_weights_in_place",
    "temporary_hooks",
    "temporary_pre_hooks",
]
