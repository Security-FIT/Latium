"""
:copyright: 2025 Jakub Res
:license: MIT
:author: Matej Olexa <olexa.matej@gmail.com>
:author: Jakub Res <iresj@fit.vut.cz>
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


@dataclass(frozen=True)
class PrerequisiteReport:
    ok: bool
    method: str
    model: str
    detail: str = ""
    files: tuple[str, ...] = ()


@dataclass
class EditOutcome:
    success: bool = True
    probe_vector: Any = None
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    modified_weights: dict[str, tuple[int, ...] | None] = field(default_factory=dict)
    restorations: dict[str, Any] = field(default_factory=dict, repr=False)
    restore_fn: Optional[Callable[[], None]] = field(default=None, repr=False)


class EditMethod(Protocol):
    identifier: str
    description: str

    def apply(self, handler: Any, case: dict[str, Any]) -> EditOutcome:
        """Apply an edit, rolling it back before raising and returning restoration state on success."""
        ...

    def evaluate(
        self,
        handler: Any,
        case: dict[str, Any],
        outcome: EditOutcome,
    ) -> dict[str, Any]:
        """Evaluate an applied edit while the edited model is still resident."""
        ...


class BatchEditMethod(EditMethod, Protocol):
    def apply_batch(self, handler: Any, cases: Sequence[dict[str, Any]]) -> EditOutcome:
        """Apply one simultaneous multi-fact edit to ``cases`` (rolling back before raising)."""
        ...

    def evaluate_batch(
        self,
        handler: Any,
        cases: Sequence[dict[str, Any]],
        outcome: EditOutcome,
    ) -> list[dict[str, Any]]:
        """Evaluate every case in ``cases`` while the batch-edited model is still resident."""
        ...


def method_execution_fingerprint(method: Any, model_cfg: Any) -> Optional[dict[str, Any]]:
    """Return optional method-specific execution fingerprint for structural cache invalidation."""
    provider = getattr(method, "execution_fingerprint", None)
    if callable(provider):
        return provider(model_cfg)
    return None


def check_method_prerequisites(
    method: Any,
    method_name: str,
    model_cfg: Any,
) -> PrerequisiteReport:
    """Validate optional method-specific prerequisites before loading a model."""
    validator = getattr(method, "validate_prerequisites", None)
    if callable(validator):
        return validator(model_cfg)
    return PrerequisiteReport(
        ok=True,
        method=str(method_name),
        model=str(getattr(model_cfg, "name", "")),
    )


def restore_edit(handler: Any, outcome: Optional[EditOutcome]) -> None:
    """Restore model state after an edit via restore_fn or weight restorations."""
    hook_error: Optional[Exception] = None
    restore_error: Optional[Exception] = None

    remove_hooks = getattr(handler, "remove_hooks", None)
    if callable(remove_hooks):
        try:
            remove_hooks()
        except Exception as exc:
            hook_error = exc

    if outcome is not None:
        if outcome.restore_fn is not None:
            try:
                outcome.restore_fn()
            except Exception as exc:
                restore_error = exc
        elif outcome.restorations:
            import torch

            for module_name, old_weight in outcome.restorations.items():
                try:
                    handler._get_module(module_name).weight = torch.nn.Parameter(old_weight)
                except Exception as exc:
                    if restore_error is None:
                        restore_error = exc

    if restore_error is not None and hook_error is not None:
        raise restore_error from hook_error
    if restore_error is not None:
        raise restore_error
    if hook_error is not None:
        raise hook_error


def modified_weight_layers(
    modified_weights: Optional[Mapping[str, Any]],
) -> tuple[tuple[int, ...], bool]:
    """Return sorted edited layer indices and whether any family modified all layers."""
    if not isinstance(modified_weights, Mapping) or not modified_weights:
        return (), False
    layers: set[int] = set()
    modified_all = False
    for raw_layers in modified_weights.values():
        if raw_layers is None:
            modified_all = True
            continue
        for layer in raw_layers:
            layers.add(int(layer))
    return tuple(sorted(layers)), modified_all


__all__ = [
    "BatchEditMethod",
    "EditMethod",
    "EditOutcome",
    "PrerequisiteReport",
    "check_method_prerequisites",
    "method_execution_fingerprint",
    "modified_weight_layers",
    "restore_edit",
]
