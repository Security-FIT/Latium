"""Phase (ii): Current H^L recomputation, residual R^l (Eq. 20), closed-form Delta^l (Eq. 14), and weight write.

Architecture validation, batched block-L capture, Linear/Conv1D orientation, and safe fp32 in-place
application are implemented below. Implement the core math in ``compute_layer_residual`` (Eq. 20)
and ``solve_memit_layer_update`` (Eq. 14) using guide.md.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import torch

from src.common.hooks import module_dict, resolve_block_output_name
from src.memit.config import MemitConfig
from src.memit.conflicts import NormalizedEditRequest
from src.memit.hooks import copy_weight_in_place
from src.memit.prefixes import capture_subject_activations

LOGGER = logging.getLogger(__name__)

# Architectures with nonlinear post-MLP normalization (f(m + Delta k) - f(m)), where additive Eq. (6) is approximate.
_NONLINEAR_POST_MLP_MODEL_TYPES = frozenset(
    {"gemma2", "gemma3", "gemma3_text", "gemma4", "gemma4_text", "olmo2", "olmo3"}
)


def compute_layer_residual(
    Z: torch.Tensor,
    H_L_cur: torch.Tensor,
    *,
    remaining_layers: int,
    residual_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """USER CORE (Krok 3A in guide.md): Compute MEMIT Eq. (20) layer residual ``R^l``.

    Returns ``(R_l_raw, R_l_effective)`` where ``R_l_raw = (Z - H_L_cur) / remaining_layers``
    and ``R_l_effective = R_l_raw / residual_scale``.
    """
    del Z, H_L_cur, remaining_layers, residual_scale
    raise NotImplementedError("Implement compute_layer_residual (MEMIT Eq. 20) following Krok 3 in guide.md.")


def solve_memit_layer_update(
    *,
    C_raw: torch.Tensor,
    K: torch.Tensor,
    R: torch.Tensor,
    mom2_update_weight: float,
    solve_dtype: torch.dtype = torch.float64,
    solve_jitter: float = 0.0,
    solve_device: torch.device | None = None,
) -> tuple[torch.Tensor, bool]:
    """USER CORE (Krok 3B in guide.md): Solve MEMIT Eq. (14) without explicit matrix inversion.

    Solves ``(lambda * C_raw + K @ K^T) X = K`` and returns ``(Delta = R @ X^T, used_lstsq_fallback)``.
    """
    del C_raw, K, R, mom2_update_weight, solve_dtype, solve_jitter, solve_device
    raise NotImplementedError("Implement solve_memit_layer_update (MEMIT Eq. 14) following Krok 3 in guide.md.")


def compute_current_h_L(
    handler: Any,
    requests: Sequence[NormalizedEditRequest],
    *,
    target_layer: int,
    micro_batch_size: int = 32,
) -> torch.Tensor:
    """Recompute clean unprefixed block-L hidden states ``H^L_cur`` of shape ``[d_model, u]`` (float32 CPU)."""
    modules = module_dict(handler.model)
    block_name = resolve_block_output_name(handler, modules, int(target_layer))
    vecs = capture_subject_activations(
        handler,
        modules[block_name],
        [req.prompt_template for req in requests],
        [req.subject for req in requests],
        capture_point="output",
        micro_batch_size=micro_batch_size,
    )
    return vecs.T.contiguous()  # [d_model, u]


def residual_scale_factor(model: torch.nn.Module, config: MemitConfig) -> float:
    """Validate architecture linearity (including nested ``text_config``) and return scalar MLP->residual multiplier."""
    model_cfg = getattr(model, "config", None)
    nested_text_cfg = getattr(model_cfg, "text_config", None)
    cfgs_to_check = [c for c in (model_cfg, nested_text_cfg) if c is not None]

    for cfg_obj in cfgs_to_check:
        model_type = str(getattr(cfg_obj, "model_type", "") or "").lower()
        if model_type in _NONLINEAR_POST_MLP_MODEL_TYPES and not config.experimental_nonlinear_mlp_block:
            raise ValueError(
                f"Model type {model_type!r} applies nonlinear post-MLP normalization (Eq. 6 is only approximate). "
                "Set memit.experimental_nonlinear_mlp_block=true to opt in explicitly."
            )

    for cfg_obj in cfgs_to_check:
        res_mult = getattr(cfg_obj, "residual_multiplier", None)
        if res_mult is not None and float(res_mult) > 0.0:
            return float(res_mult)
    return 1.0


def orient_delta_for_module(module: torch.nn.Module, delta_W: torch.Tensor) -> torch.Tensor:
    """Orient ``delta_W`` ([d_model, d_ff]) by module class, safe even for square weights."""
    weight = getattr(module, "weight", None)
    if weight is None:
        raise RuntimeError(f"Target module {type(module).__name__} has no weight parameter")

    if isinstance(module, torch.nn.Linear):
        oriented = delta_W  # [out_features=d_model, in_features=d_ff]
    elif type(module).__name__ == "Conv1D":
        oriented = delta_W.T  # [in_features=d_ff, out_features=d_model]
    else:
        raise TypeError(f"Unsupported W_out module type {type(module).__name__}; expected nn.Linear or HF Conv1D")

    if tuple(oriented.shape) != tuple(weight.shape):
        raise ValueError(
            f"Oriented delta shape {tuple(oriented.shape)} != module.weight shape {tuple(weight.shape)}"
        )
    return oriented


def apply_layer_delta_in_place(module: torch.nn.Module, delta_W: torch.Tensor) -> torch.Tensor:
    """Add oriented ``delta_W`` to ``module.weight`` in fp32, check finiteness/overflow, then copy in place."""
    oriented = orient_delta_for_module(module, delta_W)
    if not torch.isfinite(oriented).all():
        raise ValueError("Refusing to apply non-finite delta_W to module.weight")
    with torch.no_grad():
        base_fp32 = module.weight.detach().to(dtype=torch.float32)
        updated = (base_fp32 + oriented.to(device=base_fp32.device, dtype=torch.float32)).to(dtype=module.weight.dtype)
    if not torch.isfinite(updated).all():
        raise RuntimeError(f"Weight overflow/non-finite values after casting updated weight to {module.weight.dtype}")
    copy_weight_in_place(module, updated)
    return oriented


__all__ = [
    "LOGGER",
    "apply_layer_delta_in_place",
    "compute_current_h_L",
    "compute_layer_residual",
    "orient_delta_for_module",
    "residual_scale_factor",
    "solve_memit_layer_update",
]
