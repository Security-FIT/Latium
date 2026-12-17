"""Algorithm 1 orchestrator: Phase (i) z_i + sequential Phase (ii) updates with atomic rollback.

Preflight checks, conflict filtering, prefix generation, z-caching, CPU weight snapshots,
atomic rollback, and metadata construction are implemented below. Implement the core Algorithm 1
sequence in ``_run_memit_phases`` using guide.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from src.memit.compute_ks import compute_ks
from src.memit.compute_z import ComputeZResult, compute_z
from src.memit.config import MemitConfig
from src.memit.conflicts import NormalizedEditRequest, filter_conflicts
from src.memit.cov_storage import find_covariance_file, load_covariance_raw
from src.memit.hooks import module_device, restore_weights_in_place
from src.memit.prefix_gen import get_context_templates, tokenizer_identity
from src.memit.update import (
    apply_layer_delta_in_place,
    compute_current_h_L,
    compute_layer_residual,
    residual_scale_factor,
    solve_memit_layer_update,
)
from src.memit.z_cache import compute_z_cache_key, load_cached_z, save_cached_z


@dataclass
class MemitResult:
    """Output of ``run_memit`` consumed by ``src/editing/memit.py``."""

    orig_weights: dict[str, torch.Tensor]   # {module_name: orig_weight_cpu} for restore_fn
    probe_vector: torch.Tensor | None       # k^L_1 when u=1 (for bottom-rank-tokens), None when u>1
    metadata: dict[str, Any]


def _run_memit_phases(
    handler: Any,
    requests: Sequence[NormalizedEditRequest],
    *,
    config: MemitConfig,
    context_templates: Sequence[str],
    module_names: dict[int, str],
    res_scale: float,
    target_for: Callable[[NormalizedEditRequest], tuple[torch.Tensor, float | None, float | None]],
    load_layer_covariance: Callable[[int, int], torch.Tensor],
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """USER CORE (Krok 4 in guide.md): Execute MEMIT Algorithm 1 (Phase i -> sequential Phase ii).

    Returns ``(phase_diagnostics_dict, last_layer_first_key_or_none)``.
    """
    del handler, requests, config, context_templates, module_names, res_scale, target_for, load_layer_covariance
    raise NotImplementedError("Implement _run_memit_phases (MEMIT Algorithm 1) following Krok 4 in guide.md.")


def run_memit(
    handler: Any,
    cases: Sequence[dict[str, Any]],
    config: MemitConfig,
) -> MemitResult:
    """Execute full paper-faithful MEMIT (Algorithm 1) in place with complete atomic rollback on error."""
    config.validate()
    res_scale = residual_scale_factor(handler.model, config)

    conflict_report = filter_conflicts(
        cases,
        conflict_policy=config.conflict_policy,
        duplicate_policy=config.duplicate_policy,
    )
    requests = conflict_report.accepted
    if not requests:
        raise ValueError("No accepted edit requests remain after MEMIT Eq. (5) conflict filtering")

    context_templates = get_context_templates(
        handler,
        prefix_count=config.prefix_count,
        prefix_range=config.prefix_range,
        include_empty_prefix=config.include_empty_prefix,
        mode=config.prefix_mode,
        seed=config.seed,
    )

    model_name = str(handler.cfg.model.name)
    model_revision = getattr(handler.cfg.model, "revision", None)
    tok_id = tokenizer_identity(getattr(handler, "tokenizer", None))
    layers = config.layers
    solve_dtype = torch.float64 if config.solve_dtype == "float64" else torch.float32

    def target_for(req: NormalizedEditRequest) -> tuple[torch.Tensor, float | None, float | None]:
        cache_key = compute_z_cache_key(
            model_name=model_name,
            model_revision=model_revision,
            tokenizer_id=tok_id,
            config=config,
            prefixes=context_templates,
            prompt=req.prompt_template,
            subject=req.subject,
            target_new=req.target_new,
        )
        cached = load_cached_z(config.z_cache_dir, cache_key)
        if cached is not None:
            return cached, None, None
        res: ComputeZResult = compute_z(handler, req, context_templates=context_templates, config=config)
        save_cached_z(config.z_cache_dir, cache_key, res.z)
        return res.z, res.delta_norm, res.final_loss

    module_names = {layer: str(handler._layer_name_template).format(layer) for layer in layers}

    def load_layer_covariance(layer: int, expected_dim: int) -> torch.Tensor:
        cov_path = find_covariance_file(
            config.cov_dir,
            model_name,
            layer,
            dataset=config.mom2_dataset,
            n_samples=config.mom2_n_samples,
        )
        if cov_path is None:
            raise FileNotFoundError(
                f"Missing raw MEMIT covariance for {model_name} layer {layer} "
                f"(dataset={config.mom2_dataset}, n_samples={config.mom2_n_samples}) in {config.cov_dir}"
            )
        rec = load_covariance_raw(
            cov_path,
            expected_layer=layer,
            expected_dim=expected_dim,
            expected_model_name=model_name,
            expected_dataset=config.mom2_dataset,
            expected_n_samples=config.mom2_n_samples,
            expected_module_name=module_names[layer],
            dtype=solve_dtype,
        )
        return rec.cov

    # Snapshot every target weight directly to CPU (independent copy without extra GPU allocation).
    orig_weights: dict[str, torch.Tensor] = {
        name: handler._get_module(name).weight.detach().to(device="cpu", copy=True)
        for name in module_names.values()
    }

    try:
        phase_diag, last_layer_first_key = _run_memit_phases(
            handler,
            requests,
            config=config,
            context_templates=context_templates,
            module_names=module_names,
            res_scale=res_scale,
            target_for=target_for,
            load_layer_covariance=load_layer_covariance,
        )
        metadata = {
            "layers": list(layers),
            "target_layer": config.target_layer,
            "mom2_update_weight": config.mom2_update_weight,
            "requested_batch_size": len(cases),
            "batch_size": len(requests),
            "accepted_indices": list(conflict_report.accepted_indices),
            "accepted_case_ids": [req.case_id for req in requests],
            "dropped_conflict_case_ids": list(conflict_report.dropped_conflict_case_ids),
            "dropped_duplicate_case_ids": list(conflict_report.dropped_duplicate_case_ids),
            "rendered_prompt_conflict_case_ids": list(conflict_report.rendered_prompt_conflict_case_ids),
            "same_subject_multi_relation_count": conflict_report.same_subject_multi_relation_count,
            "residual_scale_factor": float(res_scale),
            **phase_diag,
        }
        return MemitResult(
            orig_weights=orig_weights,
            probe_vector=last_layer_first_key if len(requests) == 1 else None,
            metadata=metadata,
        )
    except BaseException as orig_exc:
        # Restore every snapshotted target layer; never suppress restoration failures silently.
        try:
            restore_weights_in_place(handler, orig_weights)
        except Exception as restore_exc:
            raise RuntimeError(
                f"MEMIT rollback failed after {type(orig_exc).__name__}: {restore_exc}"
            ) from orig_exc
        raise


__all__ = [
    "MemitResult",
    "_run_memit_phases",
    "apply_layer_delta_in_place",
    "compute_current_h_L",
    "compute_ks",
    "compute_layer_residual",
    "module_device",
    "run_memit",
    "solve_memit_layer_update",
]
