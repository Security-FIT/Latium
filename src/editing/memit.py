"""Latium EditMethod / BatchEditMethod adapter for paper-faithful MEMIT."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.editing.base import EditOutcome, PrerequisiteReport
from src.memit.config import MemitConfig, memit_config_fingerprint, resolve_memit_config
from src.memit.cov_storage import file_sha256, find_covariance_file
from src.memit.hooks import restore_weights_in_place


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _extract_model_and_overrides(cfg_or_model: Any) -> tuple[Any, Mapping[str, Any] | None]:
    """Accept either a full Hydra cfg (with ``.model`` + optional ``.memit``) or a model_cfg."""
    model_cfg = _get(cfg_or_model, "model", None)
    overrides = _get(cfg_or_model, "memit", None)
    return (model_cfg if model_cfg is not None else cfg_or_model), overrides


def _model_identity(model_cfg: Any) -> tuple[str, str | None]:
    name = str(_get(model_cfg, "name") or _get(model_cfg, "model_key") or "")
    rev = _get(model_cfg, "revision")
    return name, (str(rev) if rev else None)


def _locate_layer_covariances(config: MemitConfig, model_name: str) -> dict[int, Path | None]:
    return {
        layer: find_covariance_file(
            config.cov_dir,
            model_name,
            layer,
            dataset=config.mom2_dataset,
            n_samples=config.mom2_n_samples,
        )
        for layer in config.layers
    }


class MemitEditMethod:
    """MEMIT knowledge editing plugin supporting both single-case (u=1) and batch (u>=1) modes."""

    identifier = "memit"
    description = "Paper-faithful Mass-Editing Memory in a Transformer (Meng et al., ICLR 2023)."

    def resolve_config(self, cfg_or_model: Any, *, overrides: Mapping[str, Any] | None = None) -> MemitConfig:
        model_cfg, embedded_overrides = _extract_model_and_overrides(cfg_or_model)
        return resolve_memit_config(
            model_cfg,
            overrides=overrides if overrides is not None else embedded_overrides,
        )

    def validate_prerequisites(self, cfg_or_model: Any) -> PrerequisiteReport:
        """Verify exact non-inverted MEMIT covariance files exist for every layer in R."""
        model_cfg, _ = _extract_model_and_overrides(cfg_or_model)
        model_name, _ = _model_identity(model_cfg)
        try:
            config = self.resolve_config(cfg_or_model)
        except Exception as exc:
            return PrerequisiteReport(ok=False, method=self.identifier, model=model_name, detail=str(exc))

        paths = _locate_layer_covariances(config, model_name)
        found = tuple(str(p) for p in paths.values() if p is not None)
        missing = [layer for layer, p in paths.items() if p is None]
        if missing:
            return PrerequisiteReport(
                ok=False,
                method=self.identifier,
                model=model_name,
                detail=(
                    f"Missing raw MEMIT covariance files in {config.cov_dir} for layers {missing} "
                    f"(dataset={config.mom2_dataset}, n_samples={config.mom2_n_samples}). "
                    f"Run `python3 -m src memit-second-moment model=<model>`."
                ),
                files=found,
            )
        return PrerequisiteReport(
            ok=True,
            method=self.identifier,
            model=model_name,
            detail=f"Found raw MEMIT covariances for layers {list(config.layers)}",
            files=found,
        )

    def execution_fingerprint(self, cfg_or_model: Any) -> dict[str, Any] | None:
        """Return canonical fingerprint of resolved MEMIT profile + overrides + covariance digests."""
        model_cfg, _ = _extract_model_and_overrides(cfg_or_model)
        model_name, model_revision = _model_identity(model_cfg)
        try:
            config = self.resolve_config(cfg_or_model)
        except Exception:
            return None

        paths = _locate_layer_covariances(config, model_name)
        digests = {layer: file_sha256(p) if p is not None else "missing" for layer, p in paths.items()}
        return memit_config_fingerprint(
            config,
            model_name=model_name,
            model_revision=model_revision,
            covariance_fingerprints=digests,
        )

    def _run_core(self, handler: Any, cases: Sequence[dict[str, Any]]) -> EditOutcome:
        from src.memit.algorithm import run_memit

        config = self.resolve_config(getattr(handler, "cfg", None))
        result = run_memit(handler, list(cases), config)
        orig_weights = dict(result.orig_weights)

        return EditOutcome(
            success=True,
            probe_vector=result.probe_vector if len(cases) == 1 else None,
            metadata=dict(result.metadata),
            modified_weights={"proj": tuple(config.layers)},
            restorations=orig_weights,
            restore_fn=lambda: restore_weights_in_place(handler, orig_weights),
        )

    def apply(self, handler: Any, case: dict[str, Any]) -> EditOutcome:
        return self._run_core(handler, [case])

    def apply_batch(self, handler: Any, cases: Sequence[dict[str, Any]]) -> EditOutcome:
        return self._run_core(handler, cases)

    def evaluate(
        self,
        handler: Any,
        case: dict[str, Any],
        outcome: EditOutcome,
    ) -> dict[str, Any]:
        del outcome
        from src.evaluation.memit import evaluate_memit_case

        config = self.resolve_config(getattr(handler, "cfg", None))
        return evaluate_memit_case(handler, case, eval_prob_mode=config.eval_prob_mode)

    def evaluate_batch(
        self,
        handler: Any,
        cases: Sequence[dict[str, Any]],
        outcome: EditOutcome,
    ) -> list[dict[str, Any]]:
        del outcome
        from src.evaluation.memit import evaluate_memit_case

        config = self.resolve_config(getattr(handler, "cfg", None))
        return [evaluate_memit_case(handler, case, eval_prob_mode=config.eval_prob_mode) for case in cases]


__all__ = ["MemitEditMethod"]
