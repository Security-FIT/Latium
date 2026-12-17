"""Typed, validated, and fingerprinted configuration for paper-faithful MEMIT."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf

from src.common.config import strict_bool
from src.common.model_config import canonical_model_name

MEMIT_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config" / "memit"
MEMIT_ALGORITHM_VERSION = "memit_paper_v1"

_NULLABLE_FIELDS = frozenset({"early_stop_loss", "z_cache_dir", "batch_size"})
_BOOL_FIELDS = frozenset(
    {"strict_contiguous_layers", "include_empty_prefix", "experimental_nonlinear_mlp_block"}
)
_PATH_FIELDS = frozenset({"cov_dir", "z_cache_dir"})
_LOWER_STR_FIELDS = frozenset(
    {
        "mom2_dataset",
        "mom2_dtype",
        "v_optimizer",
        "loss_reduction",
        "prefix_mode",
        "solve_dtype",
        "conflict_policy",
        "duplicate_policy",
        "eval_prob_mode",
        "kl_position",
        "key_prompt_mode",
        "context_averaging",
        "layer_source",
    }
)


def _check_choice(name: str, value: str, allowed: set[str]) -> None:
    if value not in allowed:
        raise ValueError(f"Unsupported {name}: {value!r} (expected one of {sorted(allowed)})")


def _check_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


def _check_non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")


@dataclass(frozen=True)
class MemitConfig:
    """Complete, validated MEMIT hyperparameter configuration (isolated from ROME defaults)."""

    layers: tuple[int, ...]
    strict_contiguous_layers: bool = True
    mom2_update_weight: float = 15000.0
    mom2_dataset: str = "wikitext"
    mom2_n_samples: int = 100000
    mom2_dtype: str = "float32"
    v_num_grad_steps: int = 25
    v_lr: float = 0.5
    v_optimizer: str = "adam"
    loss_reduction: str = "sum"
    clamp_norm_factor: float = 0.75
    include_empty_prefix: bool = True
    prefix_count: int = 10
    prefix_range: tuple[int, int] = (2, 10)
    prefix_mode: str = "self"
    solve_dtype: str = "float64"
    solve_jitter: float = 0.0
    conflict_policy: str = "drop"
    duplicate_policy: str = "dedup"
    eval_prob_mode: str = "sum"
    experimental_nonlinear_mlp_block: bool = False
    kl_factor: float = 0.0
    kl_position: str = "subject_last"
    v_weight_decay: float = 0.0
    early_stop_loss: float | None = None
    key_prompt_mode: str = "subject_only"
    context_averaging: str = "uniform"
    cov_dir: Path = Path("data/memit_second_moments")
    z_cache_dir: Path | None = None
    batch_size: int | None = None
    layer_source: str = "unspecified"
    seed: int = 42

    @property
    def target_layer(self) -> int:
        return int(self.layers[-1])

    def validate(self) -> None:
        if not self.layers:
            raise ValueError("MEMIT requires a non-empty ascending list of target layers")
        if len(set(self.layers)) != len(self.layers) or list(self.layers) != sorted(self.layers):
            raise ValueError(f"MEMIT layers must be unique and strictly ascending, got {self.layers}")
        if any(layer < 0 for layer in self.layers):
            raise ValueError(f"MEMIT layers must be non-negative, got {self.layers}")
        if self.strict_contiguous_layers:
            expected = tuple(range(self.layers[0], self.layers[-1] + 1))
            if self.layers != expected:
                raise ValueError(
                    f"strict_contiguous_layers=True requires contiguous range {expected}, got {self.layers}"
                )

        _check_positive("mom2_update_weight", self.mom2_update_weight)
        _check_positive("mom2_n_samples", self.mom2_n_samples)
        _check_positive("v_num_grad_steps", self.v_num_grad_steps)
        _check_positive("v_lr", self.v_lr)
        _check_positive("clamp_norm_factor", self.clamp_norm_factor)
        _check_positive("prefix_count", self.prefix_count)
        _check_non_negative("solve_jitter", self.solve_jitter)
        _check_non_negative("kl_factor", self.kl_factor)
        _check_non_negative("v_weight_decay", self.v_weight_decay)

        _check_choice("mom2_dtype", self.mom2_dtype, {"float32", "float64", "float16", "bfloat16"})
        _check_choice("v_optimizer", self.v_optimizer, {"adam", "sgd"})
        _check_choice("loss_reduction", self.loss_reduction, {"sum", "mean"})
        _check_choice("prefix_mode", self.prefix_mode, {"self", "static"})
        _check_choice("solve_dtype", self.solve_dtype, {"float64", "float32"})
        _check_choice("conflict_policy", self.conflict_policy, {"drop", "error"})
        _check_choice("duplicate_policy", self.duplicate_policy, {"dedup", "keep"})
        _check_choice("eval_prob_mode", self.eval_prob_mode, {"sum", "mean"})
        _check_choice("kl_position", self.kl_position, {"subject_last", "prompt_last"})
        _check_choice("key_prompt_mode", self.key_prompt_mode, {"subject_only", "full_prompt"})
        _check_choice("context_averaging", self.context_averaging, {"uniform", "grouped"})

        if len(self.prefix_range) != 2 or self.prefix_range[0] < 1 or self.prefix_range[0] > self.prefix_range[1]:
            raise ValueError(f"Invalid prefix_range: {self.prefix_range!r}")
        if self.early_stop_loss is not None:
            _check_positive("early_stop_loss", self.early_stop_loss)
        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError("batch_size must be None or a positive integer")

    def to_canonical_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["layers"] = list(self.layers)
        raw["prefix_range"] = list(self.prefix_range)
        raw["cov_dir"] = str(self.cov_dir)
        raw["z_cache_dir"] = None if self.z_cache_dir is None else str(self.z_cache_dir)
        return raw


_VALID_FIELDS = frozenset(f.name for f in fields(MemitConfig))
_FIELD_DEFAULTS: dict[str, Any] = {
    f.name: f.default for f in fields(MemitConfig) if f.name != "layers"
}


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
    return dict(loaded)


def _extract_model_names(model_cfg_or_key: Any) -> tuple[str, str]:
    if isinstance(model_cfg_or_key, str):
        return "", model_cfg_or_key.strip()
    if isinstance(model_cfg_or_key, (Mapping, DictConfig)):
        explicit = str(model_cfg_or_key.get("_model_config_key") or model_cfg_or_key.get("model_key") or "").strip()
        raw = str(model_cfg_or_key.get("name", "")).strip()
        return explicit, raw
    explicit = str(
        getattr(model_cfg_or_key, "_model_config_key", "") or getattr(model_cfg_or_key, "model_key", "") or ""
    ).strip()
    raw = str(getattr(model_cfg_or_key, "name", "")).strip()
    return explicit, raw


def _candidate_profile_keys(model_cfg_or_key: Any) -> list[str]:
    explicit, raw = _extract_model_names(model_cfg_or_key)
    canonical = canonical_model_name(raw) if raw else ""
    candidates: list[str] = []
    for item in (
        explicit,
        canonical,
        canonical.replace("/", "_") if canonical else "",
        raw.rsplit("/", 1)[-1].lower() if "/" in raw else raw.lower(),
        raw.replace("/", "_") if raw else "",
    ):
        cleaned = str(item or "").strip()
        if cleaned and "/" not in cleaned and "\\" not in cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    return candidates


def resolve_memit_model_key(model_cfg_or_key: Any) -> str:
    """Resolve a canonical, path-safe model profile key from a model name, key, or DictConfig."""
    candidates = _candidate_profile_keys(model_cfg_or_key)
    return candidates[0] if candidates else ""


def _coerce_value(key: str, value: Any) -> Any:
    if value is None:
        return None
    if key == "layers":
        return tuple(int(layer) for layer in value)
    if key == "prefix_range":
        seq = list(value)
        if len(seq) != 2:
            raise ValueError(f"prefix_range must have exactly 2 elements, got {seq!r}")
        return (int(seq[0]), int(seq[1]))
    if key in _BOOL_FIELDS:
        return strict_bool(value, name=f"memit.{key}")
    if key in _PATH_FIELDS:
        return Path(str(value))
    if key in _LOWER_STR_FIELDS:
        return str(value).strip().lower()
    if key in {"mom2_n_samples", "v_num_grad_steps", "prefix_count", "batch_size", "seed"}:
        return int(value)
    if key in {
        "mom2_update_weight",
        "v_lr",
        "clamp_norm_factor",
        "solve_jitter",
        "kl_factor",
        "v_weight_decay",
        "early_stop_loss",
    }:
        return float(value)
    return value


def _merge_mapping(merged: dict[str, Any], incoming: Mapping[str, Any], *, source: str) -> None:
    unknown = [k for k in incoming if k not in _VALID_FIELDS]
    if unknown:
        raise ValueError(f"Unknown MEMIT config keys in {source}: {sorted(unknown)}")
    for key, value in incoming.items():
        if value is not None or key in _NULLABLE_FIELDS:
            merged[key] = value


def resolve_memit_config(
    model_cfg_or_key: Any,
    *,
    overrides: Mapping[str, Any] | DictConfig | None = None,
    config_root: Path = MEMIT_CONFIG_DIR,
) -> MemitConfig:
    """Load MEMIT config with strict precedence: dataclass defaults -> default.yaml -> profile -> overrides.

    Deliberately ignores ROME-specific fields on ``cfg.model`` (e.g. ``delta_scale``,
    ``kl_factor``, ``max_norm_multiplier``) so ROME defaults never leak into MEMIT.
    """
    merged: dict[str, Any] = {"layers": None, **_FIELD_DEFAULTS}

    default_data = _load_yaml_mapping(config_root / "default.yaml")
    default_data.pop("model_name", None)
    _merge_mapping(merged, default_data, source=str(config_root / "default.yaml"))

    _, requested_name = _extract_model_names(model_cfg_or_key)
    candidates = _candidate_profile_keys(model_cfg_or_key)
    model_key = candidates[0] if candidates else ""
    for cand in candidates:
        profile_path = config_root / "profiles" / f"{cand}.yaml"
        if profile_path.exists():
            profile_data = _load_yaml_mapping(profile_path)
            profile_model_name = str(profile_data.pop("model_name", "") or "").strip()
            if (
                profile_model_name
                and requested_name
                and requested_name != cand
                and canonical_model_name(profile_model_name).lower() != canonical_model_name(requested_name).lower()
                and profile_model_name.lower() != requested_name.lower()
            ):
                raise ValueError(
                    f"MEMIT profile {profile_path} declares model_name={profile_model_name!r}, "
                    f"which does not match requested model {requested_name!r}"
                )
            _merge_mapping(merged, profile_data, source=str(profile_path))
            model_key = cand
            break

    if overrides is not None:
        raw_overrides = (
            OmegaConf.to_container(overrides, resolve=True)
            if isinstance(overrides, DictConfig)
            else dict(overrides)
        )
        if isinstance(raw_overrides, Mapping):
            _merge_mapping(merged, raw_overrides, source="overrides")

    if merged.get("layers") is None:
        raise ValueError(
            f"No MEMIT target layers configured for model {model_key!r}. "
            f"Create {config_root / 'profiles' / f'{model_key}.yaml'} or pass explicit layers."
        )

    coerced = {key: _coerce_value(key, value) for key, value in merged.items()}
    cfg = MemitConfig(**coerced)
    cfg.validate()
    return cfg


def memit_config_fingerprint(
    config: MemitConfig,
    *,
    model_name: str,
    model_revision: str | None = None,
    covariance_fingerprints: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Return a canonical JSON-safe fingerprint dict + SHA-256 digest for cache invalidation."""
    payload: dict[str, Any] = {
        "algorithm_version": MEMIT_ALGORITHM_VERSION,
        "model_name": str(model_name),
        "model_revision": str(model_revision) if model_revision else None,
        "config": config.to_canonical_dict(),
        "covariance_fingerprints": {
            str(int(layer)): str(digest)
            for layer, digest in sorted((covariance_fingerprints or {}).items(), key=lambda kv: int(kv[0]))
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["sha256"] = hashlib.sha256(blob).hexdigest()
    return payload


__all__ = [
    "MEMIT_ALGORITHM_VERSION",
    "MEMIT_CONFIG_DIR",
    "MemitConfig",
    "memit_config_fingerprint",
    "resolve_memit_config",
    "resolve_memit_model_key",
]
