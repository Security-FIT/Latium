"""Backward-compatible re-exports of shared model hooks from ``src.common.hooks``."""

from __future__ import annotations

from src.common.hooks import (
    candidate_mlp_output_names,
    clean_cache,
    corrupt_hook,
    embedding_module_name,
    embedding_std,
    hidden_from_output,
    make_noise_samples,
    mlp_state_at_position,
    module_dict,
    patch_mlp_position,
    prepare_inputs,
    probabilities,
    probability,
    repeat_inputs,
    replace_hidden,
    resolve_mlp_output_name,
    restore_hook,
    temporary_hooks,
    top_token,
    validate_mlp_output_modules,
)

__all__ = [
    "candidate_mlp_output_names",
    "clean_cache",
    "corrupt_hook",
    "embedding_module_name",
    "embedding_std",
    "hidden_from_output",
    "make_noise_samples",
    "mlp_state_at_position",
    "module_dict",
    "patch_mlp_position",
    "prepare_inputs",
    "probabilities",
    "probability",
    "repeat_inputs",
    "replace_hidden",
    "resolve_mlp_output_name",
    "restore_hook",
    "temporary_hooks",
    "top_token",
    "validate_mlp_output_modules",
]
