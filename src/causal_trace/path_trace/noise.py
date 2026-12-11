"""Embedding activation noise scale (3 * sigma) for MEMIT causal tracing based on paper"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from src.common.hooks import (
    embedding_module_name,
    embedding_std,
    hidden_from_output,
    prepare_inputs,
    temporary_hooks,
)

from src.handlers.rome import ModelHandler
from src.causal_trace.path_trace.settings import MemitTraceSettings


class _EmbeddingStop(RuntimeError):
    """Stop forward pass instantly after capturing the embedding layer output"""


def collect_subject_embedding_std(
    handler: ModelHandler,
    modules: dict[str, torch.nn.Module],
    subjects: Sequence[str],
) -> float:
    """Compute empirical std of subject token embedding activations (MEMIT App. A).

    Stop immediately after the embedding hook so no transformer layers execute, and strips leading BOS tokens."""

    # Deduplicate non-empty subjects and resolve the model's embedding module
    unique_subjects = list(dict.fromkeys(str(s).strip() for s in subjects if str(s).strip()))
    if not unique_subjects:
        raise ValueError("collect_subject_embedding_std requires at least one non-empty subject")
    embed_name = embedding_module_name(handler.cfg)
    embed_module = modules.get(embed_name)
    if embed_module is None:
        raise KeyError(f"Embedding module not found: {embed_name}")

    bos_id = getattr(handler.tokenizer, "bos_token_id", None)
    captured: list[torch.Tensor] = []

    # Abort the forward pass right after embeddings so no transformer blocks run
    def capture_hook(_module, _input, output):
        captured.append(hidden_from_output(output).detach())
        raise _EmbeddingStop

    # Accumulate float64 running sums for a single-pass unbiased standard deviation
    sum_x = 0.0
    sum_x2 = 0.0
    count = 0

    with torch.inference_mode(), temporary_hooks([(embed_module, capture_hook)]):
        for subject in unique_subjects:
            inputs = prepare_inputs(handler, subject)
            captured.clear()
            try:
                handler.model(**inputs, use_cache=False)
            except _EmbeddingStop:
                pass
            if not captured:
                raise RuntimeError(f"Embedding hook did not fire for subject {subject!r}")
            emb = captured[0]  # [1, seq, hidden]
            input_ids = inputs["input_ids"][0]
            # Drop leading BOS token so it does not skew the subject activation scale
            has_bos = bos_id is not None and int(input_ids.numel()) > 1 and int(input_ids[0].item()) == int(bos_id)
            vals = emb[0, 1 if has_bos else 0 :, :].to(dtype=torch.float64)
            if vals.numel() == 0:
                continue
            sum_x += float(vals.sum().item())
            sum_x2 += float(vals.square().sum().item())
            count += int(vals.numel())

    # Compute unbiased sample std after hooks have been removed
    if count < 2:
        raise RuntimeError("Insufficient subject embedding elements to compute standard deviation")
    mean = sum_x / count
    variance = max(0.0, (sum_x2 - count * mean * mean) / (count - 1))
    std = math.sqrt(variance)
    if not math.isfinite(std) or std <= 0.0:
        raise RuntimeError(f"Invalid subject embedding standard deviation: {std}")
    return float(std)


def resolve_noise_std(
    handler: ModelHandler,
    modules: dict[str, torch.nn.Module],
    subjects: Sequence[str],
    settings: MemitTraceSettings,
) -> tuple[float, float | None]:
    """Return ``(noise_std, base_embedding_sigma)`` according to ``settings.noise_mode``."""
    if settings.noise_mode == "fixed_std":
        assert settings.noise_fixed_std is not None
        return float(settings.noise_fixed_std), None
    if settings.noise_mode == "embedding_weight":
        sigma = embedding_std(handler, modules)
        return float(settings.noise_multiplier * sigma), float(sigma)
    # Default paper mode: empirical std over subject token activations scaled by multiplier (3 * sigma)
    sigma = collect_subject_embedding_std(handler, modules, subjects[: settings.noise_std_num_subjects])
    return float(settings.noise_multiplier * sigma), float(sigma)


__all__ = ["collect_subject_embedding_std", "resolve_noise_std"]
