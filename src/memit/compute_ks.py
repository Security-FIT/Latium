"""Phase (ii): Key matrix K^l computation on the currently edited model (MEMIT Eq. 19).

Batched pre-hook activation capture lives in ``src/memit/prefixes.py:capture_subject_activations``.
Implement the core Eq. (19) context construction and averaging in ``compute_ks`` using guide.md.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from src.memit.config import MemitConfig
from src.memit.conflicts import NormalizedEditRequest
from src.memit.prefixes import average_context_keys, capture_subject_activations


def compute_ks(
    handler: Any,
    requests: Sequence[NormalizedEditRequest],
    *,
    layer: int,
    context_templates: Sequence[str],
    config: MemitConfig,
    micro_batch_size: int = 32,
) -> torch.Tensor:
    """USER CORE (Krok 2 in guide.md): Compute key matrix ``K^l`` of shape ``[d_ff, u]`` (MEMIT Eq. 19).

    Uses ``capture_subject_activations(..., capture_point="input")`` on ``W_out`` at ``layer``
    and aggregates across prefixes via ``average_context_keys(...)``.
    """
    del handler, requests, layer, context_templates, config, micro_batch_size
    raise NotImplementedError("Implement compute_ks (MEMIT Eq. 19) following Krok 2 in guide.md.")


__all__ = ["average_context_keys", "capture_subject_activations", "compute_ks"]
