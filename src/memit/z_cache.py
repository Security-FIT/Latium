"""Deterministic disk cache for MEMIT Phase (i) target vectors z_i (Appendix B.4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import torch

from src.memit.config import MEMIT_ALGORITHM_VERSION, MemitConfig
from src.memit.cov_storage import atomic_torch_save


def compute_z_cache_key(
    *,
    model_name: str,
    model_revision: str | None,
    config: MemitConfig,
    prefixes: Sequence[str],
    prompt: str,
    subject: str,
    target_new: str,
    tokenizer_id: str | None = None,
) -> str:
    """Compute a collision-resistant SHA-256 key for one z_i vector (independent of lambda)."""
    payload: dict[str, Any] = {
        "algorithm_version": MEMIT_ALGORITHM_VERSION,
        "model_name": str(model_name),
        "model_revision": str(model_revision) if model_revision else None,
        "tokenizer_id": tokenizer_id,
        "target_layer": int(config.target_layer),
        "clamp_norm_factor": float(config.clamp_norm_factor),
        "v_lr": float(config.v_lr),
        "v_num_grad_steps": int(config.v_num_grad_steps),
        "v_optimizer": config.v_optimizer,
        "loss_reduction": config.loss_reduction,
        "kl_factor": float(config.kl_factor),
        "kl_position": config.kl_position,
        "v_weight_decay": float(config.v_weight_decay),
        "early_stop_loss": config.early_stop_loss,
        "prefixes": [str(p) for p in prefixes],
        "prompt": str(prompt),
        "subject": str(subject),
        "target_new": str(target_new),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def z_cache_path(cache_dir: Path, key: str) -> Path:
    return Path(cache_dir) / f"z_{key}.pt"


def load_cached_z(
    cache_dir: Path | None,
    key: str,
    *,
    expected_dim: int | None = None,
) -> torch.Tensor | None:
    """Load a cached float32 z_i tensor if present and valid, else return ``None``."""
    if cache_dir is None:
        return None
    target = z_cache_path(cache_dir, key)
    if not target.exists():
        return None
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("key") != key or "z" not in payload:
        return None
    z = payload["z"].detach().to(device="cpu", dtype=torch.float32)
    if z.dim() != 1 or not torch.isfinite(z).all():
        return None
    if expected_dim is not None and int(z.shape[0]) != int(expected_dim):
        return None
    return z


def save_cached_z(cache_dir: Path | None, key: str, z: torch.Tensor) -> Path | None:
    """Atomically store a float32 z_i vector on disk."""
    if cache_dir is None:
        return None
    z_cpu = z.detach().to(device="cpu", dtype=torch.float32)
    if z_cpu.dim() != 1 or not torch.isfinite(z_cpu).all():
        raise ValueError(f"Refusing to cache invalid z tensor of shape {tuple(z_cpu.shape)}")
    return atomic_torch_save({"key": key, "z": z_cpu}, z_cache_path(Path(cache_dir), key))


__all__ = ["compute_z_cache_key", "load_cached_z", "save_cached_z", "z_cache_path"]
