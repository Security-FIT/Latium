"""Isolated raw second-moment storage (data/memit_second_moments/) and OOM backoff scheduler."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

import numpy as np
import torch

DEFAULT_MEMIT_COV_DIR = Path("data/memit_second_moments")
MEMIT_COV_FORMAT = "memit_mom2_raw_v1"

T = TypeVar("T")


@dataclass(frozen=True)
class CovarianceRecord:
    """Loaded raw (non-inverted, unscaled) second moment C_raw^l = E[k^l (k^l)^T]."""

    cov: torch.Tensor
    layer: int
    model_name: str
    module_name: str
    dataset: str
    n_samples: int
    total_tokens: int
    source_path: Path
    fingerprint: str


def _sanitize_token(value: str) -> str:
    return str(value).strip().replace("/", "_").replace(" ", "_")


def atomic_torch_save(payload: Any, target: Path) -> Path:
    """Write ``payload`` to ``target`` atomically via a temp file in the same directory."""
    dest = Path(target)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=dest.parent)
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, dest)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return dest


def covariance_filename(
    model_name: str,
    layer: int,
    *,
    dataset: str = "wikitext",
    n_samples: int = 100000,
) -> str:
    """Build deterministic filename strictly distinct from ROME's inverted covariance files."""
    return f"{_sanitize_token(model_name)}_layer{int(layer)}_mom2_raw_{_sanitize_token(dataset)}_{int(n_samples)}.pt"


def file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a covariance file for cache invalidation."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def find_covariance_file(
    cov_dir: Path,
    model_name: str,
    layer: int,
    *,
    dataset: str,
    n_samples: int,
) -> Path | None:
    """Locate the exact non-inverted MEMIT covariance file matching ``(model, layer, dataset, n_samples)``."""
    exact = Path(cov_dir) / covariance_filename(model_name, int(layer), dataset=dataset, n_samples=int(n_samples))
    return exact if exact.exists() else None


def _validate_cov_matrix(cov: torch.Tensor, source: Path, *, expected_dim: int | None) -> None:
    if cov.dim() != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"Expected square 2D covariance in {source}, got {tuple(cov.shape)}")
    if expected_dim is not None and int(cov.shape[0]) != int(expected_dim):
        raise ValueError(f"Covariance dimension mismatch in {source}: {cov.shape[0]} != {expected_dim}")
    if not torch.isfinite(cov).all():
        raise ValueError(f"Covariance in {source} contains non-finite values")


def save_covariance_raw(
    path: Path,
    *,
    cov: torch.Tensor,
    model_name: str,
    layer: int,
    module_name: str,
    dataset: str,
    n_samples: int,
    total_tokens: int,
) -> Path:
    """Atomically save a validated non-inverted second moment C_raw^l as float32."""
    cov_cpu = cov.detach().to(device="cpu", dtype=torch.float32)
    _validate_cov_matrix(cov_cpu, Path(path), expected_dim=None)
    if int(total_tokens) <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")
    if int(n_samples) <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")

    payload = {
        "format": MEMIT_COV_FORMAT,
        "inverted": False,
        "model_name": str(model_name),
        "layer": int(layer),
        "module_name": str(module_name),
        "dataset": str(dataset),
        "n_samples": int(n_samples),
        "total_tokens": int(total_tokens),
        "dtype": "float32",
        "cov": cov_cpu,
    }
    return atomic_torch_save(payload, Path(path))


def load_covariance_raw(
    path: Path,
    *,
    expected_layer: int | None = None,
    expected_dim: int | None = None,
    expected_model_name: str | None = None,
    expected_dataset: str | None = None,
    expected_n_samples: int | None = None,
    expected_module_name: str | None = None,
    dtype: torch.dtype = torch.float64,
) -> CovarianceRecord:
    """Load and validate a non-inverted C_raw^l from Latium ``.pt`` or explicit upstream ``.npz``.

    Upstream ``kmeng01/memit`` and ``EasyEdit`` ``.npz`` archives store unnormalized sum
    ``mom2.mom2`` and token count ``mom2.count``; this loader divides by ``count`` once
    and marks provenance explicitly as ``"upstream_npz"`` (never claiming verified metadata).
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"MEMIT covariance file not found: {source}")
    fingerprint = file_sha256(source)

    if source.suffix == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            if "mom2.mom2" not in archive or "mom2.count" not in archive:
                raise ValueError(
                    f"Ambiguous .npz covariance archive {source}: expected 'mom2.mom2' and 'mom2.count' keys"
                )
            count = float(np.asarray(archive["mom2.count"]).item())
            if not math.isfinite(count) or count <= 0.0:
                raise ValueError(f"Invalid mom2.count in {source}: {count}")
            raw_sum = torch.from_numpy(np.asarray(archive["mom2.mom2"])).to(dtype=torch.float64)
            cov = (raw_sum / count).to(dtype=dtype)
        _validate_cov_matrix(cov, source, expected_dim=expected_dim)
        return CovarianceRecord(
            cov=cov,
            layer=-1,
            model_name="upstream_npz",
            module_name="upstream_npz",
            dataset="upstream_npz",
            n_samples=-1,
            total_tokens=int(round(count)),
            source_path=source,
            fingerprint=fingerprint,
        )

    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != MEMIT_COV_FORMAT:
        raise ValueError(
            f"Refusing to load {source}: expected format={MEMIT_COV_FORMAT!r} "
            "(ROME inverted covariance tensors are incompatible with MEMIT)"
        )
    if payload.get("inverted", True) is not False:
        raise ValueError(f"Refusing to load inverted covariance {source} for MEMIT")

    layer = int(payload["layer"])
    model_name = str(payload["model_name"])
    module_name = str(payload["module_name"])
    dataset = str(payload["dataset"])
    n_samples = int(payload["n_samples"])
    total_tokens = int(payload["total_tokens"])
    if total_tokens <= 0:
        raise ValueError(f"Invalid total_tokens in {source}: {total_tokens}")

    checks = [
        ("layer", layer, None if expected_layer is None else int(expected_layer)),
        ("model", model_name, None if expected_model_name is None else str(expected_model_name)),
        ("dataset", dataset.lower(), None if expected_dataset is None else str(expected_dataset).strip().lower()),
        ("n_samples", n_samples, None if expected_n_samples is None else int(expected_n_samples)),
        ("module", module_name, None if expected_module_name is None else str(expected_module_name)),
    ]
    for label, actual, expected in checks:
        if expected is not None and actual != expected:
            raise ValueError(f"Covariance {label} mismatch in {source}: file has {actual!r}, expected {expected!r}")

    cov = payload["cov"].detach().to(device="cpu", dtype=dtype)
    _validate_cov_matrix(cov, source, expected_dim=expected_dim)

    return CovarianceRecord(
        cov=cov,
        layer=layer,
        model_name=model_name,
        module_name=module_name,
        dataset=dataset,
        n_samples=n_samples,
        total_tokens=total_tokens,
        source_path=source,
        fingerprint=fingerprint,
    )


def run_with_oom_backoff(
    items: Sequence[T],
    fn: Callable[[Sequence[T]], Any],
    *,
    on_result: Callable[[Any], None] | None = None,
) -> list[Any]:
    """Execute ``fn(chunk)`` over ``items``, retrying halved chunks OUTSIDE the OOM traceback."""
    if not items:
        return []
    oom = False
    try:
        res = fn(items)
    except torch.cuda.OutOfMemoryError:
        if len(items) <= 1:
            raise
        oom = True

    if not oom:
        if on_result is not None:
            on_result(res)
            return []
        return [res]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mid = len(items) // 2
    left = run_with_oom_backoff(items[:mid], fn, on_result=on_result)
    right = run_with_oom_backoff(items[mid:], fn, on_result=on_result)
    return left + right


__all__ = [
    "DEFAULT_MEMIT_COV_DIR",
    "MEMIT_COV_FORMAT",
    "CovarianceRecord",
    "atomic_torch_save",
    "covariance_filename",
    "file_sha256",
    "find_covariance_file",
    "load_covariance_raw",
    "run_with_oom_backoff",
    "save_covariance_raw",
]
