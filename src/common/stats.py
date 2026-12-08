"""Shared bootstrap confidence intervals and contiguous-index helpers.

Layer-1 utility module: depends only on stdlib + numpy.
"""

from __future__ import annotations

import math

import numpy as np


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    samples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    if array.size == 1 or int(samples) <= 0:
        value = float(np.mean(array))
        return value, value
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, array.size, size=(int(samples), array.size))
    means = array[indices].mean(axis=1)
    alpha = 1.0 - float(confidence_level)
    return float(np.quantile(means, alpha / 2.0)), float(np.quantile(means, 1.0 - alpha / 2.0))


def bootstrap_matrix_mean_ci(
    values: np.ndarray,
    *,
    samples: int,
    confidence_level: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap facts as clusters while retaining all window/layer coordinates."""
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError(f"Expected non-empty fact-by-window matrix, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("Fact-by-window effects must be finite")
    if matrix.shape[0] == 1 or int(samples) <= 0:
        mean = matrix.mean(axis=0)
        return mean.copy(), mean.copy()
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, matrix.shape[0], size=(int(samples), matrix.shape[0]))
    means = matrix[indices].mean(axis=1)
    alpha = 1.0 - float(confidence_level)
    return (
        np.quantile(means, alpha / 2.0, axis=0),
        np.quantile(means, 1.0 - alpha / 2.0, axis=0),
    )


def trimmed_mean(values: np.ndarray, fraction: float) -> float:
    array = np.sort(np.asarray(values, dtype=float))
    trim = int(math.floor(array.size * float(fraction)))
    if trim <= 0 or 2 * trim >= array.size:
        return float(np.mean(array))
    return float(np.mean(array[trim:-trim]))


def paired_difference_ci(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    samples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    difference = np.asarray(reference, dtype=float) - np.asarray(candidate, dtype=float)
    return bootstrap_mean_ci(
        difference,
        samples=samples,
        confidence_level=confidence_level,
        seed=seed,
    )


def group_contiguous(centers: list[int]) -> list[list[int]]:
    groups: list[list[int]] = []
    for center in sorted(set(int(value) for value in centers)):
        if not groups or center != groups[-1][-1] + 1:
            groups.append([center])
        else:
            groups[-1].append(center)
    return groups


__all__ = [
    "bootstrap_matrix_mean_ci",
    "bootstrap_mean_ci",
    "group_contiguous",
    "paired_difference_ci",
    "trimmed_mean",
]
