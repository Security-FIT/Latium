"""Bootstrap layer statistics and held-out critical range (R) selection for MEMIT."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.common.stats import (
    bootstrap_matrix_mean_ci,
    bootstrap_mean_ci,
    group_contiguous,
    trimmed_mean,
)


def summarize_path_layers(
    fact_results: list[dict[str, Any]],
    *,
    num_layers: int,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
) -> pd.DataFrame:
    """Summarize per-layer indirect effects and MLP/Attn mediation gaps with bootstrap CIs."""
    if not fact_results:
        return pd.DataFrame()

    # Stack per-fact [num_facts, num_layers] matrices and compute mediation gaps
    ie_full = np.asarray([r["ie_full"] for r in fact_results], dtype=np.float64)
    ie_no_attn = np.asarray([r["ie_no_attn"] for r in fact_results], dtype=np.float64)
    ie_no_mlp = np.asarray([r["ie_no_mlp"] for r in fact_results], dtype=np.float64)
    gap_mlp = ie_full - ie_no_mlp
    gap_attn = ie_full - ie_no_attn
    mlp_minus_attn = gap_mlp - gap_attn

    # Compute fact-level bootstrap CIs across all layers for each series
    ci_args = {"samples": int(bootstrap_samples), "confidence_level": float(confidence_level)}
    full_lo, full_hi = bootstrap_matrix_mean_ci(ie_full, seed=seed + 1, **ci_args)
    no_attn_lo, no_attn_hi = bootstrap_matrix_mean_ci(ie_no_attn, seed=seed + 2, **ci_args)
    no_mlp_lo, no_mlp_hi = bootstrap_matrix_mean_ci(ie_no_mlp, seed=seed + 3, **ci_args)
    gap_mlp_lo, gap_mlp_hi = bootstrap_matrix_mean_ci(gap_mlp, seed=seed + 4, **ci_args)
    gap_attn_lo, gap_attn_hi = bootstrap_matrix_mean_ci(gap_attn, seed=seed + 5, **ci_args)
    dom_lo, dom_hi = bootstrap_matrix_mean_ci(mlp_minus_attn, seed=seed + 6, **ci_args)
    n = int(ie_full.shape[0])

    # Assemble one summary row per layer
    return pd.DataFrame(
        [
            {
                "layer": int(layer),
                "num_facts": n,
                "mean_ie_full": float(np.mean(ie_full[:, layer])),
                "ie_full_ci_lower": float(full_lo[layer]),
                "ie_full_ci_upper": float(full_hi[layer]),
                "mean_ie_no_attn": float(np.mean(ie_no_attn[:, layer])),
                "ie_no_attn_ci_lower": float(no_attn_lo[layer]),
                "ie_no_attn_ci_upper": float(no_attn_hi[layer]),
                "mean_ie_no_mlp": float(np.mean(ie_no_mlp[:, layer])),
                "ie_no_mlp_ci_lower": float(no_mlp_lo[layer]),
                "ie_no_mlp_ci_upper": float(no_mlp_hi[layer]),
                "mean_gap_mlp": float(np.mean(gap_mlp[:, layer])),
                "median_gap_mlp": float(np.median(gap_mlp[:, layer])),
                "trimmed_mean_gap_mlp": trimmed_mean(gap_mlp[:, layer], 0.10),
                "gap_mlp_ci_lower": float(gap_mlp_lo[layer]),
                "gap_mlp_ci_upper": float(gap_mlp_hi[layer]),
                "mean_gap_attn": float(np.mean(gap_attn[:, layer])),
                "gap_attn_ci_lower": float(gap_attn_lo[layer]),
                "gap_attn_ci_upper": float(gap_attn_hi[layer]),
                "mean_mlp_minus_attn_gap": float(np.mean(mlp_minus_attn[:, layer])),
                "mlp_minus_attn_ci_lower": float(dom_lo[layer]),
                "mlp_minus_attn_ci_upper": float(dom_hi[layer]),
            }
            for layer in range(int(num_layers))
        ]
    )


def select_critical_layers(
    discovery_df: pd.DataFrame,
    confirmation_df: pd.DataFrame,
    confirmation_facts: list[dict[str, Any]],
    *,
    minimum_confirmation_facts: int,
    bootstrap_samples: int,
    confidence_level: float,
    gap_threshold_fraction: float,
    min_range_layers: int,
    max_range_layers: int,
    require_mlp_dominance: bool,
    seed: int,
) -> dict[str, Any]:
    """Select contiguous critical MLP range R on discovery and confirm on held-out facts."""
    base: dict[str, Any] = {
        "selection_method": "path_dependent_mlp_gap_held_out_confirmation",
        "selected_layers": [],
        "discovery_layers": [],
        "peak_gap_layer": None,
        "target_layer_L": None,
        "confirmation_passed": False,
        "failure_reason": None,
    }

    # Check that we have enough facts in both discovery and confirmation splits
    if discovery_df.empty or confirmation_df.empty or not confirmation_facts:
        return {**base, "failure_reason": "insufficient_split_facts"}
    if len(confirmation_facts) < int(minimum_confirmation_facts):
        return {**base, "failure_reason": "insufficient_confirmation_facts"}

    # Sort discovery stats by layer and find the peak MLP mediation gap
    disc = discovery_df.sort_values("layer").reset_index(drop=True)
    gaps = disc["mean_gap_mlp"].to_numpy(dtype=np.float64)
    gap_lowers = disc["gap_mlp_ci_lower"].to_numpy(dtype=np.float64)
    attn_gaps = disc["mean_gap_attn"].to_numpy(dtype=np.float64)
    num_layers = int(len(disc))

    peak_idx = int(np.argmax(gaps))
    peak_gap = float(gaps[peak_idx])
    if not math.isfinite(peak_gap) or peak_gap <= 0.0 or float(gap_lowers[peak_idx]) <= 0.0:
        return {
            **base,
            "peak_gap_layer": peak_idx,
            "discovery_peak_gap_mlp": peak_gap,
            "failure_reason": "no_positive_mlp_gap_on_discovery",
        }

    # Keep layers above the peak threshold with positive CI (and optionally MLP > Attn)
    threshold = float(gap_threshold_fraction) * peak_gap
    eligible = [
        layer
        for layer in range(num_layers)
        if float(gaps[layer]) >= threshold
        and float(gap_lowers[layer]) > 0.0
        and (not require_mlp_dominance or float(gaps[layer]) > float(attn_gaps[layer]))
    ]
    if peak_idx not in eligible:
        return {
            **base,
            "peak_gap_layer": peak_idx,
            "discovery_peak_gap_mlp": peak_gap,
            "failure_reason": "peak_layer_failed_mlp_dominance_or_ci",
        }

    # Take the contiguous component containing the peak and clamp its width to [min_len, max_len]
    component = next(group for group in group_contiguous(eligible) if peak_idx in group)
    min_len = max(1, int(min_range_layers))
    max_len = max(min_len, int(max_range_layers))

    if len(component) > max_len:
        # Too wide -> pick the max_len sub-window containing the peak with highest total gap
        windows = [
            component[start : start + max_len]
            for start in range(0, len(component) - max_len + 1)
            if peak_idx in component[start : start + max_len]
        ]
        candidate = max(windows, key=lambda sub: float(np.sum(gaps[sub])))
    else:
        # Too thin -> greedily widen with valid adjacent layers until reaching min_len
        candidate = list(component)
        while len(candidate) < min_len:
            neighbors = [
                nbr
                for nbr in (candidate[0] - 1, candidate[-1] + 1)
                if 0 <= nbr < num_layers
                and float(gap_lowers[nbr]) > 0.0
                and (not require_mlp_dominance or float(gaps[nbr]) > float(attn_gaps[nbr]))
            ]
            if not neighbors:
                break
            candidate = sorted([*candidate, max(neighbors, key=lambda idx: float(gaps[idx]))])

    if len(candidate) < min_len:
        return {
            **base,
            "discovery_layers": list(candidate),
            "peak_gap_layer": int(peak_idx),
            "discovery_peak_gap_mlp": peak_gap,
            "discovery_gap_threshold": threshold,
            "failure_reason": "insufficient_supported_range",
        }

    # Confirmation phase: verify positive 95% CI over candidate R on held-out facts
    conf_full = np.asarray([r["ie_full"] for r in confirmation_facts], dtype=np.float64)
    conf_no_mlp = np.asarray([r["ie_no_mlp"] for r in confirmation_facts], dtype=np.float64)
    conf_no_attn = np.asarray([r["ie_no_attn"] for r in confirmation_facts], dtype=np.float64)

    range_gap_mlp = (conf_full[:, candidate] - conf_no_mlp[:, candidate]).mean(axis=1)
    range_gap_attn = (conf_full[:, candidate] - conf_no_attn[:, candidate]).mean(axis=1)
    ci_lo, ci_hi = bootstrap_mean_ci(
        range_gap_mlp, samples=bootstrap_samples, confidence_level=confidence_level, seed=seed + 501
    )
    dom_lo, dom_hi = bootstrap_mean_ci(
        range_gap_mlp - range_gap_attn, samples=bootstrap_samples, confidence_level=confidence_level, seed=seed + 502
    )

    # Pass only if held-out MLP gap CI (and optionally MLP - Attn dominance CI) is strictly positive
    gap_ok = bool(math.isfinite(ci_lo) and ci_lo > 0.0)
    dom_ok = bool((not require_mlp_dominance) or (math.isfinite(dom_lo) and dom_lo > 0.0))
    passed = bool(gap_ok and dom_ok)
    failure = (
        None
        if passed
        else ("confirmation_mlp_gap_ci_not_positive" if not gap_ok else "confirmation_mlp_dominance_ci_not_positive")
    )

    return {
        **base,
        "selected_layers": list(candidate) if passed else [],
        "discovery_layers": list(candidate),
        "peak_gap_layer": int(peak_idx),
        "target_layer_L": int(max(candidate)) if passed else None,
        "discovery_peak_gap_mlp": peak_gap,
        "discovery_gap_threshold": threshold,
        "confirmation_num_facts": int(len(confirmation_facts)),
        "confirmation_mean_gap_mlp": float(np.mean(range_gap_mlp)),
        "confirmation_gap_mlp_ci_lower": float(ci_lo),
        "confirmation_gap_mlp_ci_upper": float(ci_hi),
        "confirmation_mean_gap_attn": float(np.mean(range_gap_attn)),
        "confirmation_mlp_minus_attn_ci_lower": float(dom_lo),
        "confirmation_mlp_minus_attn_ci_upper": float(dom_hi),
        "confirmation_passed": passed,
        "failure_reason": failure,
    }


__all__ = ["select_critical_layers", "summarize_path_layers"]
