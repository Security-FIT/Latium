"""Matplotlib renderers for MEMIT causal tracing (Section 4.1 Fig. 3 & Appendix A Fig. 8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.causal_trace.path_trace.grid_trace import GRID_BUCKET_LABELS


def plot_path_dependent(
    all_df: pd.DataFrame,
    selection: dict[str, Any],
    *,
    model_name: str,
    output_base: Path,
    confidence_level: float = 0.95,
) -> tuple[Path, Path]:
    """Render MEMIT Fig. 3 grouped bar chart + descriptive MLP/Attn mediation gap panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick

    layers = all_df["layer"].to_numpy(dtype=int)
    ie_full = all_df["mean_ie_full"].to_numpy(dtype=float)
    ie_no_attn = all_df["mean_ie_no_attn"].to_numpy(dtype=float)
    ie_no_mlp = all_df["mean_ie_no_mlp"].to_numpy(dtype=float)
    gap_mlp = all_df["mean_gap_mlp"].to_numpy(dtype=float)
    gap_lo = all_df["gap_mlp_ci_lower"].to_numpy(dtype=float)
    gap_hi = all_df["gap_mlp_ci_upper"].to_numpy(dtype=float)
    gap_attn = all_df["mean_gap_attn"].to_numpy(dtype=float)

    ci_pct = f"{confidence_level * 100:.1f}".rstrip("0").rstrip(".")
    selected = [int(x) for x in selection.get("selected_layers") or selection.get("discovery_layers") or []]
    passed = bool(selection.get("confirmation_passed"))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]}
    )
    width = 0.28
    ax1.bar(layers - width, ie_full, width=width, color="#7261ab", label="Effect of single state")
    ax1.bar(layers, ie_no_attn, width=width, color="#e53935", label="Effect w/ Attn severed")
    ax1.bar(layers + width, ie_no_mlp, width=width, color="#2e9f38", label="Effect w/ MLP severed")
    ax1.axhline(0.0, color="black", linewidth=0.7)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax1.set_ylabel("Average Indirect Effect")
    ax1.set_title(
        f"MEMIT Path-Dependent Causal Tracing ({model_name}, descriptive all-fact n={int(all_df['num_facts'].iloc[0])})"
    )

    ax2.plot(layers, gap_mlp, color="#2e9f38", linewidth=2.0, marker="o", markersize=3.5, label="MLP gap (full - no_mlp)")
    ax2.fill_between(layers, gap_lo, gap_hi, color="#2e9f38", alpha=0.18, label=f"All-fact MLP gap {ci_pct}% CI")
    ax2.plot(layers, gap_attn, color="#e53935", linewidth=1.5, linestyle="--", label="Attn gap (full - no_attn)")
    ax2.axhline(0.0, color="black", linewidth=0.7)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax2.set_ylabel("Mediation Gap")
    ax2.set_xlabel("Layer at which hidden state $h^l_S$ is restored")

    if selected:
        span_color = "#2e9f38" if passed else "#dd6b20"
        tag = "held-out confirmed R" if passed else "discovery R (unconfirmed)"
        for ax in (ax1, ax2):
            ax.axvspan(
                min(selected) - 0.45,
                max(selected) + 0.45,
                color=span_color,
                alpha=0.14,
                label=f"{tag} = [{min(selected)}..{max(selected)}]" if ax is ax1 else None,
            )

    ax1.legend(loc="best", frameon=True)
    ax2.legend(loc="best", frameon=True)
    fig.tight_layout()

    png_path = output_base.with_suffix(".png")
    pdf_path = output_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def plot_full_grid(
    bucket_means: dict[str, np.ndarray],
    *,
    model_name: str,
    num_facts: int,
    window_size: int,
    output_base: Path,
) -> tuple[Path, Path]:
    """Render 3-panel MEMIT Appendix A Fig. 8 heatmap (single state, MLP window, Attn window)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_positive_max = [
        float(np.nanmax(arr))
        for arr in bucket_means.values()
        if np.isfinite(arr).any()
    ]
    vmax = max(max(all_positive_max, default=0.0), 1e-4)
    has_negative = any(bool(np.nanmin(arr) < 0.0) for arr in bucket_means.values() if np.isfinite(arr).any())

    specs = [
        ("state", "Purples", f"(a) Avg IE of $h^l_t$ (n={num_facts})", f"single patched layer within {model_name}"),
        ("mlp", "Greens", f"(b) Avg IE of MLP (n={num_facts})", f"center of {window_size} patched MLP layers"),
        ("attn", "Reds", f"(c) Avg IE of Attn (n={num_facts})", f"center of {window_size} patched Attn layers"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, (key, cmap_name, title, xlabel) in zip(axes, specs):
        raw = np.asarray(bucket_means[key], dtype=np.float64)
        # Preserve missing buckets (NaN) as masked cells instead of conflating them with 0.0.
        clipped = np.where(np.isfinite(raw), np.clip(raw, 0.0, None), np.nan)
        masked = np.ma.masked_invalid(clipped)
        cmap = plt.get_cmap(cmap_name).with_extremes(bad="#e5e7eb")
        mesh = ax.pcolormesh(masked, cmap=cmap, vmin=0.0, vmax=vmax)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_yticks([0.5 + i for i in range(len(GRID_BUCKET_LABELS))])
        if ax is axes[0]:
            ax.set_yticklabels(GRID_BUCKET_LABELS, fontsize=8)
        cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.set_title("AIE (clipped >=0)" if has_negative else "AIE", fontsize=8)

    fig.tight_layout()
    png_path = output_base.with_suffix(".png")
    pdf_path = output_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


__all__ = ["plot_full_grid", "plot_path_dependent"]
