"""Optional 2D token-by-layer causal tracing grids and 6-category bucketing (MEMIT Fig. 6)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from src.causal_trace.path_trace.capture import capture_clean_all_positions
from src.causal_trace.selection import Window
from src.common.hooks import (
    corrupt_hook,
    probabilities,
    repeat_inputs,
    restore_hook,
    temporary_hooks,
)
from src.handlers.rome import ModelHandler

GRID_BUCKET_LABELS: tuple[str, ...] = (
    "First subject token",
    "Middle subject tokens",
    "Last subject token",
    "First subsequent token",
    "Further tokens",
    "Last token",
)


def build_paper_window(
    center: int,
    window_size: int,
    num_layers: int,
    *,
    alignment: str = "paper_right",
) -> Window:
    """Build an overlapping layer window matching ROME App. B.2 or kmeng01 code."""
    # Split window width around center and clamp to valid layer indices [0, num_layers)
    center, window_size, num_layers = int(center), int(window_size), int(num_layers)
    if alignment == "paper_right":
        left_width = (window_size - 1) // 2  # paper (window=10): [l-4 .. l+5]
    elif alignment == "code_left":
        left_width = window_size // 2  # kmeng01 code (window=10): [l-5 .. l+4]
    else:
        raise ValueError(f"Unsupported window_alignment: {alignment!r}")
    right_width = window_size - left_width
    start = max(0, center - left_width)
    end = min(num_layers, center + right_width)
    return Window(center=center, start=start, end=end, layers=list(range(start, end)))


def bucket_token_grid(
    fact_grids: Sequence[tuple[np.ndarray, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate variable-length ``[T, D]`` IE grids into the 6 canonical token categories."""
    if not fact_grids:
        raise ValueError("fact_grids must be non-empty")

    num_layers = int(fact_grids[0][0].shape[1])
    buckets: list[list[np.ndarray]] = [[] for _ in GRID_BUCKET_LABELS]

    # Map each variable-length prompt grid into the 6 fixed Fig. 6 token rows
    for grid, sub_start, sub_end in fact_grids:
        arr = np.asarray(grid, dtype=np.float64)
        seq_len = int(arr.shape[0])
        if int(arr.shape[1]) != num_layers:
            raise ValueError(f"Layer count mismatch in grid: {arr.shape[1]} != {num_layers}")
        b, e = int(sub_start), int(sub_end)
        last_sub, last_tok = e - 1, seq_len - 1

        buckets[0].append(arr[b])  # first subject token
        if b + 1 <= last_sub - 1:
            buckets[1].append(arr[b + 1 : last_sub].mean(axis=0))  # middle subject tokens
        buckets[2].append(arr[last_sub])  # last subject token S
        if e < last_tok:
            buckets[3].append(arr[e])  # first token after subject
        if e + 1 < last_tok:
            buckets[4].append(arr[e + 1 : last_tok].mean(axis=0))  # further tokens before end
        buckets[5].append(arr[last_tok])  # last prompt token

    # Average each bucket across all facts (leave empty buckets as NaN)
    mean_grid = np.full((len(GRID_BUCKET_LABELS), num_layers), np.nan, dtype=np.float64)
    counts = np.zeros(len(GRID_BUCKET_LABELS), dtype=np.int64)
    for idx, rows in enumerate(buckets):
        counts[idx] = len(rows)
        if rows:
            mean_grid[idx] = np.mean(np.stack(rows, axis=0), axis=0)
    return mean_grid, counts


def trace_example_full_grid(
    handler: ModelHandler,
    modules: dict[str, torch.nn.Module],
    *,
    embedding_module: torch.nn.Module,
    block_names: dict[int, str],
    mlp_names: dict[int, str],
    attn_names: dict[int, str | None],
    inputs: Any,
    subject_positions: list[int],
    noise_samples: torch.Tensor,
    corrupt_probs: np.ndarray,
    target_id: int,
    window_size: int,
    window_alignment: str,
    noise_batch_size: int,
) -> dict[str, np.ndarray]:
    """Compute 2D ``[T, D]`` IE grids for single states, MLP windows, and Attn windows."""
    seq_len = int(inputs["input_ids"].shape[1])
    num_layers = int(handler.num_of_layers)
    num_samples = int(noise_samples.shape[0])
    batch_size = max(1, min(int(noise_batch_size), num_samples))

    # Precompute layer windows and cache clean activations for every token and layer in one pass
    windows = [
        build_paper_window(layer, window_size, num_layers, alignment=window_alignment)
        for layer in range(num_layers)
    ]
    clean_blocks, clean_mlps, clean_attns = capture_clean_all_positions(
        handler, modules, block_names, mlp_names, attn_names, inputs
    )
    grids = {
        "state": np.zeros((seq_len, num_layers), dtype=np.float64),
        "mlp": np.zeros((seq_len, num_layers), dtype=np.float64),
        "attn": np.zeros((seq_len, num_layers), dtype=np.float64),
    }

    # Run a corrupted forward pass with given restore hooks and return mean paired IE
    def eval_patch(restore_hooks: list[tuple[torch.nn.Module, Any]]) -> float:
        probs = np.zeros(num_samples, dtype=np.float64)
        for batch_start in range(0, num_samples, batch_size):
            batch_end = min(num_samples, batch_start + batch_size)
            repeated = repeat_inputs(inputs, batch_end - batch_start)
            noise_chunk = noise_samples[batch_start:batch_end]
            hooks = [(embedding_module, corrupt_hook(subject_positions, noise_chunk)), *restore_hooks]
            with torch.inference_mode(), temporary_hooks(hooks):
                outputs = handler.model(**repeated, use_cache=False)
            probs[batch_start:batch_end] = probabilities(outputs, target_id)
        return float((probs - corrupt_probs).mean())

    # Fill 2D [token x layer] grids for all 3 Fig. 6 panels: single state, MLP window, Attn window
    for tok in range(seq_len):
        for layer in range(num_layers):
            # Panel (a): restore single block state h^l_t
            grids["state"][tok, layer] = eval_patch(
                [(modules[block_names[layer]], restore_hook(tok, clean_blocks[layer][tok], seq_len))]
            )
            win = windows[layer]
            # Panel (b): restore window of MLP outputs centered around layer
            grids["mlp"][tok, layer] = eval_patch(
                [(modules[mlp_names[wl]], restore_hook(tok, clean_mlps[wl][tok], seq_len)) for wl in win.layers]
            )
            # Panel (c): restore window of attention outputs centered around layer
            attn_hooks = [
                (modules[attn_names[wl]], restore_hook(tok, clean_attns[wl][tok], seq_len))
                for wl in win.layers
                if attn_names.get(wl) is not None
            ]
            grids["attn"][tok, layer] = eval_patch(attn_hooks) if attn_hooks else 0.0
    return grids


__all__ = ["GRID_BUCKET_LABELS", "bucket_token_grid", "build_paper_window", "trace_example_full_grid"]
