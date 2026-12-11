"""Single-pass clean and corrupted activation caching for MEMIT causal tracing."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from src.common.hooks import (
    corrupt_hook,
    hidden_from_output,
    probabilities,
    repeat_inputs,
    state_at_position_batched,
    state_at_position_single,
    states_all_positions_single,
    temporary_hooks,
)
from src.handlers.rome import ModelHandler


def capture_clean_states(
    handler: ModelHandler,
    modules: dict[str, torch.nn.Module],
    module_names: dict[int, str],
    inputs: Any,
    position: int,
) -> tuple[Any, dict[int, torch.Tensor]]:
    """Run one clean forward pass and cache ``[hidden]`` at ``position`` for every layer."""
    cache: dict[int, torch.Tensor] = {}
    seq_len = int(inputs["input_ids"].shape[1])

    # Capture one token vector per layer and move it to CPU to save VRAM
    def make_hook(layer: int):
        def hook(_module, _input, output):
            cache[int(layer)] = state_at_position_single(hidden_from_output(output), int(position), seq_len).cpu()
            return output

        return hook

    # Run a single clean pass with all layer hooks attached
    hooks = [(modules[name], make_hook(layer)) for layer, name in module_names.items()]
    with torch.inference_mode(), temporary_hooks(hooks):
        outputs = handler.model(**inputs, use_cache=False)

    missing = sorted(set(module_names) - set(cache))
    if missing:
        raise RuntimeError(f"Clean state cache missing layers: {missing[:10]}")
    return outputs, cache


def capture_clean_all_positions(
    handler: ModelHandler,
    modules: dict[str, torch.nn.Module],
    block_names: dict[int, str],
    mlp_names: dict[int, str],
    attn_names: dict[int, str | None],
    inputs: Any,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Run one clean forward pass and cache ``[seq, hidden]`` for blocks, MLPs, and attentions."""
    blocks: dict[int, torch.Tensor] = {}
    mlps: dict[int, torch.Tensor] = {}
    attns: dict[int, torch.Tensor] = {}
    seq_len = int(inputs["input_ids"].shape[1])

    # Save full [seq, hidden] activations per module for 2D grid restoration
    def make_hook(store: dict[int, torch.Tensor], layer: int):
        def hook(_module, _input, output):
            store[int(layer)] = states_all_positions_single(hidden_from_output(output), seq_len).cpu()
            return output

        return hook

    # Register block, MLP, and available attention hooks in one pass
    hooks: list[tuple[torch.nn.Module, Any]] = []
    for layer, name in block_names.items():
        hooks.append((modules[name], make_hook(blocks, layer)))
    for layer, name in mlp_names.items():
        hooks.append((modules[name], make_hook(mlps, layer)))
    for layer, name in attn_names.items():
        if name is not None:
            hooks.append((modules[name], make_hook(attns, layer)))

    with torch.inference_mode(), temporary_hooks(hooks):
        handler.model(**inputs, use_cache=False)
    return blocks, mlps, attns


def capture_corrupted_states(
    handler: ModelHandler,
    modules: dict[str, torch.nn.Module],
    *,
    embedding_module: torch.nn.Module,
    mlp_names: dict[int, str],
    attn_names: dict[int, str | None],
    inputs: Any,
    subject_positions: Sequence[int],
    last_subject_position: int,
    noise_samples: torch.Tensor,
    noise_batch_size: int,
    target_token_id: int,
) -> tuple[np.ndarray, dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Run corrupted baseline once across all K noise draws and cache MLP/Attn at token S."""
    num_samples = int(noise_samples.shape[0])
    batch_size = max(1, min(int(noise_batch_size), num_samples))
    seq_len = int(inputs["input_ids"].shape[1])

    # Preallocate target probabilities and per-layer chunk buffers across K noise draws
    corrupt_probs = np.zeros(num_samples, dtype=np.float64)
    mlp_chunks: dict[int, list[torch.Tensor]] = {int(layer): [] for layer in mlp_names}
    attn_chunks: dict[int, list[torch.Tensor]] = {
        int(layer): [] for layer, name in attn_names.items() if name is not None
    }

    # Process K noise draws in chunks to stay within GPU memory
    for batch_start in range(0, num_samples, batch_size):
        batch_end = min(num_samples, batch_start + batch_size)
        chunk_len = batch_end - batch_start
        repeated = repeat_inputs(inputs, chunk_len)
        noise_chunk = noise_samples[batch_start:batch_end]

        # Record [chunk_len, hidden] at the last subject token for later freezing
        def make_hook(store: dict[int, list[torch.Tensor]], layer: int, expected_batch: int):
            def hook(_module, _input, output):
                store[int(layer)].append(
                    state_at_position_batched(
                        hidden_from_output(output),
                        int(last_subject_position),
                        expected_batch,
                        seq_len,
                    ).cpu()
                )
                return output

            return hook

        # Corrupt subject embeddings and capture corrupted MLP/Attn outputs in the same pass
        hooks: list[tuple[torch.nn.Module, Any]] = [(embedding_module, corrupt_hook(subject_positions, noise_chunk))]
        for layer, name in mlp_names.items():
            hooks.append((modules[name], make_hook(mlp_chunks, layer, chunk_len)))
        for layer, name in attn_names.items():
            if name is not None:
                hooks.append((modules[name], make_hook(attn_chunks, layer, chunk_len)))

        with torch.inference_mode(), temporary_hooks(hooks):
            outputs = handler.model(**repeated, use_cache=False)
        corrupt_probs[batch_start:batch_end] = probabilities(outputs, target_token_id)

    # Concatenate per-chunk caches into full [K, hidden] tensors per layer
    corrupt_mlp = {layer: torch.cat(chunks, dim=0) for layer, chunks in mlp_chunks.items()}
    corrupt_attn = {layer: torch.cat(chunks, dim=0) for layer, chunks in attn_chunks.items()}

    return corrupt_probs, corrupt_mlp, corrupt_attn


__all__ = ["capture_clean_all_positions", "capture_clean_states", "capture_corrupted_states"]

