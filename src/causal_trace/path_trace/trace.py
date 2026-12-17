"""Per-fact path-dependent (full / Attn-severed / MLP-severed) causal tracing (MEMIT Fig. 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.causal_trace.tokenization import (
    TokenSpan,
    TraceValidationError,
    find_subject_span,
    target_token_ids,
)
from src.common.hooks import (
    corrupt_hook,
    freeze_corrupted_hook,
    make_noise_samples,
    prepare_inputs,
    probabilities,
    probability,
    repeat_inputs,
    restore_hook,
    temporary_hooks,
    top_token,
)
from src.handlers.rome import ModelHandler
from src.causal_trace.path_trace.capture import capture_clean_states, capture_corrupted_states
from src.causal_trace.path_trace.io import TraceExample


@dataclass
class PathTraceResult:
    """Path dependent tracing output for one accepted fact."""

    # Store the per-fact metrics alongside the inputs and paired baseline data
    # that another tracing pass can reuse.
    record: dict[str, Any]
    inputs: Any
    span: TokenSpan
    noise_samples: torch.Tensor
    corrupt_probs: np.ndarray
    target_id: int


def trace_example_path_dependent(
    handler: ModelHandler,
    modules: dict[str, torch.nn.Module],
    *,
    embedding_module: torch.nn.Module,
    block_names: dict[int, str],
    mlp_names: dict[int, str],
    attn_names: dict[int, str | None],
    example: TraceExample,
    noise_std: float,
    num_noise_samples: int,
    noise_batch_size: int,
    require_correct_clean: bool,
    min_total_effect: float | None = None,
    seed: int,
) -> PathTraceResult:
    """Run clean, corrupted baseline, and 3 path-dependent branches for one fact."""
    # Find every subject token to corrupt, and the last one to patch.
    # Score the first answer token after the prompt.
    inputs = prepare_inputs(handler, example.prompt)
    span = find_subject_span(handler.tokenizer, example.prompt, example.subject)
    target_ids = target_token_ids(handler.tokenizer, example.target, prompt=example.prompt)
    target_id = int(target_ids[0])
    seq_len = int(inputs["input_ids"].shape[1])
    num_layers = int(handler.num_of_layers)
    last_sub = int(span.last_position)

    # Run the clean prompt once. Save one block-output vector per layer
    # at the last subject token for later restoration.
    clean_outputs, clean_blocks = capture_clean_states(handler, modules, block_names, inputs, last_sub)

    clean_prob = probability(clean_outputs, target_id)
    clean_top_id, clean_top_prob = top_token(clean_outputs)

    # Optionally require the model to rank the target first before corruption.
    if require_correct_clean and int(clean_top_id) != target_id:
        raise TraceValidationError(
            f"clean-token mismatch: expected {handler.tokenizer.decode([target_id])!r}, "
            f"got {handler.tokenizer.decode([clean_top_id])!r}"
        )

    # Read the embedding width, device, and dtype to build matching noise.
    embedding_weight = getattr(embedding_module, "weight", None)
    if embedding_weight is None or embedding_weight.dim() != 2:
        raise RuntimeError("Embedding module must expose a 2D weight tensor")

    # Generate [samples, subject_tokens, hidden_size] once. Sample k must
    # get the same embedding noise in the baseline and every later branch.
    noise_samples = make_noise_samples(
        num_samples=int(num_noise_samples),
        subject_length=len(span.positions),
        hidden_size=int(embedding_weight.shape[-1]),
        noise_std=float(noise_std),
        device=embedding_weight.device,
        dtype=embedding_weight.dtype,
        seed=int(seed),
    )

    # Run with noise alone. Save the target probability for each sample
    # and its MLP/attention outputs at the last subject token for freezing.
    corrupt_probs, corrupt_mlp, corrupt_attn = capture_corrupted_states(
        handler,
        modules,
        embedding_module=embedding_module,
        mlp_names=mlp_names,
        attn_names=attn_names,
        inputs=inputs,
        subject_positions=span.positions,
        last_subject_position=last_sub,
        noise_samples=noise_samples,
        noise_batch_size=noise_batch_size,
        target_token_id=target_id,
    )

    # The total effect measures how much corruption lowers target probability.
    # Require a minimum drop before running the layer sweep.
    mean_corrupt = float(np.mean(corrupt_probs))
    total_effect = float(clean_prob - mean_corrupt)
    if min_total_effect is not None and total_effect < float(min_total_effect):
        raise TraceValidationError(f"low corruption effect: {total_effect:.6f} < {min_total_effect:.6f}")

    # Each result table has shape [layers, noise_samples]. A row records
    # the layer where the clean block output was restored.
    batch_size = max(1, min(int(noise_batch_size), int(num_noise_samples)))
    p_full = np.zeros((num_layers, int(num_noise_samples)), dtype=np.float64)
    p_no_attn = np.zeros((num_layers, int(num_noise_samples)), dtype=np.float64)
    p_no_mlp = np.zeros((num_layers, int(num_noise_samples)), dtype=np.float64)

    # Try restoring each block in turn. Only later layers can be frozen.
    for layer in range(num_layers):
        future_layers = list(range(layer + 1, num_layers))
        for batch_start in range(0, int(num_noise_samples), batch_size):
            # The last batch can be shorter. Make one prompt copy per
            # sample and take the matching slice of the saved noise.
            batch_end = min(int(num_noise_samples), batch_start + batch_size)
            repeated = repeat_inputs(inputs, batch_end - batch_start)
            noise_chunk = noise_samples[batch_start:batch_end]

            # Corrupt all subject embeddings, then restore the clean block
            # output at the last subject token in the current layer.
            base_hooks: list[tuple[torch.nn.Module, Any]] = [
                (embedding_module, corrupt_hook(span.positions, noise_chunk)),
                (modules[block_names[layer]], restore_hook(last_sub, clean_blocks[layer], seq_len)),
            ]

            # Full branch: let later layers respond to the restoration,
            # then store one target probability per sample in this batch.
            with torch.inference_mode(), temporary_hooks(base_hooks):
                probs_full = probabilities(handler.model(**repeated, use_cache=False), target_id)
            p_full[layer, batch_start:batch_end] = probs_full

            # At the final layer there are no later outputs to freeze, so
            # both freeze branches have the same probabilities as full.
            if not future_layers:
                p_no_attn[layer, batch_start:batch_end] = probs_full
                p_no_mlp[layer, batch_start:batch_end] = probs_full
                continue

            # Attn-severed branch: freeze later attention outputs at their
            # paired corrupted baseline values for the same noise samples.
            attn_freeze = [
                (
                    modules[attn_names[fl]],
                    freeze_corrupted_hook(last_sub, corrupt_attn[fl][batch_start:batch_end], seq_len),
                )
                for fl in future_layers
                if attn_names.get(fl) is not None
            ]
            if attn_freeze:
                with torch.inference_mode(), temporary_hooks(base_hooks + attn_freeze):
                    p_no_attn[layer, batch_start:batch_end] = probabilities(
                        handler.model(**repeated, use_cache=False), target_id
                    )
            else:
                p_no_attn[layer, batch_start:batch_end] = probs_full

            # MLP-severed branch: freeze later MLP outputs at their paired
            # corrupted baseline values for the same noise samples.
            mlp_freeze = [
                (
                    modules[mlp_names[fl]],
                    freeze_corrupted_hook(last_sub, corrupt_mlp[fl][batch_start:batch_end], seq_len),
                )
                for fl in future_layers
            ]
            with torch.inference_mode(), temporary_hooks(base_hooks + mlp_freeze):
                p_no_mlp[layer, batch_start:batch_end] = probabilities(
                    handler.model(**repeated, use_cache=False), target_id
                )

    # Subtract each sample's matching corrupted probability, then
    # average over samples to get one indirect effect per layer.
    ie_full = (p_full - corrupt_probs[None, :]).mean(axis=1)
    ie_no_attn = (p_no_attn - corrupt_probs[None, :]).mean(axis=1)
    ie_no_mlp = (p_no_mlp - corrupt_probs[None, :]).mean(axis=1)

    # Bundle the prompt, token positions, and measured effects.
    # Each gap is the drop in restoration effect when that path is frozen.
    record = {
        "prompt_id": example.prompt_id,
        "prompt": example.prompt,
        "subject": example.subject,
        "target": example.target,
        "target_first_token_id": target_id,
        "target_first_token_text": handler.tokenizer.decode([target_id]),
        "target_num_tokens": int(len(target_ids)),
        "subject_start": int(span.start),
        "subject_end": int(span.end),
        "subject_positions": list(span.positions),
        "subject_last_position": last_sub,
        "prompt_length": seq_len,
        "clean_probability": float(clean_prob),
        "clean_top_token_id": int(clean_top_id),
        "clean_top_probability": float(clean_top_prob),
        "mean_corrupt_probability": mean_corrupt,
        "total_effect": total_effect,
        "noise_std": float(noise_std),
        "ie_full": ie_full.tolist(),
        "ie_no_attn": ie_no_attn.tolist(),
        "ie_no_mlp": ie_no_mlp.tolist(),
        "gap_mlp": (ie_full - ie_no_mlp).tolist(),
        "gap_attn": (ie_full - ie_no_attn).tolist(),
    }
    # Keep the original inputs and paired baseline for further tracing.
    return PathTraceResult(
        record=record,
        inputs=inputs,
        span=span,
        noise_samples=noise_samples,
        corrupt_probs=corrupt_probs,
        target_id=target_id,
    )


__all__ = ["PathTraceResult", "trace_example_path_dependent"]

