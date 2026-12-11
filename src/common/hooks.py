"""Shared model-facing hooks, module resolution, and tensor adapters (ROME & MEMIT).

Layer-1 utility module: must not import upward into feature packages.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch
from omegaconf import DictConfig


def module_dict(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return dict(model.named_modules())


def embedding_module_name(cfg: DictConfig) -> str:
    template = str(cfg.model.corrupt_layer_name_template)
    return template.format(0) if "{}" in template else template


def candidate_mlp_output_names(handler: Any, layer: int) -> list[str]:
    """Return whole-MLP output candidates in portable-notebook order."""
    layer = int(layer)
    projection_name = str(handler._layer_name_template).format(layer)
    candidates = [projection_name]

    # ROME edits the final projection, but causal tracing restores the output of
    # the enclosing MLP module. These are distinct hook points on gated MLPs.
    for marker in (".mlp.", ".shared_mlp."):
        if marker in projection_name:
            candidates.insert(0, projection_name.split(marker, 1)[0] + marker.rstrip("."))

    restore_template = str(getattr(handler.cfg.model, "restore_layer_name_template", "")).strip()
    block_name = restore_template.format(layer) if restore_template else ""
    if block_name:
        candidates.extend(
            [
                f"{block_name}.mlp",
                f"{block_name}.shared_mlp",
                f"{block_name}.feed_forward",
                f"{block_name}.ffn",
                f"{block_name}.fc2",
                f"{block_name}.mlp.dense_4h_to_h",
            ]
        )
    candidates.extend(
        [
            f"transformer.h.{layer}.mlp",
            f"model.layers.{layer}.mlp",
            f"model.layers.{layer}.shared_mlp",
            f"model.decoder.layers.{layer}.fc2",
        ]
    )
    return list(dict.fromkeys(name for name in candidates if name))


def resolve_mlp_output_name(
    handler: Any,
    modules: dict[str, torch.nn.Module],
    layer: int,
) -> str:
    """Resolve the whole-MLP output hook used by the validated notebook."""
    candidates = candidate_mlp_output_names(handler, int(layer))
    for name in candidates:
        if name in modules:
            return name
    raise KeyError(f"Could not resolve whole-MLP output module for layer {int(layer)}; tried {candidates}")


def hidden_from_output(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def replace_hidden(output: Any, hidden: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        values = list(output)
        values[0] = hidden
        return tuple(values)
    return hidden


@contextmanager
def temporary_hooks(hooks: Iterable[tuple[torch.nn.Module, Any]]) -> Iterator[None]:
    handles = []
    try:
        for module, hook in hooks:
            handles.append(module.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def mlp_state_at_position(hidden: torch.Tensor, position: int, sequence_length: int) -> torch.Tensor:
    """Extract one token row from a batched or flattened MLP output."""
    position = int(position)
    sequence_length = int(sequence_length)
    if hidden.dim() == 3:
        if hidden.shape[0] != 1 or hidden.shape[1] != sequence_length:
            raise RuntimeError(f"Expected clean MLP output [1, {sequence_length}, hidden], got {tuple(hidden.shape)}")
        return hidden[0, position, :].detach().clone()
    if hidden.dim() == 2:
        if hidden.shape[0] % sequence_length != 0:
            raise RuntimeError(
                f"Flattened clean MLP output {tuple(hidden.shape)} is not divisible by "
                f"sequence length {sequence_length}"
            )
        return hidden[position, :].detach().clone()
    raise RuntimeError(f"Unsupported MLP output rank: {tuple(hidden.shape)}")


state_at_position_single = mlp_state_at_position


def patch_mlp_position(
    hidden: torch.Tensor,
    position: int,
    clean_state: torch.Tensor,
    sequence_length: int,
) -> torch.Tensor:
    """Patch the same token row in every item of a restoration batch."""
    changed = hidden.clone()
    state = clean_state.to(device=changed.device, dtype=changed.dtype)
    position = int(position)
    sequence_length = int(sequence_length)
    if changed.dim() == 3:
        if changed.shape[1] != sequence_length:
            raise RuntimeError(
                f"Expected MLP sequence length {sequence_length}, got output shape {tuple(changed.shape)}"
            )
        changed[:, position, :] = state
        return changed
    if changed.dim() == 2:
        if changed.shape[0] % sequence_length != 0:
            raise RuntimeError(
                f"Flattened MLP output {tuple(changed.shape)} is not divisible by sequence length {sequence_length}"
            )
        batch_size = changed.shape[0] // sequence_length
        rows = torch.arange(batch_size, device=changed.device) * sequence_length + position
        changed[rows, :] = state
        return changed
    raise RuntimeError(f"Unsupported MLP output rank: {tuple(changed.shape)}")


def embedding_std(handler: Any, modules: dict[str, torch.nn.Module]) -> float:
    name = embedding_module_name(handler.cfg)
    module = modules.get(name)
    if module is None:
        raise KeyError(f"Embedding module not found: {name}")
    weight = getattr(module, "weight", None)
    if weight is None:
        raise RuntimeError(f"Embedding module {name} has no weight")
    std = float(weight.detach().float().std().item())
    if not math.isfinite(std) or std <= 0:
        raise RuntimeError(f"Invalid embedding standard deviation: {std}")
    return std


def make_noise_samples(
    *,
    num_samples: int,
    subject_length: int,
    hidden_size: int,
    noise_std: float,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    noise = torch.randn(
        (int(num_samples), int(subject_length), int(hidden_size)),
        generator=generator,
        dtype=torch.float32,
    )
    return (noise * float(noise_std)).to(device=device, dtype=dtype)


def corrupt_hook(subject_positions: Sequence[int], noise: torch.Tensor):
    positions = [int(x) for x in subject_positions]

    def hook(_module, _input, output):
        hidden = hidden_from_output(output)
        if hidden.dim() != 3:
            raise RuntimeError(f"Expected embedding output [batch, seq, hidden], got {tuple(hidden.shape)}")
        changed = hidden.clone()
        sample = noise.to(device=changed.device, dtype=changed.dtype)
        if sample.dim() == 2:
            sample = sample.unsqueeze(0)
        expected = (changed.shape[0], len(positions), changed.shape[-1])
        if tuple(sample.shape) != expected:
            raise RuntimeError(f"Expected corruption noise {expected}, got {tuple(sample.shape)}")
        for offset, position in enumerate(positions):
            changed[:, position, :] = changed[:, position, :] + sample[:, offset, :]
        return replace_hidden(output, changed)

    return hook


def restore_hook(position: int, clean_state: torch.Tensor, sequence_length: int):
    def hook(_module, _input, output):
        hidden = hidden_from_output(output)
        changed = patch_mlp_position(hidden, int(position), clean_state, int(sequence_length))
        return replace_hidden(output, changed)

    return hook


def probability(outputs: Any, target_token_id: int) -> float:
    probs = torch.softmax(outputs.logits[:, -1, :], dim=-1)
    return float(probs[0, int(target_token_id)].detach().float().cpu().item())


def probabilities(outputs: Any, target_token_id: int) -> np.ndarray:
    probs = torch.softmax(outputs.logits[:, -1, :], dim=-1)
    return probs[:, int(target_token_id)].detach().float().cpu().numpy()


def top_token(outputs: Any) -> tuple[int, float]:
    probs = torch.softmax(outputs.logits[:, -1, :], dim=-1)
    top = int(torch.argmax(probs[0]).detach().cpu().item())
    return top, float(probs[0, top].detach().float().cpu().item())


def prepare_inputs(handler: Any, prompt: str) -> Any:
    inputs = handler.tokenize_prompt(prompt)
    if "token_type_ids" in inputs:
        # Several decoder-only models reject token_type_ids.
        inputs.pop("token_type_ids", None)
    return inputs


def repeat_inputs(inputs: Any, repeats: int) -> dict[str, torch.Tensor]:
    return {
        key: value.repeat((int(repeats),) + (1,) * (value.dim() - 1))
        for key, value in inputs.items()
        if torch.is_tensor(value)
    }


def validate_mlp_output_modules(
    handler: Any,
    modules: dict[str, torch.nn.Module],
    module_names: dict[int, str],
) -> list[dict[str, Any]]:
    """Smoke-test every whole-MLP hook before scanning factual examples."""
    inputs = prepare_inputs(handler, "The capital of France is")
    sequence_length = int(inputs["input_ids"].shape[1])
    captured: dict[int, tuple[int, ...]] = {}

    def make_hook(layer: int):
        def hook(_module, _input, output):
            captured[int(layer)] = tuple(int(value) for value in hidden_from_output(output).shape)
            return output

        return hook

    hooks = [(modules[name], make_hook(layer)) for layer, name in module_names.items()]
    with torch.inference_mode(), temporary_hooks(hooks):
        handler.model(**inputs, use_cache=False)

    rows: list[dict[str, Any]] = []
    for layer in range(int(handler.num_of_layers)):
        name = module_names[layer]
        shape = captured.get(layer)
        if shape is None:
            raise RuntimeError(f"MLP adapter captured no output for layer {layer}: {name}")
        if len(shape) == 3 and shape[0] == 1 and shape[1] == sequence_length:
            shape_mode = "batch_seq_hidden"
        elif len(shape) == 2 and shape[0] % sequence_length == 0:
            shape_mode = "flat_batch_seq_hidden"
        else:
            raise RuntimeError(
                f"Unsupported MLP output for layer {layer} module {name}: {shape}; "
                "expected [1, sequence, hidden] or [multiple*sequence, hidden]"
            )
        rows.append(
            {
                "layer": int(layer),
                "mlp_output_module": name,
                "probe_shape": list(shape),
                "shape_mode": shape_mode,
            }
        )
    return rows


def clean_cache(
    handler: Any,
    modules: dict[str, torch.nn.Module],
    module_names: dict[int, str],
    inputs: Any,
    position: int,
) -> dict[int, torch.Tensor]:
    cache: dict[int, torch.Tensor] = {}
    sequence_length = int(inputs["input_ids"].shape[1])

    def make_hook(layer: int):
        def hook(_module, _input, output):
            cache[int(layer)] = mlp_state_at_position(
                hidden_from_output(output),
                int(position),
                sequence_length,
            )
            return output

        return hook

    hooks = [(modules[name], make_hook(layer)) for layer, name in module_names.items()]
    with torch.inference_mode(), temporary_hooks(hooks):
        handler.model(**inputs, use_cache=False)
    missing = sorted(set(module_names) - set(cache))
    if missing:
        raise RuntimeError(f"Clean MLP cache missing layers: {missing[:10]}")
    return cache


def resolve_block_output_name(
    handler: Any,
    modules: dict[str, torch.nn.Module],
    layer: int,
) -> str:
    """Resolve the whole transformer block module name for layer ``layer``."""
    layer = int(layer)
    restore_template = str(getattr(handler.cfg.model, "restore_layer_name_template", "") or "").strip()
    candidates: list[str] = []
    if restore_template:
        candidates.append(restore_template.format(layer))
    candidates.extend(
        [
            f"transformer.h.{layer}",
            f"model.layers.{layer}",
            f"model.decoder.layers.{layer}",
            f"model.language_model.layers.{layer}",
            f"gpt_neox.layers.{layer}",
        ]
    )
    for name in dict.fromkeys(candidates):
        if name in modules:
            return name
    raise KeyError(f"Could not resolve transformer block module for layer {layer}; tried {candidates}")


def resolve_attn_output_name(
    handler: Any,
    modules: dict[str, torch.nn.Module],
    layer: int,
    *,
    attn_sever_policy: str = "all_mixers",
) -> tuple[str | None, str]:
    """Resolve the whole attention (or hybrid mixer) module for layer ``layer``."""
    if attn_sever_policy not in {"all_mixers", "attention_only"}:
        raise ValueError(f"Unsupported attn_sever_policy: {attn_sever_policy!r}")
    block = resolve_block_output_name(handler, modules, int(layer))
    candidates: list[tuple[str, str]] = [
        (f"{block}.self_attn", "attention"),
        (f"{block}.attn", "attention"),
        (f"{block}.self_attention", "attention"),
        (f"{block}.attention", "attention"),
    ]
    if attn_sever_policy == "all_mixers":
        candidates.extend(
            [
                (f"{block}.linear_attn", "linear_attn"),
                (f"{block}.mamba", "mamba"),
            ]
        )

    for name, kind in candidates:
        if name in modules:
            return name, kind
    if attn_sever_policy == "attention_only":
        return None, "none"
    tried = [name for name, _ in candidates]
    raise KeyError(f"Could not resolve attention/mixer module for layer {int(layer)}; tried {tried}")


def states_all_positions_single(hidden: torch.Tensor, sequence_length: int) -> torch.Tensor:
    """Extract ``[seq, hidden]`` from batch-size-1 3D or 2D activation."""
    seq = int(sequence_length)
    # Standard 3D layout [1, seq, hidden] or flattened 2D layout [seq, hidden] (OPT)
    if hidden.dim() == 3 and int(hidden.shape[0]) == 1 and int(hidden.shape[1]) == seq:
        return hidden[0].detach().clone()
    if hidden.dim() == 2 and int(hidden.shape[0]) == seq:
        return hidden.detach().clone()
    raise RuntimeError(f"Expected single-item activation for seq={seq}, got {tuple(hidden.shape)}")


def state_at_position_batched(
    hidden: torch.Tensor,
    position: int,
    batch_size: int,
    sequence_length: int,
) -> torch.Tensor:
    """Extract ``[batch, hidden]`` at ``position`` from a 3D or flattened 2D (OPT) activation."""
    pos, bsz, seq = int(position), int(batch_size), int(sequence_length)
    if hidden.dim() == 3 and int(hidden.shape[0]) == bsz and int(hidden.shape[1]) == seq:
        return hidden[:, pos, :].detach().clone()
    # Flattened 2D layout packs all batch items sequentially as [batch * seq, hidden]
    if hidden.dim() == 2 and int(hidden.shape[0]) == bsz * seq:
        rows = torch.arange(bsz, device=hidden.device) * seq + pos
        return hidden[rows, :].detach().clone()
    raise RuntimeError(f"Expected batched activation for batch={bsz}, seq={seq}, got {tuple(hidden.shape)}")


def patch_position_batched(
    hidden: torch.Tensor,
    position: int,
    batched_state: torch.Tensor,
    sequence_length: int,
) -> torch.Tensor:
    """Replace token ``position`` in each batch item with its own paired corrupted state."""
    changed = hidden.clone()
    state = batched_state.to(device=changed.device, dtype=changed.dtype)
    pos, seq = int(position), int(sequence_length)
    if state.dim() != 2:
        raise RuntimeError(f"Expected batched_state [batch, hidden], got {tuple(state.shape)}")
    bsz = int(state.shape[0])
    # Patch each sample independently so noise draw k keeps its own corrupted state
    if changed.dim() == 3 and int(changed.shape[0]) == bsz and int(changed.shape[1]) == seq:
        changed[:, pos, :] = state
        return changed
    if changed.dim() == 2 and int(changed.shape[0]) == bsz * seq:
        rows = torch.arange(bsz, device=changed.device) * seq + pos
        changed[rows, :] = state
        return changed
    raise RuntimeError(f"Shape mismatch: hidden={tuple(changed.shape)}, state={tuple(state.shape)}, seq={seq}")


def freeze_corrupted_hook(position: int, corrupted_states: torch.Tensor, sequence_length: int):
    """Forward hook freezing a module's token output at its paired corrupted baseline values."""

    def hook(_module, _input, output):
        # Replace only the target token position with its paired corrupted activation
        hidden = hidden_from_output(output)
        changed = patch_position_batched(hidden, int(position), corrupted_states, int(sequence_length))
        return replace_hidden(output, changed)

    return hook


def validate_trace_modules(
    handler: Any,
    modules: dict[str, torch.nn.Module],
    *,
    embedding_name: str,
    block_names: dict[int, str],
    mlp_names: dict[int, str],
    attn_names: dict[int, str | None],
    attn_kinds: dict[int, str],
) -> list[dict[str, Any]]:
    """Smoke-test embed, block, MLP, and attention hooks in one clean forward pass."""
    inputs = prepare_inputs(handler, "The capital of France is")
    seq_len = int(inputs["input_ids"].shape[1])
    captured: dict[tuple[str, int], tuple[int, ...]] = {}
    is_tuple_out: dict[tuple[str, int], bool] = {}

    # Record output shape and tuple structure for every hooked module
    def make_hook(kind: str, layer: int):
        def hook(_module, _input, output):
            key = (kind, int(layer))
            if key in captured:
                raise RuntimeError(f"Hook {kind}[{layer}] fired more than once in one forward pass")
            is_tuple_out[key] = isinstance(output, tuple)
            captured[key] = tuple(int(v) for v in hidden_from_output(output).shape)
            return output

        return hook

    # Attach hooks across embedding and all transformer layers, then run one dry pass
    hooks: list[tuple[torch.nn.Module, Any]] = [(modules[embedding_name], make_hook("embed", -1))]
    for layer in range(int(handler.num_of_layers)):
        hooks.append((modules[block_names[layer]], make_hook("block", layer)))
        hooks.append((modules[mlp_names[layer]], make_hook("mlp", layer)))
        if attn_names.get(layer) is not None:
            hooks.append((modules[attn_names[layer]], make_hook("attn", layer)))

    with torch.inference_mode(), temporary_hooks(hooks):
        handler.model(**inputs, use_cache=False)

    # Verify embedding shape and extract reference hidden_dim
    embed_shape = captured.get(("embed", -1))
    if embed_shape is None or len(embed_shape) != 3 or embed_shape[1] != seq_len:
        raise RuntimeError(f"Unsupported embedding output shape for {embedding_name}: {embed_shape}")
    hidden_dim = int(embed_shape[-1])

    # Check each module matches either 3D [1, seq, hidden] or flattened 2D [seq, hidden]
    def _shape_mode(kind: str, layer: int, name: str) -> str:
        shape = captured.get((kind, layer))
        if shape is None:
            raise RuntimeError(f"No output captured for {kind} layer {layer}: {name}")
        if int(shape[-1]) != hidden_dim:
            raise RuntimeError(f"Hidden dim mismatch for {kind}[{layer}] ({name}): {shape[-1]} != {hidden_dim}")
        if len(shape) == 3 and shape[0] == 1 and shape[1] == seq_len:
            return "batch_seq_hidden"
        if len(shape) == 2 and shape[0] == seq_len:
            return "flat_batch_seq_hidden"
        raise RuntimeError(f"Unsupported {kind} output shape for layer {layer} ({name}): {shape}")

    # Build a diagnostic summary row per layer
    rows: list[dict[str, Any]] = []
    for layer in range(int(handler.num_of_layers)):
        attn_name = attn_names.get(layer)
        rows.append(
            {
                "layer": int(layer),
                "block_module": block_names[layer],
                "block_shape_mode": _shape_mode("block", layer, block_names[layer]),
                "block_tuple_output": bool(is_tuple_out[("block", layer)]),
                "mlp_module": mlp_names[layer],
                "mlp_shape_mode": _shape_mode("mlp", layer, mlp_names[layer]),
                "mlp_tuple_output": bool(is_tuple_out[("mlp", layer)]),
                "attn_module": attn_name,
                "attn_kind": str(attn_kinds.get(layer, "none")),
                "attn_shape_mode": _shape_mode("attn", layer, attn_name) if attn_name is not None else "skipped",
                "attn_tuple_output": bool(is_tuple_out[("attn", layer)]) if attn_name is not None else False,
            }
        )
    return rows


__all__ = [
    "candidate_mlp_output_names",
    "clean_cache",
    "corrupt_hook",
    "embedding_module_name",
    "embedding_std",
    "freeze_corrupted_hook",
    "hidden_from_output",
    "make_noise_samples",
    "mlp_state_at_position",
    "module_dict",
    "patch_mlp_position",
    "patch_position_batched",
    "prepare_inputs",
    "probabilities",
    "probability",
    "repeat_inputs",
    "replace_hidden",
    "resolve_attn_output_name",
    "resolve_block_output_name",
    "resolve_mlp_output_name",
    "restore_hook",
    "state_at_position_batched",
    "state_at_position_single",
    "states_all_positions_single",
    "temporary_hooks",
    "top_token",
    "validate_mlp_output_modules",
    "validate_trace_modules",
]

