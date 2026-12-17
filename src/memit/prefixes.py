"""Tokenization, subject-token S alignment, teacher forcing, and batched activation capture for MEMIT."""

from __future__ import annotations

import inspect
from typing import Any, Sequence

import torch

from src.common.hooks import hidden_from_output, temporary_hooks
from src.memit.hooks import EarlyStopForward, temporary_pre_hooks
from src.memit.prefix_gen import get_context_templates


def build_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute padding-aware ``position_ids`` so left padding never shifts absolute positions (e.g. GPT-2)."""
    return (attention_mask.long().cumsum(dim=1) - 1).clamp_min(0)


def attach_position_ids_if_supported(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Attach mask-derived ``position_ids`` when ``model.forward`` accepts them."""
    if "attention_mask" not in inputs or "position_ids" in inputs:
        return inputs
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return inputs
    accepts_pos = "position_ids" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if not accepts_pos:
        return inputs
    out = dict(inputs)
    out["position_ids"] = build_position_ids(inputs["attention_mask"]).to(device=inputs["input_ids"].device)
    return out


def subject_char_span_in_template(template: str, subject: str) -> tuple[int, int]:
    """Compute exact ``[char_start, char_end)`` of the substituted ``{}`` subject occurrence."""
    pos = template.find("{}")
    if pos == -1 or template.count("{}") != 1:
        raise ValueError(f"Template must contain exactly one '{{}}' placeholder: {template!r}")
    return pos, pos + len(subject)


def strip_terminal_eos(token_ids: list[int], tokenizer: Any) -> list[int]:
    """Remove a tokenizer-appended terminal EOS token when present."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and len(token_ids) > 1 and int(token_ids[-1]) == int(eos_id):
        return token_ids[:-1]
    return token_ids


def tokenize_continuation_target(
    tokenizer: Any,
    clean_prompt: str,
    target_new: str,
) -> list[int]:
    """Extract target continuation token IDs strictly from joint tokenization (no silent fallback)."""
    prompt_ids = strip_terminal_eos(list(tokenizer(clean_prompt, add_special_tokens=True)["input_ids"]), tokenizer)
    joint_ids = strip_terminal_eos(
        list(tokenizer(clean_prompt + target_new, add_special_tokens=True)["input_ids"]),
        tokenizer,
    )
    if len(joint_ids) <= len(prompt_ids) or joint_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            f"Continuation boundary mismatch between prompt={clean_prompt!r} and target={target_new!r}: "
            "joint tokenization merged across the prompt/target boundary."
        )
    return [int(t) for t in joint_ids[len(prompt_ids) :]]


def locate_subject_last_token_in_batch(
    tokenizer: Any,
    templates: Sequence[str],
    subjects: Sequence[str],
) -> tuple[dict[str, torch.Tensor], list[int]]:
    """Tokenize ``[tpl.format(subj)]`` as a batch and return ``(encoded_inputs, last_subject_idxs)``."""
    if len(templates) != len(subjects):
        raise ValueError(f"templates ({len(templates)}) and subjects ({len(subjects)}) length mismatch")

    rendered = [tpl.format(subj) for tpl, subj in zip(templates, subjects)]
    spans = [subject_char_span_in_template(tpl, subj) for tpl, subj in zip(templates, subjects)]

    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    use_offsets = bool(getattr(tokenizer, "is_fast", False))
    try:
        enc = tokenizer(rendered, return_tensors="pt", padding=True, return_offsets_mapping=use_offsets)
    except (NotImplementedError, TypeError):
        use_offsets = False
        enc = tokenizer(rendered, return_tensors="pt", padding=True)

    if int(enc["input_ids"].shape[0]) != len(rendered):
        raise RuntimeError(
            f"Tokenizer batch size mismatch: expected {len(rendered)}, got {int(enc['input_ids'].shape[0])}"
        )

    attention_mask = enc["attention_mask"]
    lookup_idxs: list[int] = []

    if use_offsets and "offset_mapping" in enc:
        offsets_batch = enc.pop("offset_mapping")
        for row_idx, (char_start, char_end) in enumerate(spans):
            mask_row = attention_mask[row_idx].tolist()
            offsets_row = offsets_batch[row_idx].tolist()
            matching = [
                tok_idx
                for tok_idx, ((s, e), m) in enumerate(zip(offsets_row, mask_row))
                if int(m) == 1 and int(e) > char_start and int(s) < char_end
            ]
            if not matching:
                raise ValueError(
                    f"Could not map subject {subjects[row_idx]!r} (span {(char_start, char_end)}) "
                    f"to any active token in {rendered[row_idx]!r}"
                )
            lookup_idxs.append(int(matching[-1]))
    else:
        for row_idx, (tpl, subj) in enumerate(zip(templates, subjects)):
            _, char_end = spans[row_idx]
            ids_full = list(tokenizer(rendered[row_idx], add_special_tokens=True)["input_ids"])
            ids_up_to = strip_terminal_eos(
                list(tokenizer(rendered[row_idx][:char_end], add_special_tokens=True)["input_ids"]),
                tokenizer,
            )
            if not ids_up_to or ids_full[: len(ids_up_to)] != ids_up_to:
                raise ValueError(
                    f"Slow tokenizer boundary mismatch for subject {subj!r} in {tpl!r}: "
                    "prefix tokens do not align cleanly with full prompt"
                )
            first_real = attention_mask[row_idx].tolist().index(1)
            lookup_idxs.append(int(first_real + len(ids_up_to) - 1))

    enc.pop("token_type_ids", None)
    return {k: v for k, v in enc.items() if torch.is_tensor(v)}, lookup_idxs


def build_teacher_forced_batch(
    tokenizer: Any,
    prompt_inputs: dict[str, torch.Tensor],
    lookup_idxs: list[int],
    target_ids: list[int],
    *,
    num_rewriting: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[int], list[list[int]]]:
    """Append ``target_ids[:-1]`` to rewriting rows and compute exact logit indices ``b_j + n_j - 1 + k``."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    padding_side = getattr(tokenizer, "padding_side", "right")
    continuation = target_ids[:-1]
    m = len(target_ids)

    raw_rows: list[list[int]] = []
    raw_lookups: list[int] = []
    prompt_lens: list[int] = []

    input_ids = prompt_inputs["input_ids"]
    attn_mask = prompt_inputs["attention_mask"]
    for row_idx in range(int(input_ids.shape[0])):
        mask_row = attn_mask[row_idx].tolist()
        first_real = mask_row.index(1)
        real_tokens = [int(t) for t, mv in zip(input_ids[row_idx].tolist(), mask_row) if int(mv) == 1]
        real_tokens = strip_terminal_eos(real_tokens, tokenizer)
        rel_lookup = min(int(lookup_idxs[row_idx]) - first_real, len(real_tokens) - 1)
        prompt_lens.append(len(real_tokens))
        raw_lookups.append(rel_lookup)
        raw_rows.append(real_tokens + continuation if (row_idx < num_rewriting and continuation) else real_tokens)

    max_len = max(len(r) for r in raw_rows)
    padded_ids: list[list[int]] = []
    padded_mask: list[list[int]] = []
    final_lookups: list[int] = []
    logit_positions: list[list[int]] = []

    for row_idx, row in enumerate(raw_rows):
        pad_len = max_len - len(row)
        if padding_side == "left":
            b_j = pad_len
            padded_ids.append([int(pad_id)] * pad_len + row)
            padded_mask.append([0] * pad_len + [1] * len(row))
        else:
            b_j = 0
            padded_ids.append(row + [int(pad_id)] * pad_len)
            padded_mask.append([1] * len(row) + [0] * pad_len)
        final_lookups.append(b_j + raw_lookups[row_idx])
        if row_idx < num_rewriting:
            n_j = prompt_lens[row_idx]
            logit_positions.append([b_j + n_j - 1 + k for k in range(m)])

    batch = {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(padded_mask, dtype=torch.long, device=device),
    }
    return batch, final_lookups, logit_positions


def capture_subject_activations(
    handler: Any,
    module: torch.nn.Module,
    templates: Sequence[str],
    subjects: Sequence[str],
    *,
    capture_point: str,
    micro_batch_size: int = 32,
) -> torch.Tensor:
    """Capture float32 CPU vectors ``[N, dim]`` at the last subject token S across micro-batches.

    ``capture_point="input"`` attaches a forward pre-hook (used for W_out keys K^l);
    ``capture_point="output"`` attaches a forward hook (used for block-L states H^L).
    Handles both 3D ``[B, T, d]`` and flattened 2D ``[B*T, d]`` (OPT) activations.
    """
    if capture_point not in {"input", "output"}:
        raise ValueError(f"Unsupported capture_point: {capture_point!r}")
    if not templates:
        raise ValueError("capture_subject_activations requires at least one template")

    first_device = next(handler.model.parameters()).device
    collected: list[torch.Tensor] = []
    handler.model.eval()
    step = max(1, int(micro_batch_size))

    for start in range(0, len(templates), step):
        end = min(len(templates), start + step)
        enc, lookup_idxs = locate_subject_last_token_in_batch(
            handler.tokenizer, templates[start:end], subjects[start:end]
        )
        inputs = attach_position_ids_if_supported(handler.model, {k: v.to(first_device) for k, v in enc.items()})
        bsz, seq_len = int(inputs["input_ids"].shape[0]), int(inputs["input_ids"].shape[1])
        chunk: list[torch.Tensor] = []

        def _extract(tensor: torch.Tensor) -> None:
            if tensor.dim() == 3:
                vecs = torch.stack([tensor[i, lookup_idxs[i], :] for i in range(bsz)], dim=0)
            elif tensor.dim() == 2 and int(tensor.shape[0]) == bsz * seq_len:
                vecs = torch.stack([tensor[i * seq_len + lookup_idxs[i], :] for i in range(bsz)], dim=0)
            else:
                raise RuntimeError(f"Unsupported activation shape: {tuple(tensor.shape)}")
            chunk.append(vecs.detach().to(device="cpu", dtype=torch.float32))
            raise EarlyStopForward

        if capture_point == "input":
            ctx = temporary_pre_hooks([(module, lambda _m, args: _extract(args[0] if isinstance(args, tuple) else args))])
        else:
            ctx = temporary_hooks([(module, lambda _m, _i, out: _extract(hidden_from_output(out)))])

        with torch.inference_mode(), ctx:
            try:
                handler.model(**inputs, use_cache=False)
            except EarlyStopForward:
                pass
        if not chunk:
            raise RuntimeError(f"Activation hook ({capture_point}) did not fire on {type(module).__name__}")
        collected.append(chunk[0])

    return torch.cat(collected, dim=0)


def average_context_keys(
    keys: torch.Tensor,
    *,
    num_requests: int,
    num_contexts: int,
    include_empty_prefix: bool,
    context_averaging: str = "uniform",
) -> torch.Tensor:
    """Aggregate per-context keys ``[u * P, d_ff]`` -> ``[d_ff, u]`` (Eq. 19 uniform or opt-in grouped)."""
    reshaped = keys.reshape(int(num_requests), int(num_contexts), -1)
    if context_averaging == "uniform" or not include_empty_prefix or int(num_contexts) <= 1:
        averaged = reshaped.mean(dim=1)
    elif context_averaging == "grouped":
        averaged = 0.5 * (reshaped[:, 0, :] + reshaped[:, 1:, :].mean(dim=1))
    else:
        raise ValueError(f"Unsupported context_averaging: {context_averaging!r}")
    return averaged.T.contiguous()


__all__ = [
    "attach_position_ids_if_supported",
    "average_context_keys",
    "build_position_ids",
    "build_teacher_forced_batch",
    "capture_subject_activations",
    "get_context_templates",
    "locate_subject_last_token_in_batch",
    "strip_terminal_eos",
    "subject_char_span_in_template",
    "tokenize_continuation_target",
]
