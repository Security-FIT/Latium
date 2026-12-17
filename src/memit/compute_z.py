"""Phase (i): Target representation optimization z_i = h^L_i + delta_i (MEMIT Eq. 16 & App. B.4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from src.common.hooks import hidden_from_output, module_dict, replace_hidden, resolve_block_output_name, temporary_hooks
from src.memit.config import MemitConfig
from src.memit.conflicts import NormalizedEditRequest
from src.memit.hooks import EarlyStopForward, module_device, restore_requires_grad
from src.memit.prefixes import (
    attach_position_ids_if_supported,
    build_teacher_forced_batch,
    locate_subject_last_token_in_batch,
    tokenize_continuation_target,
)


@dataclass(frozen=True)
class ComputeZResult:
    """Output of Phase (i) for one fact."""

    z: torch.Tensor            # z_i = h^L_i + delta_i, shape [d_model], float32 CPU
    h_init_norm: float
    delta_norm: float
    final_loss: float
    steps_run: int


def optimize_delta(
    h_init: torch.Tensor,
    forward_with_delta: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    check_grad: Callable[[torch.Tensor], None],
    config: MemitConfig,
) -> tuple[torch.Tensor, float, int]:
    """Optimize delta_i via MEMIT Eq. (16) and L2 ball clamping (Appendix B.4)."""
    # Always optimize delta in float32 (small Adam steps underflow in bf16).
    delta = torch.zeros_like(h_init, dtype=torch.float32, requires_grad=True)
    if config.v_optimizer == "adam":
        optimizer: torch.optim.Optimizer = torch.optim.Adam([delta], lr=config.v_lr)
    else:
        optimizer = torch.optim.SGD([delta], lr=config.v_lr)

    max_norm = config.clamp_norm_factor * h_init.norm()
    final_loss = float("nan")
    steps_run = 0

    for _ in range(config.v_num_grad_steps):
        optimizer.zero_grad()

        # token_nll has shape [P, m] (P context prefixes x m target continuation tokens).
        token_nll, extra_loss = forward_with_delta(delta)
        # Literal Eq. (16) sums log-probs over target tokens; opt-in "mean" normalizes by length.
        per_prompt_nll = token_nll.sum(dim=1) if config.loss_reduction == "sum" else token_nll.mean(dim=1)
        total_loss = per_prompt_nll.mean() + extra_loss

        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Non-finite loss encountered at step {steps_run}: {total_loss.item()}")
        final_loss = float(total_loss.detach().cpu().item())

        if config.early_stop_loss is not None and final_loss < config.early_stop_loss:
            break

        total_loss.backward()
        check_grad(delta)
        optimizer.step()
        steps_run += 1

        # Project delta onto the L2 ball of radius c * ||h^L_i|| (handle radius == 0 safely).
        with torch.no_grad():
            if not torch.isfinite(delta).all():
                raise RuntimeError(f"Non-finite delta encountered at step {steps_run}")
            if float(max_norm.item()) <= 0.0:
                delta.zero_()
            else:
                scale = (max_norm / delta.norm().clamp_min(1e-12)).clamp(max=1.0)
                delta.mul_(scale)

    z = (h_init + delta.detach()).to(dtype=torch.float32, device="cpu")
    return z, final_loss, steps_run


def _capture_clean_h_init(
    handler: Any,
    block_module: torch.nn.Module,
    block_name: str,
    request: NormalizedEditRequest,
    *,
    layer_device: torch.device,
) -> torch.Tensor:
    """Capture clean unprefixed ``h^L_i`` independently of prefix ordering or ``include_empty_prefix``."""
    first_device = next(handler.model.parameters()).device
    enc, lookups = locate_subject_last_token_in_batch(
        handler.tokenizer, [request.prompt_template], [request.subject]
    )
    inputs = attach_position_ids_if_supported(handler.model, {k: v.to(first_device) for k, v in enc.items()})
    captured: list[torch.Tensor] = []

    def capture_hook(_module, _inp, output):
        hidden = hidden_from_output(output)
        if hidden.dim() == 3:
            vec = hidden[0, lookups[0], :]
        elif hidden.dim() == 2:
            vec = hidden[lookups[0], :]
        else:
            raise RuntimeError(f"Unsupported block output shape at {block_name}: {tuple(hidden.shape)}")
        captured.append(vec.detach().clone().to(device=layer_device, dtype=torch.float32))
        raise EarlyStopForward

    handler.model.eval()
    with torch.inference_mode(), temporary_hooks([(block_module, capture_hook)]):
        try:
            handler.model(**inputs, use_cache=False)
        except EarlyStopForward:
            pass
    if not captured:
        raise RuntimeError(f"Clean reference hook did not fire at {block_name}")
    return captured[0]


def compute_z(
    handler: Any,
    request: NormalizedEditRequest,
    *,
    context_templates: Sequence[str],
    config: MemitConfig,
) -> ComputeZResult:
    """Prepare inputs & block-L intervention hook, then delegate Eq. (16) optimization to ``optimize_delta``."""
    target_layer = int(config.target_layer)
    modules = module_dict(handler.model)
    block_name = resolve_block_output_name(handler, modules, target_layer)
    block_module = modules[block_name]
    layer_device = module_device(handler, block_name)
    first_device = next(handler.model.parameters()).device

    # Capture clean reference state h^L_i independently of prefix list / include_empty_prefix.
    h_init = _capture_clean_h_init(handler, block_module, block_name, request, layer_device=layer_device)

    rewriting_templates = [ctx.format(request.prompt_template) for ctx in context_templates]
    target_ids = tokenize_continuation_target(handler.tokenizer, request.rendered_prompt, request.target_new)

    use_kl = config.kl_factor > 0.0
    all_templates = rewriting_templates + (["{} is a"] if use_kl else [])
    kl_row_idx = len(rewriting_templates) if use_kl else None

    prompt_inputs, base_lookups = locate_subject_last_token_in_batch(
        handler.tokenizer, all_templates, [request.subject] * len(all_templates)
    )
    batch_inputs, lookup_idxs, logit_positions = build_teacher_forced_batch(
        handler.tokenizer,
        prompt_inputs,
        base_lookups,
        target_ids,
        num_rewriting=len(rewriting_templates),
        device=first_device,
    )
    batch_inputs = attach_position_ids_if_supported(handler.model, batch_inputs)

    target_ids_t = torch.tensor(target_ids, dtype=torch.long)
    kl_log_probs_init: torch.Tensor | None = None

    def forward_with_delta(delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal kl_log_probs_init

        def inject_delta_hook(_module, _inp, output):
            hidden = hidden_from_output(output)
            if hidden.dim() != 3:
                raise RuntimeError(f"Expected 3D block output [B, T, d_model] at {block_name}, got {tuple(hidden.shape)}")
            new_hidden = hidden.clone()
            delta_cast = delta.to(device=hidden.device, dtype=hidden.dtype)
            for row_idx, tok_idx in enumerate(lookup_idxs):
                new_hidden[row_idx, tok_idx, :] = new_hidden[row_idx, tok_idx, :] + delta_cast
            return replace_hidden(output, new_hidden)

        with temporary_hooks([(block_module, inject_delta_hook)]):
            raw_logits = handler.model(**batch_inputs, use_cache=False).logits  # [B, T, V]

        # Gather ONLY the small [P, m, V] target slices BEFORE promoting to fp32 (saves VRAM).
        tgt_dev = target_ids_t.to(device=raw_logits.device)
        nll_rows: list[torch.Tensor] = []
        for row_idx, pos_list in enumerate(logit_positions):
            step_logits = raw_logits[row_idx, pos_list, :].float()  # [m, V]
            log_probs = F.log_softmax(step_logits, dim=-1)
            nll_rows.append(-log_probs.gather(1, tgt_dev.unsqueeze(1)).squeeze(1))  # [m]
        token_nll = torch.stack(nll_rows, dim=0)  # [P, m]

        extra_loss = torch.zeros((), dtype=torch.float32, device=token_nll.device)
        if use_kl and kl_row_idx is not None:
            if config.kl_position == "subject_last":
                kl_pos = lookup_idxs[kl_row_idx]
            else:
                mask_row = batch_inputs["attention_mask"][kl_row_idx].tolist()
                kl_pos = len(mask_row) - 1 - mask_row[::-1].index(1)
            kl_lp = F.log_softmax(raw_logits[kl_row_idx, kl_pos, :].float(), dim=-1).unsqueeze(0)
            if kl_log_probs_init is None:
                kl_log_probs_init = kl_lp.detach().clone()
            extra_loss = extra_loss + config.kl_factor * F.kl_div(
                kl_log_probs_init, kl_lp, log_target=True, reduction="batchmean"
            )

        if config.v_weight_decay > 0.0:
            wd = config.v_weight_decay * (delta.norm() / (h_init.norm().pow(2) + 1e-12))
            extra_loss = extra_loss + wd.to(extra_loss.device)

        return token_nll, extra_loss

    def check_delta_gradient(delta: torch.Tensor) -> None:
        if delta.grad is None or not torch.isfinite(delta.grad).all():
            raise RuntimeError(f"Missing or non-finite gradient for delta at layer L={target_layer} ({block_name})")
        if float(delta.grad.abs().sum().item()) == 0.0:
            raise RuntimeError(
                f"Zero gradient for delta at layer L={target_layer} ({block_name}). "
                "Check that L is strictly below the final layer or that S reaches the prediction position."
            )

    handler.model.eval()
    with restore_requires_grad(handler.model):
        z_vec, final_loss, steps_run = optimize_delta(h_init, forward_with_delta, check_delta_gradient, config)

    z_cpu = z_vec.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(z_cpu).all():
        raise RuntimeError("Non-finite z_i produced at end of MEMIT Phase (i)")
    h_cpu = h_init.detach().to(device="cpu", dtype=torch.float32)
    return ComputeZResult(
        z=z_cpu,
        h_init_norm=float(h_cpu.norm().item()),
        delta_norm=float((z_cpu - h_cpu).norm().item()),
        final_loss=float(final_loss),
        steps_run=int(steps_run),
    )


__all__ = ["ComputeZResult", "compute_z", "optimize_delta", "tokenize_continuation_target"]
