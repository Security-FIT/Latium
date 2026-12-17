"""Multi-layer raw second-moment extraction C_raw^l = E[k^l (k^l)^T] (MEMIT Eq. 15)."""

from __future__ import annotations

import logging
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.common.loading import load_dataset
from src.memit.config import resolve_memit_config
from src.memit.cov_storage import covariance_filename, run_with_oom_backoff, save_covariance_raw
from src.memit.hooks import EarlyStopForward, module_device, temporary_pre_hooks
from src.memit.prefixes import attach_position_ids_if_supported

LOGGER = logging.getLogger(__name__)


def _flatten_masked_inputs(tensor: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Extract unmasked token rows ``[N_valid, d_ff]`` from 3D ``[B, T, d]`` or 2D OPT ``[B*T, d]``."""
    mask = attention_mask.to(device=tensor.device).bool()
    if tensor.dim() == 3:
        if tuple(tensor.shape[:2]) != tuple(mask.shape):
            raise RuntimeError(f"3D input shape {tuple(tensor.shape)} does not match mask shape {tuple(mask.shape)}")
        return tensor[mask]
    if tensor.dim() == 2:
        flat_mask = mask.reshape(-1)
        if int(tensor.shape[0]) != int(flat_mask.numel()):
            raise RuntimeError(
                f"Flattened 2D input shape {tuple(tensor.shape)} does not match mask size {flat_mask.numel()}"
            )
        return tensor[flat_mask]
    raise RuntimeError(f"Unsupported W_out input rank: {tuple(tensor.shape)}")


def collect_raw_covariances(
    handler: Any,
    texts: Iterable[str],
    *,
    layers: Sequence[int],
    n_samples: int,
    batch_size: int = 8,
    max_length: int = 1024,
    accum_dtype: torch.dtype = torch.float32,
) -> tuple[dict[int, torch.Tensor], int, int]:
    """Collect non-inverted C_raw^l = E[k^l (k^l)^T] for all ``layers`` on an unedited model.

    Returns ``(covs_by_layer, total_tokens, processed_samples)``.
    """
    sorted_layers = tuple(sorted(set(int(l) for l in layers)))
    if not sorted_layers:
        raise ValueError("collect_raw_covariances requires at least one layer")
    if int(n_samples) <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    max_layer = sorted_layers[-1]
    matmul_dtype = torch.float64 if accum_dtype == torch.float64 else torch.float32

    module_names = {l: str(handler._layer_name_template).format(l) for l in sorted_layers}
    modules = {l: handler._get_module(name) for l, name in module_names.items()}
    devices = {l: module_device(handler, name) for l, name in module_names.items()}
    first_device = next(handler.model.parameters()).device

    accumulators: dict[int, torch.Tensor] = {}
    total_tokens = 0
    processed_samples = 0

    handler.model.eval()
    tokenizer = handler.tokenizer
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    def process_chunk(chunk_texts: Sequence[str]) -> tuple[dict[int, torch.Tensor], int]:
        enc = tokenizer(
            list(chunk_texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=int(max_length),
        )
        enc.pop("token_type_ids", None)
        inputs = attach_position_ids_if_supported(
            handler.model,
            {k: v.to(first_device) for k, v in enc.items() if torch.is_tensor(v)},
        )
        attention_mask = inputs["attention_mask"]
        chunk_tokens = int(attention_mask.bool().sum().item())

        # Stage per-layer outer products locally; commit only after all layers succeed without OOM.
        captured: dict[int, torch.Tensor] = {}

        def make_pre_hook(layer_idx: int):
            def pre_hook(_module, args):
                x = args[0] if isinstance(args, tuple) else args
                rows = _flatten_masked_inputs(x, attention_mask)
                rows_acc = rows.detach().to(device=devices[layer_idx], dtype=matmul_dtype)
                captured[layer_idx] = rows_acc.T @ rows_acc  # [d_ff, d_ff]
                if layer_idx == max_layer:
                    raise EarlyStopForward

            return pre_hook

        hooks = [(modules[l], make_pre_hook(l)) for l in sorted_layers]
        with torch.inference_mode(), temporary_pre_hooks(hooks):
            try:
                handler.model(**inputs, use_cache=False)
            except EarlyStopForward:
                pass

        missing = [l for l in sorted_layers if l not in captured]
        if missing:
            raise RuntimeError(f"Covariance pre-hooks missed layers: {missing}")
        return captured, chunk_tokens

    def commit_chunk(result: tuple[dict[int, torch.Tensor], int]) -> None:
        nonlocal total_tokens
        batch_deltas, n_tok = result
        if n_tok <= 0:
            return
        for l, delta_mat in batch_deltas.items():
            if l not in accumulators:
                accumulators[l] = torch.zeros_like(delta_mat, dtype=matmul_dtype, device=devices[l])
            accumulators[l].add_(delta_mat)
        total_tokens += n_tok

    valid_texts = (s for raw in texts if (s := str(raw).strip()))
    stream = islice(valid_texts, int(n_samples))
    step = max(1, int(batch_size))

    with tqdm(total=int(n_samples), desc="memit-second-moment") as pbar:
        while chunk := list(islice(stream, step)):
            run_with_oom_backoff(chunk, process_chunk, on_result=commit_chunk)
            processed_samples += len(chunk)
            pbar.update(len(chunk))

    if total_tokens <= 0 or processed_samples <= 0:
        raise RuntimeError("No valid tokens collected for MEMIT second moment")
    if processed_samples < int(n_samples):
        LOGGER.warning(
            "Corpus exhausted early: collected %d / %d requested samples (%d tokens)",
            processed_samples,
            int(n_samples),
            total_tokens,
        )

    covs = {
        l: (accumulators[l].to(dtype=torch.float64) / float(total_tokens)).to(device="cpu", dtype=torch.float32)
        for l in sorted_layers
    }
    return covs, total_tokens, processed_samples


def _resolve_actual_sm_dataset_label(cfg: DictConfig, requested_dataset: str) -> str:
    ds_sm = OmegaConf.select(cfg, "dataset_sm", default=None)
    if ds_sm is not None:
        actual_name = str(OmegaConf.select(ds_sm, "name", default="") or "").strip().lower()
        if actual_name:
            if "wikitext" in actual_name:
                return "wikitext"
            if "wikipedia" in actual_name:
                return "wikipedia"
            return actual_name.replace("/", "_")
    return str(requested_dataset).strip().lower()


def collect_and_save_memit_covariances(cfg: DictConfig, handler: Any) -> list[Path]:
    """CLI entrypoint called by ``python3 -m src memit-second-moment``."""
    sec = OmegaConf.select(cfg, "command.memit_second_moment", default={}) or {}
    memit_raw = OmegaConf.select(cfg, "memit", default=None)
    overrides: dict[str, Any] = (
        dict(OmegaConf.to_container(memit_raw, resolve=True))
        if isinstance(memit_raw, DictConfig)
        else (dict(memit_raw) if isinstance(memit_raw, dict) else {})
    )
    # Merge explicit command-level overrides BEFORE resolving config (so unknown models with explicit layers work).
    if sec.get("layers") is not None:
        overrides["layers"] = list(sec["layers"])
    if sec.get("cov_dir") is not None:
        overrides["cov_dir"] = str(sec["cov_dir"])
    if sec.get("n_samples") is not None:
        overrides["mom2_n_samples"] = int(sec["n_samples"])
    if sec.get("seed") is not None:
        overrides["seed"] = int(sec["seed"])

    memit_cfg = resolve_memit_config(cfg.model, overrides=overrides or None)
    batch_size = int(sec.get("batch_size") or 8)
    max_length = int(sec.get("max_length") or 1024)
    accum_dtype = torch.float64 if memit_cfg.mom2_dtype == "float64" else torch.float32

    dataset_label = _resolve_actual_sm_dataset_label(cfg, memit_cfg.mom2_dataset)
    if dataset_label != memit_cfg.mom2_dataset:
        LOGGER.warning(
            "Loaded dataset_sm resolves to %r while profile specifies mom2_dataset=%r; saving under %r.",
            dataset_label,
            memit_cfg.mom2_dataset,
            dataset_label,
        )

    dataset = load_dataset(cfg, sm=True)
    if hasattr(dataset, "shuffle"):
        try:
            dataset = dataset.shuffle(seed=memit_cfg.seed)
        except Exception:
            pass
    texts = (row["text"] if isinstance(row, dict) else str(row) for row in dataset)
    covs, total_tokens, processed = collect_raw_covariances(
        handler,
        texts,
        layers=memit_cfg.layers,
        n_samples=memit_cfg.mom2_n_samples,
        batch_size=batch_size,
        max_length=max_length,
        accum_dtype=accum_dtype,
    )

    saved_paths: list[Path] = []
    model_name = str(cfg.model.name)
    for layer, cov in covs.items():
        fname = covariance_filename(model_name, layer, dataset=dataset_label, n_samples=processed)
        saved_paths.append(
            save_covariance_raw(
                memit_cfg.cov_dir / fname,
                cov=cov,
                model_name=model_name,
                layer=layer,
                module_name=str(handler._layer_name_template).format(layer),
                dataset=dataset_label,
                n_samples=processed,
                total_tokens=total_tokens,
            )
        )
    return saved_paths


__all__ = ["collect_and_save_memit_covariances", "collect_raw_covariances"]
