"""Orchestrator for paper-faithful MEMIT path-dependent causal tracing."""

from __future__ import annotations

import dataclasses
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from src.causal_trace.path_trace.grid_trace import GRID_BUCKET_LABELS, bucket_token_grid, trace_example_full_grid
from src.causal_trace.path_trace.io import load_examples, resolve_model_key, write_memit_profile
from src.causal_trace.path_trace.noise import resolve_noise_std
from src.causal_trace.path_trace.plotting import plot_full_grid, plot_path_dependent
from src.causal_trace.path_trace.selection import select_critical_layers, summarize_path_layers
from src.causal_trace.path_trace.settings import MemitTraceSettings
from src.causal_trace.path_trace.trace import trace_example_path_dependent
from src.causal_trace.tokenization import TraceValidationError
from src.common.hooks import (
    embedding_module_name,
    module_dict,
    resolve_attn_output_name,
    resolve_block_output_name,
    resolve_mlp_output_name,
    validate_trace_modules,
)
from src.common.io import to_serializable, write_json, write_jsonl
from src.handlers.rome import ModelHandler

LOGGER = logging.getLogger(__name__)


def _serialize_settings(settings: MemitTraceSettings) -> dict[str, Any]:
    raw = dataclasses.asdict(settings)
    return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


def run_memit_causal_trace(cfg: DictConfig, handler: ModelHandler) -> Path:
    """Execute MEMIT causal tracing using an already loaded ``ModelHandler``."""
    num_layers = int(handler.num_of_layers)
    settings = MemitTraceSettings.from_config(cfg, num_layers=num_layers)
    model_slug = str(cfg.model.name).replace("/", "_")
    out_dir = settings.output_dir / f"{model_slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)
    handler.model.eval()

    modules = module_dict(handler.model)
    embed_name = embedding_module_name(cfg)
    embed_module = modules.get(embed_name)
    if embed_module is None:
        raise KeyError(f"Embedding module not found: {embed_name}")

    block_names = {layer: resolve_block_output_name(handler, modules, layer) for layer in range(num_layers)}
    mlp_names = {layer: resolve_mlp_output_name(handler, modules, layer) for layer in range(num_layers)}
    attn_names: dict[int, str | None] = {}
    attn_kinds: dict[int, str] = {}
    for layer in range(num_layers):
        attn_names[layer], attn_kinds[layer] = resolve_attn_output_name(
            handler, modules, layer, attn_sever_policy=settings.attn_sever_policy
        )

    module_map = validate_trace_modules(
        handler,
        modules,
        embedding_name=embed_name,
        block_names=block_names,
        mlp_names=mlp_names,
        attn_names=attn_names,
        attn_kinds=attn_kinds,
    )
    write_json(out_dir / "module_map.json", module_map)

    examples = load_examples(cfg, settings)
    noise_std, base_sigma = resolve_noise_std(handler, modules, [ex.subject for ex in examples], settings)
    LOGGER.info(
        "MEMIT causal tracing: model=%s layers=%d noise_mode=%s noise_std=%.6f",
        cfg.model.name,
        num_layers,
        settings.noise_mode,
        noise_std,
    )

    fact_results: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    full_grids: dict[str, list[tuple[np.ndarray, int, int]]] = {"state": [], "mlp": [], "attn": []}
    scanned = 0

    for fact_index, example in enumerate(tqdm(examples, desc="memit-causal-trace")):
        if len(fact_results) >= settings.num_valid_facts:
            break
        scanned += 1
        try:
            res = trace_example_path_dependent(
                handler,
                modules,
                embedding_module=embed_module,
                block_names=block_names,
                mlp_names=mlp_names,
                attn_names=attn_names,
                example=example,
                noise_std=noise_std,
                num_noise_samples=settings.num_noise_samples,
                noise_batch_size=settings.noise_batch_size,
                require_correct_clean=settings.require_correct_clean_prediction,
                min_total_effect=settings.min_total_effect,
                seed=settings.seed + fact_index,
            )
            grids: dict[str, np.ndarray] | None = None
            if settings.include_full_grid:
                grids = trace_example_full_grid(
                    handler,
                    modules,
                    embedding_module=embed_module,
                    block_names=block_names,
                    mlp_names=mlp_names,
                    attn_names=attn_names,
                    inputs=res.inputs,
                    subject_positions=res.span.positions,
                    noise_samples=res.noise_samples,
                    corrupt_probs=res.corrupt_probs,
                    target_id=res.target_id,
                    window_size=settings.window_size,
                    window_alignment=settings.window_alignment,
                    noise_batch_size=settings.noise_batch_size,
                )

            # Commit accepted record and optional 2D grid together so cohorts never diverge.
            res.record["fact_index"] = int(fact_index)
            fact_results.append(res.record)
            if grids is not None:
                for key in ("state", "mlp", "attn"):
                    full_grids[key].append((grids[key], int(res.span.start), int(res.span.end)))
        except TraceValidationError as exc:
            rejections.append(
                {
                    "fact_index": int(fact_index),
                    "prompt_id": example.prompt_id,
                    "subject": example.subject,
                    "target": example.target,
                    "reason": str(exc),
                }
            )

    write_jsonl(out_dir / "fact_results.jsonl", fact_results)
    pd.DataFrame(rejections).to_csv(out_dir / "rejections.csv", index=False)

    cohort_target_met = len(fact_results) >= settings.num_valid_facts
    fact_source = str(settings.fact_file) if settings.fact_file is not None else "dataset_facts"

    if not fact_results:
        summary = {
            "model": str(cfg.model.name),
            "fact_source": fact_source,
            "requested_valid_facts": int(settings.num_valid_facts),
            "achieved_valid_facts": 0,
            "cohort_target_met": False,
            "selected_layers": [],
            "target_layer_L": None,
            "confirmation_passed": False,
            "failure_reason": "no_valid_facts",
            "num_scanned": int(scanned),
            "num_valid_facts": 0,
            "num_rejected": int(len(rejections)),
            "noise_mode": settings.noise_mode,
            "noise_std": float(noise_std),
            "settings": _serialize_settings(settings),
            "output_dir": str(out_dir),
        }
        write_json(out_dir / "summary.json", summary)
        return out_dir

    rng = np.random.default_rng(settings.seed)
    perm = rng.permutation(len(fact_results))
    disc_n = min(max(1, int(round(len(fact_results) * settings.discovery_fraction))), max(1, len(fact_results) - 1))
    disc_idx = sorted(perm[:disc_n].tolist())
    conf_idx = sorted(perm[disc_n:].tolist())
    disc_facts = [fact_results[i] for i in disc_idx]
    conf_facts = [fact_results[i] for i in conf_idx]
    split_map = {i: "discovery" for i in disc_idx}
    split_map.update({i: "confirmation" for i in conf_idx})

    pd.DataFrame(
        [
            {"fact_result_index": i, "fact_index": int(r["fact_index"]), "prompt_id": r["prompt_id"], "split": split_map[i]}
            for i, r in enumerate(fact_results)
        ]
    ).to_csv(out_dir / "split_assignments.csv", index=False)

    disc_df = summarize_path_layers(
        disc_facts, num_layers=num_layers, bootstrap_samples=settings.bootstrap_samples, confidence_level=settings.confidence_level, seed=settings.seed + 100
    )
    conf_df = summarize_path_layers(
        conf_facts, num_layers=num_layers, bootstrap_samples=settings.bootstrap_samples, confidence_level=settings.confidence_level, seed=settings.seed + 200
    )
    all_df = summarize_path_layers(
        fact_results, num_layers=num_layers, bootstrap_samples=settings.bootstrap_samples, confidence_level=settings.confidence_level, seed=settings.seed + 300
    )
    disc_df.to_csv(out_dir / "layer_profile_discovery.csv", index=False)
    conf_df.to_csv(out_dir / "layer_profile_confirmation.csv", index=False)
    all_df.to_csv(out_dir / "layer_profile_all.csv", index=False)

    selection = select_critical_layers(
        disc_df,
        conf_df,
        conf_facts,
        minimum_confirmation_facts=settings.minimum_confirmation_facts,
        bootstrap_samples=settings.bootstrap_samples,
        confidence_level=settings.confidence_level,
        gap_threshold_fraction=settings.gap_threshold_fraction,
        min_range_layers=settings.min_range_layers,
        max_range_layers=settings.max_range_layers,
        require_mlp_dominance=settings.require_mlp_dominance,
        seed=settings.seed,
    )
    write_json(out_dir / "selection.json", selection)

    plot_png, plot_pdf = plot_path_dependent(
        all_df,
        selection,
        model_name=str(cfg.model.name),
        output_base=out_dir / "path_dependent_trace",
        confidence_level=settings.confidence_level,
    )

    grid_plot_png: Path | None = None
    if settings.include_full_grid and full_grids["state"]:
        bucket_means: dict[str, np.ndarray] = {}
        bucket_counts: dict[str, np.ndarray] = {}
        for key in ("state", "mlp", "attn"):
            bucket_means[key], bucket_counts[key] = bucket_token_grid(full_grids[key])
        np.savez(
            out_dir / "full_grid_data.npz",
            state=bucket_means["state"],
            mlp=bucket_means["mlp"],
            attn=bucket_means["attn"],
            counts=bucket_counts["state"],
            labels=np.asarray(GRID_BUCKET_LABELS),
        )
        grid_plot_png, _ = plot_full_grid(
            bucket_means,
            model_name=str(cfg.model.name),
            num_facts=len(full_grids["state"]),
            window_size=settings.window_size,
            output_base=out_dir / "full_grid_trace",
        )

    profile_path: Path | None = None
    if (
        settings.write_memit_profile
        and cohort_target_met
        and selection.get("confirmation_passed")
        and selection.get("selected_layers")
    ):
        profile_path = write_memit_profile(
            resolve_model_key(cfg), str(cfg.model.name), list(selection["selected_layers"])
        )

    summary = {
        "model": str(cfg.model.name),
        "num_layers": num_layers,
        "fact_source": fact_source,
        "requested_valid_facts": int(settings.num_valid_facts),
        "achieved_valid_facts": int(len(fact_results)),
        "cohort_target_met": bool(cohort_target_met),
        "selected_layers": selection.get("selected_layers", []),
        "discovery_layers": selection.get("discovery_layers", []),
        "target_layer_L": selection.get("target_layer_L"),
        "peak_gap_layer": selection.get("peak_gap_layer"),
        "confirmation_passed": bool(selection.get("confirmation_passed", False)),
        "failure_reason": selection.get("failure_reason"),
        "num_scanned": int(scanned),
        "num_valid_facts": int(len(fact_results)),
        "num_grid_facts": int(len(full_grids["state"])),
        "num_discovery_facts": int(len(disc_facts)),
        "num_confirmation_facts": int(len(conf_facts)),
        "num_rejected": int(len(rejections)),
        "average_total_effect": float(np.mean([r["total_effect"] for r in fact_results])),
        "noise_mode": settings.noise_mode,
        "noise_multiplier": float(settings.noise_multiplier),
        "base_embedding_sigma": base_sigma,
        "noise_std": float(noise_std),
        "num_noise_samples": int(settings.num_noise_samples),
        "attn_sever_policy": settings.attn_sever_policy,
        "include_full_grid": bool(settings.include_full_grid),
        "window_alignment": settings.window_alignment,
        "plot_png": str(plot_png),
        "plot_pdf": str(plot_pdf),
        "full_grid_plot_png": str(grid_plot_png) if grid_plot_png is not None else None,
        "memit_profile_written": str(profile_path) if profile_path is not None else None,
        "settings": _serialize_settings(settings),
        "output_dir": str(out_dir),
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(to_serializable(summary), indent=2))
    return out_dir


def memit_causal_trace(cfg: DictConfig) -> Path:
    """Public entrypoint for ``python3 -m src memit-causal-trace``."""
    handler = ModelHandler(cfg)
    try:
        return run_memit_causal_trace(cfg, handler)
    finally:
        handler.remove_hooks()


__all__ = ["memit_causal_trace", "run_memit_causal_trace"]
