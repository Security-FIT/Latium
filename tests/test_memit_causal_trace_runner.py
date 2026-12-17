"""Tests for MEMIT path-dependent tracing, R selection, grid bucketing, and CLI wiring."""

from __future__ import annotations

import hydra
import numpy as np
import torch

from src.causal_trace.path_trace.capture import capture_corrupted_states
from src.causal_trace.path_trace.grid_trace import bucket_token_grid, build_paper_window
from src.causal_trace.path_trace.io import TraceExample
from src.causal_trace.path_trace.selection import select_critical_layers, summarize_path_layers
from src.causal_trace.path_trace.settings import MemitTraceSettings
from src.causal_trace.path_trace.trace import trace_example_path_dependent
from src.common.hooks import (
    corrupt_hook,
    freeze_corrupted_hook,
    make_noise_samples,
    module_dict,
    probabilities,
    repeat_inputs,
    resolve_attn_output_name,
    resolve_block_output_name,
    resolve_mlp_output_name,
    restore_hook,
    temporary_hooks,
)
from tests.test_memit_causal_trace_hooks import make_toy_handler


def test_synthetic_mlp_mediator_localizes_exact_layers() -> None:
    # On the 5-layer toy model (active MLPs at layers 1-2), restoring before them must yield positive Gap_MLP
    handler = make_toy_handler()
    mods = module_dict(handler.model)
    block_names = {l: resolve_block_output_name(handler, mods, l) for l in range(5)}
    mlp_names = {l: resolve_mlp_output_name(handler, mods, l) for l in range(5)}
    attn_names = {l: resolve_attn_output_name(handler, mods, l)[0] for l in range(5)}

    res = trace_example_path_dependent(
        handler,
        mods,
        embedding_module=mods["embed"],
        block_names=block_names,
        mlp_names=mlp_names,
        attn_names=attn_names,
        example=TraceExample("0", "Ada Lovelace invented", "Ada Lovelace", "computing"),
        noise_std=4.0,
        num_noise_samples=10,
        noise_batch_size=5,
        require_correct_clean=True,
        min_total_effect=0.0,
        seed=7,
    )
    gap_mlp = np.asarray(res.record["gap_mlp"])
    gap_attn = np.asarray(res.record["gap_attn"])
    assert gap_mlp[0] > 0.05 and gap_mlp[1] > 0.05
    assert abs(gap_mlp[2]) < 1e-6 and abs(gap_mlp[4]) < 1e-6
    assert np.max(np.abs(gap_attn)) < 1e-6


def test_freeze_future_layers_equals_freeze_all_layers_with_paired_noise() -> None:
    # Freezing only future layers l' > l must match freezing all layers 0..D-1 under paired noise
    handler = make_toy_handler()
    mods = module_dict(handler.model)
    inputs = handler.tokenize_prompt("Ada Lovelace invented")
    seq_len = int(inputs["input_ids"].shape[1])
    noise = make_noise_samples(
        num_samples=4,
        subject_length=2,
        hidden_size=4,
        noise_std=3.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=99,
    )
    mlp_names = {l: f"layers.{l}.mlp" for l in range(5)}
    attn_names = {l: f"layers.{l}.self_attn" for l in range(5)}
    _, corrupt_mlp, _ = capture_corrupted_states(
        handler,
        mods,
        embedding_module=mods["embed"],
        mlp_names=mlp_names,
        attn_names=attn_names,
        inputs=inputs,
        subject_positions=[0, 1],
        last_subject_position=1,
        noise_samples=noise,
        noise_batch_size=4,
        target_token_id=4,
    )
    with torch.inference_mode():
        clean_h1 = handler.model.layers[1](handler.model.layers[0](handler.model.embed(inputs["input_ids"]))[0])[0][0, 1]

    repeated = repeat_inputs(inputs, 4)
    base = [
        (mods["embed"], corrupt_hook([0, 1], noise)),
        (mods["layers.1"], restore_hook(1, clean_h1, seq_len)),
    ]
    future_hooks = [(mods[mlp_names[l]], freeze_corrupted_hook(1, corrupt_mlp[l], seq_len)) for l in range(2, 5)]
    all_hooks = [(mods[mlp_names[l]], freeze_corrupted_hook(1, corrupt_mlp[l], seq_len)) for l in range(0, 5)]

    with torch.inference_mode(), temporary_hooks(base + future_hooks):
        p_future = probabilities(handler.model(**repeated, use_cache=False), 4)
    with torch.inference_mode(), temporary_hooks(base + all_hooks):
        p_all = probabilities(handler.model(**repeated, use_cache=False), 4)
    np.testing.assert_allclose(p_future, p_all, atol=1e-6)


def test_select_critical_layers_reproduces_gptj_fig2_range() -> None:
    # Verify held-out selector recovers R = [3, 4, 5, 6, 7, 8] and L = 8 on a GPT-J Fig. 2 curve
    num_layers = 28
    base_full = np.zeros(num_layers)
    base_no_mlp = np.zeros(num_layers)
    full_vals = [0.029, 0.039, 0.051, 0.068, 0.077, 0.099, 0.103, 0.100, 0.102, 0.082, 0.070, 0.060, 0.049]
    nomlp_vals = [0.003, 0.010, 0.013, 0.013, 0.015, 0.026, 0.028, 0.036, 0.048, 0.045, 0.044, 0.048, 0.039]
    base_full[: len(full_vals)] = full_vals
    base_no_mlp[: len(nomlp_vals)] = nomlp_vals

    rng = np.random.default_rng(42)
    facts = [
        {
            "ie_full": (base_full + (eps := rng.normal(0.0, 0.005, size=num_layers))).tolist(),
            "ie_no_attn": (base_full + eps).tolist(),
            "ie_no_mlp": (base_no_mlp + eps * 0.5).tolist(),
        }
        for _ in range(120)
    ]
    disc_df = summarize_path_layers(facts[:60], num_layers=num_layers, bootstrap_samples=300, confidence_level=0.95, seed=1)
    conf_df = summarize_path_layers(facts[60:], num_layers=num_layers, bootstrap_samples=300, confidence_level=0.95, seed=2)

    sel = select_critical_layers(
        disc_df,
        conf_df,
        facts[60:],
        minimum_confirmation_facts=50,
        bootstrap_samples=300,
        confidence_level=0.95,
        gap_threshold_fraction=0.65,
        min_range_layers=3,
        max_range_layers=8,
        require_mlp_dominance=True,
        seed=42,
    )
    assert sel["confirmation_passed"] is True
    assert sel["selected_layers"] == [3, 4, 5, 6, 7, 8]
    assert sel["target_layer_L"] == 8


def test_build_paper_window_and_grid_bucketing() -> None:
    # Verify paper_right vs code_left windows and 6-category Fig. 6 token bucketing
    assert build_paper_window(10, 10, 28, alignment="paper_right").layers == list(range(6, 16))
    assert build_paper_window(10, 10, 28, alignment="code_left").layers == list(range(5, 15))

    grid = np.arange(5 * 3, dtype=np.float64).reshape(5, 3)
    means, counts = bucket_token_grid([(grid, 0, 2)])
    assert counts.tolist() == [1, 0, 1, 1, 1, 1]
    assert np.isnan(means[1]).all()
    np.testing.assert_array_equal(means[2], grid[1])
    np.testing.assert_array_equal(means[5], grid[4])


def test_memit_causal_trace_cli_alias_and_hydra_compose(monkeypatch) -> None:
    # Verify top-level CLI alias "memit-causal-trace" and Hydra YAML defaults
    from src import main as src_main

    captured: list[list[str]] = []
    monkeypatch.setattr(src_main, "run_hydra", lambda overrides: (captured.append(list(overrides)) or 0))
    assert src_main.main(["memit-causal-trace", "model=gpt-j-6b"]) == 0
    assert captured == [["command=memit_causal_trace", "model=gpt-j-6b"]]

    with hydra.initialize_config_dir(config_dir=str(src_main.CONFIG_DIR), version_base=None):
        cfg = hydra.compose(config_name="latium", overrides=["command=memit_causal_trace", "model=gpt-j-6b"])
    settings = MemitTraceSettings.from_config(cfg, num_layers=28)
    assert settings.noise_mode == "subject_activations"
    assert settings.noise_multiplier == 3.0
    assert settings.num_noise_samples == 10
    assert settings.window_alignment == "paper_right"
    assert settings.min_total_effect is None


def test_select_critical_layers_rejects_range_shorter_than_min_range_layers() -> None:
    # Only layer 1 has positive Gap_MLP; with min_range_layers=3 it must fail before confirmation.
    facts = [
        {
            "ie_full": [0.0, 0.25, 0.0, 0.0],
            "ie_no_attn": [0.0, 0.25, 0.0, 0.0],
            "ie_no_mlp": [0.0, 0.05, 0.0, 0.0],
        }
        for _ in range(120)
    ]
    disc_df = summarize_path_layers(facts[:60], num_layers=4, bootstrap_samples=100, confidence_level=0.95, seed=1)
    conf_df = summarize_path_layers(facts[60:], num_layers=4, bootstrap_samples=100, confidence_level=0.95, seed=2)
    sel = select_critical_layers(
        disc_df,
        conf_df,
        facts[60:],
        minimum_confirmation_facts=50,
        bootstrap_samples=100,
        confidence_level=0.95,
        gap_threshold_fraction=0.65,
        min_range_layers=3,
        max_range_layers=4,
        require_mlp_dominance=True,
        seed=42,
    )
    assert sel["confirmation_passed"] is False
    assert sel["selected_layers"] == []
    assert sel["failure_reason"] == "insufficient_supported_range"


def test_min_total_effect_optional_validation_and_strict_paper_mode() -> None:
    import pytest
    from omegaconf import OmegaConf

    from src import main as src_main

    with hydra.initialize_config_dir(config_dir=str(src_main.CONFIG_DIR), version_base=None):
        base_cfg = hydra.compose(config_name="latium", overrides=["command=memit_causal_trace", "model=gpt-j-6b"])

    # None and 0.0 are valid; NaN and negative thresholds must be rejected.
    cfg_zero = OmegaConf.merge(base_cfg, {"command": {"memit_causal_trace": {"min_total_effect": 0.0}}})
    assert MemitTraceSettings.from_config(cfg_zero, num_layers=28).min_total_effect == 0.0

    cfg_nan = OmegaConf.merge(base_cfg, {"command": {"memit_causal_trace": {"min_total_effect": float("nan")}}})
    with pytest.raises(ValueError, match="min_total_effect"):
        MemitTraceSettings.from_config(cfg_nan, num_layers=28)

    cfg_neg = OmegaConf.merge(base_cfg, {"command": {"memit_causal_trace": {"min_total_effect": -0.01}}})
    with pytest.raises(ValueError, match="min_total_effect"):
        MemitTraceSettings.from_config(cfg_neg, num_layers=28)

    # With min_total_effect=None, tracing succeeds even when noise_std=0 (total_effect == 0.0).
    handler = make_toy_handler()
    mods = module_dict(handler.model)
    res = trace_example_path_dependent(
        handler,
        mods,
        embedding_module=mods["embed"],
        block_names={l: resolve_block_output_name(handler, mods, l) for l in range(5)},
        mlp_names={l: resolve_mlp_output_name(handler, mods, l) for l in range(5)},
        attn_names={l: resolve_attn_output_name(handler, mods, l)[0] for l in range(5)},
        example=TraceExample("0", "Ada Lovelace invented", "Ada Lovelace", "computing"),
        noise_std=0.0,
        num_noise_samples=2,
        noise_batch_size=2,
        require_correct_clean=True,
        min_total_effect=None,
        seed=7,
    )
    assert abs(res.record["total_effect"]) < 1e-6
