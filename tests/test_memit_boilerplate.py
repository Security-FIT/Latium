"""Unit tests for MEMIT and path_trace boilerplate infrastructure (CPU-only)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from src.causal_trace.path_trace.io import load_examples, resolve_model_key, write_memit_profile
from src.causal_trace.path_trace.plotting import plot_full_grid, plot_path_dependent
from src.causal_trace.path_trace.runner import run_memit_causal_trace
from src.causal_trace.path_trace.settings import MemitTraceSettings
from src.editing.base import check_method_prerequisites, method_execution_fingerprint
from src.editing.memit import MemitEditMethod
from src.editing.registry import EDIT_METHODS, get_edit_method
from src.memit.config import memit_config_fingerprint, resolve_memit_config
from src.memit.cov_storage import (
    covariance_filename,
    find_covariance_file,
    load_covariance_raw,
    run_with_oom_backoff,
    save_covariance_raw,
)
from src.memit.hooks import (
    EarlyStopForward,
    copy_weight_in_place,
    restore_requires_grad,
    temporary_pre_hooks,
)
from src.memit.prefix_gen import clear_prefix_cache, get_context_templates
from src.memit.z_cache import compute_z_cache_key, load_cached_z, save_cached_z
from src.results import config_hash
from src.structural.capture.artifacts import execution_config
from src.structural.config import ModelRunPlan, StructuralBenchmarkConfig
from tests.test_memit_causal_trace_hooks import make_toy_handler


def test_path_trace_io_dict_targets_and_atomic_profile(tmp_path: Path) -> None:
    fact_file = tmp_path / "facts.json"
    fact_file.write_text(
        json.dumps(
            [
                {
                    "case_id": 10,
                    "requested_rewrite": {
                        "prompt": "{} invented",
                        "subject": "Ada Lovelace",
                        "target_true": {"str": "computing"},
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    cfg = OmegaConf.create(
        {
            "model": {"name": "EleutherAI/gpt-j-6B"},
            "command": {
                "memit_causal_trace": {
                    "output_dir": str(tmp_path),
                    "fact_file": str(fact_file),
                    "num_valid_facts": 1,
                    "max_dataset_examples_to_scan": 10,
                    "num_noise_samples": 2,
                    "noise_batch_size": 2,
                    "noise_mode": "fixed_std",
                    "noise_multiplier": 3.0,
                    "noise_fixed_std": 0.1,
                    "noise_std_num_subjects": 5,
                    "require_correct_clean_prediction": True,
                    "min_total_effect": 0.0,
                    "attn_sever_policy": "all_mixers",
                    "include_full_grid": False,
                    "window_size": 2,
                    "window_alignment": "paper_right",
                    "discovery_fraction": 0.5,
                    "minimum_confirmation_facts": 2,
                    "bootstrap_samples": 10,
                    "confidence_level": 0.95,
                    "gap_threshold_fraction": 0.65,
                    "min_range_layers": 1,
                    "max_range_layers": 3,
                    "require_mlp_dominance": True,
                    "write_memit_profile": False,
                    "seed": 1,
                }
            },
        }
    )
    settings = MemitTraceSettings.from_config(cfg, num_layers=5)
    examples = load_examples(cfg, settings)
    assert len(examples) == 1
    assert examples[0].prompt == "Ada Lovelace invented"
    assert examples[0].target == "computing"

    assert resolve_model_key(cfg) == "gpt-j-6b"

    # Existing YAML interpolation must be preserved and model mismatch must be rejected.
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "gpt-j-6b.yaml").write_text(
        "model_name: EleutherAI/gpt-j-6B\ncustom_ref: ${oc.env:TEST_VAR,fallback}\n",
        encoding="utf-8",
    )
    written = write_memit_profile("gpt-j-6b", "EleutherAI/gpt-j-6B", [3, 4, 5], profiles_dir=profiles_dir)
    raw_text = written.read_text(encoding="utf-8")
    assert "${oc.env:TEST_VAR,fallback}" in raw_text
    assert "layer_source: causal_trace" in raw_text

    with pytest.raises(ValueError, match="Refusing to overwrite profile"):
        write_memit_profile("gpt-j-6b", "other/model", [1, 2], profiles_dir=profiles_dir)


def test_path_trace_plotting_handles_custom_ci_and_nan_buckets(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "layer": layer,
                "num_facts": 10,
                "mean_ie_full": 0.1 * (layer + 1),
                "mean_ie_no_attn": 0.09 * (layer + 1),
                "mean_ie_no_mlp": 0.02 * (layer + 1),
                "mean_gap_mlp": 0.08 * (layer + 1),
                "gap_mlp_ci_lower": 0.05 * (layer + 1),
                "gap_mlp_ci_upper": 0.11 * (layer + 1),
                "mean_gap_attn": 0.01 * (layer + 1),
            }
            for layer in range(4)
        ]
    )
    png, pdf = plot_path_dependent(
        df,
        {"selected_layers": [1, 2], "confirmation_passed": True},
        model_name="toy",
        output_base=tmp_path / "fig3",
        confidence_level=0.90,
    )
    assert png.exists() and pdf.exists()

    grid = np.full((6, 4), 0.05, dtype=np.float64)
    grid[1, :] = np.nan  # missing middle subject tokens
    grid[0, 0] = -0.02
    g_png, g_pdf = plot_full_grid(
        {"state": grid, "mlp": grid, "attn": grid},
        model_name="toy",
        num_facts=10,
        window_size=2,
        output_base=tmp_path / "fig8",
    )
    assert g_png.exists() and g_pdf.exists()


def test_path_trace_runner_end_to_end_on_toy_model(tmp_path: Path) -> None:
    handler = make_toy_handler()
    fact_file = tmp_path / "toy_facts.json"
    fact_file.write_text(
        json.dumps(
            [
                {"known_id": i, "prompt": "{} invented", "subject": "Ada Lovelace", "attribute": "computing"}
                for i in range(4)
            ]
        ),
        encoding="utf-8",
    )
    cfg = OmegaConf.create(
        {
            "model": OmegaConf.to_container(handler.cfg.model, resolve=True),
            "command": {
                "memit_causal_trace": {
                    "output_dir": str(tmp_path / "out"),
                    "fact_file": str(fact_file),
                    "num_valid_facts": 6,  # deliberately higher than 4 available facts
                    "max_dataset_examples_to_scan": 10,
                    "num_noise_samples": 4,
                    "noise_batch_size": 4,
                    "noise_mode": "subject_activations",
                    "noise_multiplier": 3.0,
                    "noise_fixed_std": None,
                    "noise_std_num_subjects": 5,
                    "require_correct_clean_prediction": True,
                    "min_total_effect": 0.0,
                    "attn_sever_policy": "all_mixers",
                    "include_full_grid": True,
                    "window_size": 2,
                    "window_alignment": "paper_right",
                    "discovery_fraction": 0.5,
                    "minimum_confirmation_facts": 2,
                    "bootstrap_samples": 20,
                    "confidence_level": 0.95,
                    "gap_threshold_fraction": 0.5,
                    "min_range_layers": 1,
                    "max_range_layers": 3,
                    "require_mlp_dominance": True,
                    "write_memit_profile": True,
                    "seed": 7,
                }
            },
        }
    )
    out_dir = run_memit_causal_trace(cfg, handler)
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["requested_valid_facts"] == 6
    assert summary["achieved_valid_facts"] == 4
    assert summary["cohort_target_met"] is False
    # Must NOT write a profile when the requested cohort target was not met.
    assert summary["memit_profile_written"] is None
    assert (out_dir / "module_map.json").exists()
    assert (out_dir / "path_dependent_trace.png").exists()
    assert (out_dir / "full_grid_trace.png").exists()


def test_memit_config_resolution_ignores_rome_defaults_and_fingerprints(tmp_path: Path) -> None:
    (tmp_path / "default.yaml").write_text("mom2_update_weight: 15000.0\nkl_factor: 0.0\n", encoding="utf-8")
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "gpt-j-6b.yaml").write_text(
        "model_name: EleutherAI/gpt-j-6B\nlayers: [3, 4, 5, 6, 7, 8]\nclamp_norm_factor: 0.75\n",
        encoding="utf-8",
    )

    rome_contaminated_model_cfg = {
        "name": "EleutherAI/gpt-j-6B",
        "kl_factor": 0.0625,
        "delta_scale": 9.9,
        "max_norm_multiplier": 4.0,
    }
    cfg = resolve_memit_config(rome_contaminated_model_cfg, config_root=tmp_path)
    assert cfg.layers == (3, 4, 5, 6, 7, 8)
    assert cfg.target_layer == 8
    assert cfg.kl_factor == 0.0  # never inherited from ROME model_base
    assert cfg.clamp_norm_factor == 0.75

    fp1 = memit_config_fingerprint(cfg, model_name="EleutherAI/gpt-j-6B", covariance_fingerprints={3: "aaa"})
    fp2 = memit_config_fingerprint(cfg, model_name="EleutherAI/gpt-j-6B", covariance_fingerprints={3: "bbb"})
    assert fp1["sha256"] != fp2["sha256"]

    # Non-canonical org/repo names such as EleutherAI/gpt-neox-20b resolve cleanly to gpt-neox-20b.yaml.
    (profiles / "gpt-neox-20b.yaml").write_text(
        "model_name: EleutherAI/gpt-neox-20b\nlayers: [6, 7, 8, 9, 10]\nclamp_norm_factor: 0.30\n",
        encoding="utf-8",
    )
    neox_cfg = resolve_memit_config("EleutherAI/gpt-neox-20b", config_root=tmp_path)
    assert neox_cfg.layers == (6, 7, 8, 9, 10)
    assert neox_cfg.clamp_norm_factor == 0.30


def test_memit_hooks_inplace_copy_and_requires_grad_restore() -> None:
    lin = torch.nn.Linear(3, 2, bias=False)
    lin.weight.requires_grad_(False)
    orig_id = id(lin.weight)

    copy_weight_in_place(lin, torch.ones((2, 3), dtype=torch.float64))
    assert id(lin.weight) == orig_id
    assert lin.weight.requires_grad is False
    assert torch.allclose(lin.weight, torch.ones((2, 3)))

    lin.weight.requires_grad_(True)
    with restore_requires_grad(lin):
        assert lin.weight.requires_grad is False
    assert lin.weight.requires_grad is True

    fired: list[int] = []

    def stop_pre_hook(_mod, _inp):
        fired.append(1)
        raise EarlyStopForward

    with pytest.raises(EarlyStopForward), temporary_pre_hooks([(lin, stop_pre_hook)]):
        lin(torch.zeros((1, 3)))
    assert fired == [1]
    assert len(lin._forward_pre_hooks) == 0


def test_cov_storage_pt_and_upstream_npz_divides_by_count(tmp_path: Path) -> None:
    cov = torch.eye(4, dtype=torch.float32) * 2.5
    fname = covariance_filename("EleutherAI/gpt-j-6B", 5, dataset="wikitext", n_samples=100000)
    saved = save_covariance_raw(
        tmp_path / fname,
        cov=cov,
        model_name="EleutherAI/gpt-j-6B",
        layer=5,
        module_name="transformer.h.5.mlp.fc_out",
        dataset="wikitext",
        n_samples=100000,
        total_tokens=500000,
    )
    found = find_covariance_file(tmp_path, "EleutherAI/gpt-j-6B", 5, dataset="wikitext", n_samples=100000)
    assert found == saved
    rec = load_covariance_raw(saved, expected_layer=5, expected_dim=4, expected_model_name="EleutherAI/gpt-j-6B")
    assert rec.cov.dtype == torch.float64
    assert torch.allclose(rec.cov, cov.double())

    # Reject ROME raw inverted tensor files.
    rome_pt = tmp_path / "rome_inv.pt"
    torch.save(torch.eye(4), rome_pt)
    with pytest.raises(ValueError, match="memit_mom2_raw_v1"):
        load_covariance_raw(rome_pt)

    # P0.1: Upstream .npz stores unnormalized sum mom2.mom2 and mom2.count.
    npz_path = tmp_path / "upstream.npz"
    raw_sum = np.eye(4, dtype=np.float64) * 300.0
    np.savez(npz_path, **{"mom2.mom2": raw_sum, "mom2.count": np.array(100.0)})
    rec_npz = load_covariance_raw(npz_path, expected_dim=4)
    assert torch.allclose(rec_npz.cov, torch.eye(4, dtype=torch.float64) * 3.0)

    # OOM backoff processes every element exactly once without duplication and supports streaming on_result.
    seen: list[int] = []

    def flaky(chunk):
        if len(chunk) > 2:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        seen.extend(chunk)
        return sum(chunk)

    results = run_with_oom_backoff([1, 2, 3, 4, 5], flaky)
    assert seen == [1, 2, 3, 4, 5]
    assert sum(results) == 15

    streamed: list[int] = []
    seen.clear()
    empty_ret = run_with_oom_backoff([1, 2, 3, 4, 5], flaky, on_result=streamed.append)
    assert empty_ret == []
    assert seen == [1, 2, 3, 4, 5]
    assert sum(streamed) == 15


def test_cov_storage_exact_provenance_no_silent_substitution(tmp_path: Path) -> None:
    cov = torch.eye(4, dtype=torch.float32) * 2.0
    # Save layer 10 with n_samples=100000 and layer 1 with wikipedia/50000
    p10 = save_covariance_raw(
        tmp_path / covariance_filename("EleutherAI/gpt-j-6B", 10, dataset="wikitext", n_samples=100000),
        cov=cov,
        model_name="EleutherAI/gpt-j-6B",
        layer=10,
        module_name="transformer.h.10.mlp.fc_out",
        dataset="wikitext",
        n_samples=100000,
        total_tokens=1000,
    )
    p1_wiki = save_covariance_raw(
        tmp_path / covariance_filename("EleutherAI/gpt-j-6B", 1, dataset="wikipedia", n_samples=50000),
        cov=cov,
        model_name="EleutherAI/gpt-j-6B",
        layer=1,
        module_name="transformer.h.1.mlp.fc_out",
        dataset="wikipedia",
        n_samples=50000,
        total_tokens=1000,
    )
    # Also plant an upstream npz whose name contains digit '1' only in the sample count.
    npz_trap = tmp_path / "layer10_wikitext_100000.npz"
    np.savez(npz_trap, **{"mom2.mom2": np.eye(4) * 10.0, "mom2.count": np.array(5.0)})

    # Requesting exact wikitext/100000 for layer 1 must NOT silently fall back to wikipedia/50000 or layer 10 npz.
    assert find_covariance_file(tmp_path, "EleutherAI/gpt-j-6B", 1, dataset="wikitext", n_samples=100000) is None
    assert find_covariance_file(tmp_path, "EleutherAI/gpt-j-6B", 10, dataset="wikitext", n_samples=100000) == p10
    assert find_covariance_file(tmp_path, "EleutherAI/gpt-j-6B", 1, dataset="wikipedia", n_samples=50000) == p1_wiki

    # load_covariance_raw validates dataset, n_samples, and module_name strictly.
    with pytest.raises(ValueError, match="dataset mismatch"):
        load_covariance_raw(p1_wiki, expected_dataset="wikitext")
    with pytest.raises(ValueError, match="n_samples mismatch"):
        load_covariance_raw(p1_wiki, expected_n_samples=100000)
    with pytest.raises(ValueError, match="module mismatch"):
        load_covariance_raw(p1_wiki, expected_module_name="transformer.h.1.mlp.down_proj")

    # Ambiguous upstream npz without mom2.mom2 + mom2.count must be rejected.
    bad_npz = tmp_path / "ambiguous.npz"
    np.savez(bad_npz, cov=np.eye(4))
    with pytest.raises(ValueError, match="Ambiguous .npz"):
        load_covariance_raw(bad_npz, expected_dim=4)


def test_hooks_reject_nonfinite_and_restore_attempts_all_layers() -> None:
    lin = torch.nn.Linear(3, 2, bias=False)
    bad = torch.full((2, 3), float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        copy_weight_in_place(lin, bad)

    # Verify MemitEditMethod restore_fn attempts every layer even when the first raises.
    l1 = torch.nn.Linear(2, 2, bias=False)
    l2 = torch.nn.Linear(2, 2, bias=False)
    orig2 = l2.weight.detach().clone()
    with torch.no_grad():
        l2.weight.fill_(99.0)

    class FakeHandler:
        cfg = OmegaConf.create({"model": {"name": "toy"}})

        def _get_module(self, name: str):
            if name == "layer1":
                raise RuntimeError("simulated layer1 lookup failure")
            return l2

    method = MemitEditMethod()

    import sys
    import types

    fake_mod = types.ModuleType("src.memit.algorithm")

    def fake_run_memit(_handler, _cases, _cfg):
        return SimpleNamespace(
            orig_weights={"layer1": torch.zeros((2, 2)), "layer2": orig2},
            probe_vector=None,
            metadata={},
        )

    fake_mod.run_memit = fake_run_memit
    prev = sys.modules.get("src.memit.algorithm")
    sys.modules["src.memit.algorithm"] = fake_mod
    try:
        # Resolve config via fake profile override so resolve_memit_config succeeds.
        fake_handler = FakeHandler()
        fake_handler.cfg = OmegaConf.create({"model": {"name": "EleutherAI/gpt-j-6B"}, "memit": {"layers": [3, 4]}})
        outcome = method.apply(fake_handler, {"fact_tuple": ("{} is", "A", " B", " C")})
        with pytest.raises(RuntimeError, match="simulated layer1 lookup failure"):
            assert outcome.restore_fn is not None
            outcome.restore_fn()
        # Layer 2 MUST still have been restored despite layer 1 raising.
        assert torch.allclose(l2.weight, orig2)
    finally:
        if prev is None:
            sys.modules.pop("src.memit.algorithm", None)
        else:
            sys.modules["src.memit.algorithm"] = prev


def test_z_cache_and_prefix_gen_isolation(tmp_path: Path) -> None:
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "toy.yaml").write_text("layers: [1, 2]\n", encoding="utf-8")
    cfg = resolve_memit_config("toy", config_root=tmp_path)

    k1 = compute_z_cache_key(
        model_name="toy", model_revision="rev1", config=cfg, prefixes=["{}"],
        prompt="{} is", subject="Ada", target_new=" great",
    )
    k2 = compute_z_cache_key(
        model_name="toy", model_revision="rev1", config=cfg, prefixes=["{}"],
        prompt="{} is", subject="Ada", target_new=" brilliant",
    )
    assert k1 != k2
    z = torch.tensor([1.0, -2.0, 3.5], dtype=torch.float32)
    save_cached_z(tmp_path / "z", k1, z)
    loaded = load_cached_z(tmp_path / "z", k1)
    assert loaded is not None and torch.allclose(loaded, z)

    clear_prefix_cache()
    h = SimpleNamespace(cfg=OmegaConf.create({"model": {"name": "toy-a"}}), tokenizer=object())
    p = get_context_templates(h, prefix_count=4, include_empty_prefix=True, mode="static", seed=1)
    assert len(p) == 4 and p[0] == "{}" and all("{}" in t for t in p)


def test_memit_registry_structural_fingerprint_and_cli_aliases(tmp_path: Path, monkeypatch) -> None:
    spec = EDIT_METHODS.get("memit")
    assert spec.factory == "src.editing.memit:MemitEditMethod"
    method = get_edit_method("memit")
    assert isinstance(method, MemitEditMethod)

    # Structural execution_config must preserve identical ROME hashes when fingerprint is None,
    # and change hash when a method fingerprint is present.
    s_cfg = StructuralBenchmarkConfig()
    plan = ModelRunPlan(model_key="gpt2-large", run_id="r0", plan_id="p0", run_index=0, start_idx=0, end_idx=2)
    ec_rome_a = execution_config(s_cfg, plan, "rome")
    ec_rome_b = execution_config(s_cfg, plan, "rome", method_fingerprint=None)
    assert "method_fingerprint" not in ec_rome_a
    assert config_hash(ec_rome_a) == config_hash(ec_rome_b)

    ec_memit_1 = execution_config(s_cfg, plan, "memit", method_fingerprint={"sha256": "111"})
    ec_memit_2 = execution_config(s_cfg, plan, "memit", method_fingerprint={"sha256": "222"})
    assert config_hash(ec_memit_1) != config_hash(ec_memit_2)

    # Prerequisites check reports missing covariances cleanly.
    report = check_method_prerequisites(method, "memit", {"name": "nonexistent-model-xyz"})
    assert report.ok is False
    assert method_execution_fingerprint(method, {"name": "nonexistent-model-xyz"}) is None

    # CLI aliases and Hydra compose for memit-second-moment and memit-benchmark.
    from src import main as src_main

    captured: list[list[str]] = []
    monkeypatch.setattr(src_main, "run_hydra", lambda overrides: (captured.append(list(overrides)) or 0))
    assert src_main.main(["memit-second-moment", "model=gpt-j-6b"]) == 0
    assert src_main.main(["memit-benchmark", "model=gpt-j-6b"]) == 0
    assert captured == [
        ["command=memit_second_moment", "model=gpt-j-6b"],
        ["command=memit_benchmark", "model=gpt-j-6b"],
    ]

    with hydra.initialize_config_dir(config_dir=str(src_main.CONFIG_DIR), version_base=None):
        cfg_sm = hydra.compose(config_name="latium", overrides=["command=memit_second_moment", "model=gpt-j-6b"])
        cfg_bm = hydra.compose(config_name="latium", overrides=["command=memit_benchmark", "model=gpt-j-6b"])
    assert cfg_sm.command.name == "memit-second-moment"
    assert cfg_bm.command.name == "memit-benchmark"


def test_memit_overrides_propagate_to_prereqs_and_fingerprint(tmp_path: Path) -> None:
    cov_dir = tmp_path / "covs"
    save_covariance_raw(
        cov_dir / covariance_filename("EleutherAI/gpt-j-6B", 4, dataset="wikipedia", n_samples=123),
        cov=torch.eye(4, dtype=torch.float32),
        model_name="EleutherAI/gpt-j-6B",
        layer=4,
        module_name="transformer.h.4.mlp.fc_out",
        dataset="wikipedia",
        n_samples=123,
        total_tokens=400,
    )
    method = MemitEditMethod()
    cfg_a = OmegaConf.create(
        {
            "model": {"name": "EleutherAI/gpt-j-6B"},
            "memit": {
                "layers": [4],
                "cov_dir": str(cov_dir),
                "mom2_dataset": "wikipedia",
                "mom2_n_samples": 123,
                "v_lr": 0.5,
            },
        }
    )
    cfg_b = OmegaConf.create(
        {
            "model": {"name": "EleutherAI/gpt-j-6B"},
            "memit": {
                "layers": [4],
                "cov_dir": str(cov_dir),
                "mom2_dataset": "wikipedia",
                "mom2_n_samples": 123,
                "v_lr": 0.25,
            },
        }
    )
    rep = check_method_prerequisites(method, "memit", cfg_a)
    assert rep.ok is True
    fp_a = method_execution_fingerprint(method, cfg_a)
    fp_b = method_execution_fingerprint(method, cfg_b)
    assert fp_a is not None and fp_b is not None
    assert fp_a["sha256"] != fp_b["sha256"]


def test_prefix_gen_self_mode_is_deterministic_and_revision_scoped() -> None:
    clear_prefix_cache()

    class StochasticToyModel:
        def generate(self, input_ids, max_new_tokens=2, **_kwargs):
            # Uses global torch RNG (just like HF do_sample=True) to verify fork_rng seeding.
            sampled = torch.randint(10, 99, (input_ids.shape[0], max_new_tokens))
            return torch.cat([input_ids, sampled], dim=1)

    class ToyTok:
        eos_token_id = 0

        def __init__(self, name_or_path: str) -> None:
            self.name_or_path = name_or_path
            self.vocab_size = 100

        def decode(self, ids, skip_special_tokens=True):
            del skip_special_tokens
            return " ".join(f"tok{int(x)}" for x in ids)

    class ToyHandler:
        def __init__(self, revision: str, tok_name: str) -> None:
            self.cfg = OmegaConf.create({"model": {"name": "toy-gen", "revision": revision}})
            self.model = StochasticToyModel()
            self.tokenizer = ToyTok(tok_name)

        def tokenize_prompt(self, text: str):
            return {"input_ids": torch.tensor([[len(text) % 5 + 1]], dtype=torch.long)}

    h1 = ToyHandler("rev-a", "tok-a")
    torch.manual_seed(999)
    p1 = get_context_templates(h1, prefix_count=4, include_empty_prefix=True, mode="self", seed=42)
    clear_prefix_cache()
    torch.manual_seed(12345)  # Different ambient RNG state must NOT change generated prefixes!
    p2 = get_context_templates(h1, prefix_count=4, include_empty_prefix=True, mode="self", seed=42)
    assert p1 == p2

    # Different model revision must not collide with cached rev-a entry.
    h_rev_b = ToyHandler("rev-b", "tok-a")
    calls = 0
    orig_gen = h_rev_b.model.generate

    def counted_gen(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_gen(*args, **kwargs)

    h_rev_b.model.generate = counted_gen
    get_context_templates(h_rev_b, prefix_count=4, include_empty_prefix=True, mode="self", seed=42)
    assert calls > 0


def test_structural_edit_execution_respects_efficacy_success(tmp_path: Path) -> None:
    from src.editing.base import EditOutcome
    from src.results import ArtifactWriter, RunLayout
    from src.structural.execution.edit_execution import run_edit_method

    class FakeMemitMethod:
        identifier = "memit"

        def execution_fingerprint(self, _cfg):
            return {"sha256": "abc"}

        def apply(self, _handler, _case):
            return EditOutcome(success=True, metadata={"layers": [0]}, modified_weights={"proj": (0,)})

        def evaluate(self, _handler, _case, _outcome):
            return {"efficacy_success": False, "efficacy_log_prob_diff": -0.5}

    class FakeHandler:
        cfg = OmegaConf.create({"model": {"name": "toy"}})
        num_of_layers = 2

        def __init__(self) -> None:
            self.mod = torch.nn.Linear(2, 2, bias=False)

        def _get_module(self, _name: str):
            return self.mod

    layout = RunLayout.from_output(tmp_path, "r0").ensure()
    writer = ArtifactWriter(layout.root, run_id="r0", metadata={"models": ["toy"]})
    s_cfg = StructuralBenchmarkConfig(edit_methods=("memit",))
    plan = ModelRunPlan(model_key="toy", run_id="r0", plan_id="p0", run_index=0, start_idx=0, end_idx=1)
    handler = FakeHandler()

    res = run_edit_method(
        writer=writer,
        layout=layout,
        config=s_cfg,
        plan=plan,
        model="toy",
        handler=handler,
        test_cases=[{"case_id": 1, "fact_tuple": ("{} is", "A", " B", " C")}],
        edit_method_name="memit",
        capture_names=(),
        options={},
        baseline_records={},
        baseline_proj={0: handler.mod.weight.detach().clone()},
        baseline_fc=None,
        baseline_attention={},
        proj_template="layer.{}",
        fc_template=None,
        method_loader=lambda _name: FakeMemitMethod(),
        capture_case_fn=lambda *_args, **_kwargs: {},
    )
    assert res["skipped"] is False
    assert res["cases"] == 1
    # Verify the written execution artifact recorded edit.success=False (NOT adapter's default True!).
    exec_path = layout.execution_path("toy", "p0", edit_method="memit")
    assert exec_path.exists()
    payload = json.loads(exec_path.read_text(encoding="utf-8"))
    assert payload["summary"]["edit_success_count"] == 0
    assert payload["cases"][0]["edit"]["success"] is False
