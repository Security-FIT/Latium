"""CPU mathematical oracle, plumbing, and regression tests for MEMIT (Eqs. 5, 10, 14, 15, 16, 19, 20, App. C)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import hydra
import pytest
import torch
from omegaconf import OmegaConf

from src.evaluation.memit import (
    compute_ge_variants,
    summarize_counterfact_memit,
    summarize_zsre_memit,
    target_log_prob_score,
)
from src.memit.algorithm import run_memit
from src.memit.compute_ks import compute_ks
from src.memit.compute_z import compute_z
from src.memit.config import resolve_memit_config
from src.memit.conflicts import (
    filter_conflicts,
    filter_published_mcf_singletons,
    normalize_case_to_request,
)
from src.memit.cov_storage import covariance_filename, save_covariance_raw
from src.memit.covariance import collect_and_save_memit_covariances, collect_raw_covariances
from src.memit.prefixes import (
    locate_subject_last_token_in_batch,
    tokenize_continuation_target,
)
from src.memit.update import (
    apply_layer_delta_in_place,
    compute_current_h_L,
    orient_delta_for_module,
    residual_scale_factor,
    solve_memit_layer_update,
)


def _xfail_if_user_stub(exc: NotImplementedError) -> None:
    if "guide.md" in str(exc):
        pytest.xfail(str(exc))
    raise exc


def _make_toy_memit_handler(*, padding_side: str = "right"):
    """Deterministic 3-layer toy transformer with real mask + absolute position_ids sensitivity."""
    vocab = ["<pad>", "A", "B", "is", "in", "Rome", "Paris", "The", "story", "New", "York", "<eos>"]
    v2i = {tok: idx for idx, tok in enumerate(vocab)}

    class ToyTok:
        is_fast = False
        pad_token_id = 0
        eos_token_id = v2i["<eos>"]
        bos_token_id = None

        def __init__(self, side: str) -> None:
            self.padding_side = side
            self.name_or_path = "toy-memit-tok"
            self.vocab_size = len(vocab)

        def __call__(
            self,
            texts,
            return_tensors=None,
            padding=False,
            truncation=False,
            max_length=64,
            add_special_tokens=True,
        ):
            del truncation, add_special_tokens
            single = isinstance(texts, str)
            items = [texts] if single else list(texts)
            rows = [[v2i.get(w, 1) for w in str(t).split()][:max_length] for t in items]
            if single:
                return {"input_ids": rows[0], "attention_mask": [1] * len(rows[0])}
            max_l = max(len(r) for r in rows) if padding else len(rows[0])
            ids, mask = [], []
            for r in rows:
                pad_len = max_l - len(r)
                if self.padding_side == "left":
                    ids.append([0] * pad_len + r)
                    mask.append([0] * pad_len + [1] * len(r))
                else:
                    ids.append(r + [0] * pad_len)
                    mask.append([1] * len(r) + [0] * pad_len)
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }

    class ToyBlock(torch.nn.Module):
        def __init__(self, d: int = 4) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # Mask-aware causal prefix mean so left-padding PAD tokens never leak into active tokens.
            m = mask.unsqueeze(-1).to(dtype=x.dtype)
            active_sum = torch.cumsum(x * m, dim=1)
            active_cnt = torch.cumsum(m, dim=1).clamp_min(1.0)
            causal_ctx = active_sum / active_cnt
            return x + self.proj(torch.relu(causal_ctx))

    class ToyModel(torch.nn.Module):
        def __init__(self, d: int = 4) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=d, model_type="toy")
            self.emb = torch.nn.Embedding(len(vocab), d)
            self.pos_emb = torch.nn.Embedding(64, d)
            self.blocks = torch.nn.ModuleList([ToyBlock(d) for _ in range(3)])
            self.head = torch.nn.Linear(d, len(vocab), bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            use_cache: bool = False,
        ):
            del use_cache
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            if position_ids is None:
                position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0).expand_as(input_ids)
            h = self.emb(input_ids) + self.pos_emb(position_ids)
            for blk in self.blocks:
                h = blk(h, attention_mask)
            return SimpleNamespace(logits=self.head(h))

    torch.manual_seed(0)
    model = ToyModel()

    class ToyHandler:
        def __init__(self) -> None:
            self.model = model
            self.tokenizer = ToyTok(padding_side)
            self._layer_name_template = "blocks.{}.proj"
            self.cfg = OmegaConf.create(
                {
                    "model": {
                        "name": "toy-memit",
                        "layer_name_template": "blocks.{}.proj",
                        "restore_layer_name_template": "blocks.{}",
                    }
                }
            )

        def _get_module(self, name: str):
            return dict(self.model.named_modules())[name]

    return ToyHandler()


# --- Plumbing, invariants, and regression tests (always active) ---


def test_config_rejects_unknown_override_bad_prefix_range_and_model_mismatch(tmp_path: Path) -> None:
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "gpt-j-6b.yaml").write_text("model_name: EleutherAI/gpt-j-6B\nlayers: [3, 4]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown MEMIT config keys"):
        resolve_memit_config("EleutherAI/gpt-j-6B", overrides={"v_lrr": 0.5}, config_root=tmp_path)

    with pytest.raises(ValueError, match="prefix_range"):
        resolve_memit_config("EleutherAI/gpt-j-6B", overrides={"prefix_range": [1, 2, 3]}, config_root=tmp_path)

    (profiles / "wrong.yaml").write_text("model_name: other/model\nlayers: [1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match requested model"):
        resolve_memit_config({"name": "EleutherAI/gpt-j-6B", "model_key": "wrong"}, config_root=tmp_path)


def test_command_yaml_nullable_overrides_let_memit_overrides_win() -> None:
    from src import main as src_main

    with hydra.initialize_config_dir(config_dir=str(src_main.CONFIG_DIR), version_base=None):
        cfg_sm = hydra.compose(config_name="latium", overrides=["command=memit_second_moment", "model=gpt-j-6b"])
        cfg_bm = hydra.compose(config_name="latium", overrides=["command=memit_benchmark", "model=gpt-j-6b"])
    assert cfg_sm.command.memit_second_moment.cov_dir is None
    assert cfg_sm.command.memit_second_moment.seed is None
    assert cfg_bm.command.memit_benchmark.eval_prob_mode is None
    assert cfg_bm.command.memit_benchmark.seed is None


def test_conflicts_target_spacing_duplicates_mcf_singletons_and_repeated_ids() -> None:
    req1 = normalize_case_to_request({"fact_tuple": ("{} is in", "Paris", " Rome", " France")})
    assert req1.target_new == " Rome"
    req2 = normalize_case_to_request({"fact_tuple": ("{} is in ", "Paris", " Rome", " France")})
    assert req2.target_new == "Rome"

    with pytest.raises(ValueError, match="Empty subject"):
        normalize_case_to_request({"fact_tuple": ("{} is in", "   ", "Rome", "France")})
    with pytest.raises(ValueError, match="unnamed"):
        normalize_case_to_request({"fact_tuple": ("{} is in {city}", "Paris", "Rome", "France")})

    cases = [
        {"case_id": "1", "relation_id": "P364", "fact_tuple": ("The language of {} was", "Zero", " English", " Hebrew")},
        {"case_id": "2", "relation_id": "P407", "fact_tuple": ("The language of {} was", "Zero", " French", " Hebrew")},
        {"case_id": "3", "relation_id": "P364", "fact_tuple": ("The language of {} was", "Zero", " English", " Hebrew")},
        {"case_id": "4", "relation_id": "P19", "fact_tuple": ("{} was born in", "Zero", " Paris", " Rome")},
    ]
    rep = filter_conflicts(cases, conflict_policy="drop", duplicate_policy="dedup")
    assert [r.case_id for r in rep.accepted] == ["1", "4"]
    assert rep.accepted_indices == [0, 3]
    assert rep.rendered_prompt_conflict_case_ids == ["2"]
    assert rep.dropped_duplicate_case_ids == ["3"]
    assert rep.same_subject_multi_relation_count == 1

    # Repeated case_id="manual" must remain unambiguous via accepted_indices.
    manual_cases = [
        {"case_id": "manual", "fact_tuple": ("{} is in", "A", " Rome", " Paris")},
        {"case_id": "manual", "fact_tuple": ("{} is in", "A", " Paris", " Rome")},
        {"case_id": "manual", "fact_tuple": ("{} is in", "B", " Rome", " Paris")},
    ]
    rep_manual = filter_conflicts(manual_cases)
    assert rep_manual.accepted_indices == [0, 2]

    rep_keep = filter_conflicts([cases[0], cases[2]], conflict_policy="drop", duplicate_policy="keep")
    assert len(rep_keep.accepted) == 2 and rep_keep.same_subject_multi_relation_count == 0

    # Published MCF singletons: single normalization pass preserves original indices.
    rep_mcf = filter_published_mcf_singletons(cases)
    assert [r.case_id for r in rep_mcf.accepted] == ["2", "4"]
    assert rep_mcf.accepted_indices == [1, 3]


def test_covariance_flushes_partial_batch_and_oom_split_matches_unsplit(monkeypatch) -> None:
    handler = _make_toy_memit_handler(padding_side="left")
    texts = ["A is in Rome", "B is", "The story of A", "A in Paris"]

    cov_ref, tok_ref, n_ref = collect_raw_covariances(
        handler, texts, layers=[0, 1], n_samples=10, batch_size=8, max_length=16
    )
    assert n_ref == 4
    assert tok_ref == 13  # 4 + 2 + 4 + 3 tokens

    # Inject CUDA OOM on layer 1 whenever batch > 2; staged commit must equal unsplit reference exactly.
    orig_forward = handler.model.blocks[1].forward
    oom_hits = 0

    def flaky_layer1(x, mask):
        nonlocal oom_hits
        if x.shape[0] > 2:
            oom_hits += 1
            raise torch.cuda.OutOfMemoryError("simulated mid-forward OOM at layer 1")
        return orig_forward(x, mask)

    monkeypatch.setattr(handler.model.blocks[1], "forward", flaky_layer1)
    cov_oom, tok_oom, n_oom = collect_raw_covariances(
        handler, texts, layers=[0, 1], n_samples=10, batch_size=4, max_length=16
    )
    assert oom_hits >= 1
    assert n_oom == n_ref and tok_oom == tok_ref
    for layer in (0, 1):
        assert torch.allclose(cov_oom[layer], cov_ref[layer], atol=1e-6)


def test_covariance_cli_accepts_unknown_model_with_explicit_command_layers(tmp_path: Path, monkeypatch) -> None:
    handler = _make_toy_memit_handler()
    cfg = OmegaConf.create(
        {
            "model": {"name": "brand-new-unknown-model"},
            "dataset_sm": {"name": "wikitext"},
            "command": {
                "memit_second_moment": {
                    "layers": [0, 1],
                    "cov_dir": str(tmp_path),
                    "n_samples": 2,
                    "batch_size": 2,
                    "max_length": 16,
                    "seed": 7,
                }
            },
        }
    )
    import src.memit.covariance as cov_mod

    monkeypatch.setattr(cov_mod, "load_dataset", lambda *_args, **_kwargs: [{"text": "A is in"}, {"text": "B is"}])
    saved = collect_and_save_memit_covariances(cfg, handler)
    assert len(saved) == 2 and all(p.exists() for p in saved)


def test_left_and_right_padding_match_subject_states_and_strict_continuation() -> None:
    h_right = _make_toy_memit_handler(padding_side="right")
    h_left = _make_toy_memit_handler(padding_side="left")
    h_left.model.load_state_dict(h_right.model.state_dict())

    reqs = [
        normalize_case_to_request({"fact_tuple": ("{} is in", "A", " Rome", " Paris")}),
        normalize_case_to_request({"fact_tuple": ("The story {} is in", "B", " New York", " Rome")}),
    ]
    H_r = compute_current_h_L(h_right, reqs, target_layer=1)
    H_l = compute_current_h_L(h_left, reqs, target_layer=1)
    assert torch.allclose(H_r, H_l, atol=1e-6)

    # Multi-token target & repeated subject inside prefix locate the substituted placeholder, not earlier word.
    _, idxs = locate_subject_last_token_in_batch(h_left.tokenizer, ["A story {} is"], ["A"])
    assert idxs == [2]
    assert len(tokenize_continuation_target(h_right.tokenizer, "A is in", " New York")) == 2


def test_square_orientation_nested_text_config_and_evaluation_oracles(monkeypatch) -> None:
    delta = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    lin = torch.nn.Linear(2, 2, bias=False)
    lin.weight.requires_grad_(False)
    orig_id = id(lin.weight)
    assert torch.equal(orient_delta_for_module(lin, delta), delta)
    apply_layer_delta_in_place(lin, delta)
    assert id(lin.weight) == orig_id and lin.weight.requires_grad is False

    class Conv1D(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros((2, 2)), requires_grad=False)

    assert torch.equal(orient_delta_for_module(Conv1D(), delta), delta.T)

    nested_model = SimpleNamespace(
        config=SimpleNamespace(model_type="wrapper", text_config=SimpleNamespace(model_type="gemma4_text"))
    )
    cfg = resolve_memit_config("toy-memit", overrides={"layers": [1, 2]})
    with pytest.raises(ValueError, match="nonlinear post-MLP"):
        residual_scale_factor(nested_model, cfg)  # type: ignore[arg-type]

    # Harmonic score: measured zero -> 0.0; missing -> None.
    assert summarize_counterfact_memit(
        [{"efficacy_success": False, "paraphrase_success": 1.0, "neighborhood_success": 1.0}]
    )["S"] == 0.0
    assert summarize_counterfact_memit(
        [{"efficacy_success": True, "paraphrase_success": None, "neighborhood_success": 1.0}]
    )["S"] is None
    assert summarize_zsre_memit(
        [{"efficacy_tf": 0.0, "paraphrase_tf": 1.0, "specificity_gold_tf": 1.0}]
    )["score_tf"] == 0.0

    # Sum vs mean ranking reversal on unequal target lengths (1 token vs 2 tokens).
    handler = _make_toy_memit_handler()
    with torch.no_grad():
        handler.model.head.weight.zero_()
        # Give "New" and "York" higher per-token log-prob than "Rome", but lower sum of 2 tokens!
        # Construct deterministic uniform-ish logits by overriding forward directly.
    orig_fwd = handler.model.forward

    def fixed_logits_fwd(input_ids, attention_mask=None, position_ids=None, use_cache=False):
        del attention_mask, position_ids, use_cache
        bsz, seq_len = input_ids.shape
        logits = torch.full((bsz, seq_len, 12), -10.0)
        logits[:, :, 5] = 0.0   # "Rome" (1 token): log_prob ~ -1.39 (sum=-1.39, mean=-1.39)
        logits[:, :, 9] = 0.4   # "New"  (tok 1):   log_prob ~ -0.99
        logits[:, :, 10] = 0.4  # "York" (tok 2):   log_prob ~ -0.99 (sum=-1.98 < -1.39, mean=-0.99 > -1.39!)
        return SimpleNamespace(logits=logits)

    handler.model.forward = fixed_logits_fwd
    try:
        sum_1 = target_log_prob_score(handler, "A is in", " Rome", eval_prob_mode="sum")
        sum_2 = target_log_prob_score(handler, "A is in", " New York", eval_prob_mode="sum")
        mean_1 = target_log_prob_score(handler, "A is in", " Rome", eval_prob_mode="mean")
        mean_2 = target_log_prob_score(handler, "A is in", " New York", eval_prob_mode="mean")
        assert sum_1 > sum_2  # Under literal paper sum, 1-token Rome beats 2-token New York
        assert mean_2 > mean_1  # Under kmeng01 mean, 2-token New York beats 1-token Rome
    finally:
        handler.model.forward = orig_fwd

    import src.evaluation.memit as eval_memit

    monkeypatch.setattr(eval_memit, "n_gram_entropy", lambda _texts: 3.1)
    ge = compute_ge_variants(["The quick brown fox jumps over the lazy dog again and again."])
    assert abs(ge["ge_eq27_raw"] - 6.2) < 1e-12
    assert abs(ge["ge_half_x100"] - 310.0) < 1e-12


# --- USER CORE math oracle tests (activate automatically as you implement Kroky 1-4 in guide.md) ---


def test_eq14_minimizes_eq9_normal_equation_exact_zero_gradient() -> None:
    """Verify W0 + Delta from Eq. (14) achieves zero gradient on the full Eq. (9) objective."""
    g = torch.Generator().manual_seed(0)
    d_ff, d_model, n_old, u = 12, 8, 40, 5
    K0 = torch.randn((d_ff, n_old), generator=g, dtype=torch.float64)
    W0 = torch.randn((d_model, d_ff), generator=g, dtype=torch.float64)
    M0 = W0 @ K0
    K1 = torch.randn((d_ff, u), generator=g, dtype=torch.float64)
    M1 = torch.randn((d_model, u), generator=g, dtype=torch.float64)

    C_raw = (K0 @ K0.T) / float(n_old)
    R = M1 - W0 @ K1
    try:
        delta_W, used_fb = solve_memit_layer_update(
            C_raw=C_raw, K=K1, R=R, mom2_update_weight=float(n_old), solve_dtype=torch.float64
        )
    except NotImplementedError as exc:
        _xfail_if_user_stub(exc)
    assert used_fb is False
    W1 = W0 + delta_W
    grad = (W1 @ K0 - M0) @ K0.T + (W1 @ K1 - M1) @ K1.T
    assert torch.max(grad.abs()).item() < 1e-10


def test_eq14_u1_sherman_morrison_and_rome_limit() -> None:
    """Verify Sherman-Morrison at u=1, ||Delta k|| < ||r||, and convergence to ROME as lambda -> 0+."""
    g = torch.Generator().manual_seed(1)
    d_ff, d_model = 10, 6
    A = torch.randn((d_ff, 30), generator=g, dtype=torch.float64)
    C_raw = (A @ A.T) / 30.0 + 0.1 * torch.eye(d_ff, dtype=torch.float64)
    k = torch.randn((d_ff, 1), generator=g, dtype=torch.float64)
    r = torch.randn((d_model, 1), generator=g, dtype=torch.float64)

    lam = 50.0
    try:
        delta_memit, _ = solve_memit_layer_update(C_raw=C_raw, K=k, R=r, mom2_update_weight=lam)
    except NotImplementedError as exc:
        _xfail_if_user_stub(exc)

    C0_inv = torch.linalg.inv(lam * C_raw)
    alpha = (k.T @ C0_inv @ k).item()
    delta_sm = (r @ k.T @ C0_inv) / (1.0 + alpha)
    assert torch.allclose(delta_memit, delta_sm, atol=1e-10)
    assert float(torch.linalg.norm(delta_memit @ k)) < float(torch.linalg.norm(r))

    C_inv = torch.linalg.inv(C_raw)
    delta_rome = (r @ k.T @ C_inv) / (k.T @ C_inv @ k).item()
    delta_small_lam, _ = solve_memit_layer_update(C_raw=C_raw, K=k, R=r, mom2_update_weight=1e-7)
    assert torch.allclose(delta_small_lam, delta_rome, atol=1e-5)


def test_compute_z_uses_clean_prompt_when_include_empty_prefix_false() -> None:
    """When include_empty_prefix=False, h_init must still come from the clean prompt."""
    handler = _make_toy_memit_handler()
    req = normalize_case_to_request({"fact_tuple": ("{} is in", "A", " Rome", " Paris")})
    cfg_clean = resolve_memit_config("toy-memit", overrides={"layers": [0, 1], "v_num_grad_steps": 2, "include_empty_prefix": True})
    cfg_no_empty = resolve_memit_config("toy-memit", overrides={"layers": [0, 1], "v_num_grad_steps": 2, "include_empty_prefix": False})

    try:
        res_clean = compute_z(handler, req, context_templates=["{}"], config=cfg_clean)
        res_no_empty = compute_z(handler, req, context_templates=["The story {}"], config=cfg_no_empty)
    except NotImplementedError as exc:
        _xfail_if_user_stub(exc)
    assert abs(res_clean.h_init_norm - res_no_empty.h_init_norm) < 1e-6
    assert res_clean.steps_run == 2


def test_compute_ks_eq19_averaging_and_padding_invariance() -> None:
    """Verify Eq. (19) key averaging matches between left and right padding."""
    h_right = _make_toy_memit_handler(padding_side="right")
    h_left = _make_toy_memit_handler(padding_side="left")
    h_left.model.load_state_dict(h_right.model.state_dict())

    req = normalize_case_to_request({"fact_tuple": ("{} is in", "A", " Rome", " Paris")})
    cfg = resolve_memit_config("toy-memit", overrides={"layers": [0, 1]})
    try:
        K_r = compute_ks(h_right, [req], layer=0, context_templates=["{}", "The story {}"], config=cfg)
        K_l = compute_ks(h_left, [req], layer=0, context_templates=["{}", "The story {}"], config=cfg)
    except NotImplementedError as exc:
        _xfail_if_user_stub(exc)
    assert K_r.shape == (4, 1)
    assert torch.allclose(K_r, K_l, atol=1e-6)


def test_run_memit_end_to_end_and_atomic_rollback(tmp_path: Path, monkeypatch) -> None:
    """Verify Algorithm 1 succeeds end-to-end and rolls back ALL layers on failure right after layer 2 write."""
    handler = _make_toy_memit_handler()
    for layer in (0, 1):
        save_covariance_raw(
            tmp_path / covariance_filename("toy-memit", layer, dataset="wikitext", n_samples=10),
            cov=torch.eye(4, dtype=torch.float32),
            model_name="toy-memit",
            layer=layer,
            module_name=f"blocks.{layer}.proj",
            dataset="wikitext",
            n_samples=10,
            total_tokens=100,
        )

    cfg = resolve_memit_config(
        "toy-memit",
        overrides={
            "layers": [0, 1],
            "cov_dir": str(tmp_path),
            "mom2_dataset": "wikitext",
            "mom2_n_samples": 10,
            "v_num_grad_steps": 2,
            "prefix_count": 2,
            "prefix_mode": "static",
        },
    )
    case = {"case_id": "1", "fact_tuple": ("{} is in", "A", " Rome", " Paris")}

    w0_before = handler.model.blocks[0].proj.weight.detach().clone()
    w1_before = handler.model.blocks[1].proj.weight.detach().clone()
    try:
        res = run_memit(handler, [case], cfg)
    except NotImplementedError as exc:
        _xfail_if_user_stub(exc)

    assert res.probe_vector is not None and res.probe_vector.shape == (4,)
    assert res.metadata["batch_size"] == 1
    assert res.metadata["accepted_indices"] == [0]
    # Restore weights cleanly and now verify atomic rollback on exception right after layer 2 write.
    from src.memit.hooks import restore_weights_in_place

    restore_weights_in_place(handler, res.orig_weights)
    assert torch.allclose(handler.model.blocks[0].proj.weight, w0_before)
    assert torch.allclose(handler.model.blocks[1].proj.weight, w1_before)

    import src.memit.algorithm as algo_mod

    orig_apply = algo_mod.apply_layer_delta_in_place
    calls = 0

    def failing_after_second(module, delta_W):
        nonlocal calls
        calls += 1
        out = orig_apply(module, delta_W)
        if calls == 2:
            raise RuntimeError("boom right after 2nd layer write")
        return out

    monkeypatch.setattr(algo_mod, "apply_layer_delta_in_place", failing_after_second)
    with pytest.raises(RuntimeError, match="boom right after 2nd layer write"):
        run_memit(handler, [case], cfg)

    assert torch.allclose(handler.model.blocks[0].proj.weight, w0_before)
    assert torch.allclose(handler.model.blocks[1].proj.weight, w1_before)
