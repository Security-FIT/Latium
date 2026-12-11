"""Unit tests for shared hooks, DAG hygiene, noise scaling, and paired-noise invariants."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from src.causal_trace import model_adapter
from src.causal_trace.path_trace.capture import capture_corrupted_states
from src.causal_trace.path_trace.noise import collect_subject_embedding_std
from src.common import hooks as common_hooks
from src.common.hooks import (
    corrupt_hook,
    freeze_corrupted_hook,
    make_noise_samples,
    module_dict,
    patch_position_batched,
    probabilities,
    repeat_inputs,
    resolve_attn_output_name,
    temporary_hooks,
)


# Minimal synthetic model and tokenizer for deterministic CPU tests without a GPU
class _Enc(dict):
    def __getattr__(self, name: str):
        return self[name]


class _WordTokenizer:
    bos_token_id = 0

    def __init__(self) -> None:
        self._vocab = {"<bos>": 0, "Ada": 1, "Lovelace": 2, "invented": 3, "computing": 4, "other": 5}
        self._inv = {v: k for k, v in self._vocab.items()}

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False, return_tensors=None):
        del add_special_tokens
        words = text.strip().split(" ")
        ids = [self._vocab.get(w, 5) for w in words]
        offsets, cursor = [], 0
        for w in words:
            start = text.find(w, cursor)
            offsets.append((start, start + len(w)))
            cursor = start + len(w)
        out = {"input_ids": torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor([offsets])
        return _Enc(out)

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        return " ".join(self._inv.get(int(i), "other") for i in ids)


class _ToyAttn(torch.nn.Module):
    def __init__(self, copy_to_last: bool) -> None:
        super().__init__()
        self.copy_to_last = copy_to_last

    def forward(self, x: torch.Tensor):
        out = torch.zeros_like(x)
        # Copy the subject-channel feature to the final prompt token when enabled
        if self.copy_to_last:
            out[:, -1, 1] = x[:, 1, 1]
        return (out, None)


class _ToyMlp(torch.nn.Module):
    def __init__(self, active: bool) -> None:
        super().__init__()
        self.active = active

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        # Write subject signal from channel 0 into target logit channel 1
        if self.active:
            out[:, :, 1] = 2.0 * x[:, :, 0]
        return out


class _ToyBlock(torch.nn.Module):
    def __init__(self, *, active_mlp: bool, copy_attn: bool) -> None:
        super().__init__()
        self.self_attn = _ToyAttn(copy_to_last=copy_attn)
        self.mlp = _ToyMlp(active=active_mlp)

    def forward(self, x: torch.Tensor):
        a = self.self_attn(x)[0]
        m = self.mlp(x + a)
        return (x + a + m,)


class _ToyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(16, 4)
        with torch.no_grad():
            self.embed.weight.zero_()
            self.embed.weight[2, 0] = 1.5
            self.embed.weight[15, :] = 500.0  # unused vocab outlier
        # Active MLPs only at layers 1 and 2; final attention copies feature to last token
        self.layers = torch.nn.ModuleList(
            [
                _ToyBlock(active_mlp=False, copy_attn=False),
                _ToyBlock(active_mlp=True, copy_attn=False),
                _ToyBlock(active_mlp=True, copy_attn=False),
                _ToyBlock(active_mlp=False, copy_attn=False),
                _ToyBlock(active_mlp=False, copy_attn=True),
            ]
        )

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        del use_cache
        h = self.embed(input_ids)
        for block in self.layers:
            h = block(h)[0]
        logits = torch.zeros((*h.shape[:2], 6), dtype=h.dtype, device=h.device)
        logits[:, :, 4] = h[:, :, 1]
        return SimpleNamespace(logits=logits)


def make_toy_handler() -> SimpleNamespace:
    tok = _WordTokenizer()
    cfg = OmegaConf.create(
        {
            "model": {
                "name": "toy-memit",
                "corrupt_layer_name_template": "embed",
                "restore_layer_name_template": "layers.{}",
                "layer_name_template": "layers.{}.mlp",
            }
        }
    )
    return SimpleNamespace(
        cfg=cfg,
        model=_ToyModel().eval(),
        tokenizer=tok,
        num_of_layers=5,
        _layer_name_template="layers.{}.mlp",
        tokenize_prompt=lambda prompt: tok(prompt, return_tensors="pt"),
    )


def test_common_hooks_and_stats_have_no_upward_imports() -> None:
    # Enforce one-way DAG (src/common/* never imports domain layers) and adapter re-exports
    root = Path(__file__).resolve().parents[1]
    forbidden = ("src.causal_trace", "src.memit", "src.rome", "src.handlers", "src.structural")
    for rel in ("src/common/hooks.py", "src/common/stats.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), f"{rel} imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), f"{rel} imports {alias.name}"
    assert model_adapter.temporary_hooks is common_hooks.temporary_hooks
    assert model_adapter.mlp_state_at_position is common_hooks.state_at_position_single


def test_paired_noise_freeze_without_restore_matches_corrupt_baseline() -> None:
    """Regression test for the unpaired-noise bug in kmeng01/memit trace_with_repatch."""
    handler = make_toy_handler()
    mods = module_dict(handler.model)
    inputs = handler.tokenize_prompt("Ada Lovelace invented")
    seq_len = int(inputs["input_ids"].shape[1])
    noise = make_noise_samples(
        num_samples=6,
        subject_length=2,
        hidden_size=4,
        noise_std=2.5,
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=123,
    )
    mlp_names = {l: f"layers.{l}.mlp" for l in range(5)}
    attn_names = {l: f"layers.{l}.self_attn" for l in range(5)}
    corrupt_probs, corrupt_mlp, corrupt_attn = capture_corrupted_states(
        handler,
        mods,
        embedding_module=mods["embed"],
        mlp_names=mlp_names,
        attn_names=attn_names,
        inputs=inputs,
        subject_positions=[0, 1],
        last_subject_position=1,
        noise_samples=noise,
        noise_batch_size=6,
        target_token_id=4,
    )
    # Freezing all MLP and Attn outputs to their paired corrupted values without restoring must reproduce baseline
    hooks = [(mods["embed"], corrupt_hook([0, 1], noise))]
    for l in range(5):
        hooks.append((mods[mlp_names[l]], freeze_corrupted_hook(1, corrupt_mlp[l], seq_len)))
        hooks.append((mods[attn_names[l]], freeze_corrupted_hook(1, corrupt_attn[l], seq_len)))
    with torch.inference_mode(), temporary_hooks(hooks):
        replayed = probabilities(handler.model(**repeat_inputs(inputs, 6), use_cache=False), 4)
    np.testing.assert_allclose(replayed, corrupt_probs, atol=1e-6)


def test_freeze_corrupted_hook_supports_3d_2d_opt_and_tuple_outputs() -> None:
    # Verify batched patching for 3D [B, T, H], flattened 2D OPT [B*T, H], and tuple outputs
    batched = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    out3 = patch_position_batched(torch.zeros((2, 3, 2)), 1, batched, sequence_length=3)
    assert torch.equal(out3[:, 1, :], batched)

    out2 = patch_position_batched(torch.zeros((6, 2)), 1, batched, sequence_length=3)
    assert torch.equal(out2[1], batched[0]) and torch.equal(out2[4], batched[1])

    tup = freeze_corrupted_hook(1, batched, sequence_length=3)(None, None, (torch.zeros((2, 3, 2)), "meta"))
    assert isinstance(tup, tuple) and tup[1] == "meta" and torch.equal(tup[0][:, 1, :], batched)


def test_resolve_attn_and_hybrid_mixers() -> None:
    # Verify all_mixers vs attention_only policy on hybrid linear_attn layers
    handler = SimpleNamespace(cfg=OmegaConf.create({"model": {"restore_layer_name_template": "model.layers.{}"}}))
    dummy = torch.nn.Identity()
    mods = {
        "model.layers.0": dummy,
        "model.layers.0.linear_attn": dummy,
        "model.layers.1": dummy,
        "model.layers.1.self_attn": dummy,
    }
    assert resolve_attn_output_name(handler, mods, 0, attn_sever_policy="all_mixers") == (
        "model.layers.0.linear_attn",
        "linear_attn",
    )
    assert resolve_attn_output_name(handler, mods, 0, attn_sever_policy="attention_only") == (None, "none")
    assert resolve_attn_output_name(handler, mods, 1, attn_sever_policy="attention_only") == (
        "model.layers.1.self_attn",
        "attention",
    )


def test_collect_subject_embedding_std_ignores_unused_vocab_outliers() -> None:
    # Subject activation std must ignore unused vocabulary rows (outlier 500.0 at row 15)
    handler = make_toy_handler()
    subj_std = collect_subject_embedding_std(handler, module_dict(handler.model), ["Ada Lovelace"])
    expected = float(torch.tensor([0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0]).std().item())
    assert abs(subj_std - expected) < 1e-6 and subj_std < 5.0
