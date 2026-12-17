"""Paper-faithful evaluation metrics & simultaneous batch benchmark for MEMIT (Appendix C)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from src.evaluation.counterfact import n_gram_entropy, tfidf_similarity
from src.memit.conflicts import (
    filter_conflicts,
    filter_published_mcf_singletons,
    normalize_case_to_request,
    normalize_target_continuation,
)
from src.memit.prefixes import strip_terminal_eos, tokenize_continuation_target


def _harmonic_mean_or_zero(values: Sequence[float | None]) -> float | None:
    """Return harmonic mean of measured metrics, ``0.0`` if any is 0, ``None`` if any is missing."""
    if not values or any(v is None for v in values):
        return None
    floats = [float(v) for v in values if v is not None]
    if any(v <= 0.0 for v in floats):
        return 0.0
    return float(len(floats) / sum(1.0 / v for v in floats))


def _mean_present(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def score_target_tokens(
    handler: Any,
    prompt: str,
    target: str,
) -> tuple[torch.Tensor, list[bool], list[int]]:
    """Shared teacher-forced primitive returning ``(token_log_probs, token_top1_hits, target_ids)``."""
    spaced = normalize_target_continuation(prompt, target)
    target_ids = tokenize_continuation_target(handler.tokenizer, prompt, spaced)
    prompt_ids = strip_terminal_eos(
        list(handler.tokenizer(prompt, add_special_tokens=True)["input_ids"]),
        handler.tokenizer,
    )
    device = next(handler.model.parameters()).device
    full_ids = torch.tensor([prompt_ids + target_ids[:-1]], dtype=torch.long, device=device)

    handler.model.eval()
    with torch.inference_mode():
        logits = handler.model(input_ids=full_ids, use_cache=False).logits[0]
        pos = [len(prompt_ids) - 1 + k for k in range(len(target_ids))]
        step_logits = logits[pos, :].float()
        log_probs = F.log_softmax(step_logits, dim=-1)
        tgt_t = torch.tensor(target_ids, dtype=torch.long, device=step_logits.device)
        token_lps = log_probs.gather(1, tgt_t.unsqueeze(1)).squeeze(1).cpu()
        preds = torch.argmax(step_logits, dim=-1).cpu().tolist()

    return token_lps, [p == g for p, g in zip(preds, target_ids)], target_ids


def target_log_prob_score(
    handler: Any,
    prompt: str,
    target: str,
    *,
    eval_prob_mode: str = "sum",
) -> float:
    """Compute target log-probability (``sum`` = literal Eq. 24-26, ``mean`` = kmeng01/ROME length-norm)."""
    if eval_prob_mode not in {"sum", "mean"}:
        raise ValueError(f"Unsupported eval_prob_mode: {eval_prob_mode!r}")
    token_lps, _, _ = score_target_tokens(handler, prompt, target)
    return float(token_lps.sum().item() if eval_prob_mode == "sum" else token_lps.mean().item())


def _pairwise_hit_rate(
    handler: Any,
    prompts: Sequence[str],
    preferred: str,
    dispreferred: str,
    *,
    eval_prob_mode: str,
) -> float | None:
    if not prompts:
        return None
    hits = [
        target_log_prob_score(handler, p, preferred, eval_prob_mode=eval_prob_mode)
        > target_log_prob_score(handler, p, dispreferred, eval_prob_mode=eval_prob_mode)
        for p in prompts
    ]
    return float(np.mean(hits))


def evaluate_memit_case(
    handler: Any,
    case: dict[str, Any],
    *,
    eval_prob_mode: str = "sum",
) -> dict[str, Any]:
    """Evaluate one CounterFact case on the resident edited model (App. C.2 Eqs. 24-26)."""
    req = normalize_case_to_request(case)
    lp_new = target_log_prob_score(handler, req.rendered_prompt, req.target_new, eval_prob_mode=eval_prob_mode)
    lp_true = target_log_prob_score(handler, req.rendered_prompt, req.target_true, eval_prob_mode=eval_prob_mode)
    eff_ok = bool(lp_new > lp_true)

    return {
        "eval_prob_mode": eval_prob_mode,
        "efficacy_success": eff_ok,
        "efficacy_score": float(eff_ok),
        "efficacy_log_prob_diff": float(lp_new - lp_true),
        "efficacy_prob_diff": float(math.exp(lp_new) - math.exp(lp_true)),
        "paraphrase_success": _pairwise_hit_rate(
            handler, list(case.get("paraphrase_prompts", [])), req.target_new, req.target_true, eval_prob_mode=eval_prob_mode
        ),
        "neighborhood_success": _pairwise_hit_rate(
            handler, list(case.get("neighborhood_prompts", [])), req.target_true, req.target_new, eval_prob_mode=eval_prob_mode
        ),
    }


def compute_ge_variants(generated_texts: Sequence[str]) -> dict[str, float]:
    """Return all 3 Generation Entropy variants (Eq. 27 printed vs kmeng01 half vs Table 2 x100)."""
    half_raw = float(n_gram_entropy(list(generated_texts)))
    return {
        "ge_eq27_raw": 2.0 * half_raw,
        "ge_half_raw": half_raw,
        "ge_half_x100": 100.0 * half_raw,
    }


def compute_reference_score(
    generated_texts: Sequence[str],
    reference_texts: Sequence[str],
    vectorizer: Any | None = None,
) -> float | None:
    """Compute CounterFact Reference Score (App. C.2 TF-IDF cosine similarity) when references are available."""
    if not generated_texts or not reference_texts or vectorizer is None:
        return None
    return float(tfidf_similarity(" ".join(generated_texts), " ".join(reference_texts), vectorizer))


def generate_case_continuations(
    handler: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 100,
    seed: int = 42,
) -> list[str]:
    """Deterministically generate continuations for CounterFact ``generation_prompts`` (for GE & RS)."""
    if not prompts:
        return []
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    eos_id = getattr(handler.tokenizer, "eos_token_id", 0)
    outputs: list[str] = []
    handler.model.eval()
    for idx, prompt in enumerate(prompts):
        inputs = dict(handler.tokenize_prompt(prompt))
        inputs.pop("token_type_ids", None)
        with torch.inference_mode(), torch.random.fork_rng(devices=devices, enabled=True):
            torch.manual_seed(int(seed) + idx)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed) + idx)
            gen_ids = handler.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=True,
                top_k=5,
                pad_token_id=eos_id,
            )
        outputs.append(handler.tokenizer.decode(gen_ids[0], skip_special_tokens=True))
    return outputs


def summarize_counterfact_memit(case_metrics: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """Aggregate ES, PS, NS first, then compute harmonic Editing Score S (App. C.2)."""
    es = _mean_present(case_metrics, "efficacy_success")
    ps = _mean_present(case_metrics, "paraphrase_success")
    ns = _mean_present(case_metrics, "neighborhood_success")
    return {"ES": es, "PS": ps, "NS": ns, "S": _harmonic_mean_or_zero([es, ps, ns])}


def evaluate_zsre_answer(handler: Any, prompt: str, gold_answer: str) -> dict[str, float]:
    """Compute both teacher-forced token accuracy and exact greedy match for zsRE (App. C.1)."""
    _, hits, target_ids = score_target_tokens(handler, prompt, gold_answer)
    tf_acc = float(np.mean(hits))

    prompt_ids = strip_terminal_eos(
        list(handler.tokenizer(prompt, add_special_tokens=True)["input_ids"]),
        handler.tokenizer,
    )
    device = next(handler.model.parameters()).device
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        gen_ids = handler.model.generate(
            input_ids=prompt_t,
            max_new_tokens=len(target_ids),
            do_sample=False,
            pad_token_id=getattr(handler.tokenizer, "eos_token_id", 0),
        )[0, len(prompt_ids) :].cpu().tolist()
    return {"teacher_forced_token_acc": tf_acc, "exact_greedy_match": float(gen_ids == target_ids)}


def evaluate_zsre_case(handler: Any, case: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one zsRE case: Efficacy, Paraphrase, and GOLD Specificity (App. C.1 Eqs. 21-23)."""
    req = normalize_case_to_request(case)
    eff = evaluate_zsre_answer(handler, req.rendered_prompt, req.target_new)
    para_res = [evaluate_zsre_answer(handler, p, req.target_new) for p in case.get("paraphrase_prompts", [])]

    loc_prompts = list(case.get("neighborhood_prompts", case.get("locality_prompts", [])))
    loc_answers = list(case.get("neighborhood_answers", case.get("locality_answers", [])))
    spec_res = [
        evaluate_zsre_answer(handler, p, a)
        for p, a in zip(loc_prompts, loc_answers)
        if str(a).strip()
    ]
    return {
        "efficacy_tf": eff["teacher_forced_token_acc"],
        "efficacy_exact": eff["exact_greedy_match"],
        "paraphrase_tf": float(np.mean([r["teacher_forced_token_acc"] for r in para_res])) if para_res else None,
        "paraphrase_exact": float(np.mean([r["exact_greedy_match"] for r in para_res])) if para_res else None,
        "specificity_gold_tf": float(np.mean([r["teacher_forced_token_acc"] for r in spec_res])) if spec_res else None,
        "specificity_gold_exact": float(np.mean([r["exact_greedy_match"] for r in spec_res])) if spec_res else None,
    }


def summarize_zsre_memit(case_metrics: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """Aggregate zsRE Efficacy, Paraphrase, gold Specificity, and harmonic Score (both TF and exact)."""
    eff_tf, para_tf, spec_tf = (
        _mean_present(case_metrics, "efficacy_tf"),
        _mean_present(case_metrics, "paraphrase_tf"),
        _mean_present(case_metrics, "specificity_gold_tf"),
    )
    eff_ex, para_ex, spec_ex = (
        _mean_present(case_metrics, "efficacy_exact"),
        _mean_present(case_metrics, "paraphrase_exact"),
        _mean_present(case_metrics, "specificity_gold_exact"),
    )
    return {
        "efficacy_tf": eff_tf,
        "paraphrase_tf": para_tf,
        "specificity_gold_tf": spec_tf,
        "score_tf": _harmonic_mean_or_zero([eff_tf, para_tf, spec_tf]),
        "efficacy_exact": eff_ex,
        "paraphrase_exact": para_ex,
        "specificity_gold_exact": spec_ex,
        "score_exact": _harmonic_mean_or_zero([eff_ex, para_ex, spec_ex]),
    }


def run_memit_benchmark(cfg: DictConfig) -> dict[str, Any]:
    """Entrypoint called by ``python3 -m src memit-benchmark`` — runs simultaneous batch scaling."""
    from src.common.io import write_json
    from src.common.loading import load_dataset
    from src.editing.base import check_method_prerequisites, restore_edit
    from src.editing.memit import MemitEditMethod
    from src.handlers.rome import ModelHandler

    sec = OmegaConf.select(cfg, "command.memit_benchmark", default={}) or {}
    batch_sizes = [int(u) for u in (sec.get("batch_sizes") or [1, 10, 100])]
    dataset_kind = str(sec.get("dataset") or "counterfact").strip().lower()
    if dataset_kind not in {"counterfact", "zsre"}:
        raise ValueError(f"Unsupported memit_benchmark.dataset: {dataset_kind!r}")
    eval_generation = bool(sec.get("eval_generation", False))
    conflict_mode = str(sec.get("conflict_filter_mode") or "runtime").strip().lower()
    out_dir = Path(str(sec.get("output_dir") or "analysis_out/memit_benchmark"))
    out_dir.mkdir(parents=True, exist_ok=True)

    method = MemitEditMethod()
    prereq = check_method_prerequisites(method, "memit", cfg)
    if not prereq.ok:
        raise RuntimeError(f"MEMIT benchmark prerequisites not met ({prereq.model}): {prereq.detail}")

    memit_cfg = method.resolve_config(cfg)
    eval_prob_mode = str(sec.get("eval_prob_mode") or memit_cfg.eval_prob_mode).strip().lower()
    seed = int(sec.get("seed") if sec.get("seed") is not None else memit_cfg.seed)

    raw_dataset = [dict(row) for row in load_dataset(cfg)]
    if dataset_kind == "zsre":
        has_zsre_answers = any(
            row.get("neighborhood_answers") or row.get("locality_answers") for row in raw_dataset[:10]
        )
        if not has_zsre_answers:
            raise ValueError(
                "dataset='zsre' requires zsRE records with gold locality answers ('neighborhood_answers' or "
                "'locality_answers'); refusing to score CounterFact records as zsRE."
            )

    # Filter conflicts BEFORE constructing batches so dropped cases are never evaluated.
    if conflict_mode == "published_mcf":
        filtered = filter_published_mcf_singletons(raw_dataset)
    else:
        filtered = filter_conflicts(
            raw_dataset,
            conflict_policy=memit_cfg.conflict_policy,
            duplicate_policy=memit_cfg.duplicate_policy,
        )
    clean_cases = [req.raw_case for req in filtered.accepted]

    handler = ModelHandler(cfg)
    results_by_u: dict[str, Any] = {}
    try:
        for u in batch_sizes:
            batch_cases = clean_cases[:u]
            outcome = None
            try:
                outcome = method.apply_batch(handler, batch_cases)
                acc_idxs = outcome.metadata.get("accepted_indices")
                evaluated_cases = (
                    [batch_cases[i] for i in acc_idxs] if isinstance(acc_idxs, list) else batch_cases
                )

                if dataset_kind == "zsre":
                    per_case = [evaluate_zsre_case(handler, c) for c in evaluated_cases]
                    summary: dict[str, Any] = summarize_zsre_memit(per_case)
                else:
                    per_case = [
                        evaluate_memit_case(handler, c, eval_prob_mode=eval_prob_mode)
                        for c in evaluated_cases
                    ]
                    summary = summarize_counterfact_memit(per_case)
                    if eval_generation:
                        gen_texts: list[str] = []
                        ref_texts: list[str] = []
                        for c_idx, c in enumerate(evaluated_cases):
                            gen_texts.extend(
                                generate_case_continuations(
                                    handler, list(c.get("generation_prompts", [])), seed=seed + c_idx * 100
                                )
                            )
                            ref_texts.extend(list(c.get("attribute_prompts", [])))
                        if gen_texts:
                            summary["generation_entropy"] = compute_ge_variants(gen_texts)
                            summary["reference_score"] = compute_reference_score(gen_texts, ref_texts, vectorizer=None)

                results_by_u[str(u)] = {
                    "dataset": dataset_kind,
                    "eval_prob_mode": eval_prob_mode,
                    "requested_batch_size": int(u),
                    "effective_batch_size": int(len(evaluated_cases)),
                    "summary": summary,
                    "metadata": outcome.metadata,
                }
            finally:
                restore_edit(handler, outcome)
    finally:
        handler.remove_hooks()

    write_json(out_dir / "benchmark_summary.json", results_by_u)
    return results_by_u


__all__ = [
    "compute_ge_variants",
    "compute_reference_score",
    "evaluate_memit_case",
    "evaluate_zsre_answer",
    "evaluate_zsre_case",
    "generate_case_continuations",
    "run_memit_benchmark",
    "score_target_tokens",
    "summarize_counterfact_memit",
    "summarize_zsre_memit",
    "target_log_prob_score",
]
