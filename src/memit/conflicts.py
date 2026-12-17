"""Conflict filtering (MEMIT Eq. 5), published MCF singleton filtering, and key-collision diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from string import Formatter
from typing import Any, Sequence


@dataclass(frozen=True)
class NormalizedEditRequest:
    """Canonical representation of one MEMIT edit request (s_i, r_i, o_i)."""

    case_id: str
    prompt_template: str      # Template with exactly one "{}" marking the subject position
    subject: str              # Non-empty subject string s_i
    target_new: str           # New target object o_i (space-normalized for continuation)
    target_true: str          # Original ground-truth object o_i^c (used for evaluation)
    relation_id: str | None   # Optional CounterFact relation_id (e.g. "P364")
    raw_case: dict[str, Any]  # Original input case dict preserved for downstream evaluation

    @property
    def rendered_prompt(self) -> str:
        """Full prompt string with ``subject`` substituted into ``prompt_template``."""
        return self.prompt_template.format(self.subject).strip()

    @property
    def relation_key(self) -> tuple[str, str]:
        """Logical (s, r) identity; falls back to rendered prompt when relation_id is absent."""
        return (self.subject, self.relation_id if self.relation_id is not None else self.rendered_prompt)


@dataclass(frozen=True)
class ConflictFilterReport:
    """Accepted edit requests plus complete audit trail of dropped/conflicting records."""

    accepted: list[NormalizedEditRequest]
    accepted_indices: list[int]
    dropped_conflict_case_ids: list[str]
    dropped_duplicate_case_ids: list[str]
    rendered_prompt_conflict_case_ids: list[str]
    same_subject_multi_relation_count: int


def normalize_target_continuation(prompt: str, target: str) -> str:
    """Add one leading space to ``target`` unless ``prompt`` already ends with a space.

    "Rome" and " Rome" are different tokens in most tokenizers, so edit optimization
    and evaluation must use the exact same spacing.
    """
    clean = str(target).strip()
    if not clean:
        raise ValueError("Empty target string")
    return clean if str(prompt).endswith(" ") else f" {clean}"


def normalize_case_to_request(case: dict[str, Any], index: int = 0) -> NormalizedEditRequest:
    """Normalize a Latium structural/CounterFact case dict into ``NormalizedEditRequest``."""
    case_id = str(case.get("case_id", index))

    # Support both Latium structural format (fact_tuple) and raw CounterFact/zsRE dicts.
    if case.get("fact_tuple") is not None:
        prompt_tpl, subject, target_new, target_true = case["fact_tuple"]
    else:
        rw = case.get("requested_rewrite", case)
        prompt_tpl, subject = rw["prompt"], rw["subject"]
        tn, tt = rw.get("target_new", ""), rw.get("target_true", "")
        target_new = tn.get("str", "") if isinstance(tn, dict) else tn
        target_true = tt.get("str", "") if isinstance(tt, dict) else tt

    prompt_tpl = str(prompt_tpl)
    subject = str(subject).strip()
    if not subject:
        raise ValueError(f"Empty subject for case_id={case_id}")

    # Replace only the first subject occurrence when "{}" is absent (avoids EasyEdit's global .replace()).
    if "{}" not in prompt_tpl:
        if subject not in prompt_tpl:
            raise ValueError(f"Subject {subject!r} not found in prompt {prompt_tpl!r} (case_id={case_id})")
        prompt_tpl = prompt_tpl.replace(subject, "{}", 1)

    fields = [name for _, name, _, _ in Formatter().parse(prompt_tpl) if name is not None]
    if fields != [""]:
        raise ValueError(f"Expected one unnamed '{{}}' placeholder in {prompt_tpl!r} (case_id={case_id})")

    target_new_spaced = normalize_target_continuation(prompt_tpl.format(subject), str(target_new))
    rel_id = case.get("relation_id") or (
        case["requested_rewrite"].get("relation_id") if isinstance(case.get("requested_rewrite"), dict) else None
    )
    return NormalizedEditRequest(
        case_id=case_id,
        prompt_template=prompt_tpl,
        subject=subject,
        target_new=target_new_spaced,
        target_true=str(target_true).strip(),
        relation_id=None if rel_id in (None, "") else str(rel_id),
        raw_case=case,
    )


def _filter_normalized(
    indexed_reqs: Sequence[tuple[int, NormalizedEditRequest]],
    *,
    conflict_policy: str,
    duplicate_policy: str,
) -> ConflictFilterReport:
    if conflict_policy not in {"drop", "error"}:
        raise ValueError(f"Unsupported conflict_policy: {conflict_policy!r}")
    if duplicate_policy not in {"dedup", "keep"}:
        raise ValueError(f"Unsupported duplicate_policy: {duplicate_policy!r}")

    # Track targets by BOTH (subject, relation_id) and exact rendered prompt (catches e.g. MCF 7228 vs 7348).
    seen_rel: dict[tuple[str, str], str] = {}
    seen_prompt: dict[str, str] = {}

    accepted: list[NormalizedEditRequest] = []
    accepted_indices: list[int] = []
    dropped_conflicts: list[str] = []
    dropped_duplicates: list[str] = []
    prompt_conflicts: list[str] = []

    for orig_idx, req in indexed_reqs:
        rel_key, rendered, target = req.relation_key, req.rendered_prompt, req.target_new.strip()
        prev_rel, prev_prompt = seen_rel.get(rel_key), seen_prompt.get(rendered)

        rel_clash = prev_rel is not None and prev_rel != target
        prompt_clash = prev_prompt is not None and prev_prompt != target
        if rel_clash or prompt_clash:
            if conflict_policy == "error":
                raise ValueError(f"MEMIT Eq. (5) conflict on {rendered!r}: {prev_rel or prev_prompt!r} vs {target!r}")
            if prompt_clash and not rel_clash:
                prompt_conflicts.append(req.case_id)
            dropped_conflicts.append(req.case_id)
            continue

        if (prev_rel is not None or prev_prompt is not None) and duplicate_policy == "dedup":
            dropped_duplicates.append(req.case_id)
            continue

        seen_rel[rel_key] = target
        seen_prompt[rendered] = target
        accepted.append(req)
        accepted_indices.append(orig_idx)

    # Diagnostic: count subjects edited across > 1 DISTINCT relations (share keys under subject_only Eq. 19).
    rels_by_subject: dict[str, set[str]] = defaultdict(set)
    for req in accepted:
        rels_by_subject[req.subject].add(req.relation_key[1])

    return ConflictFilterReport(
        accepted=accepted,
        accepted_indices=accepted_indices,
        dropped_conflict_case_ids=dropped_conflicts,
        dropped_duplicate_case_ids=dropped_duplicates,
        rendered_prompt_conflict_case_ids=prompt_conflicts,
        same_subject_multi_relation_count=sum(len(r) > 1 for r in rels_by_subject.values()),
    )


def filter_conflicts(
    cases: Sequence[dict[str, Any]],
    *,
    conflict_policy: str = "drop",
    duplicate_policy: str = "dedup",
) -> ConflictFilterReport:
    """Enforce MEMIT Eq. (5) on both ``(subject, relation_id)`` and rendered prompts."""
    indexed = [(idx, normalize_case_to_request(case, idx)) for idx, case in enumerate(cases)]
    return _filter_normalized(indexed, conflict_policy=conflict_policy, duplicate_policy=duplicate_policy)


def filter_published_mcf_singletons(
    cases: Sequence[dict[str, Any]],
    *,
    clean_rendered_prompt_clashes: bool = True,
) -> ConflictFilterReport:
    """Reproduce published MultiCounterFact filtering (21,919 -> 20,877) in a single normalization pass.

    Drops the ENTIRE group of any ``(subject, relation_id)`` occurring more than once.
    When ``clean_rendered_prompt_clashes=True`` (default), also drops remaining cross-relation
    rendered-prompt contradictions (such as MCF 7228 vs. 7348).
    """
    indexed = [(idx, normalize_case_to_request(case, idx)) for idx, case in enumerate(cases)]
    counts = Counter(req.relation_key for _, req in indexed)

    singletons = [(idx, req) for idx, req in indexed if counts[req.relation_key] == 1]
    dropped_groups = [req.case_id for _, req in indexed if counts[req.relation_key] > 1]

    if not clean_rendered_prompt_clashes:
        rels_by_subject: dict[str, set[str]] = defaultdict(set)
        for _, req in singletons:
            rels_by_subject[req.subject].add(req.relation_key[1])
        return ConflictFilterReport(
            accepted=[req for _, req in singletons],
            accepted_indices=[idx for idx, _ in singletons],
            dropped_conflict_case_ids=dropped_groups,
            dropped_duplicate_case_ids=[],
            rendered_prompt_conflict_case_ids=[],
            same_subject_multi_relation_count=sum(len(r) > 1 for r in rels_by_subject.values()),
        )

    inner = _filter_normalized(singletons, conflict_policy="drop", duplicate_policy="dedup")
    return ConflictFilterReport(
        accepted=inner.accepted,
        accepted_indices=inner.accepted_indices,
        dropped_conflict_case_ids=dropped_groups + inner.dropped_conflict_case_ids,
        dropped_duplicate_case_ids=inner.dropped_duplicate_case_ids,
        rendered_prompt_conflict_case_ids=inner.rendered_prompt_conflict_case_ids,
        same_subject_multi_relation_count=inner.same_subject_multi_relation_count,
    )


__all__ = [
    "ConflictFilterReport",
    "NormalizedEditRequest",
    "filter_conflicts",
    "filter_published_mcf_singletons",
    "normalize_case_to_request",
    "normalize_target_continuation",
]
