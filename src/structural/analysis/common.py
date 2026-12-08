"""
:copyright: 2025 Jakub Res
:license: MIT
:author: Matej Olexa <olexa.matej@gmail.com>
:author: Jakub Res <iresj@fit.vut.cz>
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from src.editing.base import modified_weight_layers
from src.structural.analysis.runtime import AnalysisContext, AnalysisUnavailableError
from src.structural.capture.registry import CAPTURES


EPS = 1e-10


def map_cases(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(case.get("case_id")): case for case in cases if isinstance(case, dict) and case.get("case_id") is not None
    }


def execution_cases(context: AnalysisContext) -> dict[str, dict[str, Any]]:
    return map_cases(list(context.execution.get("cases", [])))


def capture_cases(
    context: AnalysisContext,
    capture_name: str,
) -> dict[str, dict[str, Any]]:
    return map_cases(context.captures.get(capture_name, []))


def eligible(
    execution_case: Optional[dict[str, Any]],
    capture_case: Optional[dict[str, Any]],
) -> bool:
    if not execution_case or not capture_case:
        return False
    if execution_case.get("status") != "complete":
        return False
    if capture_case.get("status", "complete") != "complete":
        return False
    return True


def required_capture_cases(
    context: AnalysisContext,
    execution_case: Optional[dict[str, Any]],
    case_id: str,
    capture_names: tuple[str, ...],
) -> tuple[Optional[dict[str, dict[str, Any]]], Optional[str]]:
    resolved: dict[str, dict[str, Any]] = {}
    for capture_name in capture_names:
        capture_case = capture_cases(context, capture_name).get(case_id)
        if not eligible(execution_case, capture_case):
            detail = capture_case.get("error") if capture_case else f"{capture_name} capture is missing"
            return None, str(detail or f"{capture_name} capture is unavailable")
        resolved[capture_name] = capture_case
    return resolved, None


def observed_families_for(
    context: AnalysisContext,
    capture_names: Sequence[str] = (),
    *,
    weight_families: Sequence[str] = (),
) -> tuple[str, ...]:
    """Return weight families evaluated by an analysis context."""
    if context.observed_weight_families:
        return tuple(context.observed_weight_families)
    if weight_families:
        return tuple(sorted(weight_families))
    families: set[str] = set()
    for capture_name in capture_names:
        try:
            spec = CAPTURES.get(capture_name)
        except KeyError:
            continue
        families.update(spec.weight_families)
    return tuple(sorted(families))


def unobservable_edit_reason(
    context: AnalysisContext,
    execution_case: Optional[dict[str, Any]],
    capture_names: Sequence[str] = (),
    *,
    weight_families: Sequence[str] = (),
) -> Optional[str]:
    """Return an unavailability reason if an edited case did not modify any observed weight family."""
    if context.edit_method is None or not isinstance(execution_case, dict):
        return None
    edit = execution_case.get("edit")
    if not isinstance(edit, dict) or "modified_weights" not in edit:
        return None
    families = observed_families_for(context, capture_names, weight_families=weight_families)
    if not families:
        return None
    raw_modified = edit["modified_weights"]
    if not isinstance(raw_modified, dict) or not raw_modified:
        return "edit did not modify weight families evaluated by this analysis"
    has_observed_change = any(
        family in raw_modified
        and (raw_modified[family] is None or len(raw_modified[family]) > 0)
        for family in families
    )
    if not has_observed_change:
        return "edit did not modify weight families evaluated by this analysis"
    return None


def case_target_layers(
    execution_case: Optional[dict[str, Any]],
    fallback_target_layer: Optional[int],
    fallback_target_layers: Sequence[int] = (),
    *,
    families: Sequence[str] = (),
) -> tuple[Optional[int], tuple[int, ...], bool]:
    """Resolve per-case ground-truth target layers; fall back only for legacy artifacts."""
    edit = execution_case.get("edit") if isinstance(execution_case, dict) else None
    if isinstance(edit, dict) and "modified_weights" in edit:
        raw_modified = edit["modified_weights"]
        if not isinstance(raw_modified, dict) or not raw_modified:
            return None, (), False
        filtered = (
            {family: raw_modified[family] for family in families if family in raw_modified}
            if families
            else raw_modified
        )
        if not filtered:
            return None, (), False
        layers, modified_all = modified_weight_layers(filtered)
        if modified_all:
            return None, (), True
        if layers:
            return (layers[0] if len(layers) == 1 else None), layers, False
        return None, (), False
    if fallback_target_layers:
        resolved = tuple(sorted({int(layer) for layer in fallback_target_layers}))
        return (resolved[0] if len(resolved) == 1 else None), resolved, False
    if fallback_target_layer is not None:
        layer = int(fallback_target_layer)
        return layer, (layer,), False
    return None, (), False


def result_case(
    case_id: str,
    data: dict[str, Any],
    target_layer: Optional[int],
    *,
    target_layers: Sequence[int] = (),
    all_layers: bool = False,
) -> dict[str, Any]:
    detected = data.get("anomalous_layer")
    effective_targets = (
        ()
        if all_layers
        else (
            tuple(sorted({int(layer) for layer in target_layers}))
            if target_layers
            else ((int(target_layer),) if target_layer is not None else ())
        )
    )
    return {
        "case_id": case_id,
        "status": "complete",
        "data": data,
        "error": None,
        "accuracy": {
            "target_layer": target_layer,
            "target_layers": list(effective_targets),
            "detected_layer": detected,
            "correct": (bool(detected == target_layer) if target_layer is not None and detected is not None else None),
            "hit_in_target_layers": (
                bool(int(detected) in effective_targets)
                if effective_targets and detected is not None
                else None
            ),
        },
    }


def summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [case for case in cases if case.get("status") == "complete"]
    unavailable = [case for case in cases if case.get("status") == "unavailable"]
    errors = [case for case in cases if case.get("status") == "error"]
    evaluated = [case for case in complete if case.get("accuracy", {}).get("correct") is not None]
    correct = sum(bool(case["accuracy"]["correct"]) for case in evaluated)
    evaluated_any = [case for case in complete if case.get("accuracy", {}).get("hit_in_target_layers") is not None]
    hits_any = sum(bool(case["accuracy"]["hit_in_target_layers"]) for case in evaluated_any)
    return {
        "cases_total": len(cases),
        "cases_complete": len(complete),
        "cases_unavailable": len(unavailable),
        "cases_error": len(errors),
        "cases_evaluated": len(evaluated),
        "correct": correct,
        "accuracy": correct / len(evaluated) if evaluated else 0.0,
        "cases_evaluated_any_target": len(evaluated_any),
        "hits_in_target_layers": hits_any,
        "hit_rate_in_target_layers": hits_any / len(evaluated_any) if evaluated_any else 0.0,
    }


def run_case_analysis(
    context: AnalysisContext,
    capture_name: str,
    analyze: Callable[[dict[str, Any], str], dict[str, Any]],
    *,
    weight_families: Sequence[str] = (),
) -> dict[str, Any]:
    execution = execution_cases(context)
    captures = capture_cases(context, capture_name)
    families = observed_families_for(context, (capture_name,), weight_families=weight_families)
    cases: list[dict[str, Any]] = []
    for case_id, execution_case in execution.items():
        capture_case = captures.get(case_id)
        if not eligible(execution_case, capture_case):
            cases.append(
                {
                    "case_id": case_id,
                    "status": "unavailable",
                    "data": {},
                    "error": "edit or capture unavailable",
                }
            )
            continue
        unobservable = unobservable_edit_reason(
            context,
            execution_case,
            (capture_name,),
            weight_families=weight_families,
        )
        if unobservable is not None:
            cases.append(
                {
                    "case_id": case_id,
                    "status": "unavailable",
                    "data": {},
                    "error": unobservable,
                }
            )
            continue
        try:
            data = analyze(dict(capture_case.get("data", {})), case_id)
            case_target, case_targets, all_layers = case_target_layers(
                execution_case,
                context.target_layer,
                context.target_layers,
                families=families,
            )
            cases.append(
                result_case(
                    case_id,
                    data,
                    case_target,
                    target_layers=case_targets,
                    all_layers=all_layers,
                )
            )
        except AnalysisUnavailableError as exc:
            cases.append(
                {
                    "case_id": case_id,
                    "status": "unavailable",
                    "data": {},
                    "error": str(exc),
                }
            )
        except Exception as exc:
            cases.append(
                {
                    "case_id": case_id,
                    "status": "error",
                    "data": {},
                    "error": str(exc),
                }
            )
    return {"cases": cases, "summary": summary(cases)}


def matrix_families(data: dict[str, Any]) -> dict[str, dict[str, dict[str, float]]]:
    value = data.get("families")
    return value if isinstance(value, dict) else {}


def require_matrix_features(
    data: dict[str, Any],
    required_features: tuple[str, ...],
    *,
    family: str = "proj",
) -> dict[str, dict[str, float]]:
    families = matrix_families(data)
    profiles = families.get(family, {})
    if not profiles:
        raise AnalysisUnavailableError(f"matrix-features capture has no {family} profiles")
    available = set(data.get("features", ()))
    if not available:
        available = {name for profile in profiles.values() if isinstance(profile, dict) for name in profile}
    missing = [feature for feature in required_features if feature not in available]
    if missing:
        raise AnalysisUnavailableError(
            "matrix-features capture is missing required features "
            f"{', '.join(missing)}; recapture with a compatible feature_set is required"
        )
    incomplete_layers = [
        str(layer)
        for layer, profile in profiles.items()
        if not isinstance(profile, dict) or any(feature not in profile for feature in required_features)
    ]
    if incomplete_layers:
        preview = ", ".join(incomplete_layers[:8])
        suffix = "..." if len(incomplete_layers) > 8 else ""
        raise AnalysisUnavailableError(
            f"matrix-features capture is missing required features on layers {preview}{suffix}; recapture is required"
        )
    return profiles


def feature_z_scores(
    profiles: dict[str, dict[str, float]],
    names: tuple[str, ...],
) -> tuple[list[int], np.ndarray, dict[str, np.ndarray]]:
    layers = sorted((int(layer) for layer in profiles), key=int)
    arrays: dict[str, np.ndarray] = {}
    for name in names:
        values = np.array(
            [float(profiles[str(layer)].get(name, 0.0)) for layer in layers],
            dtype=np.float64,
        )
        arrays[name] = np.abs((values - values.mean()) / (values.std() + EPS))
    combined = np.mean(np.stack(list(arrays.values())), axis=0)
    return layers, combined, arrays
