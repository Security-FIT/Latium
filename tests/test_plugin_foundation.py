"""Tests for the minimal method-agnostic plugin foundation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.editing.base import (
    EditOutcome,
    PrerequisiteReport,
    check_method_prerequisites,
    modified_weight_layers,
    restore_edit,
)
from src.structural.analysis.common import case_target_layers, result_case, run_case_analysis, summary
from src.structural.analysis.registry import ANALYSES
from src.structural.analysis.runtime import AnalysisContext
from src.structural.analysis.studies import analyze_matrix_anomaly
from src.structural.capture.artifacts import capture_case
from src.structural.capture.producers import CaptureContext


def test_restore_edit_prefers_restore_fn_and_clears_hooks() -> None:
    events: list[str] = []
    handler = SimpleNamespace(remove_hooks=lambda: events.append("hooks"))
    outcome = EditOutcome(
        restorations={"unused": "never-touched"},
        restore_fn=lambda: events.append("custom_restore"),
    )

    restore_edit(handler, outcome)

    assert events == ["hooks", "custom_restore"]


def test_check_method_prerequisites_defaults_ok_for_plain_methods() -> None:
    plain_method = SimpleNamespace(apply=lambda *args: EditOutcome(), evaluate=lambda *args: {})
    model_cfg = SimpleNamespace(name="toy-model", layer=2)

    report = check_method_prerequisites(plain_method, "ft", model_cfg)
    assert report == PrerequisiteReport(ok=True, method="ft", model="toy-model")

    failing_method = SimpleNamespace(
        validate_prerequisites=lambda cfg: PrerequisiteReport(
            ok=False,
            method="memit",
            model=cfg.name,
            detail="missing mom2",
        )
    )
    failed = check_method_prerequisites(failing_method, "memit", model_cfg)
    assert failed.ok is False
    assert failed.detail == "missing mom2"


def test_capture_context_baseline_flag_distinguishes_hook_only_edits() -> None:
    kwargs = dict(
        proj_weights={},
        fc_weights=None,
        attention_weights={},
        probe_vector=None,
        token_predictor=None,
        changed_weights={},
        options={},
    )
    assert CaptureContext(**kwargs).is_baseline is True
    assert CaptureContext(**kwargs, baseline=True).is_baseline is True
    assert CaptureContext(**kwargs, baseline=False).is_baseline is False


def test_per_case_target_layers_prevents_cross_case_false_hits() -> None:
    execution = {
        "cases": [
            {"case_id": "c1", "status": "complete", "edit": {"modified_weights": {"proj": [3]}}},
            {"case_id": "c2", "status": "complete", "edit": {"modified_weights": {"proj": [7]}}},
            {"case_id": "c3", "status": "complete", "edit": {"modified_weights": {"proj": [3, 4, 5]}}},
            {"case_id": "c4", "status": "complete", "edit": {"modified_weights": {"proj": None}}},
        ],
        "summary": {"target_layer": None, "target_layers": [3, 4, 5, 7]},
    }
    captures = {
        "matrix-features": [
            {"case_id": "c1", "status": "complete", "data": {"pred": 7}},
            {"case_id": "c2", "status": "complete", "data": {"pred": 7}},
            {"case_id": "c3", "status": "complete", "data": {"pred": 4}},
            {"case_id": "c4", "status": "complete", "data": {"pred": 4}},
        ]
    }
    context = AnalysisContext(
        run_root=Path("."),
        model="toy",
        plan_id="p1",
        edit_method="multi",
        target_layer=None,
        target_layers=(3, 4, 5, 7),
        execution=execution,
        captures=captures,
        config={},
    )

    out = run_case_analysis(
        context,
        "matrix-features",
        lambda data, _: {"anomalous_layer": data["pred"]},
    )
    by_id = {case["case_id"]: case["accuracy"] for case in out["cases"]}

    # c1 edited layer 3 only: predicting layer 7 must NOT be a hit even though c2 edited layer 7.
    assert by_id["c1"]["target_layers"] == [3]
    assert by_id["c1"]["correct"] is False
    assert by_id["c1"]["hit_in_target_layers"] is False

    # c2 edited layer 7 only: exact hit.
    assert by_id["c2"]["correct"] is True
    assert by_id["c2"]["hit_in_target_layers"] is True

    # c3 edited [3, 4, 5]: single-layer exact is None, multi-layer hit is True.
    assert by_id["c3"]["target_layer"] is None
    assert by_id["c3"]["target_layers"] == [3, 4, 5]
    assert by_id["c3"]["correct"] is None
    assert by_id["c3"]["hit_in_target_layers"] is True

    # c4 edited all layers (None): must NOT grant a free localization hit.
    assert by_id["c4"]["target_layers"] == []
    assert by_id["c4"]["correct"] is None
    assert by_id["c4"]["hit_in_target_layers"] is None

    assert out["summary"]["cases_evaluated"] == 2
    assert out["summary"]["correct"] == 1
    assert out["summary"]["cases_evaluated_any_target"] == 3
    assert out["summary"]["hits_in_target_layers"] == 2


def test_legacy_case_target_layers_falls_back_to_summary_target_layer() -> None:
    target_layer, target_layers, all_layers = case_target_layers(
        {"case_id": "old", "status": "complete", "edit": {"method": "rome", "success": True}},
        fallback_target_layer=5,
        fallback_target_layers=(),
    )
    assert (target_layer, target_layers, all_layers) == (5, (5,), False)
    case = result_case("old", {"anomalous_layer": 5}, target_layer, target_layers=target_layers)
    assert case["accuracy"]["correct"] is True
    assert case["accuracy"]["hit_in_target_layers"] is True
    assert summary([case])["hit_rate_in_target_layers"] == 1.0
    assert modified_weight_layers({"proj": (5, 3), "attention": (5,)}) == ((3, 5), False)


def test_explicit_empty_modified_weights_does_not_inherit_summary_target() -> None:
    target_layer, target_layers, all_layers = case_target_layers(
        {"case_id": "hook_only", "status": "complete", "edit": {"modified_weights": {}}},
        fallback_target_layer=7,
        fallback_target_layers=(7,),
    )
    assert (target_layer, target_layers, all_layers) == (None, (), False)
    case = result_case("hook_only", {"anomalous_layer": 7}, target_layer, target_layers=target_layers)
    assert case["accuracy"]["correct"] is None
    assert case["accuracy"]["hit_in_target_layers"] is None


def test_capture_case_marks_unobservable_weight_edits_unavailable() -> None:
    hook_only_ctx = CaptureContext(
        proj_weights={},
        fc_weights=None,
        attention_weights={},
        probe_vector=None,
        token_predictor=None,
        changed_weights={},
        options={},
        baseline=False,
    )
    gram_empty = capture_case("gram-localization", hook_only_ctx, case_id="c1")
    assert gram_empty["status"] == "unavailable"

    attn_only_ctx = CaptureContext(
        proj_weights={},
        fc_weights=None,
        attention_weights={},
        probe_vector=None,
        token_predictor=None,
        changed_weights={"attention": (3,)},
        options={},
        baseline=False,
    )
    gram_attn_only = capture_case("gram-localization", attn_only_ctx, case_id="c2")
    assert gram_attn_only["status"] == "unavailable"


def test_restore_edit_runs_restore_even_if_remove_hooks_raises() -> None:
    events: list[str] = []

    def bad_hooks() -> None:
        events.append("hooks")
        raise RuntimeError("hook cleanup failed")

    handler = SimpleNamespace(remove_hooks=bad_hooks)
    outcome = EditOutcome(restore_fn=lambda: events.append("restored"))

    try:
        restore_edit(handler, outcome)
        raise AssertionError("expected hook cleanup error")
    except RuntimeError as exc:
        assert str(exc) == "hook cleanup failed"
    assert events == ["hooks", "restored"]

    events.clear()

    def bad_restore() -> None:
        events.append("restore_failed")
        raise ValueError("weight restore failed")

    try:
        restore_edit(handler, EditOutcome(restore_fn=bad_restore))
        raise AssertionError("expected restore error")
    except ValueError as exc:
        assert str(exc) == "weight restore failed"
        assert isinstance(exc.__cause__, RuntimeError)
    assert events == ["hooks", "restore_failed"]


def test_analysis_marks_unchanged_weight_family_unavailable() -> None:
    execution = {
        "cases": [
            {"case_id": "attn_only", "status": "complete", "edit": {"modified_weights": {"attention": [3]}}},
        ],
        "summary": {"target_layer": 3, "target_layers": [3]},
    }
    captures = {
        "matrix-anomaly-features": [
            {"case_id": "attn_only", "status": "complete", "data": {"pred": 3}},
        ]
    }
    proj_context = AnalysisContext(
        run_root=Path("."),
        model="toy",
        plan_id="p1",
        edit_method="attn-edit",
        target_layer=3,
        target_layers=(3,),
        observed_weight_families=("fc", "proj"),
        execution=execution,
        captures=captures,
        config={},
    )
    called = []
    out = run_case_analysis(
        proj_context,
        "matrix-anomaly-features",
        lambda data, _: called.append(data) or {"anomalous_layer": data["pred"]},
    )
    assert called == []
    assert out["cases"][0]["status"] == "unavailable"
    assert out["summary"]["cases_evaluated"] == 0
    assert out["summary"]["cases_evaluated_any_target"] == 0

    # Cross-family context that DOES observe attention still evaluates against layer 3.
    attn_context = AnalysisContext(
        run_root=Path("."),
        model="toy",
        plan_id="p1",
        edit_method="attn-edit",
        target_layer=3,
        target_layers=(3,),
        observed_weight_families=("attention", "fc", "proj"),
        execution=execution,
        captures=captures,
        config={},
    )
    out_attn = run_case_analysis(
        attn_context,
        "matrix-anomaly-features",
        lambda data, _: {"anomalous_layer": data["pred"]},
    )
    assert out_attn["cases"][0]["status"] == "complete"
    assert out_attn["cases"][0]["accuracy"]["correct"] is True
    assert out_attn["cases"][0]["accuracy"]["hit_in_target_layers"] is True


def test_matrix_anomaly_marks_fc_only_edit_unavailable() -> None:
    assert ANALYSES.get("matrix-anomaly").weight_families == ("proj",)
    assert ANALYSES.get("spectral").weight_families == ("proj", "fc")
    assert ANALYSES.get("attention").weight_families == ("proj", "attention")

    execution = {
        "cases": [
            {"case_id": "fc_only", "status": "complete", "edit": {"modified_weights": {"fc": [3]}}},
        ],
        "summary": {"target_layer": 3, "target_layers": [3]},
    }
    captures = {
        "matrix-anomaly-features": [
            {
                "case_id": "fc_only",
                "status": "complete",
                "data": {
                    "families": {
                        "proj": {
                            "0": {"row_entropy": 1.0},
                            "1": {"row_entropy": 1.0},
                            "2": {"row_entropy": 1.0},
                            "3": {"row_entropy": 9.0},
                        },
                        "fc": {
                            "3": {"row_entropy": 5.0},
                        },
                    }
                },
            }
        ]
    }
    for families in (ANALYSES.get("matrix-anomaly").weight_families, ()):
        context = AnalysisContext(
            run_root=Path("."),
            model="toy",
            plan_id="p1",
            edit_method="fc-edit",
            target_layer=3,
            target_layers=(3,),
            observed_weight_families=families,
            execution=execution,
            captures=captures,
            config={},
        )
        out = analyze_matrix_anomaly(context)
        assert out["cases"][0]["status"] == "unavailable"
        assert out["summary"]["cases_evaluated"] == 0
        assert out["summary"]["cases_evaluated_any_target"] == 0
