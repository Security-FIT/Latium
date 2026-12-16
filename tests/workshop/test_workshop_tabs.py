"""Real Gradio rendering/streaming: cached edits keep other tabs and chat intact."""

import asyncio
from importlib import import_module
from types import SimpleNamespace

import pytest


@pytest.fixture
def ui_runtime(runtime):
    runtime["session"].handler._layer = 5
    return import_module("src.workshop.workshop_ui"), runtime


def ancestors(layout, target, path=()):
    if layout["id"] == target:
        return path
    for child in layout.get("children", []):
        found = ancestors(child, target, path + (layout["id"],))
        if found is not None:
            return found
    return None


def event_for(demo, label):
    button = next(c for c in demo.config["components"] if c["props"].get("value") == label)
    dependency = next(d for d in demo.config["dependencies"] if [button["id"], "click"] in [list(t) for t in d["targets"]])
    return demo.fns[dependency["id"]], dependency


def test_five_tabs_closed_source_panels_and_persistent_status(ui_runtime):
    ui, runtime = ui_runtime
    demo, _, _ = ui.build_workshop_ui(runtime["session"].handler)
    try:
        items = {item["id"]: item for item in demo.config["components"]}
        assert [c["props"]["label"] for c in items.values() if c["type"] == "tabitem"] == list(ui.TAB_LABELS)
        sources = [c for c in items.values() if c["type"] == "accordion" and c["props"]["label"].startswith("Zdrojový kód")]
        assert len(sources) == 5 and all(not c["props"]["open"] for c in sources)
        assert sum(c["type"] == "chatbot" for c in items.values()) == 2
        assert not any(c["props"].get("label") == "Vícekrokový scénář" for c in items.values())
        trace = [c for c in items.values() if "trace-fact-toggle" in (c["props"].get("elem_classes") or [])]
        assert len(trace) == 4 and sum(c["props"]["value"] for c in trace) == 1
        assert all(c["props"]["interactive"] for c in trace)
        plot = next(c for c in items.values() if c["props"].get("elem_id") == "trace-plot")
        assert not plot["props"]["visible"]
        assert all(not c["props"]["render_markdown"] for c in items.values() if c["type"] == "chatbot")
        assert not any(c["props"].get("label") == "Připravený příklad" for c in items.values())
        template = next(c for c in items.values() if c["props"].get("label") == "Šablona vlastního editu")
        assert template["props"]["value"] == "Vlastní fakt"
        assert len(template["props"]["choices"]) == 5
        subjects = [c for c in items.values() if c["props"].get("label") == "Co chceme editovat?"]
        assert [c["props"]["interactive"] for c in subjects] == [False, True]
        status = next(c for c in items.values() if c["props"].get("elem_id") == "workshop-operation-status")
        assert status["props"].get("max_height") is None and not status["props"].get("autoscroll", False)
        for label in ("Provést připravenou editaci", "Ověřit důsledky editu Eiffelova věž → Řím", "Najít kandidátní vrstvu"):
            fn, event = event_for(demo, label)
            assert fn.concurrency_id == "latium-model" and event["show_progress"] == "hidden"
    finally:
        demo.close()


async def drain(demo, fn, inputs):
    response = await demo.process_api(fn, inputs=inputs, session_hash="test")
    frames = [response]
    while response["is_generating"]:
        response = await demo.process_api(fn, inputs=[], iterator=response["iterator"], session_hash="test")
        frames.append(response)
    return frames


def test_actual_gradio_edit_stream_has_no_log_scores_and_does_not_repeat(ui_runtime):
    ui, runtime = ui_runtime
    runtime["probing"].generate_completion.side_effect = lambda handler, prompt, **kwargs: "Paris" if handler.weight.item() == 1 else "Rome"
    def edit(handler, fact, **kwargs):
        handler.weight.add_(2)
        kwargs["on_progress"](.5, desc="ROME · iterace 2/4")
        return SimpleNamespace(seconds=1, peak_gb=0)
    runtime["api"].apply_rome_edit.side_effect = edit
    demo, _, _ = ui.build_workshop_ui(runtime["session"].handler)
    try:
        fn, _ = event_for(demo, "Provést připravenou editaci")
        args = []
        frames = asyncio.run(drain(demo, fn, args))
        shown = str([f["data"] for f in frames])
        assert "Výsledek editace" in shown and "Rome" in shown and "operation-progress" in shown
        assert "Log-skóre" not in shown and "zneplatněn" not in shown
        asyncio.run(drain(demo, fn, args))
        assert runtime["api"].apply_rome_edit.call_count == 1
        runtime["probing"].score_target.assert_not_called()
    finally:
        demo.close()


def test_multihop_keeps_prepared_results_and_conversation(ui_runtime):
    ui, runtime = ui_runtime
    runtime["probing"].generate_completion.side_effect = lambda h, prompt, **kwargs: "Rome" if h.weight.item() != 1 else "Paris"
    def edit(handler, fact, **kwargs):
        handler.weight.add_(2)
        return SimpleNamespace(seconds=1, peak_gb=0)
    runtime["api"].apply_rome_edit.side_effect = edit
    coordinator = ui.WorkshopCoordinator(runtime["session"])
    list(coordinator.mutate("prepared"))
    coordinator.conversation = [{"role": "user", "content": "keep this"}]
    revision = coordinator.revision
    frames = list(coordinator.mutate("multihop"))
    assert not any(key.startswith("trace_") and key.endswith("_input") for frame in frames for key in frame)
    assert coordinator.revision == revision and coordinator.conversation
    assert all("prepared_rows" not in frame for frame in frames)
    assert runtime["api"].apply_rome_edit.call_count == 1


def test_failed_input_does_not_erase_previous_result(ui_runtime):
    ui, runtime = ui_runtime
    coordinator = ui.WorkshopCoordinator(runtime["session"])
    frames = list(coordinator.mutate("custom", "", "", "", "", "", ""))
    assert "nepodařila" in frames[-1]["system_status"]
    assert all("prepared_rows" not in frame for frame in frames)


def test_diagnostic_events_stream_from_shared_session(ui_runtime, monkeypatch):
    from matplotlib.figure import Figure
    ui, runtime = ui_runtime
    seen = []
    def trace(self, *args, **kwargs):
        seen.append(self.session)
        return "trace", [], Figure()
    monkeypatch.setattr(ui.DiagnosticActions, "trace_suite", trace)
    demo, _, _ = ui.build_workshop_ui(runtime["session"].handler)
    try:
        frames = list(event_for(demo, "Najít kandidátní vrstvu")[0].fn(True, False, False, False, True, 1, 1, 3, 42, True))
        assert len(frames) >= 2 and seen == [runtime["session"]]
        assert "Hotovo" in frames[-1][-1] and frames[-1][2]["visible"]
    finally:
        demo.close()


@pytest.mark.parametrize("extended", [False, True])
def test_workshop_variants_keep_their_own_lesson_order_and_controls(ui_runtime, extended):
    ui, runtime = ui_runtime
    demo, _, _ = ui.build_workshop_ui(runtime["session"].handler, extended=extended)
    try:
        items = demo.config["components"]
        tabs = [item for item in items if item["type"] == "tabitem"]
        expected = ["připravený edit", "vícekrokové otázky", "Kauzální trasování"]
        if not extended:
            expected.insert(0, expected.pop())
        for tab, topic in zip(tabs[:3], expected, strict=True):
            assert topic in tab["props"]["label"]
        labels = [item["props"].get("label") or "" for item in items]
        assert any(label.startswith("Zápis dvojice") for label in labels) == extended
        assert any("15–35 min" in str(item["props"].get("value")) for item in items) == extended
        for name in ("ROME iterace", "Režim ukázky"):
            control, = [item for item in items if item["props"].get("label") == name]
            assert (tabs[3]["id"] in ancestors(demo.config["layout"], control["id"])) == extended
    finally:
        demo.close()


@pytest.mark.parametrize("extended", [False, True])
def test_language_switch_preserves_inputs_and_template_keys(ui_runtime, extended):
    ui, runtime = ui_runtime
    demo, _, css = ui.build_workshop_ui(runtime["session"].handler, extended=extended)
    try:
        switch = next(block for block in demo.blocks.values() if block.elem_id == "workshop-english")
        assert switch.value is False
        event = next(fn for fn in demo.fns.values() if fn.inputs == [switch] and fn.fn)
        en = dict(zip(event.outputs, event.fn(True), strict=True))
        cs = dict(zip(event.outputs, event.fn(False), strict=True))
        assert any(props.get("label") == "Eiffel Tower · Paris" for props in en.values())
        assert any("**Target answer:** William Shakespeare" in props.get("value", "") for props in en.values())
        assert any(props.get("value") == "Prepare model" for props in en.values())
        assert any("90–110 min" in props.get("value", "") for props in en.values()) == extended
        for block, props in en.items():
            if isinstance(block, (ui.gr.Textbox, ui.gr.Checkbox, ui.gr.Dropdown, ui.gr.Slider, ui.gr.Chatbot)):
                assert "value" not in props
            if "choices" in props:
                assert [key for _, key in props["choices"]] == [key for _, key in cs[block]["choices"]]
            if "label" in props:
                assert cs[block]["label"] == block.label
        assert "#trace-facts .trace-fact-card" in css
    finally:
        demo.close()
