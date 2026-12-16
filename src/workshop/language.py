"""Per-browser workshop language. Keep prompts, answers and callback keys intact."""

import json
import re

import gradio as gr

from .assets import ASSET_DIR


def bind_language(demo, checkbox):
    translations = json.loads((ASSET_DIR / "en.json").read_text(encoding="utf-8"))
    changes = {}
    for block in demo.blocks.values():
        original = {}
        english = {}
        for prop in ("label", "info", "placeholder"):
            text = getattr(block, prop, None)
            if isinstance(text, str) and text in translations:
                original[prop], english[prop] = text, translations[text]
        if isinstance(block, gr.Dropdown):
            choices = [(translations.get(label, label), key) for label, key in block.choices]
            if choices != block.choices:
                original["choices"], english["choices"] = block.choices, choices
        if isinstance(block, (gr.Markdown, gr.Button)) and block.value in translations:
            original["value"], english["value"] = block.value, translations[block.value]
        if isinstance(block, gr.HTML) and ('class="demo-hero"' in block.value or 'class="workshop-intro"' in block.value):
            def translate(match):
                text = match.group().strip()
                return translations.get(text, match.group())

            original["value"] = block.value
            english["value"] = re.sub(r"(?<=>)[^<>]+(?=<)", translate, block.value)
        if original:
            changes[block] = (original, english)

    def toggle(enabled):
        return [gr.update(**props[enabled]) for props in changes.values()]

    checkbox.input(toggle, inputs=checkbox, outputs=list(changes), queue=False, show_progress="hidden")
    script = (ASSET_DIR / "output-language.js").read_text(encoding="utf-8")
    outputs = (ASSET_DIR / "output-en.json").read_text(encoding="utf-8")
    checkbox.input(None, inputs=checkbox, js=script.replace("OUTPUT_TRANSLATIONS", outputs), queue=False)
