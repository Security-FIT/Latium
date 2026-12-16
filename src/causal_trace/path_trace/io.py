"""Dataset loading and atomic MEMIT profile persistence for path-dependent causal tracing."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from omegaconf import DictConfig, OmegaConf

from src.causal_trace.path_trace.settings import MemitTraceSettings
from src.common.loading import load_dataset
from src.common.model_config import canonical_model_name

# src/causal_trace/path_trace/io.py -> parents[2] is src/
MEMIT_PROFILES_DIR = Path(__file__).resolve().parents[2] / "config" / "memit" / "profiles"
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class TraceExample:
    """Single factual prompt record for causal tracing."""

    prompt_id: str
    prompt: str
    subject: str
    target: str


def _extract_target_text(raw_target: Any) -> str:
    if isinstance(raw_target, dict):
        raw_target = raw_target.get("str", raw_target.get("text", ""))
    return str(raw_target or "").strip()


def _iter_dataset_records(dataset: Any, cfg: DictConfig) -> Iterable[Any]:
    # HuggingFace DatasetDict exposes split names when iterated directly; select a split explicitly.
    if hasattr(dataset, "keys") and hasattr(dataset, "__getitem__") and not isinstance(dataset, dict):
        split_name = str(OmegaConf.select(cfg, "dataset_facts.split", default="train") or "train")
        if split_name in dataset:
            dataset = dataset[split_name]
        else:
            first_key = next(iter(dataset.keys()))
            dataset = dataset[first_key]
    if isinstance(dataset, dict):
        if "requested_rewrite" in dataset:
            return ({"requested_rewrite": row} for row in dataset["requested_rewrite"])
        split_name = str(OmegaConf.select(cfg, "dataset_facts.split", default="train") or "train")
        if split_name in dataset:
            return dataset[split_name]
        if len(dataset) == 1:
            return next(iter(dataset.values()))
    return dataset


def load_examples(cfg: DictConfig, settings: MemitTraceSettings) -> list[TraceExample]:
    """Load factual examples from an explicit JSON ``fact_file`` or CounterFact."""
    if settings.fact_file is not None:
        raw = json.loads(settings.fact_file.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"Expected JSON list in fact_file {settings.fact_file}, got {type(raw).__name__}")
        examples: list[TraceExample] = []
        for idx, row in enumerate(raw[: settings.max_dataset_examples_to_scan]):
            if not isinstance(row, dict):
                raise ValueError(f"Malformed record at index {idx} in {settings.fact_file}: expected dict")
            rewrite = row.get("requested_rewrite", row)
            subject = str(rewrite.get("subject", "")).strip()
            prompt_raw = str(rewrite.get("prompt", ""))
            if not subject or not prompt_raw:
                raise ValueError(f"Malformed record at index {idx} in {settings.fact_file}: missing subject or prompt")
            prompt = prompt_raw.format(subject) if "{}" in prompt_raw else prompt_raw
            target = _extract_target_text(rewrite.get("attribute", rewrite.get("target_true", "")))
            if not target:
                raise ValueError(f"Malformed record at index {idx} in {settings.fact_file}: missing target")
            examples.append(
                TraceExample(
                    prompt_id=str(row.get("known_id", row.get("case_id", idx))),
                    prompt=prompt,
                    subject=subject,
                    target=target,
                )
            )
        return examples

    dataset = load_dataset(cfg)
    records = _iter_dataset_records(dataset, cfg)

    examples = []
    for idx, record in enumerate(records):
        if idx >= int(settings.max_dataset_examples_to_scan):
            break
        raw = dict(record)
        rewrite = raw.get("requested_rewrite", raw)
        subject = str(rewrite.get("subject", "")).strip()
        prompt_raw = str(rewrite.get("prompt", ""))
        target = _extract_target_text(rewrite.get("target_true", rewrite.get("attribute", "")))
        if not subject or not prompt_raw or not target:
            raise ValueError(f"Malformed dataset record at index {idx}: missing subject, prompt, or target")
        prompt = prompt_raw.format(subject) if "{}" in prompt_raw else prompt_raw
        examples.append(
            TraceExample(
                prompt_id=str(raw.get("case_id", raw.get("relation_id", idx))),
                prompt=prompt,
                subject=subject,
                target=target,
            )
        )
    return examples


def resolve_model_key(cfg: DictConfig) -> str:
    """Resolve a safe, canonical Hydra model key for profile persistence."""
    choice = OmegaConf.select(cfg, "command.memit_causal_trace._model_config_key", default=None)
    if not choice:
        choice = OmegaConf.select(cfg, "hydra.runtime.choices.model", default=None)
    if choice:
        key = str(choice).strip()
    else:
        raw_name = str(cfg.model.name).strip()
        canonical = canonical_model_name(raw_name)
        key = canonical if canonical else raw_name.replace("/", "_")
    if not key or not _SAFE_KEY_RE.match(key) or key in {".", ".."}:
        raise ValueError(f"Unsafe or empty model profile key: {key!r}")
    return key


def write_memit_profile(
    model_key: str,
    model_name: str,
    layers: list[int],
    *,
    source: str = "causal_trace",
    profiles_dir: Path = MEMIT_PROFILES_DIR,
) -> Path:
    """Atomically write confirmed ``layers`` to ``src/config/memit/profiles/<model_key>.yaml``."""
    key = str(model_key).strip()
    if not key or not _SAFE_KEY_RE.match(key) or key in {".", ".."}:
        raise ValueError(f"Unsafe model_key for profile persistence: {model_key!r}")
    if not layers:
        raise ValueError("write_memit_profile requires a non-empty list of layers")

    profiles_dir.mkdir(parents=True, exist_ok=True)
    target = profiles_dir / f"{key}.yaml"
    existing: dict[str, Any] = {}
    if target.exists():
        # Preserve any Hydra interpolations in existing profile fields.
        loaded = OmegaConf.to_container(OmegaConf.load(target), resolve=False)
        if not isinstance(loaded, dict):
            raise ValueError(f"Existing MEMIT profile {target} must be a YAML mapping")
        existing_model = loaded.get("model_name")
        if existing_model and str(existing_model) != str(model_name):
            raise ValueError(
                f"Refusing to overwrite profile {target}: existing model_name={existing_model!r} != {model_name!r}"
            )
        existing = dict(loaded)

    existing["model_name"] = str(model_name)
    existing["layers"] = [int(layer) for layer in layers]
    existing["layer_source"] = str(source)
    yaml_text = OmegaConf.to_yaml(OmegaConf.create(existing))

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=profiles_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(yaml_text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return target


__all__ = ["MEMIT_PROFILES_DIR", "TraceExample", "load_examples", "resolve_model_key", "write_memit_profile"]
