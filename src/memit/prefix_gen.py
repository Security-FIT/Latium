"""Context-prefix string generation and keyed in-process caching for MEMIT (zero ROME imports)."""

from __future__ import annotations

from typing import Any

import torch

# Curated deterministic prefixes for static mode / CPU tests (always ASCII, no braces).
STATIC_PREFIX_POOL: tuple[str, ...] = (
    "In recent years,",
    "According to public records,",
    "During the lecture, someone noted that",
    "Historians often recall that",
    "As widely documented,",
    "In an interview, it was mentioned that",
    "Among modern references,",
    "For many readers, it is known that",
    "At the conference, speakers observed that",
    "From early biographies, we learn that",
    "In the archive, an entry states that",
    "Over the past decade,",
)

_SEED_STARTERS: tuple[str, ...] = ("The", "Therefore", "Because", "I", "You")
_PREFIX_CACHE: dict[tuple[Any, ...], tuple[str, ...]] = {}


def clear_prefix_cache() -> None:
    _PREFIX_CACHE.clear()


def _sanitize_prefix(text: str) -> str:
    cleaned = " ".join(str(text).replace("{", " ").replace("}", " ").split()).strip()
    if not cleaned:
        return "{}"
    if cleaned[-1] not in ".!?,;:":
        cleaned = f"{cleaned}."
    return f"{cleaned} {{}}"


def _seeded_generate(model: Any, inputs: dict[str, Any], gen_kwargs: dict[str, Any], *, seed: int) -> torch.Tensor:
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []

    def _run(extra: dict[str, Any]) -> torch.Tensor:
        with torch.inference_mode(), torch.random.fork_rng(devices=devices, enabled=True):
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            return model.generate(**inputs, **gen_kwargs, **extra)

    try:
        return _run({})
    except (TypeError, ValueError):
        # Hybrid architectures (e.g. Qwen3.5 / Granite) may reject default KV-cache settings;
        # retry from the exact same RNG seed with use_cache=False.
        return _run({"use_cache": False})


def _generate_self_prefixes(
    handler: Any,
    *,
    num_generated: int,
    prefix_range: tuple[int, int],
    seed: int,
) -> list[str]:
    if num_generated <= 0:
        return []
    rng = torch.Generator(device="cpu").manual_seed(seed)
    lengths = torch.randint(prefix_range[0], prefix_range[1] + 1, (num_generated,), generator=rng).tolist()

    generated: list[str] = []
    for idx, max_new in enumerate(lengths):
        starter = _SEED_STARTERS[idx % len(_SEED_STARTERS)]
        inputs = dict(handler.tokenize_prompt(starter))
        inputs.pop("token_type_ids", None)
        gen_kwargs = {
            "max_new_tokens": int(max_new),
            "do_sample": True,
            "top_k": 5,
            "pad_token_id": handler.tokenizer.eos_token_id,
        }
        out_ids = _seeded_generate(handler.model, inputs, gen_kwargs, seed=seed + idx)
        text = handler.tokenizer.decode(out_ids[0], skip_special_tokens=True)
        generated.append(_sanitize_prefix(text))
    return generated


def tokenizer_identity(tokenizer: Any) -> str:
    """Compact identifier capturing tokenizer class, source path, and vocabulary size."""
    return f"{type(tokenizer).__name__}:{getattr(tokenizer, 'name_or_path', '')}:{getattr(tokenizer, 'vocab_size', '')}"


def get_context_templates(
    handler: Any,
    *,
    prefix_count: int = 10,
    prefix_range: tuple[int, int] = (2, 10),
    include_empty_prefix: bool = True,
    mode: str = "self",
    seed: int = 42,
) -> list[str]:
    """Return ``prefix_count`` context templates (first is ``"{}"`` when ``include_empty_prefix=True``)."""
    count = int(prefix_count)
    if count <= 0:
        raise ValueError("prefix_count must be positive")
    model_cfg = getattr(getattr(handler, "cfg", None), "model", None)
    model_name = str(getattr(model_cfg, "name", "unknown") or "unknown")
    model_rev = str(getattr(model_cfg, "revision", "") or "")
    cache_key = (
        model_name,
        model_rev,
        tokenizer_identity(getattr(handler, "tokenizer", None)),
        int(seed),
        count,
        (int(prefix_range[0]), int(prefix_range[1])),
        bool(include_empty_prefix),
        str(mode),
    )

    cached = _PREFIX_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    templates: list[str] = ["{}"] if include_empty_prefix else []
    needed = count - len(templates)
    if needed > 0:
        if mode == "static":
            templates.extend(
                _sanitize_prefix(STATIC_PREFIX_POOL[i % len(STATIC_PREFIX_POOL)])
                for i in range(needed)
            )
        elif mode == "self":
            templates.extend(
                _generate_self_prefixes(handler, num_generated=needed, prefix_range=prefix_range, seed=int(seed))
            )
        else:
            raise ValueError(f"Unsupported prefix_mode: {mode!r}")

    _PREFIX_CACHE[cache_key] = tuple(templates)
    return list(templates)


__all__ = ["STATIC_PREFIX_POOL", "clear_prefix_cache", "get_context_templates", "tokenizer_identity"]
