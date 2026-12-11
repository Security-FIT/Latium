"""Path-dependent causal tracing for multi-layer knowledge editing methods."""

from __future__ import annotations

from typing import Any

from src.causal_trace.path_trace.settings import MemitTraceSettings


def __getattr__(name: str) -> Any:
    # Lazily load the heavy runner entrypoint so lightweight submodules stay importable on their own
    if name == "memit_causal_trace":
        from src.causal_trace.path_trace.runner import memit_causal_trace

        return memit_causal_trace
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["MemitTraceSettings", "memit_causal_trace"]
