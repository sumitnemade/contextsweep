"""Summarization for evicted items.

Default is an extractive summarizer (first line + salient marker lines) that
needs no network. Plug in an LLM summarizer by passing any object with
``summarize(text: str) -> str`` (e.g. a Haiku-backed class) to ContextSweep.
"""
from __future__ import annotations

from typing import Callable

from .scoring import MARKER_RE


def extractive_summary(text: str, max_chars: int = 240) -> str:
    """Cheap, deterministic summary: first line + up to two marker lines."""
    if not text:
        return ""
    text = text.strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        flat = " ".join(text.split())
        return flat[:max_chars] + ("..." if len(flat) > max_chars else "")

    head = lines[0]
    parts = [head]
    budget = max_chars - len(head)
    for ln in lines[1:]:
        if budget <= 20:
            break
        if MARKER_RE.search(ln):
            cut = ln[: max(0, budget - 1)]
            parts.append(cut)
            budget -= len(cut) + 1
    out = " | ".join(parts)
    if len(out) > max_chars:
        out = out[: max(0, max_chars - 3)] + "..."
    return out


class LLMGradSummarizer:
    """Adapter turning any ``text -> str`` callable into a summarizer."""

    def __init__(self, fn: Callable[[str], str]):
        self.fn = fn

    def summarize(self, text: str) -> str:
        try:
            return self.fn(text) or ""
        except Exception:
            return extractive_summary(text)
