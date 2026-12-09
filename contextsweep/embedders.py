"""Embedding backends for the semantic part of hybrid scoring.

Zero-dependency default: :class:`HashingEmbedder` maps word tokens + character
n-grams into a fixed-dimension vector via a stable hash, then L2-normalizes.
Deterministic, offline, good enough as a lexical-fuzzy signal. Plug in any
real embedder (OpenAI, local sentence-transformers, ...) by implementing the
same ``embed(text) -> list[float]`` interface.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import List, Protocol

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+|\d+")
_MAX_CHARS = 4000
_MAX_FEATURES = 1200


class Embedder(Protocol):
    def embed(self, text: str) -> List[float]: ...


class HashingEmbedder:
    """Feature-hashing embedder: word unigrams + char trigrams, no deps."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _features(self, text: str) -> List[str]:
        text = text.lower()[:_MAX_CHARS]
        words = _WORD_RE.findall(text)[:300]
        feats = list(words)
        for w in words:
            if len(w) >= 3:
                feats.extend(w[i : i + 3] for i in range(len(w) - 2))
        return feats[:_MAX_FEATURES]

    def embed(self, text: str) -> List[float]:
        v = [0.0] * self.dim
        for f in self._features(text or ""):
            h = int(hashlib.md5(
                f.encode("utf-8", "ignore"),
                usedforsecurity=False,
            ).hexdigest()[:8], 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


def cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a)) or 1.0
    db = math.sqrt(sum(y * y for y in b)) or 1.0
    return num / (da * db)
