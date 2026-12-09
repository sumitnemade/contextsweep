"""Hybrid relevance scoring: recency decay + salience heuristics + semantic match.

The score for each context item is a weighted blend::

    total = w_recency  * recency      # exp decay by message distance
          + w_semantic * semantic     # BM25 (+ optional embedding cosine) vs current task
          + w_salience * salience     # decision/error/constraint markers, size penalty
          + w_role     * role_weight  # user > assistant > tool_use > tool_result

Eviction ranks items by ``total / tokens`` (value per token) ascending, so a
huge low-relevance tool result is evicted before a tiny low-relevance note and
tiny items are effectively free to keep.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence

from .embedders import Embedder, cosine
from .types import Item, Policy, Score

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}|\d+")

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "of", "to",
    "in", "on", "at", "by", "for", "with", "from", "as", "is", "are", "was",
    "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "you", "your", "we", "our", "they", "their", "he", "she", "i", "me",
    "my", "do", "does", "did", "so", "such", "not", "no", "yes", "will",
    "would", "can", "could", "should", "shall", "may", "might", "just",
    "also", "very", "here", "there", "when", "where", "which", "who", "what",
}


def _stem(tok: str) -> str:
    """Light suffix stripping so plural/singular queries match (LONG_RUN G6):
    "timestamps" -> "timestamp", "keys" -> "key", "policies" -> "policy".
    Conservative on purpose — no aggressive Porter stemming."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens minus stopwords, lightly stemmed; dependency-free."""
    return [
        _stem(t.lower())
        for t in _TOKEN_RE.findall(text or "")
        if t.lower() not in STOPWORDS
    ]


class BM25:
    """Minimal BM25 (Okapi) over pre-tokenized documents."""

    def __init__(self, docs: Sequence[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        # N must be the real doc count: score() iterates range(N) over dl[],
        # so an `or 1` fallback here makes an empty corpus raise IndexError
        # (found via MCP search on a session with no archived items)
        self.N = len(docs)
        self.dl = [len(d) for d in docs]
        total = sum(self.dl)
        self.avgdl = (total / self.N) if total else 1.0
        self.tf: List[dict] = []
        df: dict = {}
        for d in docs:
            tf: dict = {}
            for t in d:
                tf[t] = tf.get(t, 0) + 1
            self.tf.append(tf)
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {
            t: math.log(1 + (self.N - c + 0.5) / (c + 0.5)) for t, c in df.items()
        }

    def score(self, query: Sequence[str]) -> List[float]:
        out = []
        for i in range(self.N):
            s = 0.0
            dl = self.dl[i] or 1
            for t in query:
                f = self.tf[i].get(t, 0)
                if not f:
                    continue
                idf = self.idf.get(t, 0.0)
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


MARKER_RE = re.compile(
    r"\b(important|critical|must|decided|decision|agreed|requirement|constraint|"
    r"todo|fixme|error|failed|failure|traceback|exception|remember|note that|"
    r"architecture|blocker|root cause|final)\b",
    re.I,
)
_PATH_RE = re.compile(
    r"(/[\w./@-]{2,}"
    r"|\b[\w@.-]+\.(?:py|pyi|ts|tsx|js|jsx|mjs|cjs|json|md|yaml|yml|toml|txt|"
    r"sql|sh|dart|go|rs|java|kt|kts|swift|m|mm|c|cc|cpp|h|hpp|cs|rb|php|"
    r"scala|gradle|xml|html|css|scss|vue|svelte|proto|graphql|env|ini|cfg|"
    r"conf|lock)\b)")


def salience(text: str, tokens: int) -> float:
    """Heuristic importance in [0, 1]: markers, code/paths, size penalty."""
    s = 0.0
    hits = len(MARKER_RE.findall(text or ""))
    s += min(0.35, 0.09 * hits)
    if _PATH_RE.search(text or ""):
        s += 0.10
    if "```" in text or "def " in text or "class " in text or "import " in text:
        s += 0.05
    if tokens > 2000:
        s -= 0.10  # verbose blobs are cheaper to lose
    elif tokens > 800:
        s -= 0.04
    return max(0.0, min(1.0, s))


_ROLE_WEIGHTS = {"user": 1.0, "assistant": 0.85}


class HybridScorer:
    """Scores items for the current task using the hybrid blend."""

    def __init__(self, policy: Policy, embedder: Optional[Embedder] = None):
        self.p = policy
        self.embedder = embedder

    def score(self, items: Sequence[Item], query_text: str, last_turn: int) -> List[Score]:
        p = self.p
        docs = [tokenize(it.content) for it in items]
        bm = BM25(docs)
        q = tokenize(query_text) if query_text else []
        bm_scores = bm.score(q) if q else [0.0] * len(items)
        max_bm = max(bm_scores) if bm_scores else 0.0

        q_emb = None
        if self.embedder is not None and query_text:
            q_emb = self.embedder.embed(query_text)

        scores: List[Score] = []
        for i, it in enumerate(items):
            age = max(0, last_turn - it.turn)
            if age < p.protect_recent_messages:
                rec = 1.0
            else:
                rec = math.exp(-age / max(p.recency_tau_messages, 0.1))

            sem_lex = (bm_scores[i] / max_bm) if max_bm > 0 else 0.0
            sem = sem_lex
            if q_emb is not None and self.embedder is not None:
                sem = 0.5 * sem_lex + 0.5 * cosine(q_emb, self.embedder.embed(it.content))

            sal = salience(it.content, it.tokens)
            role = _ROLE_WEIGHTS.get(it.role, 0.7)
            if it.kind == "tool_result":
                role = min(role, 0.6)
            elif it.kind == "tool_use":
                role = min(role, 0.75)

            total = (
                p.w_recency * rec
                + p.w_semantic * sem
                + p.w_salience * sal
                + p.w_role * role
            )
            scores.append(
                Score(
                    aid=it.aid, turn=it.turn, role=it.role, kind=it.kind,
                    tokens=it.tokens, recency=rec, semantic=sem, salience=sal,
                    role_weight=role, total=min(1.0, total), pinned=it.pinned,
                )
            )
        return scores
