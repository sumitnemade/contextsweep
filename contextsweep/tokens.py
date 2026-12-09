"""Token counting.

Two implementations:

* :class:`HeuristicCounter` — deterministic, offline. CJK characters count as
  ~1 token each (CJK scripts tokenize far denser than the chars/4 English
  rule); everything else uses ``chars/4`` plus small per-message/block
  overhead. Calibrated against real API usage: the old pure ``chars/4`` rule
  undercounted Chinese ~2.2x and would silently blow real budgets.
* :class:`AnthropicCounter` — exact counts via ``client.messages.count_tokens``
  with per-call heuristic fallback and a calibration factor for mixed lists.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Optional, Protocol, runtime_checkable

from .blocks import content_blocks

# CJK kana / ideographs / compatibility ideographs / Hangul / CJK punctuation
# and fullwidth forms: ~1 token per character in modern tokenizers.
_CJK_RE = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\uac00-\ud7af\u3000-\u303f\uff00-\uffef]"
)


@runtime_checkable
class TokenCounter(Protocol):
    def count_text(self, text: str) -> int: ...

    def count_message(self, msg: Dict[str, Any]) -> int: ...


class HeuristicCounter:
    """Offline estimator: CJK chars ~1 token each, other chars ``/4`` + overhead."""

    CHARS_PER_TOKEN = 4
    MESSAGE_OVERHEAD = 4
    BLOCK_OVERHEAD = 2
    TOOL_BLOCK_OVERHEAD = 3

    def count_text(self, text: str) -> int:
        t = text or ""
        cjk = len(_CJK_RE.findall(t))
        other = len(t) - cjk
        return max(1, cjk + math.ceil(other / self.CHARS_PER_TOKEN))

    def count_message(self, msg: Dict[str, Any]) -> int:
        n = self.MESSAGE_OVERHEAD
        for b in content_blocks(msg.get("content")):
            t = b.get("type")
            if t == "text":
                n += self.count_text(b.get("text", ""))
            elif t == "tool_use":
                n += self.count_text(json.dumps(b.get("input", {}), default=str))
                n += self.TOOL_BLOCK_OVERHEAD
            elif t == "tool_result":
                c = b.get("content")
                if isinstance(c, str):
                    n += self.count_text(c)
                elif isinstance(c, list):
                    n += sum(
                        self.count_text(x.get("text", ""))
                        for x in c
                        if isinstance(x, dict)
                    )
                else:
                    n += self.count_text(json.dumps(c, default=str))
                n += self.TOOL_BLOCK_OVERHEAD
            elif t == "thinking":
                n += self.count_text(b.get("thinking", ""))
            else:
                n += self.count_text(json.dumps(b, default=str))
            n += self.BLOCK_OVERHEAD
        return n


class AnthropicCounter:
    """Exact counting through the Anthropic API with heuristic fallback.

    ``count_tokens`` validates message shape, so lone tool_result messages may
    be rejected — those fall back to the heuristic counter automatically.
    """

    def __init__(self, client: Any, model: str, fallback: Optional[TokenCounter] = None):
        self.client = client
        self.model = model
        self.fallback = fallback or HeuristicCounter()
        self.scale = 1.0

    def count_text(self, text: str) -> int:
        try:
            resp = self.client.messages.count_tokens(
                model=self.model,
                messages=[{"role": "user", "content": text or "(empty)"}],
            )
            return int(resp.input_tokens)
        except Exception:
            return self.fallback.count_text(text)

    def count_message(self, msg: Dict[str, Any]) -> int:
        try:
            resp = self.client.messages.count_tokens(model=self.model, messages=[msg])
            return int(resp.input_tokens)
        except Exception:
            return max(1, int(self.fallback.count_message(msg) * self.scale))

    def calibrate(self, messages: Any) -> Optional[float]:
        """Compare exact total vs heuristic for a message list; store factor."""
        try:
            exact = int(
                self.client.messages.count_tokens(model=self.model, messages=messages).input_tokens
            )
            est = sum(self.fallback.count_message(m) for m in messages) or 1
            self.scale = exact / est
            return self.scale
        except Exception:
            return None
