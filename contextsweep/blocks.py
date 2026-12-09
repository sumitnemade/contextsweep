"""Helpers for Anthropic-style message content blocks.

Messages follow the Anthropic API shape::

    {"role": "user" | "assistant", "content": str | [block, ...]}

Blocks seen in the wild: ``text``, ``tool_use``, ``tool_result``,
``thinking``. Everything here is defensive: unknown shapes degrade to a JSON
dump rather than raising.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List


def content_blocks(content: Any) -> List[Dict[str, Any]]:
    """Normalize ``content`` (str / list / other) to a list of block dicts."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    return [{"type": "text", "text": json.dumps(content, default=str)}]


def message_text(msg: Dict[str, Any]) -> str:
    """Extract the human-readable text of a message (incl. tool payloads)."""
    parts: List[str] = []
    for b in content_blocks(msg.get("content")):
        t = b.get("type")
        if t == "text":
            parts.append(b.get("text", ""))
        elif t == "tool_result":
            c = b.get("content")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                parts.extend(x.get("text", "") for x in c if isinstance(x, dict))
            else:
                parts.append(json.dumps(c, default=str))
        elif t == "tool_use":
            parts.append(json.dumps(b.get("input", {}), default=str))
        elif t == "thinking":
            parts.append(b.get("thinking", ""))
        else:
            parts.append(json.dumps(b, default=str))
    return "\n".join(p for p in parts if p)


def message_kind(msg: Dict[str, Any]) -> str:
    """Classify a message: ``tool_use``, ``tool_result`` or plain ``text``."""
    types = {b.get("type") for b in content_blocks(msg.get("content"))}
    if "tool_use" in types:
        return "tool_use"
    if "tool_result" in types:
        return "tool_result"
    return "text"
