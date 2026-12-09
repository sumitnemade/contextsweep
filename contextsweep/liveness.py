"""Liveness analysis over the message array — GC / dead-store elimination
for LLM context.

v0.5 curation model: the request should contain only context that is
*enforced* (task, constraints, recent tail, pins), *live* (still referenced),
or *possibly live* (uncertain — kept, because the collector is conservative).
Collection is independent of any token budget, exactly like dead-code
elimination runs on a 10-line program, not just when the binary is too big.

Only *provably dead* content is ever collected:

``superseded``
    A tool result is a store into the conversation's memory. When the same
    channel (tool name + normalized target) stores a newer value, the older
    store is dead — the same way ``x = 5`` dies at ``x = 7``. The newest
    value of every channel is always kept.
``duplicate``
    Identical content stored again later (same analyzer run re-run, two
    tools dumping the same bytes) — keep the newest copy only.

Protections (a candidate matching any of these is kept, the way a held
pointer keeps a GC object reachable):

* inside the protected turns (recent tail / pinned turns / the task
  statement turn) — enforced roots;
* still referenced by an enforced message: a shared file path or archive id
  in a root's text is a pointer back into the old dump.

Granularity is *block-level*: a user message can carry several
``tool_result`` blocks (parallel tool calls); only the dead ones are
stubbed, their live siblings survive untouched. OpenAI-shaped traffic is
handled too: assistant ``tool_calls`` + role-``tool`` feedback messages map
onto the same channel model.

Classes (per block): ENFORCED > LIVE > UNCERTAIN(stale candidates) > DEAD.
The stale sweep (old + task-unrelated + low-salience + big enough to be
worth a stub) lives in :mod:`contextsweep.manager` because it needs the
hybrid scores; everything provably dead is decided here.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from .blocks import content_blocks, message_text

try:  # shared path tokenizer; keep this module import-light on failure
    from .scoring import _PATH_RE
except Exception:  # pragma: no cover
    _PATH_RE = re.compile(
        r"(/[\w./-]{2,}|\b[\w.-]+\.(?:py|ts|js|json|md|yaml|yml|toml)\b)")

_AID_RE = re.compile(r"\bck_\d{4}_[0-9a-f]{8}\b")

# input keys that identify *what* a tool acted on; the first present string
# wins, so Bash("flutter analyze") and Bash("flutter test") are different
# channels but two runs of the same command share one
TARGET_KEYS = (
    "file_path", "path", "notebook_path", "url", "pattern", "query",
    "command", "cmd", "glob", "target", "file", "directory", "selector",
    "symbol", "topic",
)


@dataclass
class Blk:
    """One addressable content block of the conversation."""

    turn: int
    bidx: int  # index into content_blocks(msg); -1 = message-level pseudo block
    role: str
    kind: str  # "text" | "tool_use" | "tool_result"
    text: str
    channel: Optional[str] = None  # "name::key:target" for tool payload blocks
    call_id: Optional[str] = None


def parse_input(raw: Any) -> Dict[str, Any]:
    """Tool input as a dict (OpenAI passes JSON-encoded argument strings)."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {}
        except ValueError:
            return {}
    return {}


def channel_of(name: str, inp: Any) -> str:
    """Normalize a tool call to its channel: ``name::key:target``.

    List-valued args (codex sends ``{"command": ["flutter", "analyze"]}``)
    are joined so both harness shapes land on the same channel."""
    d = parse_input(inp)
    for k in TARGET_KEYS:
        v = d.get(k)
        if isinstance(v, (list, tuple)):
            v = " ".join(str(x) for x in v)
        if isinstance(v, str) and v.strip():
            return f"{name}::{k}:{' '.join(v.strip().split())[:160]}"
    return f"{name}::"


def _result_text(b: Dict[str, Any]) -> str:
    return message_text({"content": [b]})


def inventory(msgs: List[Dict[str, Any]]) -> Tuple[List[Blk], List[Blk]]:
    """Block-level scan. Returns ``(blocks, results)`` where ``results`` are
    the tool payload blocks that can die (``tool_result``)."""
    calls: Dict[str, str] = {}  # call_id -> channel, filled as we scan
    blocks: List[Blk] = []
    for t, m in enumerate(msgs):
        role = m.get("role", "user")
        if role == "tool":  # OpenAI feedback message == one result block
            cid = m.get("tool_call_id")
            ch = calls.get(cid) if isinstance(cid, str) else None
            blocks.append(Blk(t, 0, role, "tool_result", message_text(m),
                              ch, cid if isinstance(cid, str) else None))
            continue
        for j, tc in enumerate(m.get("tool_calls") or []):
            fn = tc.get("function") or {}
            ch = channel_of(fn.get("name", ""), fn.get("arguments"))
            cid = tc.get("id") or f"openai::{t}::{j}"
            if tc.get("id"):
                calls[tc["id"]] = ch
            blocks.append(Blk(t, -1, role, "tool_use",
                              f"{fn.get('name', '')} {str(fn.get('arguments', ''))[:200]}",
                              ch, cid))
        for bi, b in enumerate(content_blocks(m.get("content"))):
            bt = b.get("type")
            if bt == "tool_use":
                ch = channel_of(b.get("name", ""), b.get("input", {}))
                cid = b.get("id") or f"anthropic::{t}::{bi}"
                if b.get("id"):
                    calls[b["id"]] = ch
                blocks.append(Blk(t, bi, role, "tool_use",
                                  message_text({"content": [b]}), ch, cid))
            elif bt == "tool_result":
                cid = b.get("tool_use_id")
                ch = calls.get(cid) if isinstance(cid, str) else None
                blocks.append(Blk(t, bi, role, "tool_result",
                                  _result_text(b), ch,
                                  cid if isinstance(cid, str) else None))
            else:
                blocks.append(Blk(t, bi, role, "text",
                                  message_text({"content": [b]})))
    results = [b for b in blocks if b.kind == "tool_result"]
    return blocks, results


def reference_tokens(text: str) -> Set[str]:
    """Path / archive-id tokens — the 'pointers' a message can hold."""
    toks = set(_PATH_RE.findall(text or ""))
    toks.update(_AID_RE.findall(text or ""))
    return {t.lower() for t in toks}


def dead_blocks(msgs: List[Dict[str, Any]], protected_turns: Set[int],
                keep_last: int = 1) -> Dict[Tuple[int, int], str]:
    """Return ``{(turn, bidx): reason}`` for provably-dead result blocks.

    ``protected_turns`` must contain every enforced root turn (recent tail,
    pinned turns, task statement). Reasons: ``superseded`` — a newer result
    exists on the same channel; ``duplicate`` — identical content stored
    again later. Candidates a protected message still references (shared
    path / archive id) are kept alive."""
    _, results = inventory(msgs)
    prot_refs: Set[str] = set()
    for t, m in enumerate(msgs):
        if t in protected_turns:
            prot_refs |= reference_tokens(message_text(m))

    def ref_alive(b: Blk) -> bool:
        return bool(prot_refs) and bool(reference_tokens(b.text) & prot_refs)

    dead: Dict[Tuple[int, int], str] = {}

    # 1) dead stores: superseded by a newer result on the same channel
    by_channel: Dict[str, List[Blk]] = {}
    for b in results:
        if b.channel:
            by_channel.setdefault(b.channel, []).append(b)
    keep = max(1, keep_last)
    for group in by_channel.values():
        for b in group[:-keep]:
            if b.turn in protected_turns or ref_alive(b):
                continue
            dead[(b.turn, b.bidx)] = "superseded"

    # 2) duplicate stores: identical content kept more than once
    by_hash: Dict[str, List[Blk]] = {}
    for b in results:
        if not b.text.strip():
            continue
        h = hashlib.md5(
            " ".join(b.text.split()).encode("utf-8", "ignore"),
            usedforsecurity=False,
        ).hexdigest()
        by_hash.setdefault(h, []).append(b)
    for group in by_hash.values():
        for b in group[:-1]:
            if b.turn in protected_turns:
                continue
            dead.setdefault((b.turn, b.bidx), "duplicate")
    return dead
