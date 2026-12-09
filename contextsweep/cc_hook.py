"""Claude Code hook bridge for contextsweep.

Wires the archive into Claude Code's hook system (see CLAUDE_CODE.md):

  PreCompact   — archive the full session transcript into SQLite *before*
                 Claude Code compacts it away, so past context stays
                 searchable/recallable via the contextsweep MCP tools.
  SessionStart — print a short archive overview to stdout; Claude Code adds
                 plain-text stdout of SessionStart hooks to the model's
                 context, so every session learns the archive exists.

Contract (from the Claude Code hooks reference):
  * event JSON arrives on stdin: {hook_event_name, session_id,
    transcript_path, cwd, trigger, ...}
  * PreCompact stdout becomes instructions for the compaction summary, so
    this hook prints NOTHING on stdout for PreCompact
  * exit 2 would block compaction — this hook therefore always exits 0,
    even on errors (a failed archive must never wedge a session)
  * transcript_path can be empty in some Claude Code versions
    (anthropics/claude-code#13668) — handled by skipping with a stderr note

Run from hooks settings (no args needed):
  python3 -m contextsweep.cc_hook
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .archive import Archive
from .summarize import extractive_summary
from .tokens import HeuristicCounter
from .types import Item


def _extract_blocks(content: Any) -> Tuple[str, str]:
    """Return (text, kind) for Anthropic-style message content.

    Handles plain strings and block lists (text / tool_use / tool_result /
    thinking); tolerates unknown block types and nested tool_result content.
    """
    if isinstance(content, str):
        return content, "text"
    parts: List[str] = []
    kind = "text"
    for b in content if isinstance(content, list) else []:
        if not isinstance(b, dict):
            parts.append(str(b))
            continue
        t = b.get("type")
        if t == "text":
            parts.append(str(b.get("text", "")))
        elif t == "thinking":
            parts.append("[thinking] " + str(b.get("thinking", ""))[:4000])
        elif t == "tool_use":
            kind = "tool_use"
            try:
                inp = json.dumps(b.get("input", {}), ensure_ascii=False)[:2000]
            except Exception:
                inp = "{}"
            parts.append(f"[tool_use: {b.get('name', '?')}] {inp}")
        elif t == "tool_result":
            kind = "tool_result"
            inner = b.get("content")
            if isinstance(inner, str):
                txt = inner
            else:
                txt = "\n".join(
                    str(c.get("text", ""))
                    for c in inner if isinstance(c, dict) and c.get("type") == "text"
                ) if isinstance(inner, list) else str(inner or "")
            parts.append("[tool_result] " + txt)
        elif isinstance(t, str):
            parts.append(f"[{t}]")
    text = "\n".join(p for p in parts if p)
    return text, kind


def iter_transcript(path: str) -> Iterator[Tuple[int, str, str, str, Dict[str, Any]]]:
    """Yield (idx, role, kind, text, meta) for every usable transcript line.

    Tolerant by design: unknown entry types, malformed lines and empty
    messages are skipped, never raised.
    """
    idx = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            msg = entry.get("message")
            if not isinstance(msg, dict):
                continue  # summary/system/progress entries: nothing to store
            text, kind = _extract_blocks(msg.get("content"))
            if not text.strip():
                continue
            yield idx, str(msg.get("role", "user")), kind, text, {
                "sessionId": entry.get("sessionId", ""),
                "uuid": entry.get("uuid", ""),
                "isSidechain": bool(entry.get("isSidechain", False)),
                "source": "claude_code_transcript",
            }
            idx += 1


def ingest_transcript(transcript_path: str, session: str,
                      db_path: str) -> Dict[str, Any]:
    """Archive a Claude Code transcript JSONL into a session. Idempotent:
    deterministic aids mean re-ingesting replaces rows instead of duplicating."""
    archive = Archive(db_path)
    counter = HeuristicCounter()
    n, skipped, tokens = 0, 0, 0
    for idx, role, kind, text, meta in iter_transcript(transcript_path):
        aid = "cs_t%04d_%s" % (
            idx, hashlib.md5(
                (role + "\x00" + text).encode("utf-8", "ignore"),
                usedforsecurity=False,
            ).hexdigest()[:8]
        )
        item = Item(
            aid=aid, turn=idx, role=role,
            kind=kind if kind in ("text", "tool_use", "tool_result") else "text",
            content=text, tokens=counter.count_text(text),
            summary=extractive_summary(text, 240), meta=meta,
        )
        archive.put_item(session, item)
        archive.mark_evicted(session, aid, 0.0, item.tokens, item.tokens)
        tokens += item.tokens
        n += 1
    if n == 0:
        skipped = sum(1 for _ in iter_transcript(transcript_path))
    archive.upsert_session(session, "", "{}")
    archive.log_event(
        session, "ingest", detail=f"{n} messages from {os.path.basename(transcript_path)}"
    )
    archive.close()
    return {"session": session, "ingested": n, "skipped": skipped, "tokens": tokens}


def _overview(db_path: str, current: str, limit: int = 4) -> str:
    """Plain-text archive summary for SessionStart stdout (model context)."""
    if not os.path.exists(db_path):
        return (
            f"contextsweep: no archive at {db_path} yet. It fills automatically "
            "before compaction (PreCompact hook) and via contextsweep_ingest."
        )
    try:
        archive = Archive(db_path)
        rows = list(archive.conn.execute(
            """SELECT session, COUNT(*) AS items,
                      COALESCE(SUM(tokens), 0) AS tokens
               FROM items GROUP BY session ORDER BY COUNT(*) DESC LIMIT ?""",
            (limit,),
        ))
        total = archive.conn.execute("SELECT COUNT(*) c FROM items").fetchone()["c"]
        archive.close()
    except Exception as e:
        return f"contextsweep: archive unreadable ({e})"
    if not rows:
        return (
            f"contextsweep: archive {db_path} is empty. It fills automatically "
            "before compaction (PreCompact hook) and via contextsweep_ingest."
        )
    lines = [f"contextsweep archive: {total} items in {db_path}. Top sessions:"]
    for r in rows:
        mark = " (this session)" if r["session"] == current else ""
        lines.append(f"  {r['session']}: {r['items']} items, ~{r['tokens']} tok{mark}")
    lines.append(
        "Use contextsweep_search to find archived material, "
        "contextsweep_retrieve for the full original of an archive id, and "
        "contextsweep_ingest to stash notes that must survive compaction."
    )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    try:
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
        if not isinstance(data, dict):
            data = {}
    except ValueError as e:
        print(f"contextsweep hook: bad stdin JSON ({e})", file=sys.stderr)
        return 0  # never block the session

    event = str(data.get("hook_event_name", ""))
    db_path = os.environ.get("CS_DB", "contextsweep.db")
    transcript_path = str(data.get("transcript_path", "") or "")
    session_id = str(data.get("session_id", "") or "")
    session = f"cc:{session_id}" if session_id else "cc:unknown"

    if event == "SessionStart":
        # plain-text stdout is added to the model's context by Claude Code
        print(_overview(db_path, session))
        return 0

    if event == "PreCompact":
        # stdout would become compaction instructions — stay silent on stdout
        if not transcript_path:
            print(
                "contextsweep hook: PreCompact fired without transcript_path "
                "(known Claude Code issue #13668); nothing archived",
                file=sys.stderr,
            )
            return 0
        if not os.path.exists(transcript_path):
            print(
                f"contextsweep hook: transcript not found: {transcript_path}",
                file=sys.stderr,
            )
            return 0
        try:
            res = ingest_transcript(transcript_path, session, db_path)
            print(
                f"contextsweep hook: archived {res['ingested']} messages "
                f"({res['tokens']} tok) -> {db_path} [{res['session']}]",
                file=sys.stderr,
            )
        except Exception as e:  # a failed archive must never block compaction
            print(f"contextsweep hook: ingest failed: {type(e).__name__}: {e}",
                  file=sys.stderr)
        return 0

    print(f"contextsweep hook: ignored event '{event or '?'}'", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
