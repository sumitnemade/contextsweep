"""Drop-in Anthropic tool definitions + dispatcher for archive recall.

Add ``CONTEXTSWEEP_TOOLS`` to your ``tools=[...]`` and route tool calls named
``contextsweep_*`` through :func:`dispatch_tool`. The agent can then recall
or search anything the manager evicted — eviction stops being information
loss and becomes retrieval-on-demand.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

CONTEXTSWEEP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "contextsweep_retrieve",
        "description": (
            "Recall the full original content of a context item that was archived by "
            "the contextsweep window manager. Use whenever a pointer stub like "
            "[contextsweep:archived id=...] references material you need."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "archive_id": {
                    "type": "string",
                    "description": "The id from the stub, e.g. cs_0003_ab12cd34",
                }
            },
            "required": ["archive_id"],
        },
    },
    {
        "name": "contextsweep_search",
        "description": (
            "Search the contextsweep archive for archived context relevant to a "
            "query. Returns archive ids, scores, summaries and excerpts. Results "
            "are flagged current or superseded_by=<id> when newer versions of the "
            "same file exist — prefer current hits. A zero-match query returns "
            "the newest rows with hint=true instead of nothing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for"},
                "k": {"type": "integer", "description": "Max hits (default 5)"},
                "scope": {
                    "type": "string",
                    "enum": ["session", "all"],
                    "description": "session = this session only (default); all = whole project database",
                },
            },
            "required": ["query"],
        },
    },
]


def dispatch_tool(keeper: Any, name: str, tool_input: Dict[str, Any]) -> str:
    """Handle a ``contextsweep_*`` tool call; returns the tool_result text."""
    try:
        if name == "contextsweep_retrieve":
            rec = keeper.recall(str(tool_input.get("archive_id", "")))
            return str(rec["content"])
        if name == "contextsweep_search":
            raw_k = tool_input.get("k", 5)
            # `or 5` would coerce an explicit k=0 (falsy) into 5 — QA finding;
            # distinguish "not provided" from an explicit 0 instead
            k = 5 if raw_k is None else int(raw_k)
            scope = str(tool_input.get("scope", "session") or "session")
            hits = keeper.search(str(tool_input.get("query", "")), k,
                                 scope="all" if scope == "all" else "session")
            return json.dumps(hits, indent=2)
        return f"error: unknown tool '{name}'"
    except KeyError as e:
        return f"error: {e.args[0] if e.args else e}"
    except Exception as e:  # tool results must never crash the agent loop
        return f"error: {type(e).__name__}: {e}"
