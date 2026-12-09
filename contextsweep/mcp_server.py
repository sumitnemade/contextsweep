"""MCP (Model Context Protocol) stdio server for contextsweep.

Exposes the contextsweep archive to any MCP client — Claude Code, Claude
Desktop, IDE agents — as newline-delimited JSON-RPC 2.0 over stdin/stdout
(the MCP stdio transport). Standard library only, no MCP SDK dependency.

Tools
  contextsweep_retrieve   full original content for one archive id
  contextsweep_search     BM25 search over archived content (session or all)
  contextsweep_ingest     stash a note so it is searchable and recallable
  contextsweep_pin        never-lose flag on an archive id (works pre-archive)
  contextsweep_unpin      remove the flag
  contextsweep_stats      archive statistics for a session
  contextsweep_sessions   list every session stored in the database

Configuration (environment variables)
  CS_DB       SQLite path           (default: contextsweep.db)
  CS_SESSION  default session name  (default: cc)

Run (see CLAUDE_CODE.md for the Claude Code wiring)
  python -m contextsweep.mcp_server
  contextsweep-mcp          # installed console script
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .agent_tools import CONTEXTSWEEP_TOOLS, dispatch_tool
from .archive import Archive
from .manager import ContextSweep
from .summarize import extractive_summary
from .tokens import HeuristicCounter
from .types import Item, Policy

# Versions this server can speak. Per the MCP lifecycle spec the server must
# echo the client's requested version when it supports it, otherwise respond
# with the latest version it does support.
PROTOCOL_VERSIONS = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"]

SERVER_NAME = "contextsweep"

SERVER_INSTRUCTIONS = (
    "contextsweep archives LLM context (including Claude Code transcripts "
    "captured by its PreCompact hook) into SQLite. Use contextsweep_search "
    "to find archived material, contextsweep_retrieve to read the full "
    "original of any archive id, and contextsweep_ingest to stash notes "
    "that must survive compaction."
)


def _mcp_tool(name: str, description: str, properties: Dict[str, Any],
              required: List[str]) -> Dict[str, Any]:
    """Build an MCP tools/list entry (inputSchema is JSON Schema)."""
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def _session_prop() -> Dict[str, Any]:
    return {
        "type": "string",
        "description": (
            "Archive session name (default: $CS_SESSION). "
            "'all' searches every session."
        ),
    }


TOOLS: List[Dict[str, Any]] = (
    [
        {
            # Anthropic schema {input_schema} -> MCP schema {inputSchema}
            "name": t["name"],
            "description": t["description"],
            "inputSchema": t["input_schema"],
        }
        for t in CONTEXTSWEEP_TOOLS
    ]
    + [
        _mcp_tool(
            "contextsweep_ingest",
            "Store a note/finding/decision in the contextsweep archive so it "
            "survives compaction and stays searchable. Use for anything the "
            "conversation must not lose.",
            {
                "text": {"type": "string", "description": "What to remember"},
                "role": {"type": "string", "description": "user|assistant (default user)"},
                "pinned": {"type": "boolean", "description": "Mark never-lose (default false)"},
                "session": _session_prop(),
            },
            ["text"],
        ),
        _mcp_tool(
            "contextsweep_pin",
            "Mark an archive id as pinned: contextsweep never evicts it and "
            "you can always retrieve it.",
            {
                "archive_id": {"type": "string", "description": "e.g. cs_0003_ab12cd34"},
                "session": _session_prop(),
            },
            ["archive_id"],
        ),
        _mcp_tool(
            "contextsweep_unpin",
            "Remove the never-lose flag from an archive id.",
            {
                "archive_id": {"type": "string", "description": "e.g. cs_0003_ab12cd34"},
                "session": _session_prop(),
            },
            ["archive_id"],
        ),
        _mcp_tool(
            "contextsweep_stats",
            "Archive statistics: item counts, archived tokens, event history.",
            {"session": _session_prop()},
            [],
        ),
        _mcp_tool(
            "contextsweep_sessions",
            "List all archive sessions in the database with item counts.",
            {},
            [],
        ),
    ]
)


class CkServer:
    """JSON-RPC handler backed by one Archive and per-session ContextSweeps."""

    def __init__(self, db_path: Optional[str] = None,
                 default_session: Optional[str] = None):
        self.db_path = db_path or os.environ.get("CS_DB", "contextsweep.db")
        self.default_session = default_session or os.environ.get("CS_SESSION", "cc")
        self.archive = Archive(self.db_path)
        # CS_STRICT_SESSION=1: recall never falls back to other sessions —
        # for deployments where several conversations share one DB file
        self.strict_session = os.environ.get("CS_STRICT_SESSION") == "1"
        self._keepers: Dict[str, ContextSweep] = {}
        self._counter = HeuristicCounter()

    # ------------------------------------------------------------- keepers
    def keeper(self, session: Optional[str]) -> ContextSweep:
        s = session or self.default_session
        if s not in self._keepers:
            policy = (Policy(allow_cross_session_recall=False)
                      if self.strict_session else None)
            self._keepers[s] = ContextSweep(
                archive=self.archive, session=s, policy=policy)
        return self._keepers[s]

    # --------------------------------------------------------------- tools
    def call_tool(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        """Return (text, is_error). Tool results must never raise."""
        args = args or {}
        session = args.get("session") or None
        try:
            if name == "contextsweep_retrieve":
                text = dispatch_tool(self.keeper(session), name, args)
                return text, text.startswith("error:")

            if name == "contextsweep_search":
                if (session or self.default_session) == "all":
                    return self._search_all(args), False
                text = dispatch_tool(self.keeper(session), name, args)
                return text, text.startswith("error:")

            if name == "contextsweep_ingest":
                text_body = str(args.get("text", "")).strip()
                if not text_body:
                    return "error: contextsweep_ingest needs non-empty 'text'", True
                role = str(args.get("role", "user")) or "user"
                k = self.keeper(session)
                aid = "cs_m_" + hashlib.md5(
                    (role + "\x00" + text_body).encode("utf-8", "ignore"),
                    usedforsecurity=False,
                ).hexdigest()[:12]
                item = Item(
                    aid=aid, turn=0, role=role, kind="text",
                    content=text_body, tokens=self._counter.count_text(text_body),
                    meta={"source": "mcp_ingest"},
                )
                item.summary = extractive_summary(
                    text_body, k.policy.summary_max_chars
                )
                self.archive.put_item(k.session, item)
                if args.get("pinned"):
                    k.pin(aid=aid)
                self.archive.log_event(
                    k.session, "ingest", aid=aid,
                    detail=f"mcp_ingest {item.tokens}tok",
                )
                return (
                    f"ingested {aid} ({item.tokens} tok) into session "
                    f"'{k.session}'; recall/search is now possible", False
                )

            if name == "contextsweep_pin":
                self.keeper(session).pin(aid=str(args.get("archive_id", "")))
                return f"pinned {args.get('archive_id')}", False

            if name == "contextsweep_unpin":
                self.keeper(session).unpin(aid=str(args.get("archive_id", "")))
                return f"unpinned {args.get('archive_id')}", False

            if name == "contextsweep_stats":
                s = session or self.default_session
                stats = self.keeper(s).stats()
                stats["db"] = self.db_path
                return json.dumps(stats, indent=2), False

            if name == "contextsweep_sessions":
                return json.dumps(self.sessions_overview(), indent=2), False

            return f"error: unknown tool '{name}'", True
        except Exception as e:  # pragma: no cover - defensive
            return f"error: {type(e).__name__}: {e}", True

    def _search_all(self, args: Dict[str, Any]) -> str:
        raw_k = args.get("k", 5)
        k = 5 if raw_k is None else max(1, int(raw_k))
        # scope="all" searches the whole database in one pass; hits already
        # carry their session tag (and current/superseded flags, hint rows)
        hits = self.keeper(None).search(
            str(args.get("query", "")), k, scope="all")
        return json.dumps(hits[:k], indent=2)

    def sessions_overview(self) -> List[Dict[str, Any]]:
        cur = self.archive.conn.execute(
            """SELECT session, COUNT(*) AS items,
                      COALESCE(SUM(CASE WHEN evicted_at IS NOT NULL
                                   THEN 1 ELSE 0 END), 0) AS evicted,
                      COALESCE(SUM(tokens), 0) AS tokens
               FROM items GROUP BY session ORDER BY COUNT(*) DESC LIMIT 50"""
        )
        return [dict(r) for r in cur.fetchall()]

    # ------------------------------------------------------------ protocol
    def handle(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """One JSON-RPC message in -> response dict, or None (notifications)."""
        method = msg.get("method", "")
        mid = msg.get("id")

        if method == "initialize":
            req = (msg.get("params") or {}).get("protocolVersion")
            version = req if req in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[-1]
            return {
                "jsonrpc": "2.0", "id": mid,
                "result": {
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            }

        if method.startswith("notifications/"):
            return None  # notifications never get a response

        if method == "ping":
            return {"jsonrpc": "2.0", "id": mid, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}

        if method == "tools/call":
            params = msg.get("params") or {}
            text, is_error = self.call_tool(
                str(params.get("name", "")), params.get("arguments") or {}
            )
            return {
                "jsonrpc": "2.0", "id": mid,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": bool(is_error),
                },
            }

        return {
            "jsonrpc": "2.0", "id": mid,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def main(argv: Optional[List[str]] = None) -> int:
    """Read newline-delimited JSON-RPC on stdin, answer on stdout.

    stdout carries protocol messages only; everything else goes to stderr.
    """
    server = CkServer()
    print(
        f"contextsweep MCP server: db={server.db_path} "
        f"session={server.default_session}",
        file=sys.stderr,
    )
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("not a JSON object")
        except ValueError as e:
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "id": None,
                "error": {"code": -32700, "message": f"Parse error: {e}"},
            }) + "\n")
            sys.stdout.flush()
            continue
        resp = server.handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, default=str) + "\n")
            sys.stdout.flush()
    return 0  # stdin closed -> clean shutdown (spec: stdio lifecycle)


if __name__ == "__main__":
    sys.exit(main())
