"""SQLite archive: evicted context, pins, sessions, and run events.

Everything the manager removes from the window lands here — nothing is ever
lost, only demoted. Composite primary key ``(session, aid)`` keeps sessions
isolated in one database file.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from .types import Item

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
  session TEXT NOT NULL,
  aid TEXT NOT NULL,
  turn INTEGER,
  role TEXT,
  kind TEXT,
  content TEXT NOT NULL,
  summary TEXT DEFAULT '',
  tokens INTEGER DEFAULT 0,
  pinned INTEGER DEFAULT 0,
  evicted_at TEXT,
  recalled_at TEXT,
  created_at TEXT NOT NULL,
  meta TEXT DEFAULT '{}',
  PRIMARY KEY (session, aid)
);
CREATE INDEX IF NOT EXISTS idx_items_session ON items(session);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  session TEXT,
  type TEXT NOT NULL,
  aid TEXT,
  tokens_before INTEGER,
  tokens_after INTEGER,
  score REAL,
  detail TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
  session TEXT PRIMARY KEY,
  task TEXT DEFAULT '',
  policy TEXT DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pins (
  session TEXT NOT NULL,
  aid TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (session, aid)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Archive:
    """Durable store behind the manager. Path ``:memory:`` works for tests."""

    def __init__(self, path: str = "contextsweep.db"):
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ------------------------------------------------------------------ items
    def put_item(self, session: str, item: Item) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO items
               (session, aid, turn, role, kind, content, summary, tokens,
                pinned, evicted_at, recalled_at, created_at, meta)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                session, item.aid, item.turn, item.role, item.kind,
                item.content, item.summary, item.tokens,
                1 if item.pinned else 0, None, None,
                _now(), json.dumps(item.meta, default=str),
            ),
        )
        self.conn.commit()

    def get(self, session: str, aid: str) -> Optional[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT * FROM items WHERE session=? AND aid=?", (session, aid)
        )
        return cur.fetchone()

    def set_pinned(self, session: str, aid: str, pinned: bool) -> None:
        """Update the display flag on an archived item row (no-op if absent).

        The source of truth for pinning is the ``pins`` table — see
        :meth:`add_pin` / :meth:`remove_pin` — which works even for aids that
        have never been archived.
        """
        self.conn.execute(
            "UPDATE items SET pinned=? WHERE session=? AND aid=?",
            (1 if pinned else 0, session, aid),
        )
        self.conn.commit()

    def add_pin(self, session: str, aid: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO pins (session, aid, created_at) VALUES (?,?,?)",
            (session, aid, _now()),
        )
        self.conn.commit()

    def remove_pin(self, session: str, aid: str) -> None:
        self.conn.execute(
            "DELETE FROM pins WHERE session=? AND aid=?", (session, aid)
        )
        self.conn.commit()

    def mark_evicted(self, session: str, aid: str, score: float,
                     tokens_before: int, tokens_after: int) -> None:
        self.conn.execute(
            "UPDATE items SET evicted_at=? WHERE session=? AND aid=?",
            (_now(), session, aid),
        )
        self.conn.commit()

    def mark_recalled(self, session: str, aid: str) -> None:
        self.conn.execute(
            "UPDATE items SET recalled_at=? WHERE session=? AND aid=?",
            (_now(), session, aid),
        )
        self.conn.commit()

    def evicted_aids(self, session: str) -> Set[str]:
        cur = self.conn.execute(
            "SELECT aid FROM items WHERE session=? AND evicted_at IS NOT NULL",
            (session,),
        )
        return {r["aid"] for r in cur.fetchall()}

    def pinned_aids(self, session: str) -> Set[str]:
        """All pinned aids for a session (``pins`` table is the source of truth)."""
        cur = self.conn.execute("SELECT aid FROM pins WHERE session=?", (session,))
        return {r["aid"] for r in cur.fetchall()}

    def list_items(self, session: str) -> List[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT rowid AS rid, * FROM items WHERE session=? ORDER BY turn", (session,)
        )
        return cur.fetchall()

    def list_items_all(self) -> List[sqlite3.Row]:
        """Every archived row in the database, all sessions (G1 project search)."""
        cur = self.conn.execute("SELECT rowid AS rid, * FROM items ORDER BY rowid")
        return cur.fetchall()

    def get_any(self, aid: str) -> Optional[sqlite3.Row]:
        """Cross-session lookup by aid within the same database (G1 fallback)."""
        cur = self.conn.execute(
            "SELECT rowid AS rid, * FROM items WHERE aid=? ORDER BY rowid LIMIT 1",
            (aid,),
        )
        return cur.fetchone()

    def get_by_content(self, session: str, content: str) -> Optional[sqlite3.Row]:
        """Exact-content lookup used for dedup (G5): identical text re-sent at
        a shifted turn must reuse the existing row instead of duplicating it."""
        cur = self.conn.execute(
            "SELECT rowid AS rid, * FROM items WHERE session=? AND content=? ORDER BY rowid LIMIT 1",
            (session, content),
        )
        return cur.fetchone()

    # --------------------------------------------------------------- sessions
    def upsert_session(self, session: str, task: str, policy_json: str) -> None:
        self.conn.execute(
            """INSERT INTO sessions (session, task, policy, created_at, updated_at)
               VALUES (?,?,?,?,?)
               ON CONFLICT(session) DO UPDATE SET
                 task=excluded.task, policy=excluded.policy, updated_at=excluded.updated_at""",
            (session, task, policy_json, _now(), _now()),
        )
        self.conn.commit()

    def get_session(self, session: str) -> Optional[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT * FROM sessions WHERE session=?", (session,)
        )
        return cur.fetchone()

    # ----------------------------------------------------------------- events
    def log_event(self, session: str, type_: str, aid: Optional[str] = None,
                  tokens_before: Optional[int] = None,
                  tokens_after: Optional[int] = None,
                  score: Optional[float] = None,
                  detail: Optional[str] = None) -> None:
        self.conn.execute(
            """INSERT INTO events (ts, session, type, aid, tokens_before,
                                   tokens_after, score, detail)
               VALUES (?,?,?,?,?,?,?,?)""",
            (_now(), session, type_, aid, tokens_before, tokens_after, score, detail),
        )
        self.conn.commit()

    def recent_events(self, session: str, limit: int = 20) -> List[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT * FROM events WHERE session=? ORDER BY id DESC LIMIT ?",
            (session, limit),
        )
        return cur.fetchall()

    def stats(self, session: str) -> Dict[str, Any]:
        row = self.conn.execute(
            """SELECT COUNT(*) AS items,
                      COALESCE(SUM(CASE WHEN evicted_at IS NOT NULL THEN 1 ELSE 0 END), 0) AS evicted_items,
                      COALESCE(SUM(CASE WHEN evicted_at IS NOT NULL THEN tokens ELSE 0 END), 0) AS archived_tokens
               FROM items WHERE session=?""",
            (session,),
        ).fetchone()
        counts: Dict[str, int] = {}
        for r in self.conn.execute(
            "SELECT type, COUNT(*) AS c FROM events WHERE session=? GROUP BY type",
            (session,),
        ):
            counts[r["type"]] = r["c"]
        return {
            "session": session,
            "items": row["items"],
            "evicted_items": row["evicted_items"],
            "archived_tokens": row["archived_tokens"],
            "events": counts,
        }

    def purge(self, session: str, before_iso: str, keep_pinned: bool = True,
              dry_run: bool = False) -> Dict[str, Any]:
        """Delete rows (and events) older than ``before_iso`` (G5 GC).

        Pinned rows are kept unless ``keep_pinned`` is False. Returns the
        counts that were (or with ``dry_run`` would be) removed."""
        pinned = self.pinned_aids(session) if keep_pinned else set()
        rows = self.conn.execute(
            "SELECT aid FROM items WHERE session=? AND created_at < ?",
            (session, before_iso),
        ).fetchall()
        aids = [r["aid"] for r in rows if r["aid"] not in pinned]
        ev = self.conn.execute(
            "SELECT COUNT(*) AS n FROM events WHERE session=? AND ts < ?",
            (session, before_iso),
        ).fetchone()["n"]
        counts = {"items": len(aids), "events": int(ev), "kept_pinned": len(pinned)}
        if not dry_run:
            for aid in aids:
                self.conn.execute(
                    "DELETE FROM items WHERE session=? AND aid=?", (session, aid))
                self.conn.execute(
                    "DELETE FROM pins WHERE session=? AND aid=?", (session, aid))
            self.conn.execute(
                "DELETE FROM events WHERE session=? AND ts < ?", (session, before_iso))
            self.conn.commit()
        return counts

    def close(self) -> None:
        self.conn.close()
