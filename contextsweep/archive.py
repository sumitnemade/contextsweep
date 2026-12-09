"""SQLite archive: evicted context, pins, sessions, and run events.

Everything the manager removes from the window lands here — nothing is ever
lost, only demoted. Composite primary key ``(session, aid)`` keeps sessions
isolated in one database file.

Thread-safety (enterprise G3): one Archive shares its connection across
threads (check_same_thread=False) so all sessions can use one file. CPython's
sqlite3 statement cache is NOT thread-safe even though SQLite itself is —
concurrent identical SQL on one connection raises InterfaceError — so every
public method is serialized through ``_conn_lock``. Statements are
sub-millisecond; this costs nothing real and makes the guarantee explicit.
"""
from __future__ import annotations

import contextvars
import functools
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from .types import Item

# Request correlation (enterprise G2): the proxy sets this per HTTP request;
# log_event appends it to the event detail so an incident can be traced from
# an access log line to an archive event and back. Lives here (leaf module)
# to avoid a circular import with proxy.py.
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "cs_request_id", default="")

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


def _serialized(fn):
    """Serialize one Archive call through the shared-connection lock."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._conn_lock:
            return fn(self, *args, **kwargs)

    return wrapper


class Archive:
    """Durable store behind the manager. Path ``:memory:`` works for tests."""

    def __init__(self, path: str = "contextsweep.db"):
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        # enterprise G3/G4: wait instead of failing with SQLITE_BUSY when a
        # CLI (backup/export) touches the same file while the proxy writes;
        # NORMAL sync pairs with WAL for fast, crash-safe commits
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self._conn_lock = threading.RLock()

    # ------------------------------------------------------------------ items
    @_serialized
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

    @_serialized
    def get(self, session: str, aid: str) -> Optional[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT * FROM items WHERE session=? AND aid=?", (session, aid)
        )
        return cur.fetchone()

    @_serialized
    def set_pinned(self, session: str, aid: str, pinned: bool) -> None:
        """Update the display flag on an archived item row (no-op if absent).

        The source of truth for pinning is the ``pins`` table — see
        :meth:`add_pin` / :meth:`remove_pin` — which works even for aids that
        have never been archived."""
        self.conn.execute(
            "UPDATE items SET pinned=? WHERE session=? AND aid=?",
            (1 if pinned else 0, session, aid),
        )
        self.conn.commit()

    @_serialized
    def add_pin(self, session: str, aid: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO pins (session, aid, created_at) VALUES (?,?,?)",
            (session, aid, _now()),
        )
        self.conn.commit()

    @_serialized
    def remove_pin(self, session: str, aid: str) -> None:
        self.conn.execute(
            "DELETE FROM pins WHERE session=? AND aid=?", (session, aid)
        )
        self.conn.commit()

    @_serialized
    def mark_evicted(self, session: str, aid: str, score: float,
                     tokens_before: int, tokens_after: int) -> None:
        self.conn.execute(
            "UPDATE items SET evicted_at=? WHERE session=? AND aid=?",
            (_now(), session, aid),
        )
        self.conn.commit()

    @_serialized
    def mark_recalled(self, session: str, aid: str) -> None:
        self.conn.execute(
            "UPDATE items SET recalled_at=? WHERE session=? AND aid=?",
            (_now(), session, aid),
        )
        self.conn.commit()

    @_serialized
    def evicted_aids(self, session: str) -> Set[str]:
        cur = self.conn.execute(
            "SELECT aid FROM items WHERE session=? AND evicted_at IS NOT NULL",
            (session,),
        )
        return {r["aid"] for r in cur.fetchall()}

    @_serialized
    def pinned_aids(self, session: str) -> Set[str]:
        """All pinned aids for a session (``pins`` table is the source of truth)."""
        cur = self.conn.execute("SELECT aid FROM pins WHERE session=?", (session,))
        return {r["aid"] for r in cur.fetchall()}

    @_serialized
    def list_items(self, session: str) -> List[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT rowid AS rid, * FROM items WHERE session=? ORDER BY turn", (session,)
        )
        return cur.fetchall()

    @_serialized
    def list_items_all(self) -> List[sqlite3.Row]:
        """Every archived row in the database, all sessions (G1 project search)."""
        cur = self.conn.execute("SELECT rowid AS rid, * FROM items ORDER BY rowid")
        return cur.fetchall()

    @_serialized
    def get_any(self, aid: str) -> Optional[sqlite3.Row]:
        """Cross-session lookup by aid within the same database (G1 fallback)."""
        cur = self.conn.execute(
            "SELECT rowid AS rid, * FROM items WHERE aid=? ORDER BY rowid LIMIT 1",
            (aid,),
        )
        return cur.fetchone()

    @_serialized
    def get_by_content(self, session: str, content: str) -> Optional[sqlite3.Row]:
        """Exact-content lookup used for dedup (G5): identical text re-sent at
        a shifted turn must reuse the existing row instead of duplicating it."""
        cur = self.conn.execute(
            "SELECT rowid AS rid, * FROM items WHERE session=? AND content=? ORDER BY rowid LIMIT 1",
            (session, content),
        )
        return cur.fetchone()

    # --------------------------------------------------------------- sessions
    @_serialized
    def upsert_session(self, session: str, task: str, policy_json: str) -> None:
        self.conn.execute(
            """INSERT INTO sessions (session, task, policy, created_at, updated_at)
               VALUES (?,?,?,?,?)
               ON CONFLICT(session) DO UPDATE SET
                 task=excluded.task, policy=excluded.policy, updated_at=excluded.updated_at""",
            (session, task, policy_json, _now(), _now()),
        )
        self.conn.commit()

    @_serialized
    def get_session(self, session: str) -> Optional[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT * FROM sessions WHERE session=?", (session,)
        )
        return cur.fetchone()

    # ----------------------------------------------------------------- events
    @_serialized
    def log_event(self, session: Optional[str], type_: str, aid: Optional[str] = None,
                  tokens_before: Optional[int] = None,
                  tokens_after: Optional[int] = None,
                  score: Optional[float] = None,
                  detail: Optional[str] = None) -> None:
        rid = request_id_var.get()
        if rid:  # correlate the event to the HTTP request that caused it
            detail = f"{detail} [req:{rid}]" if detail else f"[req:{rid}]"
        self.conn.execute(
            """INSERT INTO events (ts, session, type, aid, tokens_before,
                                   tokens_after, score, detail)
               VALUES (?,?,?,?,?,?,?,?)""",
            (_now(), session, type_, aid, tokens_before, tokens_after, score, detail),
        )
        self.conn.commit()

    @_serialized
    def recent_events(self, session: str, limit: int = 20) -> List[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT * FROM events WHERE session=? ORDER BY id DESC LIMIT ?",
            (session, limit),
        )
        return cur.fetchall()

    @_serialized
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

    @_serialized
    def count_items(self) -> int:
        """Whole-archive item count (metrics gauge, cheap aggregate)."""
        return int(self.conn.execute("SELECT COUNT(*) FROM items").fetchone()[0])

    @_serialized
    def count_events(self) -> int:
        """Whole-archive event count (metrics gauge, cheap aggregate)."""
        return int(self.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])

    # ----------------------------------------------------------------- export
    @_serialized
    def iter_export(self, since_iso: Optional[str] = None):
        """Whole-archive export as NDJSON lines (enterprise G4/SIEM/legal hold).

        Yields one JSON object per line with ``record`` in {item, event,
        session, pin} — ``record`` rather than ``kind`` because the items
        table itself has a ``kind`` column (text/tool_use/tool_result) that
        must survive unchanged. ``since_iso`` (inclusive) filters items by
        created_at and events by ts. Streams row-by-row so huge archives do
        not need to fit in memory. Includes content — the export IS the
        data, so treat the destination as sensitive."""
        for r in self.conn.execute(
                "SELECT * FROM items WHERE created_at >= ? ORDER BY rowid"
                if since_iso else
                "SELECT * FROM items ORDER BY rowid",
                (since_iso,) if since_iso else ()):
            yield json.dumps({"record": "item", **{k: r[k] for k in r.keys()}})
        for r in self.conn.execute(
                "SELECT * FROM events WHERE ts >= ? ORDER BY id"
                if since_iso else
                "SELECT * FROM events ORDER BY id",
                (since_iso,) if since_iso else ()):
            yield json.dumps({"record": "event", **{k: r[k] for k in r.keys()}})
        for r in self.conn.execute("SELECT * FROM sessions ORDER BY session"):
            yield json.dumps({"record": "session", **{k: r[k] for k in r.keys()}})
        for r in self.conn.execute("SELECT * FROM pins ORDER BY session, aid"):
            yield json.dumps({"record": "pin", **{k: r[k] for k in r.keys()}})

    # ----------------------------------------------------------------- GC
    @_serialized
    def purge_all(self, before_iso: str, dry_run: bool = False) -> Dict[str, Any]:
        """Retention across every session (enterprise G4: retention as code).

        Calls :meth:`purge` per session with pin protection on; sessions are
        harvested from both items and events (events can outlive items)."""
        sessions = [r["session"] for r in self.conn.execute(
            "SELECT DISTINCT session FROM "
            "(SELECT session FROM items UNION SELECT session FROM events) "
            "WHERE session IS NOT NULL")]
        total = {"items": 0, "events": 0, "kept_pinned": 0,
                 "sessions": len(sessions), "dry_run": dry_run}
        for s in sessions:
            res = self.purge(s, before_iso, keep_pinned=True, dry_run=dry_run)
            total["items"] += res["items"]
            total["events"] += res["events"]
            total["kept_pinned"] += res["kept_pinned"]
        return total

    @_serialized
    def backup(self, dest_path: str) -> Dict[str, Any]:
        """Consistent snapshot into ``dest_path`` via SQLite's online backup
        API (enterprise G4: no more live-file copies that tear on WAL).

        Safe to run while a proxy is writing: the backup operates on its own
        destination connection and reads a consistent committed snapshot. An
        existing destination file is overwritten page-by-page. Python >= 3.7
        only — fine, the package requires >= 3.10."""
        dest_path = os.path.abspath(dest_path)
        dest = sqlite3.connect(dest_path)
        try:
            self.conn.backup(dest)
        finally:
            dest.close()
        return {"source": os.path.abspath(self.path), "dest": dest_path,
                "items": self.count_items(), "events": self.count_events()}

    @_serialized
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

    @_serialized
    def close(self) -> None:
        self.conn.close()
