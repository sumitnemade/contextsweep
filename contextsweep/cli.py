"""contextsweep command-line interface.

Commands:
  run      manage a conversation JSON ({system, messages[, task]}) -> managed JSON
  flush    archive every remaining item at session end -> stubbed JSON
  stats    per-session archive statistics + recent events
  show     print the full original content of an archived item
  search   BM25 search over the archive (current/superseded flags; --all = project scope)
  purge    delete archive rows and events older than N days
  backup   consistent snapshot of the archive (SQLite online backup API)
  pin      mark an item as never-evict
  unpin    remove the pin
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import List, Optional

from .archive import Archive
from .manager import ContextSweep
from .types import Policy


def _build_keeper(args: argparse.Namespace) -> ContextSweep:
    policy = Policy()
    if getattr(args, "budget", None):
        policy.max_context_tokens = args.budget
    if getattr(args, "reserve", None):
        policy.response_reserve_tokens = args.reserve
    return ContextSweep(
        policy=policy,
        archive_path=args.db,
        session=getattr(args, "session", "default"),
        task=(getattr(args, "task", None) or ""),
    )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="contextsweep",
        description="Automatic LLM context-window manager: keep relevant context, archive the rest.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="manage a conversation JSON ({system, messages[, task]})")
    p.add_argument("input", help="path to JSON file, or '-' for stdin")
    p.add_argument("--db", default="contextsweep.db")
    p.add_argument("--session", default="cli")
    p.add_argument("--budget", type=int, default=None, help="max_context_tokens override")
    p.add_argument("--reserve", type=int, default=None, help="response_reserve_tokens override")
    p.add_argument("--task", default=None, help="override the current-task query text")
    p.add_argument("--out", default=None, help="write result JSON to this file instead of stdout")

    p = sub.add_parser("stats", help="archive statistics for a session")
    p.add_argument("--db", default="contextsweep.db")
    p.add_argument("--session", default="default")

    p = sub.add_parser("show", help="print the full original content of an archived item")
    p.add_argument("aid")
    p.add_argument("--db", default="contextsweep.db")
    p.add_argument("--session", default="default")
    p.add_argument("--any-session", action="store_true", dest="any_session",
                   help="fall back to the whole database if the session lacks the aid")

    p = sub.add_parser("search", help="search the archive")
    p.add_argument("query")
    p.add_argument("--db", default="contextsweep.db")
    p.add_argument("--session", default="default")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--all", action="store_true", dest="all_sessions",
                   help="search every session in the database (project scope)")

    p = sub.add_parser("flush", help="archive every remaining item (end-of-session flush)")
    p.add_argument("input", help="path to conversation JSON ({system, messages})")
    p.add_argument("--db", default="contextsweep.db")
    p.add_argument("--session", default="cli")
    p.add_argument("--out", default=None, help="write the stubbed conversation JSON here")

    p = sub.add_parser("purge", help="delete old archive rows and events")
    p.add_argument("--db", default="contextsweep.db")
    p.add_argument("--session", default="default")
    p.add_argument("--older-than", type=float, default=30.0, dest="older_than",
                   help="delete rows created more than N days ago (default 30)")
    p.add_argument("--no-keep-pinned", action="store_true", dest="no_keep_pinned",
                   help="also delete pinned rows")
    p.add_argument("--dry-run", action="store_true", dest="dry_run",
                   help="report what would be deleted without deleting")

    p = sub.add_parser("backup",
                       help="consistent snapshot of the archive (SQLite online backup API)")
    p.add_argument("dest", nargs="?", default=None,
                   help="backup file path (default: <db>-backup-<timestamp>.db)")
    p.add_argument("--db", default="contextsweep.db")

    p = sub.add_parser("export",
                       help="export the whole archive as NDJSON (items, events, sessions, pins)")
    p.add_argument("--db", default="contextsweep.db")
    p.add_argument("--out", default=None,
                   help="write NDJSON here instead of stdout")
    p.add_argument("--since", default=None,
                   help="only rows created at/after this ISO-8601 timestamp")

    p = sub.add_parser("pin", help="mark an item as never-evict")
    p.add_argument("aid")
    p.add_argument("--db", default="contextsweep.db")
    p.add_argument("--session", default="default")

    p = sub.add_parser("unpin", help="remove the pin from an item")
    p.add_argument("aid")
    p.add_argument("--db", default="contextsweep.db")
    p.add_argument("--session", default="default")

    args = ap.parse_args(argv)

    if args.cmd == "run":
        raw = sys.stdin.read() if args.input == "-" else open(
            args.input, "r", encoding="utf-8"
        ).read()
        data = json.loads(raw)
        keeper = _build_keeper(args)
        mc = keeper.prepare(system=data.get("system"), messages=data.get("messages", []))
        out = {"report": mc.report.to_dict(), "messages": mc.messages}
        text = json.dumps(out, indent=2, default=str)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text)
            print(
                f"wrote {args.out}  "
                f"({mc.report.tokens_before} -> {mc.report.tokens_after} tokens, "
                f"{len(mc.report.evicted)} evicted)"
            )
        else:
            print(text)
        return 0

    if args.cmd == "flush":
        raw = sys.stdin.read() if args.input == "-" else open(
            args.input, "r", encoding="utf-8"
        ).read()
        data = json.loads(raw)
        keeper = ContextSweep(archive_path=args.db, session=args.session)
        mc = keeper.flush(system=data.get("system"), messages=data.get("messages", []))
        out = {"report": mc.report.to_dict(), "messages": mc.messages}
        text = json.dumps(out, indent=2, default=str)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text)
            print(
                f"wrote {args.out}  "
                f"(flushed {len(mc.report.evicted)} items, "
                f"archived={sum(1 for e in mc.report.evicted if e.archived)})"
            )
        else:
            print(text)
        return 0

    if args.cmd == "backup":
        arch = Archive(args.db)
        dest = args.dest or f"{args.db}-backup-{time.strftime('%Y%m%d-%H%M%S')}.db"
        res = arch.backup(dest)
        arch.log_event(None, "backup", detail=f"dest={dest}")
        print(f"backed up {res['items']} items / {res['events']} events "
              f"-> {dest}")
        return 0

    if args.cmd == "export":
        arch = Archive(args.db)
        fh = open(args.out, "w", encoding="utf-8") if args.out else None
        n = 0
        try:
            for line in arch.iter_export(since_iso=args.since):
                if fh:
                    fh.write(line + "\n")
                else:
                    print(line)
                n += 1
        finally:
            if fh:
                fh.close()
        where = args.out or "stdout"
        print(f"exported {n} records -> {where}", file=sys.stderr)
        return 0

    if args.cmd == "purge":
        keeper = ContextSweep(archive_path=args.db, session=args.session)
        res = keeper.purge(
            older_than_days=args.older_than,
            keep_pinned=not args.no_keep_pinned,
            dry_run=args.dry_run,
        )
        verb = "would purge" if args.dry_run else "purged"
        print(f"{verb}: items={res['items']} events={res['events']} "
              f"kept_pinned={res['kept_pinned']}")
        return 0

    if args.cmd == "stats":
        arch = Archive(args.db)
        s = arch.stats(args.session)
        print(
            f"session={s['session']}  items={s['items']}  "
            f"evicted={s['evicted_items']}  archived_tokens={s['archived_tokens']}"
        )
        for t, c in sorted(s["events"].items()):
            print(f"  events/{t}: {c}")
        for ev in arch.recent_events(args.session, limit=10):
            tb = ev["tokens_before"] if ev["tokens_before"] is not None else ""
            ta = ev["tokens_after"] if ev["tokens_after"] is not None else ""
            print(f"  [{ev['ts']}] {ev['type']:<8} {ev['aid'] or '-':<16} {tb}->{ta}  {ev['detail'] or ''}")
        return 0

    if args.cmd == "show":
        arch = Archive(args.db)
        row = arch.get(args.session, args.aid)
        if row is None and args.any_session:
            row = arch.get_any(args.aid)
            if row is not None:
                print(f"# note: resolved from session '{row['session']}'")
        if row is None:
            print(f"error: unknown archive_id '{args.aid}' in session '{args.session}'")
            return 1
        print(row["content"])
        return 0

    if args.cmd == "search":
        keeper = ContextSweep(archive_path=args.db, session=args.session)
        hits = keeper.search(args.query, args.k,
                             scope="all" if args.all_sessions else "session")
        if not hits:
            print("no hits")
            return 0
        if all(h.get("hint") for h in hits):
            print("# no lexical match; newest archived rows (hint)")
        for h in hits:
            flags = []
            if h.get("hint"):
                flags.append("hint")
            if h.get("superseded_by"):
                flags.append(f"superseded_by={h['superseded_by']}")
            elif not h.get("hint"):
                flags.append("current")
            print(
                f"{h['archive_id']}  score={h['score']:<9} turn={h['turn']:<4} "
                f"tokens={h['tokens']:<6} archived={h['archived']} "
                f"session={h.get('session', args.session)} archived_on={h['archived_on']}"
                + (f"  [{', '.join(flags)}]" if flags else "")
            )
            if h["summary"]:
                print(f"    {h['summary'][:140]}")
        return 0

    if args.cmd in ("pin", "unpin"):
        keeper = ContextSweep(archive_path=args.db, session=args.session)
        if args.cmd == "pin":
            keeper.pin(aid=args.aid)
        else:
            keeper.unpin(aid=args.aid)
        print(f"{args.cmd}ned {args.aid}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
