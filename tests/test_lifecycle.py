"""Data-lifecycle tests (P1-G4): NDJSON export, purge_all, retention as code."""
from __future__ import annotations

import json
import sqlite3

from contextsweep.archive import Archive
from contextsweep.cli import main as cli_main
from contextsweep.manager import ContextSweep
from contextsweep.proxy import apply_retention


def _seed(db: str, session: str = "s1") -> None:
    keeper = ContextSweep(archive_path=db, session=session)
    keeper.flush(messages=[{"role": "user",
                            "content": f"export payload for {session} "
                                       + "filler " * 10}])


def test_export_ndjson(tmp_path, capsys):
    db = str(tmp_path / "x.db")
    _seed(db, "alpha")
    _seed(db, "beta")
    rc = cli_main(["export", "--db", db, "--out", str(tmp_path / "out.ndjson")])
    assert rc == 0
    recs = [json.loads(l) for l in
            open(tmp_path / "out.ndjson", encoding="utf-8")]
    recs_by_tag = {r["record"] for r in recs}
    assert {"item", "event"} <= recs_by_tag
    blob = json.dumps(recs)
    assert "export payload for alpha" in blob
    assert "export payload for beta" in blob
    # stdout carries only data (nothing); the summary goes to stderr
    captured = capsys.readouterr()
    assert captured.out.strip() == ""
    assert "exported" in captured.err


def test_export_stdout_is_pure_ndjson(tmp_path, capsys):
    db = str(tmp_path / "x.db")
    _seed(db)
    rc = cli_main(["export", "--db", db])
    assert rc == 0
    out = capsys.readouterr()
    lines = [l for l in out.out.splitlines() if l.strip()]
    parsed = [json.loads(l) for l in lines]  # every line is valid JSON
    assert any(r["record"] == "item" for r in parsed)


def test_export_since_filter(tmp_path):
    db = str(tmp_path / "x.db")
    _seed(db)
    conn = sqlite3.connect(db)
    conn.execute("UPDATE items SET created_at = '2000-01-01T00:00:00+00:00'")
    conn.commit()
    conn.close()
    _seed2 = ContextSweep(archive_path=db, session="fresh")
    _seed2.flush(messages=[{"role": "user",
                            "content": "new row content " + "z" * 120}])
    rc = cli_main(["export", "--db", db, "--since", "2026-01-01T00:00:00+00:00",
                   "--out", str(tmp_path / "since.ndjson")])
    assert rc == 0
    blob = open(tmp_path / "since.ndjson", encoding="utf-8").read()
    assert "new row content" in blob
    assert "2000-01-01" not in blob


def test_purge_all_and_retention(tmp_path):
    db = str(tmp_path / "x.db")
    _seed(db, "old-session")
    conn = sqlite3.connect(db)
    conn.execute("UPDATE items SET created_at = '2000-01-01T00:00:00+00:00'")
    conn.execute("UPDATE events SET ts = '2000-01-01T00:00:00+00:00'")
    conn.commit()
    conn.close()
    keeper = ContextSweep(archive_path=db, session="new-session")
    keeper.flush(messages=[{"role": "user",
                            "content": "keep me " + "y" * 120}])
    arch = Archive(db)
    # pin an old row so retention protects it
    arch.add_pin("old-session", "stub-unknown")  # pins table row, not items
    res = arch.purge_all("2026-01-01T00:00:00+00:00", dry_run=True)
    assert res["dry_run"] and res["items"] >= 1
    res = arch.purge_all("2026-01-01T00:00:00+00:00")
    assert res["items"] >= 1 and res["events"] >= 1
    conn = sqlite3.connect(db)
    dates = [r[0] for r in conn.execute("SELECT created_at FROM items")]
    conn.close()
    assert all(d >= "2026-01-01" for d in dates)


def test_apply_retention_disabled_and_enabled(tmp_path):
    db = str(tmp_path / "x.db")
    _seed(db)
    arch = Archive(db)
    assert apply_retention(arch, 0) is None  # 0 = off
    logs = []
    res = apply_retention(arch, 30, log=lambda **rec: logs.append(rec))
    assert res is not None and logs and logs[-1]["dir"] == "retention"
    assert "retention_days" in logs[-1]
