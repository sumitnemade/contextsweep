"""Regression tests for the LONG_RUN multi-day findings (G1-G8)."""
import json

from conftest import build_conversation, tight_policy
from contextsweep.archive import Archive
from contextsweep.blocks import message_text
from contextsweep.cli import main
from contextsweep.manager import ContextSweep, STUB_MARK, DERIVED_MARK


def _keeper(tmp_path, session="s1", **over):
    return ContextSweep(policy=tight_policy(**over),
                         archive_path=str(tmp_path / "cs.db"), session=session)


def _doc(path, secret, lines=40):
    body = [f"[tool_result for read_file {path}]"]
    body += [f"# filler {i}: entry_{i} = {i}" for i in range(lines)]
    body.append(secret)
    return "\n".join(body)


# ---------------------------------------------------------------- G2 flush
def test_flush_archives_facts_prepare_left_behind(tmp_path):
    msgs = [
        {"role": "user", "content": "session intro"},
        {"role": "user", "content": "Decision: every POST /payments request must carry an idempotency key."},
        {"role": "assistant", "content": "Noted."},
    ]
    k = _keeper(tmp_path, max_context_tokens=100_000)
    mc = k.prepare(messages=msgs)
    assert mc.report.evicted == []          # nothing forced out (small conv)
    mc2 = k.flush(messages=msgs)            # end of session
    assert any(e.archived for e in mc2.report.evicted)
    assert STUB_MARK in message_text(mc2.messages[1])
    hits = k.search("idempotency key")
    assert hits and "idempotency" in k.recall(hits[0]["archive_id"])["content"]


def test_flush_is_idempotent(tmp_path):
    msgs = [{"role": "user", "content": _doc("src/a.py", "SECRET=one", lines=60)}]
    k = _keeper(tmp_path)
    k.flush(messages=msgs)
    n = k.stats()["items"]
    k.flush(messages=msgs)
    assert k.stats()["items"] == n


# ------------------------------------------------- G3 hygiene / G5 dedup
def test_harness_traffic_is_omitted_not_archived(tmp_path):
    msgs = [
        {"role": "tool", "content": "no hits\n"},                       # OpenAI tool feedback
        {"role": "assistant", "content": "\n"},                          # blank chatter
        {"role": "user", "content": _doc("src/big.py", "KEEP=me", lines=80)},
    ]
    k = _keeper(tmp_path)
    mc = k.flush(messages=msgs)
    assert k.stats()["items"] == 1                       # only the real doc
    assert DERIVED_MARK in message_text(mc.messages[0])
    assert DERIVED_MARK in message_text(mc.messages[1])
    hits = k.search("KEEP")
    assert hits and "KEEP=me" in k.recall(hits[0]["archive_id"])["content"]


def test_large_tool_feedback_is_still_archived(tmp_path):
    # OpenAI-shaped harnesses carry real read_file payloads in role "tool":
    # above TOOL_FEEDBACK_ARCHIVE_MIN they are archived, not omitted
    big = "x" * 1000
    msgs = [{"role": "tool", "content": f"[tool_result]\n{big}"}]
    k = _keeper(tmp_path)
    k.flush(messages=msgs)
    assert k.stats()["items"] == 1


def test_replayed_content_reuses_row_no_duplicates(tmp_path):
    system, messages = build_conversation(scaffold_lines=120)
    k = _keeper(tmp_path, max_context_tokens=2000)
    mc1 = k.prepare(system=system, messages=messages)
    aid = mc1.report.evicted[0].aid                      # turn-0 scaffold row
    n = k.stats()["items"]
    # harness replays the history with 10 leading padding turns (shifted aids)
    replay = [{"role": "user", "content": f"padding {i}"} for i in range(10)] + messages
    k.prepare(system=system, messages=replay)
    assert k.stats()["items"] == n                       # no duplicate rows (G5)
    rec = k.recall(aid)                                  # old stub still resolves
    assert rec["content"].startswith("PROJECT SCAFFOLD EXAMPLE")


def test_recall_dump_reprepare_does_not_rearchive(tmp_path):
    system, messages = build_conversation(scaffold_lines=120)
    # protect_recent_messages=0 so the appended recall dump is evictable
    # (otherwise it sits in the protected tail by design)
    k = _keeper(tmp_path, max_context_tokens=2000, protect_recent_messages=0)
    mc = k.prepare(system=system, messages=messages)
    aid = mc.report.evicted[0].aid
    k.recall_into(mc.messages, aid)
    mc2 = k.prepare(system=system, messages=mc.messages)
    # no archive row ever stores the recalled dump (G3): the scaffold content
    # exists exactly once, and the in-window dump became a stub of the original
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "cs.db"))
    n_dump_rows = conn.execute(
        "SELECT COUNT(*) FROM items WHERE content LIKE '%RECALL_MARK%'").fetchone()[0]
    n_scaffold_rows = conn.execute(
        "SELECT COUNT(*) FROM items WHERE content LIKE '%PROJECT SCAFFOLD EXAMPLE%'"
    ).fetchone()[0]
    assert n_dump_rows == 0 and n_scaffold_rows == 1
    tail = message_text(mc2.messages[-1])
    assert aid in tail and STUB_MARK in tail             # stub points at original


# ------------------------------------------------ G4 supersede / G7 hint
def test_search_flags_superseded_versions(tmp_path):
    v1 = _doc("src/config.py", 'CURRENCY="USD"', lines=30)
    v2 = _doc("src/config.py", 'CURRENCY="EUR"', lines=30)
    k = _keeper(tmp_path)
    k.flush(messages=[{"role": "user", "content": v1}])
    k.flush(messages=[{"role": "user", "content": v2}])
    hits = k.search("config currency")
    assert hits, "both versions share the path, supersede must keep one current"
    assert hits[0]["current"] is True and hits[0]["superseded_by"] is None
    older = [h for h in hits if h["superseded_by"]]
    assert older and older[0]["superseded_by"] == hits[0]["archive_id"]
    assert 'CURRENCY="EUR"' in k.recall(hits[0]["archive_id"])["content"]


def test_search_hint_on_lexical_miss(tmp_path):
    k = _keeper(tmp_path)
    k.flush(messages=[{"role": "user", "content": _doc("src/a.py", "FACT=1", lines=30)}])
    hits = k.search("zzzqqqwwx totally unrelated")
    assert hits and all(h["hint"] for h in hits)         # G7: no bare dead end
    fresh = k.search("FACT")
    assert fresh and fresh[0]["hint"] is False and fresh[0]["score"] > 0


# ------------------------------------------------------- G6 stemming
def test_singular_query_matches_plural_content(tmp_path):
    k = _keeper(tmp_path)
    k.flush(messages=[{"role": "user", "content":
        "TIMESTAMP_POLICY: all timestamps are stored as UTC ISO-8601 strings."}])
    hits = k.search("timestamp")
    assert hits and "ISO-8601" in k.recall(hits[0]["archive_id"])["content"]


# ------------------------------------------- G1 cross-session + project scope
def test_recall_falls_back_across_sessions(tmp_path):
    k1 = _keeper(tmp_path, session="day1")
    k1.flush(messages=[{"role": "user", "content": _doc("docs/x.md", "XYZZY=42", lines=20)}])
    aid = k1.search("XYZZY")[0]["archive_id"]
    k2 = _keeper(tmp_path, session="day2")               # fresh day, same DB
    rec = k2.recall(aid)                                 # previously KeyError
    assert rec["session"] == "day1" and "XYZZY=42" in rec["content"]


def test_strict_policy_blocks_cross_session_recall(tmp_path):
    k1 = _keeper(tmp_path, session="day1")
    k1.flush(messages=[{"role": "user", "content": _doc("docs/z.md", "SECRET=9", lines=20)}])
    aid = k1.search("SECRET")[0]["archive_id"]
    k2 = _keeper(tmp_path, session="day2", allow_cross_session_recall=False)
    import pytest
    with pytest.raises(KeyError):
        k2.recall(aid)                                   # isolation restored


def test_search_scope_all_spans_sessions(tmp_path):
    k1 = _keeper(tmp_path, session="day1")
    k1.flush(messages=[{"role": "user", "content": _doc("docs/y.md", "OTHER=1", lines=20)}])
    aid = k1.search("OTHER")[0]["archive_id"]
    k2 = _keeper(tmp_path, session="day2")
    hits = k2.search("OTHER", scope="all")
    assert hits and hits[0]["archive_id"] == aid and hits[0]["session"] == "day1"


# ------------------------------------------------------------- G5 purge
def test_purge_respects_cutoff_and_pins(tmp_path):
    from contextsweep.types import Item
    a = Archive(str(tmp_path / "cs.db"))
    for i in range(2):
        a.put_item("s", Item(aid=f"cs_{i:04d}_deadbeef{i}", turn=i, role="user",
                             kind="text", content=f"old content {i}", tokens=10))
        a.conn.execute("UPDATE items SET created_at=? WHERE aid=?",
                       ("2020-01-01T00:00:00+00:00", f"cs_{i:04d}_deadbeef{i}"))
    a.conn.commit()
    a.add_pin("s", "cs_0000_deadbeef0")                  # pin one OLD row
    res = a.purge("s", "2990-01-01T00:00:00+00:00", dry_run=True)
    assert res["items"] == 1                             # only the unpinned one
    res = a.purge("s", "2990-01-01T00:00:00+00:00")
    assert res["items"] == 1
    assert a.get("s", "cs_0000_deadbeef0") is not None   # pinned survives
    assert a.get("s", "cs_0001_deadbeef1") is None


# ---------------------------------------------------------- CLI surface
def test_cli_flush_and_purge(tmp_path, capsys):
    conv = tmp_path / "conv.json"
    _, messages = build_conversation(scaffold_lines=10, old_result_lines=5,
                                     auth_result_lines=5)
    conv.write_text(json.dumps({"system": "s", "messages": messages}))
    db = str(tmp_path / "cs.db")
    rc = main(["flush", str(conv), "--db", db, "--session", "s",
               "--out", str(tmp_path / "flushed.json")])
    assert rc == 0 and "flushed" in capsys.readouterr().out
    out = json.load(open(tmp_path / "flushed.json"))
    assert any(STUB_MARK in message_text(m) for m in out["messages"])

    rc = main(["purge", "--db", db, "--session", "s", "--older-than", "36500",
               "--dry-run"])
    assert rc == 0 and "would purge" in capsys.readouterr().out
    rc = main(["purge", "--db", db, "--session", "s", "--older-than", "36500"])
    assert rc == 0 and "purged" in capsys.readouterr().out


def test_cli_show_any_session_and_search_all(tmp_path, capsys):
    conv = tmp_path / "conv.json"
    _, messages = build_conversation(scaffold_lines=10, old_result_lines=5,
                                     auth_result_lines=5)
    conv.write_text(json.dumps({"system": "s", "messages": messages}))
    db = str(tmp_path / "cs.db")
    main(["run", str(conv), "--db", db, "--session", "day1", "--budget", "800"])
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        main(["search", "scaffold boilerplate", "--db", db, "--session", "day1"])
    aid = buf.getvalue().split()[0]
    capsys.readouterr()
    assert main(["show", aid, "--db", db, "--session", "other"]) == 1
    capsys.readouterr()
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["show", aid, "--db", db, "--session", "other",
                     "--any-session"]) == 0
    assert "day1" in buf.getvalue() and "PROJECT SCAFFOLD" in buf.getvalue()
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["search", "scaffold boilerplate", "--db", db,
                     "--session", "other", "--all"]) == 0
    assert aid in buf.getvalue()
