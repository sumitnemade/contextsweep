"""Claude Code hook bridge tests: transcript ingest + stdout contracts."""
import json
import os
import subprocess
import sys

from contextsweep.archive import Archive
from contextsweep.cc_hook import ingest_transcript, iter_transcript
from contextsweep.manager import ContextSweep

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _write_transcript(tmp_path):
    lines = [
        json.dumps({"type": "summary", "summary": "old summary", "leafUuid": "x"}),
        json.dumps({"uuid": "u1", "sessionId": "s1", "type": "user",
                    "message": {"role": "user",
                                "content": "Plan the auth refactor. IMPORTANT: keep tokens valid."}}),
        json.dumps({"uuid": "u2", "sessionId": "s1", "type": "assistant",
                    "message": {"role": "assistant", "content": [
                        {"type": "text", "text": "Reading auth module."},
                        {"type": "tool_use", "id": "t1", "name": "read_file",
                         "input": {"path": "src/auth.py"}}]}}),
        json.dumps({"uuid": "u3", "sessionId": "s1", "type": "user",
                    "message": {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": [
                            {"type": "text",
                             "text": "def verify_token(): ... ROOT CAUSE near line 40"}]}]}}),
        json.dumps({"uuid": "u4", "sessionId": "s1", "type": "user",
                    "isSidechain": True,
                    "message": {"role": "user", "content": "sidechain grep output lorem"}}),
        json.dumps({"type": "system", "content": "meta line"}),
        "{this line is not json",
        json.dumps({"uuid": "u5", "type": "assistant",
                    "message": {"role": "assistant", "content": []}}),
    ]
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def _run_hook(tmp_path, payload, env_extra=None):
    env = dict(os.environ, PYTHONPATH=REPO, CS_DB=str(tmp_path / "cs.db"))
    env.update(env_extra or {})
    p = subprocess.run(
        [sys.executable, "-m", "contextsweep.cc_hook"],
        input=json.dumps(payload), capture_output=True, text=True,
        env=env, cwd=REPO, timeout=60,
    )
    return p


def test_iter_transcript_yields_only_message_lines(tmp_path):
    path = _write_transcript(tmp_path)
    rows = list(iter_transcript(path))
    assert [r[0] for r in rows] == [0, 1, 2, 3]  # summary/system/bad/empty skipped
    assert rows[0][1] == "user" and rows[0][2] == "text"
    assert rows[1][2] == "tool_use" and "read_file" in rows[1][3]
    assert rows[2][2] == "tool_result" and "ROOT CAUSE" in rows[2][3]
    assert rows[3][4]["isSidechain"] is True


def test_ingest_transcript_is_searchable(tmp_path):
    path = _write_transcript(tmp_path)
    db = str(tmp_path / "cs.db")
    res = ingest_transcript(path, "cc:s1", db)
    assert res["ingested"] == 4 and res["tokens"] > 0

    k = ContextSweep(archive_path=db, session="cc:s1")
    hits = k.search("root cause verify_token")
    assert hits and hits[0]["archive_id"].startswith("cs_t0002_")
    assert "ROOT CAUSE" in hits[0]["excerpt"]
    full = k.recall(hits[0]["archive_id"])
    assert "verify_token" in full["content"]

    stats = k.stats()
    assert stats["items"] == 4
    roles = {r["role"] for r in Archive(db).list_items("cc:s1")}
    assert roles == {"user", "assistant"}


def test_ingest_is_idempotent(tmp_path):
    path = _write_transcript(tmp_path)
    db = str(tmp_path / "cs.db")
    ingest_transcript(path, "cc:s1", db)
    ingest_transcript(path, "cc:s1", db)  # compaction can fire twice per session
    assert Archive(db).stats("cc:s1")["items"] == 4


def test_hook_precompact_archives_silently(tmp_path):
    path = _write_transcript(tmp_path)
    p = _run_hook(tmp_path, {
        "hook_event_name": "PreCompact", "session_id": "s1",
        "transcript_path": path, "cwd": str(tmp_path), "trigger": "auto",
    })
    assert p.returncode == 0
    assert p.stdout == "", "PreCompact stdout would become compaction instructions"
    assert "archived 4 messages" in p.stderr
    assert Archive(str(tmp_path / "cs.db")).stats("cc:s1")["items"] == 4


def test_hook_sessionstart_prints_context(tmp_path):
    path = _write_transcript(tmp_path)
    db = str(tmp_path / "cs.db")
    ingest_transcript(path, "cc:s1", db)
    p = _run_hook(tmp_path, {
        "hook_event_name": "SessionStart", "session_id": "s1",
        "transcript_path": path, "source": "startup",
    })
    assert p.returncode == 0
    assert "contextsweep archive" in p.stdout
    assert "cc:s1" in p.stdout and "contextsweep_search" in p.stdout


def test_hook_empty_transcript_path_is_safe(tmp_path):
    # anthropics/claude-code#13668: PreCompact can receive transcript_path=""
    p = _run_hook(tmp_path, {
        "hook_event_name": "PreCompact", "session_id": "s1",
        "transcript_path": "",
    })
    assert p.returncode == 0 and p.stdout == ""
    assert "transcript_path" in p.stderr


def test_hook_missing_file_and_bad_stdin_never_block(tmp_path):
    p = _run_hook(tmp_path, {"hook_event_name": "PreCompact", "session_id": "s1",
                             "transcript_path": str(tmp_path / "nope.jsonl")})
    assert p.returncode == 0 and p.stdout == ""

    p = _run_hook(tmp_path, {"hook_event_name": "PreCompact", "session_id": "s1"})
    assert p.returncode == 0 and p.stdout == ""

    env = dict(os.environ, PYTHONPATH=REPO, CS_DB=str(tmp_path / "cs.db"))
    p = subprocess.run([sys.executable, "-m", "contextsweep.cc_hook"],
                       input="not json at all", capture_output=True, text=True,
                       env=env, cwd=REPO, timeout=60)
    assert p.returncode == 0 and p.stdout == ""
