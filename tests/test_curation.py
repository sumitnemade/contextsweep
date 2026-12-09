"""v0.5 curation tests — liveness, not budget.

The whole point: a dead store is collected on a tiny, UNDER-budget request
exactly like on a huge one (DCE runs on a 10-line program too), while
enforced context (task statement, user instructions, protected tail) and
referenced stores stay alive. Budget remains only an emergency backstop.
"""
from __future__ import annotations

from contextsweep.archive import Archive
from contextsweep.manager import ContextSweep, STUB_MARK
from contextsweep.types import Policy


# ------------------------------------------------------------- fixtures
def analyze_conversation(v1_lines: int = 20, v2_lines: int = 20):
    """Anthropic-shaped 'run flutter analyze and fix all issues' session.

    Turn 2 holds analyze dump v1 (old store), turn 5 dump v2 (newest of the
    Bash::command:'flutter analyze' channel)."""
    dump_v1 = "\n".join(
        f"lib/model_{i:02d}.dart • error E{i}: unused import"
        for i in range(v1_lines)) + f"\n{v1_lines} issues found"
    dump_v2 = "\n".join(
        f"lib/model_{i:02d}.dart • info I{i}: lint note"
        for i in range(v2_lines)) + f"\n{v2_lines} infos found"
    msgs = [
        {"role": "user", "content": "Run flutter analyze and fix all issues."},   # 0 task
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1",
            "name": "Bash", "input": {"command": "flutter analyze"}}]},           # 1
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
            "content": dump_v1}]},                                                # 2 OLD STORE
        {"role": "assistant", "content": "Seen. Fixing the analyzer output now."},  # 3
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t2",
            "name": "Bash", "input": {"command": "flutter analyze"}}]},           # 4
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2",
            "content": dump_v2}]},                                                # 5 NEWEST
        {"role": "assistant", "content": "All fixed."},                           # 6
        {"role": "user", "content": "Anything else pending?"},                    # 7
    ]
    return dump_v1, dump_v2, msgs


def curation_policy(**over) -> Policy:
    p = Policy(max_context_tokens=10_000_000, response_reserve_tokens=1_000,
               protect_recent_messages=2, stale_sweep=False)
    for k, v in over.items():
        setattr(p, k, v)
    return p


def keeper(tmp_path, policy, session="t") -> ContextSweep:
    return ContextSweep(policy=policy,
                         archive=Archive(str(tmp_path / "cs.db")),
                         session=session)


def _pairing_ok(msgs) -> None:
    seen = set()
    for m in msgs:
        content = m.get("content")
        for b in (content if isinstance(content, list) else []):
            if b.get("type") == "tool_use":
                seen.add(b["id"])
            elif b.get("type") == "tool_result":
                assert b["tool_use_id"] in seen, f"orphan {b.get('tool_use_id')}"


# ------------------------------------------------------- dead stores
def test_superseded_result_collected_under_budget(tmp_path):
    dump_v1, dump_v2, msgs = analyze_conversation()
    mc = keeper(tmp_path, curation_policy()).prepare(messages=msgs)
    assert [(e.turn, e.reason) for e in mc.report.evicted] == [(2, "superseded")]
    blk = mc.messages[2]["content"][0]
    assert blk["type"] == "tool_result" and blk["content"].startswith(STUB_MARK)
    assert mc.messages[5]["content"][0]["content"] == dump_v2, "newest store kept"
    assert mc.messages[0]["content"] == "Run flutter analyze and fix all issues."
    assert mc.report.tokens_after < mc.report.tokens_before
    _pairing_ok(mc.messages)
    row = keeper(tmp_path, curation_policy()).archive  # same db file
    assert any("unused import" in r["content"] for r in row.list_items("t"))


def test_referenced_old_dump_stays_alive(tmp_path):
    dump_v1, _, msgs = analyze_conversation()
    msgs[7] = {"role": "user",
               "content": "First re-check lib/model_03.dart, then stop."}
    mc = keeper(tmp_path, curation_policy()).prepare(messages=msgs)
    assert mc.report.evicted == [], "a root still points into dump v1"
    assert mc.messages[2]["content"][0]["content"] == dump_v1


def test_duplicate_store_kept_once(tmp_path):
    same = "\n".join(f"note {i}: stable content line" for i in range(30))
    msgs = [
        {"role": "user", "content": "Summarize notes.md then verify by cat."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "r1",
            "name": "Read", "input": {"file_path": "notes.md"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r1",
            "content": same}]},
        {"role": "assistant", "content": "Read it."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "r2",
            "name": "Bash", "input": {"command": "cat notes.md"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r2",
            "content": same}]},
        {"role": "assistant", "content": "Identical, good."},
        {"role": "user", "content": "Proceed."},
    ]
    mc = keeper(tmp_path, curation_policy()).prepare(messages=msgs)
    # different channels (Read vs Bash) — only the duplicate rule catches it
    assert [(e.turn, e.reason) for e in mc.report.evicted] == [(2, "duplicate")]
    assert mc.messages[2]["content"][0]["content"].startswith(STUB_MARK)
    assert mc.messages[5]["content"][0]["content"] == same


def test_tiny_dead_store_not_stubbed(tmp_path):
    _, _, msgs = analyze_conversation(v1_lines=0, v2_lines=0)
    msgs[2]["content"][0]["content"] = "done"
    msgs[5]["content"][0]["content"] = "done again"
    mc = keeper(tmp_path, curation_policy()).prepare(messages=msgs)
    assert mc.report.evicted == [], "stubbing 'done' would grow the window"
    assert mc.messages[2]["content"][0]["content"] == "done"


def test_block_level_stubbing_keeps_live_siblings(tmp_path):
    dump_v1, dump_v2, _ = analyze_conversation()
    read_dump = "\n".join(f"src/config_{i:02d}.py: setting_{i} = {i}"
                          for i in range(25))
    conv = [
        {"role": "user", "content": "Run flutter analyze and fix all issues."},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a1", "name": "Bash",
             "input": {"command": "flutter analyze"}},
            {"type": "tool_use", "id": "a2", "name": "Read",
             "input": {"file_path": "src/config.py"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "a1", "content": dump_v1},
            {"type": "tool_result", "tool_use_id": "a2", "content": read_dump},
        ]},
        {"role": "assistant", "content": "Config looks fine; fixing analyzer issues."},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a3", "name": "Bash",
             "input": {"command": "flutter analyze"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a3",
            "content": dump_v2}]},
        {"role": "assistant", "content": "All fixed."},
        {"role": "user", "content": "Anything else pending?"},
    ]
    mc = keeper(tmp_path, curation_policy()).prepare(messages=conv)
    assert [(e.turn, e.reason) for e in mc.report.evicted] == [(2, "superseded")]
    blk0, blk1 = mc.messages[2]["content"]
    assert blk0["content"].startswith(STUB_MARK), "analyze v1 is a dead store"
    assert blk1["content"] == read_dump, "live sibling block survives"
    row = keeper(tmp_path, curation_policy()).archive
    hit = [r for r in row.list_items("t") if r["aid"] == mc.report.evicted[0].aid]
    assert hit and read_dump in hit[0]["content"], "full original archived"


def test_openai_tool_shape_supersession(tmp_path):
    dump_v1, dump_v2, _ = analyze_conversation()
    conv = [
        {"role": "user", "content": "Run flutter analyze and fix all issues."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "shell",
                          "arguments": '{"command":["flutter","analyze"]}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": dump_v1},
        {"role": "assistant", "content": "Seen."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c2", "type": "function",
             "function": {"name": "shell",
                          "arguments": '{"command":["flutter","analyze"]}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": dump_v2},
        {"role": "assistant", "content": "All fixed."},
        {"role": "user", "content": "Anything else pending?"},
    ]
    mc = keeper(tmp_path, curation_policy()).prepare(messages=conv)
    assert [(e.turn, e.reason) for e in mc.report.evicted] == [(2, "superseded")]
    assert mc.messages[2]["content"].startswith(STUB_MARK)
    assert mc.messages[5]["content"] == dump_v2


# ------------------------------------------------------- stale sweep
def test_stale_sweep_collects_old_unrelated_chatter(tmp_path):
    blob = "Let me plan the team lunch menu in detail. " * 12
    msgs = [
        {"role": "user", "content": "Run flutter analyze and fix all issues."},   # 0
        {"role": "assistant", "content": blob},                                   # 1 old + unrelated
        {"role": "user", "content": "IMPORTANT: keep the public API stable."},    # 2 old instruction
    ]
    for t in range(3, 30):
        msgs.append({"role": "assistant",
                     "content": f"Working on it, step {t}." if t % 2 else "ok"})
        if t % 2:
            msgs.append({"role": "user", "content": "continue"})
    msgs.append({"role": "user",
                 "content": "Where are we with the flutter analyze fixes?"})
    mc = keeper(tmp_path, curation_policy(stale_sweep=True)).prepare(messages=msgs)
    assert [(e.turn, e.reason) for e in mc.report.evicted] == [(1, "stale")]
    assert mc.messages[1]["content"].startswith(STUB_MARK)
    assert mc.messages[0]["content"] == "Run flutter analyze and fix all issues."
    assert mc.messages[2]["content"] == "IMPORTANT: keep the public API stable.", \
        "user instructions are enforced, never stale"
    k = keeper(tmp_path, curation_policy(stale_sweep=True))
    assert "lunch menu" in k.recall(mc.report.evicted[0].aid)["content"]


# ------------------------------------------------- mode / backstop
def test_budget_mode_is_legacy_paging(tmp_path):
    dump_v1, _, msgs = analyze_conversation()
    mc = keeper(tmp_path, curation_policy(curation_mode="budget")
                ).prepare(messages=msgs)
    assert mc.report.evicted == [], "under budget the 0.4.x trigger never fires"
    assert mc.messages[2]["content"][0]["content"] == dump_v1


def test_off_mode_is_pure_passthrough(tmp_path):
    _, _, msgs = analyze_conversation()
    mc = keeper(tmp_path, curation_policy(
        curation_mode="off", max_context_tokens=300,
        response_reserve_tokens=50)).prepare(messages=msgs)
    assert mc.report.evicted == []
    assert mc.report.tokens_after == mc.report.tokens_before


def test_backstop_still_fires_but_task_statement_survives(tmp_path):
    _, _, msgs = analyze_conversation(v1_lines=40, v2_lines=120)
    mc = keeper(tmp_path, curation_policy(
        max_context_tokens=800, response_reserve_tokens=100)).prepare(messages=msgs)
    reasons = {e.reason for e in mc.report.evicted}
    assert "superseded" in reasons and "budget" in reasons
    assert mc.messages[0]["content"] == "Run flutter analyze and fix all issues.", \
        "the task statement is enforced even by the backstop"
    assert mc.report.tokens_after <= 700
    _pairing_ok(mc.messages)


def test_pasted_first_dump_is_data_not_law(tmp_path):
    big = "\n".join(f"scaffold module {i} boilerplate" for i in range(300))
    msgs = [
        {"role": "user", "content": big},  # 2100+ tok dump, not a task statement
        {"role": "assistant", "content": "Read it."},
        {"role": "user", "content": "Now run flutter analyze and fix all issues."},
        {"role": "assistant", "content": "On it."},
    ]
    p = curation_policy(max_context_tokens=900, response_reserve_tokens=100)
    mc = keeper(tmp_path, p).prepare(messages=msgs)
    assert any(e.turn == 0 and e.reason == "budget" for e in mc.report.evicted), \
        "oversized first message is data — the backstop may collect it"
    assert mc.messages[2]["content"] == "Now run flutter analyze and fix all issues.", \
        "the (small) real task statement survives"
