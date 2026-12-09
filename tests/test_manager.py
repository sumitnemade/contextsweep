
from conftest import assert_pairing_valid, build_conversation, tight_policy
from contextsweep.blocks import message_text
from contextsweep.manager import ContextSweep, RECALL_MARK, STUB_MARK


def _aid_of_turn(report, turn):
    for s in report.scores:
        if s.turn == turn:
            return s.aid
    raise AssertionError(f"no score for turn {turn}")


def test_evicts_stale_scaffold_within_budget(tmp_path, conv):
    system, messages = conv
    keeper = ContextSweep(
        policy=tight_policy(), archive_path=str(tmp_path / "cs.db"), session="s1"
    )
    mc = keeper.prepare(system=system, messages=messages)
    r = mc.report

    # over budget going in, within budget coming out
    assert r.tokens_before > r.budget_effective
    assert r.tokens_after <= r.budget_effective
    assert not r.budget_unmet
    assert r.evicted_tokens == sum(e.tokens_before - e.tokens_after for e in r.evicted)

    # the stale scaffold (turn 0) was the big low-relevance item: evicted first
    assert len(r.evicted) >= 1
    assert r.evicted[0].turn == 0
    assert STUB_MARK in message_text(mc.messages[0])

    # archive keeps the original, stub points at it
    aid = r.evicted[0].aid
    assert aid == _aid_of_turn(r, 0)
    rec = keeper.recall(aid)
    assert rec["content"].startswith("PROJECT SCAFFOLD EXAMPLE")
    assert str(aid) in message_text(mc.messages[0])

    # recent task turns untouched, structural pairing intact
    for i in range(13, len(mc.messages)):
        assert STUB_MARK not in message_text(mc.messages[i])
    assert_pairing_valid(mc.messages)


def test_idempotent_second_pass(tmp_path, conv):
    system, messages = conv
    keeper = ContextSweep(
        policy=tight_policy(), archive_path=str(tmp_path / "cs.db"), session="s1"
    )
    mc = keeper.prepare(system=system, messages=messages)
    mc2 = keeper.prepare(system=system, messages=mc.messages)
    assert mc2.report.evicted == []
    assert mc2.report.tokens_after == mc.report.tokens_after


def test_pinned_item_never_evicted(tmp_path, conv):
    system, messages = conv
    db = str(tmp_path / "cs.db")
    keeper1 = ContextSweep(policy=tight_policy(), archive_path=db, session="s1")
    mc1 = keeper1.prepare(system=system, messages=messages)
    scaffold_aid = mc1.report.evicted[0].aid

    keeper2 = ContextSweep(policy=tight_policy(), archive_path=db, session="s1")
    keeper2.pin(aid=scaffold_aid)
    mc2 = keeper2.prepare(system=system, messages=messages)
    assert STUB_MARK not in message_text(mc2.messages[0])
    assert mc2.report.evicted  # pressure was relieved elsewhere instead
    assert all(e.aid != scaffold_aid for e in mc2.report.evicted)


def test_recent_messages_protected(tmp_path, conv):
    system, messages = conv
    keeper = ContextSweep(
        policy=tight_policy(max_context_tokens=2000),
        archive_path=str(tmp_path / "cs.db"),
        session="s1",
    )
    mc = keeper.prepare(system=system, messages=messages)
    last = len(mc.messages)
    for i in range(last - 4, last):
        assert STUB_MARK not in message_text(mc.messages[i])
    assert mc.report.evicted  # still evicted whatever it could


def test_tool_result_stub_keeps_pairing(tmp_path):
    system, messages = build_conversation(
        scaffold_lines=5, old_result_lines=150, auth_result_lines=100
    )
    keeper = ContextSweep(
        policy=tight_policy(), archive_path=str(tmp_path / "cs.db"), session="s1"
    )
    mc = keeper.prepare(system=system, messages=messages)
    assert mc.report.evicted
    # turn 2 = first old tool_result: stubbed, but tool_use_id must survive
    blk = mc.messages[2]["content"][0]
    assert blk["type"] == "tool_result"
    assert blk["tool_use_id"] == "tu_0"
    assert STUB_MARK in blk["content"]
    assert_pairing_valid(mc.messages)


def test_recall_into_appends_message(tmp_path, conv):
    system, messages = conv
    keeper = ContextSweep(
        policy=tight_policy(), archive_path=str(tmp_path / "cs.db"), session="s1"
    )
    mc = keeper.prepare(system=system, messages=messages)
    aid = mc.report.evicted[0].aid
    n_before = len(mc.messages)
    keeper.recall_into(mc.messages, aid)
    assert len(mc.messages) == n_before + 1
    assert RECALL_MARK in mc.messages[-1]["content"]
    assert "PROJECT SCAFFOLD EXAMPLE" in mc.messages[-1]["content"]


def test_search_finds_archived_content(tmp_path, conv):
    system, messages = conv
    keeper = ContextSweep(
        policy=tight_policy(), archive_path=str(tmp_path / "cs.db"), session="s1"
    )
    keeper.prepare(system=system, messages=messages)
    hits = keeper.search("scaffold boilerplate", k=3)
    assert hits and hits[0]["turn"] == 0 and hits[0]["archived"] is True


def test_protect_first_turn_flag(tmp_path, conv):
    system, messages = conv
    keeper = ContextSweep(
        policy=tight_policy(protect_first_turn=True),
        archive_path=str(tmp_path / "cs.db"),
        session="s1",
    )
    mc = keeper.prepare(system=system, messages=messages)
    assert STUB_MARK not in message_text(mc.messages[0])
    assert mc.report.evicted  # budget pressure handled without touching turn 0


def test_clear_tool_inputs_option(tmp_path, conv):
    system, messages = conv
    keeper = ContextSweep(
        policy=tight_policy(clear_tool_inputs=True, protect_first_turn=True),
        archive_path=str(tmp_path / "cs.db"),
        session="s1",
    )
    mc = keeper.prepare(system=system, messages=messages)
    archived_inputs = []
    for m in mc.messages:
        for b in (m["content"] if isinstance(m["content"], list) else []):
            if b.get("type") == "tool_use" and isinstance(b.get("input"), dict):
                if "contextsweep_archived" in b["input"]:
                    archived_inputs.append(b)
    assert archived_inputs  # at least one tool_use input was cleared
    assert all(b["id"] for b in archived_inputs)  # ids survive for pairing
    assert_pairing_valid(mc.messages)


def test_budget_unmet_is_reported(tmp_path, conv):
    system, messages = conv
    keeper = ContextSweep(
        policy=tight_policy(max_context_tokens=10, response_reserve_tokens=1),
        archive_path=str(tmp_path / "cs.db"),
        session="s1",
    )
    mc = keeper.prepare(system=system, messages=messages)
    assert mc.report.budget_unmet is True  # protected tail alone exceeds it


def test_policy_from_dict_ignores_unknown_keys():
    from contextsweep.types import Policy

    p = Policy.from_dict({"max_context_tokens": 123, "nope": 1})
    assert p.max_context_tokens == 123
    assert p.w_recency == 0.35
