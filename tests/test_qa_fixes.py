"""Regression tests for every issue found in the QA pass."""

import pytest

from conftest import assert_pairing_valid, build_conversation, tight_policy
from contextsweep.archive import Archive
from contextsweep.blocks import message_text
from contextsweep.manager import ContextSweep, RECALL_MARK, STUB_MARK
from contextsweep.tokens import HeuristicCounter
from contextsweep.types import Item, Policy


def test_cjk_counter_counts_cjk_dense():
    c = HeuristicCounter()
    # 4 CJK chars ~ 1 token each; the old chars/4 rule said 1
    assert c.count_text("这是测试") == 4
    # pure ASCII unchanged
    assert c.count_text("abcd") == 1
    # mixed: "模块 def " = 2 CJK chars + 5 other chars -> 2 + ceil(5/4) = 4
    assert c.count_text("模块 def ") == 4
    # CJK-dense text must not collapse to chars/4
    assert c.count_text("这是一个项目脚手架示例" * 10) >= 100


def test_pin_before_evict_same_instance(tmp_path, conv):
    system, messages = conv
    db = str(tmp_path / "cs.db")
    k = ContextSweep(policy=tight_policy(max_context_tokens=100_000),
                      archive_path=db, session="s")
    probe = k.prepare(system=system, messages=messages)
    aid = next(s.aid for s in probe.report.scores if s.turn == 0)
    k.pin(aid=aid)
    k2 = ContextSweep(policy=tight_policy(), archive_path=db, session="s")
    mc = k2.prepare(system=system, messages=messages)
    assert STUB_MARK not in message_text(mc.messages[0])
    assert mc.report.evicted  # pressure relieved elsewhere
    assert all(e.aid != aid for e in mc.report.evicted)


def test_pin_before_evict_cross_instance(tmp_path, conv):
    """pin(aid) must survive even when the aid has never been archived yet."""
    system, messages = conv
    db = str(tmp_path / "cs.db")
    # the aid is deterministic: hash(role + text) at the item's turn
    import hashlib
    role, text = "user", message_text(messages[0])
    h = hashlib.md5(
        (role + "\x00" + text).encode("utf-8", "ignore"),
        usedforsecurity=False,
    ).hexdigest()[:8]
    aid = f"cs_0000_{h}"
    k1 = ContextSweep(policy=tight_policy(), archive_path=db, session="s")
    k1.pin(aid=aid)
    k2 = ContextSweep(policy=tight_policy(), archive_path=db, session="s")
    mc = k2.prepare(system=system, messages=messages)
    assert STUB_MARK not in message_text(mc.messages[0])
    # and the pin persists for yet another instance
    a = Archive(db)
    assert aid in a.pinned_aids("s")


def test_unpin_restores_evictability(tmp_path, conv):
    system, messages = conv
    db = str(tmp_path / "cs.db")
    k = ContextSweep(policy=tight_policy(), archive_path=db, session="s")
    probe = k.prepare(system=system, messages=messages)
    aid = next(s.aid for s in probe.report.scores if s.turn == 0)
    k.pin(aid=aid)
    k.unpin(aid=aid)
    mc = k.prepare(system=system, messages=messages)
    assert STUB_MARK in message_text(mc.messages[0])  # evicted again


def test_policy_from_dict_warns_on_typos():
    with pytest.warns(UserWarning, match="unknown keys"):
        p = Policy.from_dict({"max_context_token": 5})
    assert p.max_context_tokens == 100_000  # typo did not set anything
    with pytest.warns(UserWarning, match="unknown keys"):
        Policy.from_dict({"bogus_key": 1, "w_recency": 0.5})


def test_query_skips_recall_and_stub_messages(tmp_path, conv):
    system, messages = conv
    k = ContextSweep(policy=tight_policy(), archive_path=str(tmp_path / "cs.db"),
                      session="s")
    mc = k.prepare(system=system, messages=messages)
    aid = mc.report.evicted[0].aid
    mc.messages.append({"role": "user",
                        "content": f"{RECALL_MARK} {aid}\nhuge recalled dump here"})
    q = k._query_text(mc.messages)
    assert not q.startswith(RECALL_MARK)
    assert "login bug" in q  # falls back to the real user task


def test_chat_strips_native_opts_for_plain_client(tmp_path, conv):
    system, messages = conv
    k = ContextSweep(policy=tight_policy(), archive_path=str(tmp_path / "cs.db"),
                      session="s")
    captured = {}

    class _Msgs:
        def create(self, **kw):
            captured.update(kw)

            class _U:
                input_tokens = 1

            class _R:
                usage = _U()
                content = []

            return _R()

    class _PlainClient:  # deliberately no .beta namespace
        messages = _Msgs()

    with pytest.warns(UserWarning, match="beta"):
        k.chat(_PlainClient(), model="claude-sonnet-4-5", system=system,
               messages=messages)
    assert "context_management" not in captured
    assert "compaction" not in captured
    assert "betas" not in captured


def test_reevict_originals_no_duplicate_events(tmp_path, conv):
    system, messages = conv
    db = str(tmp_path / "cs.db")
    k = ContextSweep(policy=tight_policy(), archive_path=db, session="s")
    k.prepare(system=system, messages=messages)
    n_evicted_items = k.stats()["evicted_items"]
    k.prepare(system=system, messages=messages)  # originals again
    assert k.stats()["events"].get("evict", 0) == n_evicted_items
    assert k.stats()["evicted_items"] == n_evicted_items


def test_search_hits_carry_content_excerpt(tmp_path):
    system, messages = build_conversation(
        scaffold_lines=5, old_result_lines=150, auth_result_lines=100
    )
    k = ContextSweep(policy=tight_policy(), archive_path=str(tmp_path / "cs.db"),
                      session="s")
    k.prepare(system=system, messages=messages)
    hits = k.search("generated content helper", k=3)
    assert hits
    h = hits[0]
    assert 0 < len(h["excerpt"]) <= 400
    assert "file_000" in h["excerpt"]  # raw content head, not just the summary
    assert_pairing_valid  # (keep import meaningful)


def test_search_negative_k_clamps(tmp_path):
    db = str(tmp_path / "cs.db")
    a = Archive(db)
    for i in range(5):
        a.put_item("s", Item(aid=f"cs_{i:04d}_h{i}", turn=i, role="user",
                             kind="text", content=f"note {i}", tokens=10))
        a.mark_evicted("s", f"cs_{i:04d}_h{i}", 0.1, 10, 5)
    k = ContextSweep(archive_path=db, session="s")
    hits = k.search("note", k=-5)
    assert len(hits) == 1  # max(1, k) clamps, no exception, no "everything"
