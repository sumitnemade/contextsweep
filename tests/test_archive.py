import json

from contextsweep.archive import Archive
from contextsweep.types import Item


def _item(aid="cs_0001_deadbeef", turn=1):
    return Item(
        aid=aid, turn=turn, role="user", kind="text",
        content="the original scaffold content " * 5, tokens=42,
    )


def test_put_get_roundtrip(tmp_path):
    a = Archive(str(tmp_path / "db.sqlite"))
    a.put_item("s1", _item())
    row = a.get("s1", "cs_0001_deadbeef")
    assert row is not None
    assert row["content"].startswith("the original scaffold")
    assert row["tokens"] == 42
    assert row["evicted_at"] is None


def test_sessions_are_isolated(tmp_path):
    a = Archive(str(tmp_path / "db.sqlite"))
    a.put_item("s1", _item())
    assert a.get("s2", "cs_0001_deadbeef") is None
    a.put_item("s2", _item(turn=9))
    assert a.get("s2", "cs_0001_deadbeef")["turn"] == 9
    assert a.get("s1", "cs_0001_deadbeef")["turn"] == 1


def test_evict_recall_and_pins(tmp_path):
    a = Archive(str(tmp_path / "db.sqlite"))
    a.put_item("s1", _item())
    assert a.evicted_aids("s1") == set()

    a.mark_evicted("s1", "cs_0001_deadbeef", 0.31, 100, 45)
    assert a.evicted_aids("s1") == {"cs_0001_deadbeef"}

    a.mark_recalled("s1", "cs_0001_deadbeef")
    assert a.get("s1", "cs_0001_deadbeef")["recalled_at"] is not None

    a.add_pin("s1", "cs_0001_deadbeef")
    assert a.pinned_aids("s1") == {"cs_0001_deadbeef"}
    a.set_pinned("s1", "cs_0001_deadbeef", True)  # display flag on the row
    assert a.get("s1", "cs_0001_deadbeef")["pinned"] == 1
    a.remove_pin("s1", "cs_0001_deadbeef")
    assert a.pinned_aids("s1") == set()


def test_list_items_ordered_by_turn(tmp_path):
    a = Archive(str(tmp_path / "db.sqlite"))
    a.put_item("s1", _item("cs_0002_b", turn=2))
    a.put_item("s1", _item("cs_0000_a", turn=0))
    rows = a.list_items("s1")
    assert [r["turn"] for r in rows] == [0, 2]


def test_session_upsert(tmp_path):
    a = Archive(str(tmp_path / "db.sqlite"))
    a.upsert_session("s1", "task one", json.dumps({"max_context_tokens": 100}))
    a.upsert_session("s1", "task two", "{}")
    row = a.get_session("s1")
    assert row["task"] == "task two"
    assert json.loads(row["policy"]) == {}


def test_stats_and_events(tmp_path):
    a = Archive(str(tmp_path / "db.sqlite"))
    a.put_item("s1", _item())
    a.mark_evicted("s1", "cs_0001_deadbeef", 0.2, 100, 45)
    a.log_event("s1", "evict", aid="cs_0001_deadbeef", tokens_before=100,
                tokens_after=45, score=0.2, detail="text turn=1")
    a.log_event("s1", "recall", aid="cs_0001_deadbeef")
    s = a.stats("s1")
    assert s["items"] == 1
    assert s["evicted_items"] == 1
    assert s["archived_tokens"] == 42
    assert s["events"]["evict"] == 1 and s["events"]["recall"] == 1
    assert len(a.recent_events("s1", limit=5)) == 2
