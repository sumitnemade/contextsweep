import json

from conftest import tight_policy
from contextsweep.agent_tools import CONTEXTSWEEP_TOOLS, dispatch_tool
from contextsweep.manager import ContextSweep


def _prepared_keeper(tmp_path, conv):
    system, messages = conv
    keeper = ContextSweep(
        policy=tight_policy(), archive_path=str(tmp_path / "cs.db"), session="s1"
    )
    mc = keeper.prepare(system=system, messages=messages)
    return keeper, mc


def test_tool_definitions_are_anthropic_shaped():
    names = [t["name"] for t in CONTEXTSWEEP_TOOLS]
    assert names == ["contextsweep_retrieve", "contextsweep_search"]
    for t in CONTEXTSWEEP_TOOLS:
        assert t["input_schema"]["type"] == "object"
        assert t["input_schema"]["required"]


def test_retrieve_returns_full_original(tmp_path, conv):
    keeper, mc = _prepared_keeper(tmp_path, conv)
    aid = mc.report.evicted[0].aid
    out = dispatch_tool(keeper, "contextsweep_retrieve", {"archive_id": aid})
    assert out.startswith("PROJECT SCAFFOLD EXAMPLE")


def test_retrieve_unknown_id_is_soft_error(tmp_path, conv):
    keeper, _ = _prepared_keeper(tmp_path, conv)
    out = dispatch_tool(keeper, "contextsweep_retrieve", {"archive_id": "cs_9999_x"})
    assert out.startswith("error:")
    assert "unknown archive_id" in out


def test_search_returns_json_hits(tmp_path, conv):
    keeper, _ = _prepared_keeper(tmp_path, conv)
    out = dispatch_tool(keeper, "contextsweep_search", {"query": "scaffold boilerplate"})
    hits = json.loads(out)
    assert hits and hits[0]["turn"] == 0


def test_unknown_tool_is_soft_error(tmp_path, conv):
    keeper, _ = _prepared_keeper(tmp_path, conv)
    out = dispatch_tool(keeper, "not_a_tool", {})
    assert out.startswith("error:")
