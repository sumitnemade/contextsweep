from contextsweep.native import (
    CLEAR_THINKING_STRATEGY,
    CLEAR_TOOL_USES_STRATEGY,
    COMPACT_BETA,
    CONTEXT_EDITING_BETA,
    native_request_options,
)
from contextsweep.types import Policy


def test_default_options_match_documented_api():
    opts = native_request_options(Policy())
    edits = opts["context_management"]["edits"]
    assert edits[0]["type"] == CLEAR_TOOL_USES_STRATEGY
    assert edits[0]["trigger"] == {"input_tokens": 100_000}
    assert edits[0]["keep"] == 3
    assert "contextsweep_retrieve" in edits[0]["exclude_tools"]
    assert opts["betas"] == [CONTEXT_EDITING_BETA]
    assert "compaction" not in opts
    assert "clear_at_least" not in edits[0]


def test_optional_fields_included_when_set():
    p = Policy(
        native_trigger_tokens=50_000,
        native_keep_tool_uses=1,
        native_clear_at_least_tokens=20_000,
        clear_tool_inputs=True,
        native_clear_thinking=True,
    )
    opts = native_request_options(p)
    edits = opts["context_management"]["edits"]
    assert edits[0]["trigger"] == {"input_tokens": 50_000}
    assert edits[0]["keep"] == 1
    assert edits[0]["clear_at_least"] == {"input_tokens": 20_000}
    assert edits[0]["clear_tool_inputs"] is True
    assert edits[1]["type"] == CLEAR_THINKING_STRATEGY


def test_compaction_beta_appended():
    p = Policy(native_compaction_beta=True, native_compaction_body={"mode": "threshold"})
    opts = native_request_options(p)
    assert COMPACT_BETA in opts["betas"]
    assert opts["compaction"] == {"mode": "threshold"}


def test_editing_disabled_leaves_no_edit_keys():
    p = Policy(native_context_editing=False, native_compaction_beta=False)
    opts = native_request_options(p)
    assert "context_management" not in opts
    assert opts["betas"] == []
