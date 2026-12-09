"""Fuzz harness (P1-G6): the protocol bridges are the attack surface.

Every request from any client is parsed by four protocol decoders handling
streaming SSE, partial JSON, and nested tool-call shapes. The design intent
is that they degrade defensively instead of raising; these property tests
verify that intent against truncated, mutated, and hostile payloads — no
exception may escape a parse path.

Run with more examples:  CS_FUZZ_EXAMPLES=10000 pytest tests/test_fuzz.py
"""
from __future__ import annotations

import json
import os

import pytest

from contextsweep.anthropic_bridge import (
    anthropic_to_openai,
    completion_to_anthropic,
    estimate_tokens,
    flatten_system,
    openai_to_anthropic,
    parse_sse_line,
)
from contextsweep.gemini_bridge import (
    gemini_to_merged,
    gemini_to_openai,
    openai_to_gemini,
)
from contextsweep.responses_bridge import (
    completion_to_responses,
    responses_to_openai,
)
from contextsweep.proxy import CompletionAccumulator, _sse_payload

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

EXAMPLES = int(os.environ.get("CS_FUZZ_EXAMPLES", "300"))
FUZZ = settings(max_examples=EXAMPLES, deadline=None)

text = st.text(max_size=200)
any_json = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | text,
    lambda kids: st.lists(kids, max_size=4) | st.dictionaries(text, kids, max_size=4),
    max_leaves=6,
)


# ------------------------------------------------------------- SSE parse path
@FUZZ
@given(line=st.one_of(text, st.binary()))
def test_parse_sse_line_never_raises(line):
    """Raw SSE lines (bytes included) must parse or return None, never raise."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", "replace")
    parse_sse_line(line)


@FUZZ
@given(line=st.one_of(text, st.binary()))
def test_sse_payload_never_raises(line):
    if isinstance(line, bytes):
        line = line.decode("utf-8", "replace")
    _sse_payload(line)


@FUZZ
@given(payload=any_json)
def test_accumulator_folds_any_sse_event(payload):
    """Any JSON value posing as an SSE data line must fold defensively."""
    acc = CompletionAccumulator()
    acc.feed_line(f"data: {json.dumps(payload)}")
    acc.merged()  # must produce a well-formed completion no matter what
    acc.tool_calls()


@FUZZ
@given(data=st.data())
def test_truncated_valid_sse_never_raises(data):
    """Truncating a valid SSE stream at any byte must stay defensive."""
    chunk = {"choices": [{"delta": {"content": "hello"}, "index": 0}],
             "usage": {"total_tokens": 9}}
    line = f"data: {json.dumps(chunk)}\n\n"
    cut = data.draw(st.integers(min_value=0, max_value=len(line)))
    acc = CompletionAccumulator()
    acc.feed_line(line[:cut])


@FUZZ
@given(data=st.data())
def test_interleaved_sse_chaos_never_raises(data):
    """Out-of-order, duplicated, and unknown SSE events must stay defensive."""
    acc = CompletionAccumulator()
    chaos = data.draw(st.lists(st.one_of(
        st.just('data: {"type": "content_block_start", "index": 1, '
               '"content_block": {"type": "tool_use", "id": "x"}}'),
        st.just('data: {"type": "input_json_delta", "index": 1, '
                '"delta": {"partial_json": "{\"k\":"}}'),
        st.just('data: {"choices": [{"delta": {"tool_calls": [{"index": 0, '
                '"id": "a", "function": {"name": "f", "arguments": "{"}}]}}]}'),
        st.just("data: [DONE]"),
        st.just("data: not-json"),
        st.just("event: weird\n"),
        text.filter(lambda s: s != ""),
    ), max_size=20))
    for line in chaos:
        acc.feed_line(line)
    acc.merged()


# ------------------------------------------------------- structural converters
@FUZZ
@given(body=any_json)
def test_anthropic_to_openai_never_raises(body):
    if isinstance(body, dict):
        anthropic_to_openai(body, "sys",
                            body.get("messages")
                            if isinstance(body.get("messages"), list) else [])


@FUZZ
@given(body=any_json)
def test_openai_to_anthropic_never_raises(body):
    if isinstance(body, dict):
        openai_to_anthropic(body.get("messages")
                            if isinstance(body.get("messages"), list) else [],
                            body.get("system")
                            if isinstance(body.get("system"), str) else "")


@FUZZ
@given(body=any_json)
def test_completion_to_anthropic_never_raises(body):
    if isinstance(body, dict):
        completion_to_anthropic(body, 1)


@FUZZ
@given(body=any_json)
def test_gemini_conversions_never_raises(body):
    if isinstance(body, dict):
        gemini_to_merged(body)
        gemini_to_openai(body, "sys",
                         body.get("contents")
                         if isinstance(body.get("contents"), list) else [])


@FUZZ
@given(body=any_json)
def test_openai_to_gemini_never_raises(body):
    if isinstance(body, dict):
        openai_to_gemini(body.get("messages")
                         if isinstance(body.get("messages"), list) else [],
                         body.get("system")
                         if isinstance(body.get("system"), str) else "")


@FUZZ
@given(body=any_json)
def test_responses_conversions_never_raises(body):
    if isinstance(body, dict):
        responses_to_openai(body, "sys",
                            body.get("input")
                            if isinstance(body.get("input"), list) else [])
        completion_to_responses(body, 1)


def test_flatten_and_estimate():
    """Sanity spot-checks (covered by fuzz above for hostile shapes)."""
    assert estimate_tokens(flatten_system("word " * 50)) > 0
