"""Offline tests for the Anthropic <-> OpenAI bridge (zai /v1/messages path)."""
from __future__ import annotations

import json

from contextsweep.anthropic_bridge import (
    AnthropicStream,
    anthropic_to_openai,
    completion_to_anthropic,
    estimate_tokens,
    flatten_system,
)


# ------------------------------------------------------------- request side
def test_flatten_system_str_and_blocks():
    assert flatten_system("hello") == "hello"
    assert flatten_system([{"type": "text", "text": "a"},
                           {"type": "text", "text": "b"}]) == "a\nb"
    assert flatten_system(None) == ""


def test_tools_and_choice_translation():
    body = {
        "model": "glm-4.6", "max_tokens": 512,
        "system": [{"type": "text", "text": "sys"}],
        "tools": [{"name": "Bash", "description": "run",
                   "input_schema": {"$schema": "http://x", "type": "object",
                                    "properties": {}}}],
        "tool_choice": {"type": "auto"},
        "messages": [{"role": "user", "content": "hi"}],
    }
    p = anthropic_to_openai(body, "sys", body["messages"])
    assert p["model"] == "glm-4.6" and p["max_tokens"] == 512
    assert p["messages"][0] == {"role": "system", "content": "sys"}
    assert p["messages"][1] == {"role": "user", "content": "hi"}
    assert p["tools"] == [{"type": "function", "function": {
        "name": "Bash", "description": "run",
        "parameters": {"type": "object", "properties": {}}}}]  # $schema stripped
    assert p["tool_choice"] == "auto"


def test_tool_use_and_result_roundtrip_shape():
    msgs = [
        {"role": "user", "content": "run ls"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "checking"},
            {"type": "tool_use", "id": "tu_1", "name": "Bash",
             "input": {"command": "ls"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu_1",
             "content": "file1\nfile2"}]},
    ]
    p = anthropic_to_openai({"model": "m"}, "", msgs)
    assert p["messages"][0] == {"role": "user", "content": "run ls"}
    a = p["messages"][1]
    assert a["role"] == "assistant" and a["content"] == "checking"
    assert a["tool_calls"] == [{"id": "tu_1", "type": "function",
                                "function": {"name": "Bash",
                                             "arguments": '{"command": "ls"}'}}]
    t = p["messages"][2]
    assert t["role"] == "tool" and t["tool_call_id"] == "tu_1"
    assert t["content"] == "file1\nfile2"


def test_parallel_results_and_error_result():
    msgs = [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "R", "input": {}},
            {"type": "tool_use", "id": "b", "name": "R", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "a", "content": "ok"},
            {"type": "tool_result", "tool_use_id": "b", "content": "boom",
             "is_error": True}]},
    ]
    p = anthropic_to_openai({"model": "m"}, "", msgs)
    tools = [m for m in p["messages"] if m["role"] == "tool"]
    assert [t["tool_call_id"] for t in tools] == ["a", "b"]
    assert tools[1]["content"] == "[error] boom"


def test_thinking_and_image_blocks_dropped():
    msgs = [
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hmm", "signature": "x"},
            {"type": "text", "text": "answer"}]},
        {"role": "user", "content": [
            {"type": "image", "source": {"data": "..."}},
            {"type": "text", "text": "see?"}]},
    ]
    p = anthropic_to_openai({"model": "m"}, "", msgs)
    assert p["messages"][0]["content"] == "answer"
    assert p["messages"][1]["content"] == "[image omitted by contextsweep]\nsee?"


def test_tool_choice_any_and_named():
    p = anthropic_to_openai({"tool_choice": {"type": "any"}}, "", [])
    assert p["tool_choice"] == "required"
    p = anthropic_to_openai({"tool_choice": {"type": "tool", "name": "Read"}},
                            "", [])
    assert p["tool_choice"] == {"type": "function", "function": {"name": "Read"}}


# ------------------------------------------------------------- response side
def test_completion_to_anthropic_text_and_tools():
    merged = {
        "id": "cs-1", "model": "glm-4.6",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "let me check",
            "tool_calls": [{"id": "call_9", "type": "function",
                            "function": {"name": "Bash",
                                         "arguments": '{"command": ["ls"]}'}}]}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }
    m = completion_to_anthropic(merged, input_tokens=99)
    assert m["type"] == "message" and m["role"] == "assistant"
    assert m["stop_reason"] == "tool_use"
    assert m["usage"] == {"input_tokens": 99, "output_tokens": 7}
    assert m["content"][0] == {"type": "text", "text": "let me check"}
    assert m["content"][1] == {"type": "tool_use", "id": "call_9",
                               "name": "Bash", "input": {"command": ["ls"]}}


def test_completion_to_anthropic_broken_args_survive():
    merged = {"id": "x", "model": "m", "choices": [{"finish_reason": "stop",
        "message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c", "type": "function", "function": {
                "name": "W", "arguments": "{not json"}}]}}], "usage": {}}
    m = completion_to_anthropic(merged, input_tokens=1)
    assert m["content"][0]["type"] == "tool_use"
    assert m["content"][0]["input"].get("_raw") == "{not json"


# ------------------------------------------------------------- streaming side
_OAI_TEXT = [
    'data: {"choices":[{"delta":{"role":"assistant","content":"Hello"}}]}',
    'data: {"choices":[{"delta":{"content":" world"}}]}',
]
_OAI_TOOLS = [
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
    '"function":{"name":"Bash","arguments":"{\\"command\\""}}]}}]}',
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
    '"function":{"arguments":": \\"ls\\"}"}}]}}]}',
    'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],'
    '"usage":{"prompt_tokens":10,"completion_tokens":6}}',
    "data: [DONE]",
]


def _parse_events(event_strs):
    out = []
    for ev in event_strs:
        lines = ev.strip("\n").split("\n")
        etypes = [l[7:] for l in lines if l.startswith("event: ")]
        datas = [l[6:] for l in lines if l.startswith("data: ")]
        assert len(etypes) == 1 and len(datas) == 1, ev[:80]
        obj = json.loads(datas[0])
        assert obj.get("type") == etypes[0], f"type/event mismatch: {ev[:80]}"
        out.append(obj)
    return out


def test_stream_full_sequence():
    s = AnthropicStream(model="glm-4.6", input_tokens=42)
    events = _parse_events(s.start())
    for line in _OAI_TEXT + _OAI_TOOLS:
        events += _parse_events(s.feed_line(line))
    events += _parse_events(s.finish())
    types = [e["type"] for e in events]
    assert types[0] == "message_start"
    assert types[-1] == "message_stop"
    assert types.count("message_delta") == 1
    md = next(e for e in events if e["type"] == "message_delta")
    assert md["delta"]["stop_reason"] == "tool_use"
    assert md["usage"]["output_tokens"] == 6
    # block sequence: text block opened/closed before the tool block
    starts = [e for e in events if e["type"] == "content_block_start"]
    assert [b["content_block"]["type"] for b in starts] == ["text", "tool_use"]
    assert starts[1]["content_block"]["id"] == "call_1"
    assert starts[1]["content_block"]["name"] == "Bash"
    deltas = [e for e in events if e["type"] == "content_block_delta"]
    assert "".join(d["delta"]["text"] for d in deltas
                   if d["delta"]["type"] == "text_delta") == "Hello world"
    partial = "".join(d["delta"]["partial_json"] for d in deltas
                      if d["delta"]["type"] == "input_json_delta")
    assert json.loads(partial) == {"command": "ls"}
    assert s.final_blocks()[1]["input"] == {"command": "ls"}
    assert s.text == "Hello world"


def test_stream_indices_sequential_no_overlap():
    s = AnthropicStream(model="m", input_tokens=1)
    events = _parse_events(s.start())
    for line in _OAI_TEXT + _OAI_TOOLS:
        events += _parse_events(s.feed_line(line))
    events += _parse_events(s.finish())
    idx_seq = [(e["type"], e.get("index")) for e in events
               if e["type"].startswith("content_block")]
    # indices never decrease within the run and stops precede next starts
    seen_stop = False
    last = -1
    for t, i in idx_seq:
        if t == "content_block_stop":
            seen_stop = True
        else:
            if seen_stop:
                assert i > last, f"block reused after stop: {t} {i}"
                seen_stop = False
            else:
                assert i == last or i == last + 1, f"gap {t} {i}"
        if t != "content_block_stop":
            last = max(last, i)


def test_stream_error_event_midway():
    s = AnthropicStream(model="m", input_tokens=1)
    evs = _parse_events(s.start() + s.feed_line(_OAI_TEXT[0]))
    evs += _parse_events(s.feed_line(
        'data: {"error": {"message": "429 too many requests"}}'))
    assert s.saw_error and "429" in s.saw_error
    assert evs[-1]["type"] == "error"
    assert evs[-1]["error"]["message"].startswith("429")


def test_stream_empty_reply_still_wellformed():
    s = AnthropicStream(model="m", input_tokens=3)
    events = _parse_events(s.start() + s.feed_line(
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}'))
    events += _parse_events(s.finish())
    assert events[-1]["type"] == "message_stop"
    blocks = s.final_blocks()
    assert blocks == [{"type": "text", "text": ""}]


def test_estimate_tokens_cjk_and_ascii():
    assert estimate_tokens("abcd" * 100) >= 90
    assert estimate_tokens("上下文管理" * 10) >= 38
