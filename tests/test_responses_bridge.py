"""Offline tests for the OpenAI Responses API bridge (codex path)."""
from __future__ import annotations

import json

from contextsweep.responses_bridge import (
    ResponsesStream,
    completion_to_responses,
    responses_to_openai,
)


# ------------------------------------------------------------- request side
def test_string_input():
    out = responses_to_openai({"model": "gpt-5"}, "be terse",
                              [{"type": "message", "role": "user",
                                "content": "hi"}])
    assert out["messages"][0] == {"role": "system", "content": "be terse"}
    assert out["messages"][1] == {"role": "user", "content": "hi"}


def test_plain_string_input():
    out = responses_to_openai({"model": "g"}, "", ["just do it"])
    assert out["messages"] == [{"role": "user", "content": "just do it"}]


def test_function_call_roundtrip():
    items = [
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "run tests"}]},
        {"type": "function_call", "call_id": "call_42", "name": "bash",
         "arguments": "{\"cmd\": \"pytest\"}"},
        {"type": "function_call_output", "call_id": "call_42",
         "output": "12 failed"},
        {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "done"}]},
    ]
    out = responses_to_openai({"model": "g"}, "", items)
    assert out["messages"][0] == {"role": "user", "content": "run tests"}
    asst = out["messages"][1]
    assert asst["tool_calls"][0]["id"] == "call_42"
    assert asst["tool_calls"][0]["function"]["name"] == "bash"
    assert out["messages"][2] == {"role": "tool", "tool_call_id": "call_42",
                                  "content": "12 failed"}
    assert out["messages"][3] == {"role": "assistant", "content": "done"}


def test_flat_tools_and_choice():
    body = {"model": "g",
            "tools": [{"type": "function", "name": "bash", "description": "run",
                       "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "bash"},
            "max_output_tokens": 77}
    out = responses_to_openai(body, "", [])
    assert out["tools"][0]["function"]["name"] == "bash"
    assert out["tool_choice"] == {"type": "function", "function": {"name": "bash"}}
    assert out["max_tokens"] == 77


def test_reasoning_items_dropped():
    out = responses_to_openai({"model": "g"}, "sys", [
        {"type": "reasoning", "summary": []},
        {"type": "item_reference", "id": "item_1"},
        {"type": "message", "role": "developer", "content": "dev plumbing"},
        {"type": "message", "role": "user", "content": "hi"},
    ])
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["system", "user"]  # instructions -> system; dev/reasoning dropped


# ------------------------------------------------------------ response side
def test_completion_to_responses():
    merged = {"id": "cs-1", "model": "glm-4.6",
              "choices": [{"finish_reason": "tool_calls", "message": {
                  "role": "assistant", "content": "checking",
                  "tool_calls": [{"id": "call_42", "type": "function",
                                  "function": {"name": "bash",
                                               "arguments": "{\"cmd\": \"ls\"}"}}]}}],
              "usage": {"prompt_tokens": 8, "completion_tokens": 4}}
    out = completion_to_responses(merged, 8)
    assert out["object"] == "response" and out["status"] == "completed"
    assert out["output"][0]["type"] == "message"
    assert out["output"][0]["content"][0]["text"] == "checking"
    fc = out["output"][1]
    assert fc["type"] == "function_call" and fc["call_id"] == "call_42"
    assert fc["name"] == "bash"
    assert out["usage"]["input_tokens"] == 8
    assert out["usage"]["output_tokens"] == 4
    assert out["output_text"] == "checking"


def test_incomplete_on_length():
    merged = {"id": "cs", "model": "m", "choices": [{
        "finish_reason": "length", "message": {"role": "assistant",
                                               "content": "half"}}]}
    out = completion_to_responses(merged, 1)
    assert out["status"] == "incomplete"
    assert out["incomplete_details"] == {"reason": "max_output_tokens"}


def test_stream_event_sequence():
    s = ResponsesStream("gpt-5", 10)
    events = s.start()
    types = [e.split("\n")[0][7:] for e in events]
    assert types == ["response.created", "response.in_progress"]
    created = json.loads(events[0].split("\n", 1)[1][5:])
    assert created["type"] == "response.created"
    assert created["response"]["object"] == "response"

    ev = s.feed_line('data: {"choices":[{"delta":{"content":"FAKE"}}]}')
    assert "response.output_text.delta" in ev[0]
    assert json.loads(ev[0].split("\n", 1)[1][5:])["delta"] == "FAKE"
    s.feed_line('data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
                '"id":"call_7","function":{"name":"bash"}}]}}]}')
    s.feed_line('data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
                '"function":{"arguments":"{}"}}]},'
                '"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,'
                '"completion_tokens":2}}')
    tail = s.finish()
    tail_types = [json.loads(e.split("\n", 1)[1][5:])["type"] for e in tail]
    assert tail_types[-1] == "response.completed"
    done_items = [json.loads(e.split("\n", 1)[1][5:])["item"] for e in tail
                  if "output_item.done" in e]
    assert done_items[0]["type"] == "message"
    assert done_items[0]["content"][0]["text"] == "FAKE"
    assert done_items[1]["type"] == "function_call"
    assert done_items[1]["call_id"] == "call_7"
    final = json.loads(tail[-1].split("\n", 1)[1][5:])["response"]
    assert final["usage"]["output_tokens"] == 2
    assert len(final["output"]) == 2


def test_feed_merged_burst():
    s = ResponsesStream("gpt-5", 5)
    merged = {"id": "cs-9", "model": "glm", "choices": [{
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "hello there"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
    events = s.feed_merged(merged)
    types = [e.split("\n")[0][7:] for e in events]
    assert types[0] == "response.created"
    assert "response.output_text.delta" in types
    assert types[-1] == "response.completed"
    final = json.loads(events[-1].split("\n", 1)[1][5:])["response"]
    assert final["output_text"] == "hello there"
    assert final["usage"]["total_tokens"] == 7
