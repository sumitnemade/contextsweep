"""Offline tests for the Gemini <-> OpenAI bridge (gemini CLI / antigravity path)."""
from __future__ import annotations

import json

from contextsweep.gemini_bridge import (
    GeminiStream,
    completion_to_gemini,
    flatten_system_instruction,
    gemini_to_merged,
    gemini_to_openai,
    openai_to_gemini,
)


# ------------------------------------------------------------- request side
def test_flatten_system_instruction():
    assert flatten_system_instruction("be terse") == "be terse"
    assert flatten_system_instruction({"parts": [{"text": "a"}, {"text": "b"}]}) == "a\nb"
    assert flatten_system_instruction(None) == ""


def test_text_and_generation_config():
    body = {
        "model": "gemini-2.0-flash",
        "generationConfig": {"maxOutputTokens": 99, "stopSequences": ["END"],
                             "temperature": 0.5, "topP": 0.9},
        "systemInstruction": {"parts": [{"text": "be terse"}]},
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
    }
    out = gemini_to_openai(body, "be terse", body["contents"])
    assert out["model"] == "gemini-2.0-flash"
    assert out["max_tokens"] == 99
    assert out["stop"] == ["END"]
    assert out["temperature"] == 0.5 and out["top_p"] == 0.9
    assert out["messages"][0] == {"role": "system", "content": "be terse"}
    assert out["messages"][1] == {"role": "user", "content": "hi"}


def test_function_call_response_pairing():
    contents = [
        {"role": "user", "parts": [{"text": "run tests"}]},
        {"role": "model", "parts": [{"text": "calling"},
                                    {"functionCall": {"name": "bash",
                                                      "args": {"cmd": "pytest"}}}]},
        {"role": "user", "parts": [{"functionResponse": {
            "name": "bash", "response": {"output": "12 failed"}}}]},
    ]
    out = gemini_to_openai({"model": "g"}, "", contents)
    asst = out["messages"][1]
    assert asst["role"] == "assistant"
    assert asst["tool_calls"][0]["function"]["name"] == "bash"
    assert json.loads(asst["tool_calls"][0]["function"]["arguments"]) == {
        "cmd": "pytest"}
    tool = out["messages"][2]
    assert tool["role"] == "tool"
    assert tool["tool_call_id"] == asst["tool_calls"][0]["id"]
    assert json.loads(tool["content"]) == {"output": "12 failed"}


def test_tools_and_tool_config():
    body = {
        "tools": [{"functionDeclarations": [
            {"name": "bash", "description": "run",
             "parameters": {"type": "object", "$schema": "drop-me"}}],
            "googleSearch": {}}],
        "toolConfig": {"functionCallingConfig": {
            "mode": "ANY", "allowedFunctionNames": ["bash"]}},
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
    }
    out = gemini_to_openai(body, "", body["contents"])
    assert len(out["tools"]) == 1  # googleSearch dropped
    assert "$schema" not in out["tools"][0]["function"]["parameters"]
    assert out["tool_choice"] == {"type": "function", "function": {"name": "bash"}}


def test_inline_data_placeholder():
    contents = [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}]}]
    out = gemini_to_openai({"model": "g"}, "", contents)
    assert "[image omitted by contextsweep]" in out["messages"][0]["content"]


def test_openai_to_gemini_roundtrip():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "run"},
        {"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "bash", "arguments": "{\"cmd\": \"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "file.txt"},
    ]
    out = openai_to_gemini(messages[1:], "sys")
    assert out["systemInstruction"]["parts"][0]["text"] == "sys"
    assert out["contents"][0] == {"role": "user", "parts": [{"text": "run"}]}
    model = out["contents"][1]
    assert model["role"] == "model"
    assert model["parts"][0] == {"text": "ok"}
    assert model["parts"][1]["functionCall"]["name"] == "bash"
    resp = out["contents"][2]
    assert resp["parts"][0]["functionResponse"]["name"] == "bash"
    assert resp["parts"][0]["functionResponse"]["response"] == {"result": "file.txt"}


# ------------------------------------------------------------ response side
def test_completion_to_gemini_and_back():
    merged = {"id": "cs-1", "model": "glm-4.6",
              "choices": [{"index": 0, "finish_reason": "tool_calls",
                           "message": {"role": "assistant", "content": "done",
                                       "tool_calls": [
                                           {"id": "call_1", "type": "function",
                                            "function": {"name": "bash",
                                                         "arguments": "{\"a\": 1}"}}]}}],
              "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                        "total_tokens": 15}}
    out = completion_to_gemini(merged)
    cand = out["candidates"][0]
    assert cand["finishReason"] == "STOP"  # functionCall implies stop in gemini
    parts = cand["content"]["parts"]
    assert parts[0] == {"text": "done"}
    assert parts[1]["functionCall"]["name"] == "bash"
    assert parts[1]["functionCall"]["args"] == {"a": 1}
    assert out["usageMetadata"]["candidatesTokenCount"] == 5
    back = gemini_to_merged(out)
    assert back["choices"][0]["message"]["content"] == "done"
    assert back["choices"][0]["finish_reason"] == "stop"
    assert back["usage"]["prompt_tokens"] == 10


def test_stream_text_and_calls():
    s = GeminiStream("gemini-2.0-flash")
    ev = s.feed_line('data: {"choices":[{"delta":{"content":"FAKE"}}],"model":"m"}')
    assert len(ev) == 1
    obj = json.loads(ev[0][5:])
    assert obj["candidates"][0]["content"]["parts"][0]["text"] == "FAKE"
    assert obj["candidates"][0]["content"]["role"] == "model"
    s.feed_line('data: {"choices":[{"delta":{"content":"-OK"}}]}')
    s.feed_line("data: " + json.dumps({
        "choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_9",
             "function": {"name": "bash", "arguments": "{\"a\""}}]}}]}))
    s.feed_line("data: " + json.dumps({
        "choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": ":1}"}}]},
            "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 7}}))
    tail = s.finish()
    call_event = json.loads(tail[0][5:])
    assert call_event["candidates"][0]["content"]["parts"][0]["functionCall"] == {
        "name": "bash", "args": {"a": 1}}
    last = json.loads(tail[1][5:])
    assert last["candidates"][0]["finishReason"] == "STOP"
    assert last["usageMetadata"]["totalTokenCount"] == 10
    assert s.text == "FAKE-OK"
    blocks = s.final_parts()
    assert blocks[0] == {"type": "text", "text": "FAKE-OK"}
    assert blocks[1]["type"] == "tool_use" and blocks[1]["input"] == {"a": 1}


def test_stream_error_surface():
    s = GeminiStream("m")
    ev = s.feed_line('data: {"error": {"message": "boom"}}')
    assert s.saw_error == "boom"
    assert json.loads(ev[0][5:])["error"]["message"] == "boom"


def test_feed_merged_burst():
    s = GeminiStream("m")
    merged = {"id": "cs-2", "model": "glm",
              "choices": [{"finish_reason": "stop", "message": {
                  "role": "assistant", "content": "hello"}}],
              "usage": {"prompt_tokens": 2, "completion_tokens": 3}}
    ev = s.feed_merged(merged)
    assert len(ev) == 2  # text part + finish chunk
    assert json.loads(ev[0][5:])["candidates"][0]["content"]["parts"][0][
        "text"] == "hello"
    assert json.loads(ev[1][5:])["candidates"][0]["finishReason"] == "STOP"
    assert json.loads(ev[1][5:])["usageMetadata"]["totalTokenCount"] == 5
