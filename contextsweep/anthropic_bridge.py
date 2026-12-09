"""Anthropic <-> OpenAI protocol bridge (pure Python, stdlib only).

Lets the ``zai`` backend serve Anthropic-protocol clients (claude code) by
translating on the fly:

    claude code ──/v1/messages──► bridge.to_openai ──► zai node helper ──► GLM
    claude code ◄──SSE events──── bridge.stream ◄──── OpenAI deltas ◄──────┘

The node helper (backends/zai_backend.mjs) is untouched: it keeps its
whitelist, retry/backoff and stream handling. Everything protocol-shaped
lives here so it can be unit-tested offline.

Coverage notes
--------------
* tool_use  <-> tool_calls (ids preserved both ways: pairing invariant)
* tool_result <-> role-"tool" messages (multiple results -> multiple messages,
  in order, directly after the assistant call message — OpenAI constraint)
* thinking / redacted_thinking / image blocks are dropped (GLM has no
  equivalent here); images become a placeholder note
* tool_choice: auto|any|tool -> auto|required|{"type":"function",...}
* tools: input_schema -> function.parameters ($schema stripped)
* stop_reason: tool_calls->tool_use, length->max_tokens, else end_turn
* Anthropic SSE: message_start, content_block_start/delta/stop,
  message_delta(stop_reason), message_stop — block indices are assigned in
  order of first appearance and never overlap
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from .blocks import content_blocks, message_text
from .tokens import HeuristicCounter

_STOP_REASON = {
    "stop": "end_turn", "end_turn": "end_turn",
    "tool_calls": "tool_use", "tool_use": "tool_use", "function_call": "tool_use",
    "length": "max_tokens", "max_tokens": "max_tokens",
}


def openai_to_anthropic(messages: List[Dict[str, Any]],
                        system_text: str) -> List[Dict[str, Any]]:
    """Canonical (curated) OpenAI-shaped messages -> Anthropic /v1/messages
    ``messages`` (the caller sets ``system`` and the model). Used when an
    OpenAI- or Gemini-protocol client talks to an Anthropic-compatible
    upstream (``CS_UPSTREAM_PROTOCOL=anthropic``)."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        text = message_text(m)
        if role == "assistant":
            blocks: List[Dict[str, Any]] = []
            if text.strip():
                blocks.append({"type": "text", "text": text})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    if not isinstance(args, dict):
                        args = {"_raw": args}
                except ValueError:
                    args = {"_raw": (fn.get("arguments") or "")[:2000]}
                blocks.append({"type": "tool_use",
                               "id": tc.get("id") or "call_0",
                               "name": fn.get("name", "unknown"),
                               "input": args})
            if not blocks:
                blocks.append({"type": "text", "text": ""})
            out.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            out.append({"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": m.get("tool_call_id") or "unknown",
                "content": text or "(empty result)"}]})
        elif role == "system":
            continue  # system lives in the top-level system field
        else:
            out.append({"role": "user", "content": text or ""})
    return out


def anth_to_merged(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Full Anthropic message object -> merged OpenAI completion, so generic
    upstream responses can flow through the same accumulation path."""
    blocks = obj.get("content") or []
    text_parts: List[str] = []
    calls: List[Dict[str, Any]] = []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            text_parts.append(b.get("text", ""))
        elif t == "tool_use":
            calls.append({"id": b.get("id") or f"call_{len(calls)}",
                          "type": "function",
                          "function": {"name": b.get("name", ""),
                                       "arguments": json.dumps(
                                           b.get("input") or {}, default=str)}})
    usage = obj.get("usage") or {}
    stop = obj.get("stop_reason") or "end_turn"
    finish = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls",
              "max_tokens": "length"}.get(stop, "stop")
    return {"id": obj.get("id") or "cs-anth", "object": "chat.completion",
            "model": obj.get("model") or "claude",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant",
                                     "content": "".join(text_parts) or None,
                                     "tool_calls": calls or None}}],
            "usage": {"prompt_tokens": usage.get("input_tokens") or 0,
                      "completion_tokens": usage.get("output_tokens") or 0,
                      "total_tokens": (usage.get("input_tokens") or 0)
                      + (usage.get("output_tokens") or 0)}}


class OpenAIStream:
    """Merged completion -> OpenAI chat.completion.chunk SSE lines (burst).

    Cross-protocol generic upstreams (``CS_UPSTREAM_PROTOCOL`` != client
    protocol) buffer the upstream reply, then emit it in the client's
    protocol; passthrough and zai paths keep true token streaming."""

    def __init__(self, model: str):
        self.model = model

    def events(self, merged: Dict[str, Any]) -> List[str]:
        def chunk(payload: Dict[str, Any]) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        ch = (merged.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        cid = merged.get("id") or f"cs-{time.time_ns() % 10**10:010d}"
        self.model = merged.get("model") or self.model
        out = [chunk({"id": cid, "object": "chat.completion.chunk",
                      "model": self.model,
                      "choices": [{"index": 0, "delta": {"role": "assistant",
                                                         "content": ""}}]})]
        if msg.get("content"):
            out.append(chunk({"id": cid, "object": "chat.completion.chunk",
                              "model": self.model,
                              "choices": [{"index": 0,
                                           "delta": {"content": msg["content"]}}]}))
        for ti, tc in enumerate(msg.get("tool_calls") or []):
            out.append(chunk({"id": cid, "object": "chat.completion.chunk",
                              "model": self.model,
                              "choices": [{"index": 0, "delta": {
                                  "tool_calls": [{
                                      "index": ti,
                                      "id": tc.get("id") or "call_0",
                                      "type": "function",
                                      "function": {
                                          "name": (tc.get("function") or {})
                                          .get("name", ""),
                                          "arguments": (tc.get("function") or {})
                                          .get("arguments", "")}}]}}]}))
        usage = merged.get("usage") or {}
        out.append(chunk({"id": cid, "object": "chat.completion.chunk",
                          "model": self.model,
                          "choices": [{"index": 0, "delta": {},
                                       "finish_reason": ch.get("finish_reason")
                                       or "stop"}],
                          "usage": usage or None}))
        out.append("data: [DONE]\n\n")
        return out


def parse_sse_line(line: str) -> Optional[Any]:
    line = line.strip()
    if not line.startswith("data:"):
        return None
    body = line[5:].strip()
    if body == "[DONE]":
        return "[DONE]"
    try:
        return json.loads(body)
    except ValueError:
        return None


def flatten_system(system: Any) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    return message_text({"content": system})


def _tool_result_text(b: Dict[str, Any]) -> str:
    c = b.get("content")
    if isinstance(c, str):
        txt = c
    elif isinstance(c, list):
        txt = "\n".join(x.get("text", "") for x in c
                        if isinstance(x, dict) and x.get("type") == "text")
    else:
        txt = json.dumps(c, default=str) if c is not None else ""
    if b.get("is_error"):
        txt = f"[error] {txt}" if txt else "[error]"
    return txt


def _clean_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in (schema or {}).items() if k != "$schema"}
    return out or {"type": "object"}


def _tool_choice_to_openai(tc: Any) -> Optional[Any]:
    if not isinstance(tc, dict):
        return None
    t = tc.get("type")
    if t == "auto":
        return "auto"
    if t == "any":
        return "required"
    if t == "none":
        return "none"
    if t == "tool" and tc.get("name"):
        return {"type": "function", "function": {"name": tc["name"]}}
    return None


def anthropic_to_openai(body: Dict[str, Any], system_text: str,
                        messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build an OpenAI chat-completions payload from an Anthropic /v1/messages
    body, using the (already curated) Anthropic-shaped ``messages``."""
    out: Dict[str, Any] = {"model": body.get("model") or "glm-4.6"}
    if body.get("max_tokens"):
        out["max_tokens"] = body["max_tokens"]
    for k in ("temperature", "top_p"):
        if body.get(k) is not None:
            out[k] = body[k]
    if body.get("stop_sequences"):
        out["stop"] = body["stop_sequences"]

    tools = [t for t in (body.get("tools") or [])
             if isinstance(t, dict) and t.get("name")]
    if tools:
        out["tools"] = [{
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description") or "",
                "parameters": _clean_schema(t.get("input_schema")
                                            or {"type": "object"}),
            },
        } for t in tools]
    tc = _tool_choice_to_openai(body.get("tool_choice"))
    if tc is not None:
        out["tool_choice"] = tc

    msgs: List[Dict[str, Any]] = []
    if system_text.strip():
        msgs.append({"role": "system", "content": system_text})

    for m in messages:
        role = m.get("role", "user")
        blocks = content_blocks(m.get("content"))
        if role == "user":
            tool_msgs: List[Dict[str, Any]] = []
            text_parts: List[str] = []
            for b in blocks:
                t = b.get("type")
                if t == "tool_result":
                    tool_msgs.append({
                        "role": "tool",
                        "tool_call_id": b.get("tool_use_id") or "unknown",
                        "content": _tool_result_text(b) or "(empty result)",
                    })
                elif t == "text":
                    text_parts.append(b.get("text", ""))
                elif t == "image":
                    text_parts.append("[image omitted by contextsweep]")
                else:
                    text_parts.append(message_text({"content": [b]}))
            msgs.extend(tool_msgs)
            joined = "\n".join(p for p in text_parts if p).strip()
            if joined:
                msgs.append({"role": "user", "content": joined})
            elif not tool_msgs:
                msgs.append({"role": "user", "content": ""})
        elif role == "assistant":
            text_parts = []
            calls: List[Dict[str, Any]] = []
            for b in blocks:
                t = b.get("type")
                if t == "text":
                    text_parts.append(b.get("text", ""))
                elif t == "tool_use":
                    calls.append({
                        "id": b.get("id") or f"call_{len(calls)}",
                        "type": "function",
                        "function": {
                            "name": b.get("name", ""),
                            "arguments": json.dumps(b.get("input") or {},
                                                    default=str),
                        },
                    })
                # thinking / redacted_thinking: dropped (no GLM equivalent)
            joined = "\n".join(p for p in text_parts if p).strip()
            msg: Dict[str, Any] = {"role": "assistant",
                                   "content": joined if joined else ""}
            if calls:
                msg["tool_calls"] = calls
            msgs.append(msg)
        else:
            msgs.append({"role": role, "content": message_text(m)})
    out["messages"] = msgs
    return out


def estimate_tokens(text: str) -> int:
    return HeuristicCounter().count_text(text)


def _final_blocks(content: Optional[str],
                  tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    if content:
        blocks.append({"type": "text", "text": content})
    for tc in tool_calls:
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                args = {"_raw": args}
        except ValueError:
            args = {"_raw": (fn.get("arguments") or "")[:2000]}
        blocks.append({"type": "tool_use", "id": tc.get("id") or "call_0",
                       "name": fn.get("name", "unknown"), "input": args})
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    return blocks


def _stop_reason_of(finish: Optional[str]) -> str:
    return _STOP_REASON.get(finish or "stop", "end_turn")


def completion_to_anthropic(merged: Dict[str, Any],
                            input_tokens: int) -> Dict[str, Any]:
    """Merged OpenAI completion -> full Anthropic message object.

    Defensive against hostile shapes (fuzz harness P1-G6): ``choices`` /
    ``usage`` / ``tool_calls`` must be the right container type, not just
    truthy — ``{"usage": True}`` used to raise AttributeError here."""
    choices = merged.get("choices")
    ch0 = (choices[0]
           if isinstance(choices, list) and choices
           and isinstance(choices[0], dict) else {})
    msg0 = ch0.get("message")
    msg0 = msg0 if isinstance(msg0, dict) else {}
    usage = merged.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    tool_calls = msg0.get("tool_calls")
    tool_calls = tool_calls if isinstance(tool_calls, list) else []
    blocks = _final_blocks(msg0.get("content"), tool_calls)
    out_tokens = usage.get("completion_tokens") or estimate_tokens(
        "\n".join(json.dumps(b, default=str) for b in blocks))
    return {
        "id": merged.get("id") or f"msg_ck{time.time_ns() % 10**10:010d}",
        "type": "message", "role": "assistant",
        "model": merged.get("model") or "glm",
        "content": blocks,
        "stop_reason": _stop_reason_of(ch0.get("finish_reason")),
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": out_tokens},
    }


class AnthropicStream:
    """OpenAI delta chunks in, Anthropic SSE events out.

    Feed the raw ``data:`` lines the node helper forwards; collect
    :meth:`feed_line`'s event strings; call :meth:`finish` for the tail
    events and the final content blocks (for archiving)."""

    def __init__(self, model: str, input_tokens: int):
        self.model = model
        self.input_tokens = input_tokens
        self.msg_id = f"msg_ck{time.time_ns() % 10**10:010d}"
        self._next_index = 0
        self._open: Optional[int] = None
        self._open_is_text = False
        self._text_parts: List[str] = []
        self._calls: Dict[int, Dict[str, str]] = {}
        self._block_of_call: Dict[int, int] = {}
        self._blocks: List[Dict[str, Any]] = []  # {"index", "block"}
        self.finish_reason: Optional[str] = None
        self.output_tokens: Optional[int] = None
        self.saw_error: Optional[str] = None
        self.usage: Dict[str, Any] = {}

    # -- event helpers ------------------------------------------------------
    @staticmethod
    def _ev(etype: str, obj: Dict[str, Any]) -> str:
        return f"event: {etype}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n"

    def start(self) -> List[str]:
        return [self._ev("message_start", {
            "type": "message_start",
            "message": {"id": self.msg_id, "type": "message",
                        "role": "assistant", "model": self.model,
                        "content": [], "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": self.input_tokens,
                                  "output_tokens": 0}}})]

    def _close_open(self, out: List[str]) -> None:
        if self._open is not None:
            out.append(self._ev("content_block_stop", {
                "type": "content_block_stop", "index": self._open}))
            self._open = None

    def _open_block(self, out: List[str], block: Dict[str, Any]) -> int:
        self._close_open(out)
        idx = self._next_index
        self._next_index += 1
        self._blocks.append({"index": idx, "block": block})
        out.append(self._ev("content_block_start", {
            "type": "content_block_start", "index": idx,
            "content_block": block}))
        self._open = idx
        return idx

    # -- ingestion ----------------------------------------------------------
    def feed_line(self, line: str) -> List[str]:
        out: List[str] = []
        obj = parse_sse_line(line)
        if obj is None or obj == "[DONE]" or not isinstance(obj, dict):
            return out
        if obj.get("error"):
            self.saw_error = str((obj["error"] or {}).get("message", "upstream error"))[:500]
            out.append(self._ev("error", {
                "type": "error",
                "error": {"type": "api_error", "message": self.saw_error}}))
            return out
        usage = obj.get("usage")
        if isinstance(usage, dict) and usage.get("completion_tokens"):
            self.output_tokens = usage["completion_tokens"]
        ch = (obj.get("choices") or [{}])[0]
        if ch.get("finish_reason"):
            self.finish_reason = ch["finish_reason"]
        d = ch.get("delta") or {}
        for tc in d.get("tool_calls") or []:
            self._feed_tool_call(out, tc)
        txt = d.get("content")
        if txt:
            if not (self._open is not None and self._open_is_text):
                self._open_block(out, {"type": "text", "text": ""})
                self._open_is_text = True
            self._text_parts.append(txt)
            out.append(self._ev("content_block_delta", {
                "type": "content_block_delta", "index": self._open,
                "delta": {"type": "text_delta", "text": txt}}))
        return out

    def _feed_tool_call(self, out: List[str], tc: Dict[str, Any]) -> None:
        i = tc.get("index", 0)
        slot = self._calls.setdefault(
            i, {"id": "", "name": "", "args": ""})
        if tc.get("id"):
            slot["id"] = tc["id"]
        fn = tc.get("function") or {}
        if fn.get("name"):
            slot["name"] = fn["name"]
        if fn.get("arguments"):
            slot["args"] += fn["arguments"]
        if i not in self._block_of_call:
            idx = self._open_block(out, {
                "type": "tool_use",
                "id": slot["id"] or f"call_{i}",
                "name": slot["name"] or "unknown", "input": {}})
            self._block_of_call[i] = idx
            self._open_is_text = False
        if fn.get("arguments"):
            out.append(self._ev("content_block_delta", {
                "type": "content_block_delta",
                "index": self._block_of_call[i],
                "delta": {"type": "input_json_delta",
                          "partial_json": fn["arguments"]}}))
        elif tc.get("id") or fn.get("name"):
            # GLM sometimes sends id/name on their own event; nothing to emit
            pass

    # -- completion ---------------------------------------------------------
    def final_blocks(self) -> List[Dict[str, Any]]:
        blocks: List[Dict[str, Any]] = []
        text = "".join(self._text_parts)
        if text:
            blocks.append({"type": "text", "text": text})
        for i in sorted(self._calls):
            slot = self._calls[i]
            try:
                args = json.loads(slot["args"] or "{}")
                if not isinstance(args, dict):
                    args = {"_raw": args}
            except ValueError:
                args = {"_raw": slot["args"][:2000]}
            blocks.append({"type": "tool_use",
                           "id": slot["id"] or f"call_{i}",
                           "name": slot["name"] or "unknown", "input": args})
        if not blocks:
            blocks.append({"type": "text", "text": ""})
        return blocks

    @property
    def text(self) -> str:
        return "".join(self._text_parts)

    def finish(self) -> List[str]:
        out: List[str] = []
        self._close_open(out)
        stop_reason = _stop_reason_of(self.finish_reason)
        out_tokens = self.output_tokens
        if not out_tokens:
            out_tokens = estimate_tokens(
                self.text + json.dumps(self.final_blocks(), default=str))
        out.append(self._ev("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": out_tokens}}))
        out.append(self._ev("message_stop", {"type": "message_stop"}))
        return out

    def feed_merged(self, merged: Dict[str, Any]) -> List[str]:
        """Burst: one merged chat completion as a complete Anthropic SSE
        stream (cross-protocol generic upstreams buffer, then emit)."""
        self.usage = merged.get("usage") or self.usage
        ch = (merged.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        out = self.start()
        idx = 0
        if msg.get("content"):
            self._text_parts.append(msg["content"])
            out.append(self._ev("content_block_start", {
                "type": "content_block_start", "index": idx,
                "content_block": {"type": "text", "text": ""}}))
            out.append(self._ev("content_block_delta", {
                "type": "content_block_delta", "index": idx,
                "delta": {"type": "text_delta", "text": msg["content"]}}))
            out.append(self._ev("content_block_stop", {
                "type": "content_block_stop", "index": idx}))
            idx += 1
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    args = {"_raw": args}
            except ValueError:
                args = {"_raw": (fn.get("arguments") or "")[:2000]}
            self._calls[i] = {"id": tc.get("id") or f"call_{i}",
                              "name": fn.get("name", "unknown"),
                              "args": fn.get("arguments") or "{}"}
            out.append(self._ev("content_block_start", {
                "type": "content_block_start", "index": idx,
                "content_block": {"type": "tool_use",
                                  "id": self._calls[i]["id"],
                                  "name": self._calls[i]["name"],
                                  "input": {}}}))
            out.append(self._ev("content_block_delta", {
                "type": "content_block_delta", "index": idx,
                "delta": {"type": "input_json_delta",
                          "partial_json": json.dumps(args, default=str)}}))
            out.append(self._ev("content_block_stop", {
                "type": "content_block_stop", "index": idx}))
            idx += 1
        self.finish_reason = ch.get("finish_reason") or self.finish_reason
        out.extend(self.finish())
        return out
