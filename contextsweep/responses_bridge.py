"""OpenAI Responses API <-> chat-completions bridge (pure Python, stdlib only).

Lets the proxy serve Responses-protocol clients (codex CLI with
``wire_api = "responses"``, the OpenAI Agents SDK, ...) by translating on the
fly:

    codex ──POST /v1/responses──► responses_to_openai ──► zai helper / gateway
    codex ◄──SSE response.* events ResponsesStream ◄──── OpenAI deltas ────┘

Coverage notes
--------------
* input items: message (input_text/output_text/input_image/refusal parts),
  function_call, function_call_output; ``input`` as a plain string works
* ``instructions`` -> system message (curation extracts it, never evicts it)
* reasoning / item_reference / unknown item types are dropped silently (no
  upstream equivalent here; codex tolerates their absence)
* tools: the Responses flat shape ``{"type":"function","name",...}`` ->
  chat-completions nested ``{"type":"function","function":{...}}``; tool_choice
  ``{"type":"function","name"}`` likewise
* max_output_tokens -> max_tokens; previous_response_id / store /
  reasoning-effort knobs are dropped (stateless proxy)
* response object: message -> output_text item, tool_calls -> function_call
  items (call ids preserved both ways); usage mapped to input/output_tokens
* streaming: ``event:``/``data:`` pairs — response.created, response.in_progress,
  response.output_item.added, response.output_text.delta,
  response.function_call_arguments.delta, response.output_item.done,
  response.completed
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from .anthropic_bridge import estimate_tokens, parse_sse_line

_RESP_ID = "resp_ck{t:010d}"


def _now_id(prefix: str) -> str:
    return f"{prefix}_{time.time_ns() % 10**10:010d}"


def _item_text(content: Any) -> str:
    """message content: string or list of typed parts -> plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for p in content:
            if not isinstance(p, dict):
                continue
            t = p.get("type", "")
            if t in ("input_text", "output_text", "text"):
                parts.append(p.get("text", ""))
            elif t in ("input_image",):
                parts.append("[image omitted by contextsweep]")
            elif t == "refusal":
                parts.append(p.get("refusal", ""))
            elif t in ("input_file",):
                parts.append("[file omitted by contextsweep]")
        return "\n".join(x for x in parts if x)
    return ""


# ----------------------------------------------------------------- request
def responses_to_openai(body: Dict[str, Any], instructions: str,
                        input_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a chat-completions payload from a /v1/responses body.

    ``input_items`` are the raw request items; curation runs on the returned
    canonical ``messages`` (the proxy re-invokes the upstream with them)."""
    out: Dict[str, Any] = {"model": body.get("model") or "gpt"}
    if body.get("max_output_tokens"):
        out["max_tokens"] = body["max_output_tokens"]
    for k in ("temperature", "top_p"):
        if body.get(k) is not None:
            out[k] = body[k]
    if body.get("stop"):
        out["stop"] = body["stop"]

    tools = [t for t in (body.get("tools") or [])
             if isinstance(t, dict) and t.get("type") == "function"
             and t.get("name")]
    if tools:
        out["tools"] = [{
            "type": "function",
            "function": {"name": t["name"],
                         "description": t.get("description") or "",
                         "parameters": t.get("parameters") or {"type": "object"}},
        } for t in tools]
    tc = body.get("tool_choice")
    if isinstance(tc, dict) and tc.get("type") == "function" and tc.get("name"):
        out["tool_choice"] = {"type": "function",
                              "function": {"name": tc["name"]}}
    elif tc in ("auto", "none", "required"):
        out["tool_choice"] = tc

    msgs: List[Dict[str, Any]] = []
    if (instructions or "").strip():
        msgs.append({"role": "system", "content": instructions})
    for item in input_items:
        if not isinstance(item, dict):
            if isinstance(item, str):
                msgs.append({"role": "user", "content": item})
            continue
        itype = item.get("type", "message")
        if itype == "message":
            role = item.get("role", "user")
            if role in ("developer", "system") and instructions:
                continue  # duplicate system plumbing; instructions already set
            msgs.append({"role": "assistant" if role == "assistant" else
                         ("system" if role in ("developer", "system") else "user"),
                         "content": _item_text(item.get("content"))})
        elif itype == "function_call":
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{
                             "id": item.get("call_id") or _now_id("call"),
                             "type": "function",
                             "function": {"name": item.get("name", ""),
                                          "arguments": item.get("arguments")
                                          or "{}"}}]})
        elif itype == "function_call_output":
            outp = item.get("output")
            msgs.append({"role": "tool",
                         "tool_call_id": item.get("call_id") or "unknown",
                         "content": _item_text(outp) if not isinstance(
                             outp, str) else outp or "(empty result)"})
        # reasoning / item_reference / local_shell_call / custom_tool_call ...:
        # dropped (no upstream equivalent; absence is tolerated by clients)
    out["messages"] = msgs
    return out


# ---------------------------------------------------------------- response
def completion_to_responses(merged: Dict[str, Any],
                            input_tokens: int) -> Dict[str, Any]:
    """Merged chat completion -> full response object."""
    msg = (merged.get("choices") or [{}])[0].get("message") or {}
    finish = (merged.get("choices") or [{}])[0].get("finish_reason") or "stop"
    usage = merged.get("usage") or {}
    out_tokens = usage.get("completion_tokens") or estimate_tokens(
        msg.get("content") or "")
    output: List[Dict[str, Any]] = []
    text = msg.get("content") or ""
    if text:
        output.append({"type": "message", "id": _now_id("msg"),
                       "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": text,
                                    "annotations": []}]})
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        output.append({"type": "function_call", "id": _now_id("fc"),
                       "call_id": tc.get("id") or _now_id("call"),
                       "name": fn.get("name", "unknown"),
                       "arguments": fn.get("arguments") or "{}",
                       "status": "completed"})
    return {
        "id": merged.get("id") and ("resp_" + str(merged["id"])) or _now_id("resp"),
        "object": "response", "created_at": int(time.time()),
        "status": "completed" if finish != "length" else "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"} if finish == "length"
        else None,
        "model": merged.get("model") or "gpt",
        "output": output,
        "output_text": text,
        "usage": {"input_tokens": usage.get("prompt_tokens") or input_tokens,
                  "output_tokens": out_tokens,
                  "total_tokens": usage.get("total_tokens")
                  or (usage.get("prompt_tokens") or input_tokens) + out_tokens,
                  "input_tokens_details": {"cached_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 0}},
        "parallel_tool_calls": True,
    }


# ----------------------------------------------------------------- stream
class ResponsesStream:
    """OpenAI delta chunks in, Responses SSE events out.

    ``feed_line`` consumes raw ``data:`` lines (zai helper or an OpenAI
    upstream); ``feed_merged`` bursts one already-merged completion (cross-
    protocol generic upstreams buffer, then emit). Every event carries both
    ``event:`` and ``data:`` lines, per the Responses wire format."""

    def __init__(self, model: str, input_tokens: int):
        self.model = model
        self.input_tokens = input_tokens
        self.resp_id = _now_id("resp")
        self._text_parts: List[str] = []
        self._calls: Dict[int, Dict[str, str]] = {}
        self.finish_reason: Optional[str] = None
        self.usage: Optional[Dict[str, Any]] = None
        self.saw_error: Optional[str] = None

    @staticmethod
    def _ev(etype: str, obj: Dict[str, Any]) -> str:
        obj = dict(obj)
        obj.setdefault("type", etype)
        return f"event: {etype}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n"

    # -- response object building -------------------------------------------
    def _usage_obj(self) -> Dict[str, Any]:
        usage = self.usage or {}
        out_tokens = usage.get("completion_tokens") or estimate_tokens(self.text)
        inp = usage.get("prompt_tokens") or self.input_tokens
        return {"input_tokens": inp, "output_tokens": out_tokens,
                "total_tokens": usage.get("total_tokens") or inp + out_tokens,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0}}

    def _items(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        text = self.text
        if text:
            items.append({"type": "message", "id": "msg_" + self.resp_id[5:],
                          "role": "assistant", "status": "completed",
                          "content": [{"type": "output_text", "text": text,
                                       "annotations": []}]})
        for i in sorted(self._calls):
            slot = self._calls[i]
            items.append({"type": "function_call", "id": f"fc_{i}_{self.resp_id[5:]}",
                          "call_id": slot["id"] or f"call_{i}",
                          "name": slot["name"] or "unknown",
                          "arguments": slot["args"] or "{}",
                          "status": "completed"})
        return items

    def _response_obj(self, status: str) -> Dict[str, Any]:
        return {"id": self.resp_id, "object": "response",
                "created_at": int(time.time()), "status": status,
                "model": self.model, "output": self._items(),
                "output_text": self.text, "usage": self._usage_obj()}

    # -- ingestion ----------------------------------------------------------
    def feed_line(self, line: str) -> List[str]:
        obj = parse_sse_line(line)
        return self._feed_obj(obj)

    def _feed_obj(self, obj: Any) -> List[str]:
        out: List[str] = []
        if obj is None or obj == "[DONE]":
            return out
        if not isinstance(obj, dict):
            return out
        if obj.get("error"):
            self.saw_error = str((obj["error"] or {}).get("message",
                                                          "upstream error"))[:500]
            out.append(self._ev("error", {"code": "server_error",
                                          "message": self.saw_error,
                                          "param": None, "sequence_number": 0}))
            return out
        if obj.get("usage"):
            self.usage = obj["usage"]
        ch = (obj.get("choices") or [{}])[0]
        if ch.get("finish_reason"):
            self.finish_reason = ch["finish_reason"]
        d = ch.get("delta") or ch.get("message") or {}
        for tc in d.get("tool_calls") or []:
            i = tc.get("index", 0)
            slot = self._calls.setdefault(i, {"id": "", "name": "", "args": ""})
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] = fn["name"]
            if fn.get("arguments"):
                slot["args"] += fn["arguments"]
        txt = d.get("content")
        if txt:
            self._text_parts.append(txt)
            out.append(self._ev("response.output_text.delta", {
                "item_id": "msg_" + self.resp_id[5:], "output_index": 0,
                "content_index": 0, "delta": txt}))
        return out

    def start(self) -> List[str]:
        return [
            self._ev("response.created", {"response": self._response_obj(
                "in_progress") | {"output": []}}),
            self._ev("response.in_progress", {"response": self._response_obj(
                "in_progress") | {"output": []}}),
        ]

    def finish(self) -> List[str]:
        out: List[str] = []
        text = self.text
        if text:
            out.append(self._ev("response.output_item.done", {
                "output_index": 0,
                "item": {"type": "message", "id": "msg_" + self.resp_id[5:],
                         "role": "assistant", "status": "completed",
                         "content": [{"type": "output_text", "text": text,
                                      "annotations": []}]}}))
        for i in sorted(self._calls):
            slot = self._calls[i]
            out.append(self._ev("response.output_item.done", {
                "output_index": (1 if text else 0) + i,
                "item": {"type": "function_call",
                         "id": f"fc_{i}_{self.resp_id[5:]}",
                         "call_id": slot["id"] or f"call_{i}",
                         "name": slot["name"] or "unknown",
                         "arguments": slot["args"] or "{}",
                         "status": "completed"}}))
        status = "incomplete" if self.finish_reason == "length" else "completed"
        out.append(self._ev("response.completed",
                            {"response": self._response_obj(status)}))
        return out

    def feed_merged(self, merged: Dict[str, Any]) -> List[str]:
        """Burst: created -> items (with full text/arguments deltas) -> completed."""
        self.usage = merged.get("usage") or self.usage
        self.finish_reason = ((merged.get("choices") or [{}])[0].get(
            "finish_reason")) or self.finish_reason
        msg = (merged.get("choices") or [{}])[0].get("message") or {}
        out = self.start()
        oi = 0
        if msg.get("content"):
            self._text_parts.append(msg["content"])
            out.append(self._ev("response.output_item.added", {
                "output_index": oi, "item": {
                    "type": "message", "id": "msg_" + self.resp_id[5:],
                    "role": "assistant", "status": "in_progress", "content": []}}))
            out.append(self._ev("response.output_text.delta", {
                "item_id": "msg_" + self.resp_id[5:], "output_index": oi,
                "content_index": 0, "delta": msg["content"]}))
            oi += 1
        for tc in msg.get("tool_calls") or []:
            i = len(self._calls)
            self._calls[i] = {"id": tc.get("id") or "",
                              "name": (tc.get("function") or {}).get("name", ""),
                              "args": (tc.get("function") or {}).get(
                                  "arguments", "")}
        out.extend(self.finish())
        return out

    @property
    def text(self) -> str:
        return "".join(self._text_parts)

    def final_text(self) -> str:
        return self.text
