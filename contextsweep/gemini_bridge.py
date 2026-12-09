"""Gemini <-> OpenAI protocol bridge (pure Python, stdlib only).

Lets the proxy serve Gemini-protocol clients (gemini CLI, antigravity, any
Google-genai SDK user) and, in the reverse direction, forward to
Gemini-protocol upstreams (``CS_UPSTREAM_PROTOCOL=gemini``):

    gemini CLI ──:generateContent──► gemini_to_openai ──► zai helper / gateway
    gemini CLI ◄──alt=sse events──── GeminiStream ◄────── OpenAI deltas ────┘

Coverage notes
--------------
* contents/parts <-> messages; role ``model`` -> ``assistant``
* functionCall parts <-> tool_calls (Gemini has no call ids — stable
  ``call_NNNN`` ids are synthesized and paired with functionResponse by name)
* functionResponse parts <-> role-"tool" messages (response payload wrapped
  as ``{"result": <text>}``)
* systemInstruction (str or {parts}) flattened by the proxy before curation
* inlineData / blob parts -> placeholder note (no vision upstream here)
* thought parts dropped; ``tools[].functionDeclarations`` -> OpenAI tools;
  non-function tools (googleSearch, codeExecution, ...) are dropped
* toolConfig.functionCallingConfig: AUTO->auto ANY->required NONE->none;
  a single allowedFunctionNames entry forces that function
* generationConfig: maxOutputTokens->max_tokens, stopSequences->stop,
  temperature/topP->top_p
* finishReason: STOP->stop, MAX_TOKENS->length, SAFETY->content_filter
* streaming (``alt=sse``): ``data: {"candidates":[...]}`` chunks; text parts
  are forwarded live, functionCall parts are emitted complete on finish;
  no [DONE] sentinel (Gemini just ends the stream)
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from .anthropic_bridge import parse_sse_line  # re-exported for symmetry
from .blocks import message_text
from .tokens import HeuristicCounter

_FINISH = {"stop": "STOP", "length": "MAX_TOKENS",
           "content_filter": "SAFETY", "SAFETY": "SAFETY"}


def flatten_system_instruction(si: Any) -> str:
    """``systemInstruction`` may be a string or ``{"parts": [...]}``."""
    if si is None:
        return ""
    if isinstance(si, str):
        return si
    if isinstance(si, list):
        si = {"parts": si}
    if isinstance(si, dict):
        return "\n".join(p.get("text", "") for p in (si.get("parts") or [])
                         if isinstance(p, dict))
    return message_text({"content": si})


def estimate_tokens(text: str) -> int:
    return HeuristicCounter().count_text(text)


def _clean_schema(schema: Any) -> Dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object"}
    out = {k: v for k, v in schema.items() if k != "$schema"}
    return out or {"type": "object"}


# ----------------------------------------------------------------- request
def gemini_to_openai(body: Dict[str, Any], system_text: str,
                     contents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build an OpenAI chat-completions payload from a generateContent body.

    ``contents`` may be the raw request's contents or already-curated ones
    (the proxy curates the OpenAI-shaped projection, then calls
    :func:`openai_to_gemini` for gemini upstreams — so this function is also
    the one-shot converter for zai/openai upstreams)."""
    out: Dict[str, Any] = {"model": body.get("model") or body.get("modelVersion")
                           or "gemini"}
    # defensive against hostile shapes (fuzz harness P1-G6): truthy-but-wrong
    # types ({"generationConfig": True}) used to raise AttributeError here
    gen = body.get("generationConfig")
    if not isinstance(gen, dict):
        gen = {}
    if gen.get("maxOutputTokens"):
        out["max_tokens"] = gen["maxOutputTokens"]
    for gk, ok in (("temperature", "temperature"), ("topP", "top_p")):
        if gen.get(gk) is not None:
            out[ok] = gen[gk]
    if gen.get("stopSequences"):
        out["stop"] = gen["stopSequences"]

    decls: List[Dict[str, Any]] = []
    tools = body.get("tools")
    for t in (tools if isinstance(tools, list) else []):
        if isinstance(t, dict) and isinstance(t.get("functionDeclarations"), list):
            decls.extend(d for d in t["functionDeclarations"]
                         if isinstance(d, dict))
    if decls:
        out["tools"] = [{
            "type": "function",
            "function": {"name": d.get("name", ""),
                         "description": d.get("description") or "",
                         "parameters": _clean_schema(d.get("parameters"))},
        } for d in decls if isinstance(d, dict) and d.get("name")]
    tc = body.get("toolConfig")
    fcc = tc.get("functionCallingConfig") if isinstance(tc, dict) else None
    cfg = fcc if isinstance(fcc, dict) else {}
    mode = cfg.get("mode")
    allowed = cfg.get("allowedFunctionNames") or []
    if mode == "ANY" and len(allowed) == 1:
        out["tool_choice"] = {"type": "function",
                              "function": {"name": allowed[0]}}
    elif mode in ("ANY", "AUTO", "NONE"):
        out["tool_choice"] = {"ANY": "required", "AUTO": "auto",
                              "NONE": "none"}[mode]

    msgs: List[Dict[str, Any]] = []
    if system_text.strip():
        msgs.append({"role": "system", "content": system_text})

    # hostile payloads (fuzz harness P1-G6): contents must be a list of dicts
    contents = [c for c in contents if isinstance(c, dict)] \
        if isinstance(contents, list) else []
    call_of_name: Dict[str, str] = {}
    counter = 0
    for c in contents:
        role = "assistant" if c.get("role") == "model" else "user"
        parts = [p for p in (c.get("parts") or []) if isinstance(p, dict)]
        if role == "assistant":
            text_parts: List[str] = []
            calls: List[Dict[str, Any]] = []
            for p in parts:
                if p.get("thought"):
                    continue
                if p.get("text"):
                    text_parts.append(p["text"])
                elif p.get("functionCall"):
                    fc = p["functionCall"]
                    counter += 1
                    cid = f"call_{counter:04d}"
                    call_of_name[fc.get("name", "")] = cid
                    calls.append({"id": cid, "type": "function",
                                  "function": {"name": fc.get("name", ""),
                                               "arguments": json.dumps(
                                                   fc.get("args") or {},
                                                   default=str)}})
                elif p.get("inlineData") or p.get("blob"):
                    text_parts.append("[image omitted by contextsweep]")
            joined = "\n".join(t for t in text_parts if t).strip()
            msg: Dict[str, Any] = {"role": "assistant",
                                   "content": joined if joined else ""}
            if calls:
                msg["tool_calls"] = calls
            msgs.append(msg)
        else:
            tool_msgs: List[Dict[str, Any]] = []
            text_parts = []
            for p in parts:
                if p.get("functionResponse"):
                    fr = p["functionResponse"]
                    name = fr.get("name", "")
                    resp = fr.get("response")
                    txt = json.dumps(resp, default=str) if not isinstance(
                        resp, str) else resp
                    tool_msgs.append({
                        "role": "tool",
                        "tool_call_id": call_of_name.get(name)
                        or call_of_name.get(name.lower()) or f"call_{name}",
                        "content": txt or "(empty result)",
                    })
                elif p.get("text"):
                    text_parts.append(p["text"])
                elif p.get("inlineData") or p.get("blob"):
                    text_parts.append("[image omitted by contextsweep]")
            msgs.extend(tool_msgs)
            joined = "\n".join(t for t in text_parts if t).strip()
            msgs.append({"role": "user", "content": joined})
    out["messages"] = msgs
    return out


def openai_to_gemini(messages: List[Dict[str, Any]],
                     system_text: str) -> Dict[str, Any]:
    """Canonical (curated) OpenAI-shaped messages -> generateContent pieces.

    Returns ``{"systemInstruction": ..., "contents": [...]}`` (model and
    generationConfig are carried by the caller)."""
    contents: List[Dict[str, Any]] = []
    name_of_call: Dict[str, str] = {}
    for m in messages:
        role = m.get("role", "user")
        text = message_text(m)
        if role == "assistant":
            parts: List[Dict[str, Any]] = []
            if text.strip():
                parts.append({"text": text})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {"_raw": (fn.get("arguments") or "")[:2000]}
                name = fn.get("name", "unknown")
                name_of_call[tc.get("id") or ""] = name
                parts.append({"functionCall": {"name": name, "args": args}})
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            name = name_of_call.get(m.get("tool_call_id") or "", "function")
            parts = [{"functionResponse": {"name": name,
                                           "response": {"result": text or ""}}}]
            contents.append({"role": "user", "parts": parts})
        elif role == "system":
            continue  # system handled separately
        else:
            if text.strip() or not contents:
                contents.append({"role": "user", "parts": [{"text": text or ""}]})
    out: Dict[str, Any] = {"contents": contents or
                           [{"role": "user", "parts": [{"text": ""}]}]}
    if system_text.strip():
        out["systemInstruction"] = {"parts": [{"text": system_text}]}
    return out


def _finish_of(reason: Optional[str]) -> str:
    return _FINISH.get(reason or "stop", "STOP")


def _usage_to_gemini(usage: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    usage = usage or {}
    prompt = usage.get("prompt_tokens") or 0
    comp = usage.get("completion_tokens") or 0
    return {"promptTokenCount": prompt, "candidatesTokenCount": comp,
            "totalTokenCount": usage.get("total_tokens") or prompt + comp}


# ---------------------------------------------------------------- response
def completion_to_gemini(merged: Dict[str, Any]) -> Dict[str, Any]:
    """Merged OpenAI completion -> full generateContent response object."""
    ch = (merged.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    parts: List[Dict[str, Any]] = []
    if msg.get("content"):
        parts.append({"text": msg["content"]})
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                args = {"_raw": args}
        except ValueError:
            args = {"_raw": (fn.get("arguments") or "")[:2000]}
        parts.append({"functionCall": {"name": fn.get("name", "unknown"),
                                       "args": args}})
    if not parts:
        parts.append({"text": ""})
    return {
        "responseId": merged.get("id") or f"cs-{time.time_ns() % 10**10:010d}",
        "candidates": [{"content": {"role": "model", "parts": parts},
                        "finishReason": _finish_of(ch.get("finish_reason")),
                        "index": 0}],
        "modelVersion": merged.get("model") or "gemini",
        "usageMetadata": _usage_to_gemini(merged.get("usage")),
    }


def gemini_to_merged(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Full (or best-effort partial) generateContent response -> merged OpenAI
    completion, so the generic upstream paths can reuse one accumulator.

    Defensive against hostile shapes (fuzz harness P1-G6): nested containers
    must be the right type, not just truthy."""
    cands = obj.get("candidates")
    cand = (cands[0] if isinstance(cands, list) and cands
            and isinstance(cands[0], dict) else {})
    content = cand.get("content")
    content = content if isinstance(content, dict) else {}
    text_parts: List[str] = []
    calls: List[Dict[str, Any]] = []
    parts = content.get("parts")
    for p in (parts if isinstance(parts, list) else []):
        if not isinstance(p, dict):
            continue
        if p.get("text"):
            text_parts.append(p["text"])
        elif p.get("functionCall"):
            fc = p["functionCall"]
            fc = fc if isinstance(fc, dict) else {}
            args = fc.get("args")
            calls.append({"id": f"call_{len(calls)}", "type": "function",
                          "function": {"name": fc.get("name", ""),
                                       "arguments": json.dumps(
                                           args if isinstance(args, dict) else {},
                                           default=str)}})
    fr = cand.get("finishReason")
    finish = {"STOP": "stop", "MAX_TOKENS": "length",
              "SAFETY": "content_filter"}.get(fr or "STOP", "stop")
    usage = obj.get("usageMetadata")
    usage = usage if isinstance(usage, dict) else {}
    return {"id": obj.get("responseId") or obj.get("id") or "cs-gemini",
            "object": "chat.completion", "model": obj.get("modelVersion") or "gemini",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant",
                                     "content": "".join(text_parts) or None,
                                     "tool_calls": calls or None}}],
            "usage": {"prompt_tokens": usage.get("promptTokenCount") or 0,
                      "completion_tokens": usage.get("candidatesTokenCount") or 0,
                      "total_tokens": usage.get("totalTokenCount") or 0}}


# ----------------------------------------------------------------- stream
class GeminiStream:
    """OpenAI delta chunks in, Gemini ``alt=sse`` events out.

    ``feed_line`` consumes raw ``data:`` lines (zai helper or an OpenAI
    upstream); ``feed_merged`` bursts one already-merged completion (cross-
    protocol generic upstreams buffer, then emit). Text parts stream live;
    functionCall parts are emitted complete (Gemini has no argument deltas).
    """

    def __init__(self, model: str):
        self.model = model
        self._text_parts: List[str] = []
        self._calls: Dict[int, Dict[str, str]] = {}
        self.finish_reason: Optional[str] = None
        self.usage: Optional[Dict[str, Any]] = None
        self.saw_error: Optional[str] = None
        self._emitted_calls = False

    @staticmethod
    def _ev(obj: Dict[str, Any]) -> str:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    def _cand(self, parts: List[Dict[str, Any]],
              finish: Optional[str] = None) -> Dict[str, Any]:
        cand: Dict[str, Any] = {"content": {"role": "model", "parts": parts},
                                "index": 0}
        if finish:
            cand["finishReason"] = _finish_of(finish)
        return {"candidates": [cand], "modelVersion": self.model}

    def feed_line(self, line: str) -> List[str]:
        out: List[str] = []
        obj = parse_sse_line(line)
        if obj is None or obj == "[DONE]" or not isinstance(obj, dict):
            return out
        if obj.get("error"):
            self.saw_error = str((obj["error"] or {}).get("message",
                                                          "upstream error"))[:500]
            out.append(self._ev({"error": {"code": 502, "message": self.saw_error,
                                           "status": "INTERNAL"}}))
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
            out.append(self._ev(self._cand([{"text": txt}])))
        return out

    def _call_parts(self) -> List[Dict[str, Any]]:
        parts: List[Dict[str, Any]] = []
        for i in sorted(self._calls):
            slot = self._calls[i]
            try:
                args = json.loads(slot["args"] or "{}")
                if not isinstance(args, dict):
                    args = {"_raw": args}
            except ValueError:
                args = {"_raw": slot["args"][:2000]}
            parts.append({"functionCall": {"name": slot["name"] or "unknown",
                                           "args": args}})
        return parts

    def _final_usage(self) -> Dict[str, Any]:
        usage = self.usage or {}
        comp = usage.get("completion_tokens") or estimate_tokens(self.text)
        return {"prompt_tokens": usage.get("prompt_tokens") or 0,
                "completion_tokens": comp,
                "total_tokens": (usage.get("prompt_tokens") or 0) + comp}

    def finish(self) -> List[str]:
        out: List[str] = []
        calls = self._call_parts()
        if calls:
            out.append(self._ev(self._cand(calls)))
        out.append(self._ev(self._cand([{"text": ""}],
                                        finish=self.finish_reason or "stop")
                             | {"usageMetadata": _usage_to_gemini(
                                 self._final_usage())}))
        return out

    def feed_merged(self, merged: Dict[str, Any]) -> List[str]:
        """Burst: emit one merged completion as a complete alt=sse stream."""
        self.usage = merged.get("usage") or self.usage
        msg = (merged.get("choices") or [{}])[0].get("message") or {}
        out: List[str] = []
        if msg.get("content"):
            self._text_parts.append(msg["content"])
            out.append(self._ev(self._cand([{"text": msg["content"]}])))
        self.finish_reason = (merged.get("choices") or [{}])[0].get(
            "finish_reason") or self.finish_reason
        for tc in msg.get("tool_calls") or []:
            i = len(self._calls)
            self._calls[i] = {"id": tc.get("id") or "", "name":
                              (tc.get("function") or {}).get("name", ""),
                              "args": (tc.get("function") or {}).get(
                                  "arguments", "")}
        out.extend(self.finish())
        return out

    def final_parts(self) -> List[Dict[str, Any]]:
        """Canonical blocks for archiving (text + tool_use)."""
        blocks: List[Dict[str, Any]] = []
        if self.text:
            blocks.append({"type": "text", "text": self.text})
        for i in sorted(self._calls):
            slot = self._calls[i]
            try:
                args = json.loads(slot["args"] or "{}")
                if not isinstance(args, dict):
                    args = {"_raw": args}
            except ValueError:
                args = {"_raw": slot["args"][:2000]}
            blocks.append({"type": "tool_use", "id": slot["id"] or f"call_{i}",
                           "name": slot["name"] or "unknown", "input": args})
        return blocks or [{"type": "text", "text": ""}]

    @property
    def text(self) -> str:
        return "".join(self._text_parts)
