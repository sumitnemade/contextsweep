"""Anthropic-native context management bridge.

Composes the request-body extras for Claude's server-side context management
so it runs *after* contextsweep's local pass (archive first, native clearing
as belt-and-braces):

* Context editing — strategy ``clear_tool_uses_20250919`` with ``trigger``,
  ``keep``, ``clear_at_least``, ``exclude_tools``, ``clear_tool_inputs``;
  beta header ``context-management-2025-06-27``. Optionally also
  ``clear_thinking_20251015``.
* Compaction — beta header ``compact-2026-09-04`` with an optional
  top-level ``compaction`` body (passthrough; check the Compaction docs page
  for the exact body schema of the mode you want).

contextsweep's own recall tools are always added to ``exclude_tools`` so the
recall path is never cleared by the server.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .types import Policy

CONTEXT_EDITING_BETA = "context-management-2025-06-27"
COMPACT_BETA = "compact-2026-09-04"
CLEAR_TOOL_USES_STRATEGY = "clear_tool_uses_20250919"
CLEAR_THINKING_STRATEGY = "clear_thinking_20251015"


def native_request_options(policy: Policy) -> Dict[str, Any]:
    """Build request extras for Anthropic-native context management.

    Returns a dict like::

        {
          "context_management": {"edits": [...]},   # when editing enabled
          "compaction": {...},                      # when compaction enabled + body given
          "betas": ["context-management-2025-06-27", ...]
        }

    ``betas`` must be passed to ``client.beta.messages.create(betas=[...])`` —
    :meth:`ContextSweep.chat` handles that routing automatically.
    """
    body: Dict[str, Any] = {}
    headers: List[str] = []
    edits: List[Dict[str, Any]] = []

    if policy.native_context_editing:
        edit: Dict[str, Any] = {
            "type": CLEAR_TOOL_USES_STRATEGY,
            "trigger": {"input_tokens": policy.native_trigger_tokens},
            "keep": policy.native_keep_tool_uses,
        }
        if policy.native_clear_at_least_tokens > 0:
            edit["clear_at_least"] = {"input_tokens": policy.native_clear_at_least_tokens}
        if policy.native_exclude_tools:
            edit["exclude_tools"] = list(policy.native_exclude_tools)
        if policy.clear_tool_inputs:
            edit["clear_tool_inputs"] = True
        edits.append(edit)
        if policy.native_clear_thinking:
            edits.append({"type": CLEAR_THINKING_STRATEGY})
        body["context_management"] = {"edits": edits}
        headers.append(CONTEXT_EDITING_BETA)

    if policy.native_compaction_beta:
        headers.append(COMPACT_BETA)
        if policy.native_compaction_body:
            body["compaction"] = dict(policy.native_compaction_body)

    body["betas"] = headers
    return body
