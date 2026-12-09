import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from contextsweep.types import Policy  # noqa: E402


def scaffold_text(n_lines: int = 120) -> str:
    lines = ["PROJECT SCAFFOLD EXAMPLE (reference only, may become stale)"]
    for i in range(n_lines):
        lines.append(
            f"src/app/module_{i:02d}.py — def scaffold_fn_{i}(): pass  # boilerplate line {i}"
        )
    return "\n".join(lines)


def big_tool_result(tag: str, n: int = 15) -> str:
    return "\n".join(
        f"{tag}/gen/file_{i:03d}.py: def helper_{i}(x): return x + {i}  # generated content"
        for i in range(n)
    )


def build_conversation(
    scaffold_lines: int = 120,
    old_result_lines: int = 15,
    auth_result_lines: int = 100,
):
    """A realistic tool-using-agent conversation.

    Turn 0 is the classic stale-scaffold case: a big example dump that stops
    being relevant once the real task ("fix the login bug in auth.py") starts.
    """
    system = "You are a precise coding agent. Follow repo conventions."
    msgs = [{"role": "user", "content": scaffold_text(scaffold_lines)}]
    for t in range(4):
        msgs.append({
            "role": "assistant",
            "content": [{
                "type": "tool_use", "id": f"tu_{t}",
                "name": "read_file", "input": {"path": f"src/old_{t}.py"},
            }],
        })
        msgs.append({
            "role": "user",
            "content": [{
                "type": "tool_result", "tool_use_id": f"tu_{t}",
                "content": big_tool_result(f"old_{t}", old_result_lines),
            }],
        })
        msgs.append({
            "role": "assistant",
            "content": f"Reviewed old_{t}. Nothing critical found in chunk {t}.",
        })
    msgs.append({
        "role": "user",
        "content": "Now fix the login bug in auth.py. IMPORTANT: keep the token refresh flow intact.",
    })
    msgs.append({
        "role": "assistant",
        "content": [{
            "type": "tool_use", "id": "tu_auth",
            "name": "read_file", "input": {"path": "src/auth.py"},
        }],
    })
    msgs.append({
        "role": "user",
        "content": [{
            "type": "tool_result", "tool_use_id": "tu_auth",
            "content": big_tool_result("auth", auth_result_lines),
        }],
    })
    msgs.append({
        "role": "assistant",
        "content": "Root cause found: verify_token checks expiry with local time instead of UTC.",
    })
    return system, msgs


def assert_pairing_valid(msgs):
    """Every tool_result must follow an earlier assistant tool_use with the same id."""
    seen_tool_uses = set()
    for m in msgs:
        content = m.get("content")
        for b in (content if isinstance(content, list) else []):
            if b.get("type") == "tool_use":
                seen_tool_uses.add(b["id"])
            elif b.get("type") == "tool_result":
                assert b["tool_use_id"] in seen_tool_uses, (
                    f"orphan tool_result {b.get('tool_use_id')}"
                )


def tight_policy(**over):
    p = Policy(
        max_context_tokens=4500,
        response_reserve_tokens=500,
        protect_recent_messages=4,
    )
    for k, v in over.items():
        setattr(p, k, v)
    return p


@pytest.fixture
def conv():
    return build_conversation()
