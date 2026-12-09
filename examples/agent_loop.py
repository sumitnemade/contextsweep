"""End-to-end demo: contextsweep managing a tool-using agent's window.

No API key or network needed — the "LLM call" is simulated. In a real agent,
swap the final print for ``keeper.chat(anthropic.Anthropic(), model=...)`` and
add ``CONTEXTSWEEP_TOOLS`` to your tools list.

Run:  python examples/agent_loop.py
"""
import json
import os
import sys
import tempfile

try:
    from contextsweep import (
        CONTEXTSWEEP_TOOLS,
        ContextSweep,
        Policy,
        dispatch_tool,
        native_request_options,
    )
except ImportError:  # running from a checkout without installing
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from contextsweep import (
        CONTEXTSWEEP_TOOLS,
        ContextSweep,
        Policy,
        dispatch_tool,
        native_request_options,
    )


def scaffold(n=120):
    lines = ["PROJECT SCAFFOLD EXAMPLE (reference only, may become stale)"]
    for i in range(n):
        lines.append(f"src/app/module_{i:02d}.py — def scaffold_fn_{i}(): pass  # boilerplate {i}")
    return "\n".join(lines)


def gen_lines(tag, n=15):
    return "\n".join(
        f"{tag}/gen/file_{i:03d}.py: def helper_{i}(x): return x + {i}" for i in range(n)
    )


def build_messages():
    msgs = [{"role": "user", "content": scaffold()}]
    for t in range(4):
        msgs.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"tu_{t}", "name": "read_file",
             "input": {"path": f"src/old_{t}.py"}}]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"tu_{t}",
             "content": gen_lines(f"old_{t}")}]})
        msgs.append({"role": "assistant",
                     "content": f"Reviewed old_{t}. Nothing critical in chunk {t}."})
    msgs.append({"role": "user", "content": "Now fix the login bug in auth.py. "
                                            "IMPORTANT: keep the token refresh flow intact."})
    msgs.append({"role": "assistant", "content": [
        {"type": "tool_use", "id": "tu_auth", "name": "read_file",
         "input": {"path": "src/auth.py"}}]})
    msgs.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu_auth",
         "content": gen_lines("auth", 100)}]})
    msgs.append({"role": "assistant", "content":
                 "Root cause found: verify_token checks expiry with local time instead of UTC."})
    return msgs


def main():
    db = os.path.join(tempfile.gettempdir(), "contextsweep_demo.db")
    if os.path.exists(db):
        os.remove(db)

    policy = Policy(max_context_tokens=4500, response_reserve_tokens=500,
                    protect_recent_messages=4)
    keeper = ContextSweep(policy=policy, archive_path=db, session="demo",
                           task="Fix the login bug in auth.py; keep token refresh intact.")

    system = "You are a precise coding agent. Follow repo conventions."
    messages = build_messages()

    print("=" * 68)
    print("1) The agent's window BEFORE management: the stale scaffold from")
    print("   turn 0 (~2.3k tok) is still squatting in the context window.")
    print("=" * 68)
    print(f"messages={len(messages)}  turn0 chars={len(messages[0]['content'])}")

    mc = keeper.prepare(system=system, messages=messages)
    r = mc.report

    print()
    print("=" * 68)
    print("2) One prepare() pass: hybrid scoring evicts lowest value/token")
    print("=" * 68)
    print(f"tokens: {r.tokens_before} -> {r.tokens_after}  "
          f"(budget {r.budget}, effective {r.budget_effective})")
    for e in r.evicted:
        print(f"  evicted turn {e.turn:<3} {e.aid}  "
              f"{e.tokens_before:>5} -> {e.tokens_after:>3} tok  score={e.score:.3f}")
        print(f"      summary: {e.summary[:90]}")

    print()
    print("=" * 68)
    print("3) What the model sees at turn 0 now (pointer stub, not the dump)")
    print("=" * 68)
    print(mc.messages[0]["content"][:230])

    print()
    print("=" * 68)
    print("4) Native Claude context-management options shipped with the request")
    print("   (archive locally first, server-side clearing as belt-and-braces)")
    print("=" * 68)
    print(json.dumps(native_request_options(policy), indent=2))
    print(f"agent tool definitions: {[t['name'] for t in CONTEXTSWEEP_TOOLS]}")

    aid = r.evicted[0].aid
    print()
    print("=" * 68)
    print(f"5) Later the agent needs the scaffold: contextsweep_retrieve('{aid}')")
    print("=" * 68)
    out = dispatch_tool(keeper, "contextsweep_retrieve", {"archive_id": aid})
    print(out[:160] + " ...")

    print()
    print("6) Archive search over everything ever evicted:")
    for h in keeper.search("scaffold boilerplate", k=3):
        print(f"   {h['archive_id']}  score={h['score']:<8} turn={h['turn']}  archived={h['archived']}")

    stats = keeper.stats()
    print()
    print(f"7) Archive stats: {stats['items']} items, {stats['evicted_items']} evicted, "
          f"{stats['archived_tokens']} tokens parked outside the window")


if __name__ == "__main__":
    main()
