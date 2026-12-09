from contextsweep.tokens import AnthropicCounter, HeuristicCounter


def test_count_text_monotonic_and_positive():
    c = HeuristicCounter()
    assert c.count_text("") >= 1
    assert c.count_text("abcd") == 1  # ceil(4/4)
    assert c.count_text("a" * 40) == 10
    assert c.count_text("a" * 400) > c.count_text("a" * 40)


def test_count_message_overheads():
    c = HeuristicCounter()
    m = {"role": "user", "content": "hi"}
    # message overhead 4 + text 1 + block overhead 2
    assert c.count_message(m) == 7
    m2 = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {"path": "x.py"}}],
    }
    assert c.count_message(m2) > c.count_message(m)


def test_count_message_handles_tool_result_list_and_none():
    c = HeuristicCounter()
    m = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1",
                     "content": [{"type": "text", "text": "a" * 80}]}],
    }
    assert c.count_message(m) >= 20
    assert c.count_message({"role": "user", "content": None}) >= 1


class _FakeCountClient:
    def __init__(self, value=42):
        self.value = value
        self.calls = 0

    @property
    def messages(self):
        outer = self

        class _M:
            def count_tokens(self, **kw):
                outer.calls += 1

                class _R:
                    input_tokens = outer.value

                return _R()

        return _M()


def test_anthropic_counter_exact_path():
    client = _FakeCountClient(42)
    c = AnthropicCounter(client, model="claude-sonnet-4-5")
    assert c.count_text("hello") == 42
    assert c.count_message({"role": "user", "content": "hello"}) == 42
    assert client.calls == 2


def test_anthropic_counter_falls_back_on_error():
    class _Broken:
        @property
        def messages(self):
            raise RuntimeError("no network")

    c = AnthropicCounter(_Broken(), model="claude-sonnet-4-5")
    assert c.count_text("a" * 40) == 10  # heuristic fallback
