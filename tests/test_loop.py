from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletionMessage

from agent import loop
from agent.tools import ToolResult


class FakeClient:
    """Replays scripted model messages and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, messages, **_):
        self.requests.append(list(messages))
        reply = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)])


def answer(text):
    return ChatCompletionMessage(role="assistant", content=text)


def tool_calls(*ids):
    calls = [
        {"id": i, "type": "function", "function": {"name": "get_sales", "arguments": "{}"}}
        for i in ids
    ]
    return ChatCompletionMessage(role="assistant", content=None, tool_calls=calls)


@pytest.fixture(autouse=True)
def fake_tool(monkeypatch):
    monkeypatch.setattr(loop, "run_tool", lambda name, arguments: ToolResult(f"{name} result"))


def test_returns_answer_without_tools():
    assert loop.run_agent("hi", client=FakeClient(answer("hello"))) == ("hello", [])


def test_sends_history_before_the_new_question():
    history = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]
    client = FakeClient(answer("a2"))
    loop.run_agent("q2", history, client)
    system, *rest = client.requests[0]
    assert system["role"] == "system"
    assert rest == [*history, {"role": "user", "content": "q2"}]


def test_sends_every_tool_result_back():
    client = FakeClient(tool_calls("a", "b"), answer("done"))
    assert loop.run_agent("q", client=client).text == "done"
    assistant, *results = client.requests[1][2:]
    assert [c["id"] for c in assistant["tool_calls"]] == ["a", "b"]
    assert results == [
        {"role": "tool", "tool_call_id": i, "content": "get_sales result"} for i in ("a", "b")
    ]


def test_gives_up_after_max_rounds():
    client = FakeClient(*[tool_calls("a")] * loop.MAX_ROUNDS)
    with pytest.raises(RuntimeError):
        loop.run_agent("q", client=client)


def test_returns_charts_in_order(monkeypatch):
    charts = iter([{"title": "one"}, {"title": "two"}])
    monkeypatch.setattr(loop, "run_tool", lambda name, arguments: ToolResult("{}", next(charts)))
    client = FakeClient(tool_calls("a"), tool_calls("b"), answer("done"))
    assert loop.run_agent("q", client=client).charts == [{"title": "one"}, {"title": "two"}]
