from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def calls(monkeypatch):
    """Replace the agent and record the question and history it is given."""
    calls = []

    def fake_agent(question, history):
        calls.append((question, list(history)))
        return f"{question}: $5 vs $6"

    monkeypatch.setattr("agent.loop.run_agent", fake_agent)
    return calls


def ask(app, question):
    app.chat_input[0].set_value(question).run()
    assert not app.exception


def test_follow_up_includes_and_shows_the_earlier_exchange(calls):
    app = AppTest.from_file(APP).run()
    ask(app, "q1")
    ask(app, "q2")
    assert calls == [
        ("q1", []),
        (
            "q2",
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "q1: $5 vs $6"},
            ],
        ),
    ]
    shown = [m.value for m in app.markdown]
    assert shown == ["q1", r"q1: \$5 vs \$6", "q2", r"q2: \$5 vs \$6"]


def test_new_chat_clears_the_history(calls):
    app = AppTest.from_file(APP).run()
    ask(app, "q1")
    app.button[0].click().run()
    assert not app.markdown
    ask(app, "q2")
    assert calls[-1] == ("q2", [])
