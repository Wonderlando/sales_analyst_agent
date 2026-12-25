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
    ask(app, "CA")
    ask(app, "TX")
    assert calls == [
        ("CA", []),
        (
            "TX",
            [
                {"role": "user", "content": "CA"},
                {"role": "assistant", "content": "CA: $5 vs $6"},
            ],
        ),
    ]
    shown = [m.value for m in app.markdown]
    assert shown == ["CA", r"CA: \$5 vs \$6", "TX", r"TX: \$5 vs \$6"]


def test_new_chat_clears_the_history(calls):
    app = AppTest.from_file(APP).run()
    ask(app, "CA")
    app.button[0].click().run()
    assert not app.markdown
    ask(app, "TX")
    assert calls[-1] == ("TX", [])
