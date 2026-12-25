from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agent.loop import AgentAnswer

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def calls(monkeypatch):
    """Replace the agent and record the question and history it is given."""
    calls = []

    def fake_agent(question, history):
        calls.append((question, list(history)))
        return AgentAnswer(f"{question}: $5 vs $6", [])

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


LINE = {
    "chart_type": "line",
    "title": "Revenue by month and state",
    "metric": "revenue",
    "x": "month",
    "series": "state_id",
    "start_date": "2015-01-01",
    "end_date": "2015-02-28",
    "filters": {"cat_id": "FOODS"},
    "note": None,
    "data": [
        {"month": m, "state_id": s, "revenue": 5.0}
        for m in ("2015-01", "2015-02")
        for s in ("CA", "TX")
    ],
}
BAR = LINE | {
    "chart_type": "bar",
    "x": "store_id",
    "series": None,
    "note": "Top 1 of 2",
    "data": [{"store_id": "CA_1", "revenue": 5.0}],
}


@pytest.mark.parametrize("chart", [LINE, BAR])
def test_chart_is_shown_and_stays_after_the_next_question(monkeypatch, chart):
    answers = iter([AgentAnswer("with chart", [chart]), AgentAnswer("without", [])])
    histories = []

    def fake_agent(question, history):
        histories.append(history)
        return next(answers)

    monkeypatch.setattr("agent.loop.run_agent", fake_agent)
    app = AppTest.from_file(APP).run()
    ask(app, "q1")
    assert len(app.get("vega_lite_chart")) == 1
    ask(app, "q2")
    assert len(app.get("vega_lite_chart")) == 1
    # Charts are for the UI only; the model's API would reject the extra key.
    assert all(set(message) == {"role", "content"} for message in histories[1])
