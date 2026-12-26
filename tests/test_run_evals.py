import pytest
import yaml

from agent.loop import AgentAnswer
from evals import run_evals
from evals.run_evals import QUESTIONS, chart_matches, find_problems, has_name, has_number

FIELDS = {"question", "answer", "numbers", "names", "charts", "review", "follow_up"}
CHART = {
    "chart_type": "bar",
    "metric": "units",
    "x": "state_id",
    "filters": {},
    "data": [{"state_id": "CA", "units": 5}, {"state_id": "TX", "units": 3}],
}


def all_turns():
    for question in yaml.safe_load(QUESTIONS.read_text()):
        while question:
            yield question
            question = question.get("follow_up")


@pytest.mark.parametrize("turn", list(all_turns()), ids=lambda t: t["question"])
def test_reference_answers_pass_their_own_checks(turn):
    assert turn.keys() <= FIELDS
    assert turn.keys() & {"numbers", "names", "charts", "review"}
    text_checks = {k: v for k, v in turn.items() if k != "charts"}
    assert find_problems(text_checks, AgentAnswer(turn["answer"], [])) == []


@pytest.mark.parametrize(
    "text", ["$42,416,456.61", "**$42.4M**", "42.42 million", "$42,416,457 in 2015."]
)
def test_accepts_exact_and_rounded_numbers(text):
    assert has_number(text, 42416456.61)


@pytest.mark.parametrize("text", ["$42.5M", "$40M", "42.4", "$42,416,999", "ITEM_42416457", ""])
def test_rejects_wrong_numbers(text):
    assert not has_number(text, 42416456.61)


def test_names_match_whole_words_and_alternatives():
    assert has_name("It was **CA_1**.", "CA_1")
    assert not has_name("It was CA_10.", "CA_1")
    assert not has_name("I can calculate", ["CA", "California"])
    assert has_name("in california", ["CA", "California"])


def test_chart_fields_rows_and_data():
    assert chart_matches({"x": ["cat_id", "state_id"], "filters": {}, "rows": 2}, CHART)
    assert chart_matches({"data": [{"state_id": "TX", "units": 3}]}, CHART)
    assert not chart_matches({"data": [{"state_id": "TX", "units": 4}]}, CHART)
    assert not chart_matches({"data": [{"month": "2015-01", "units": 3}]}, CHART)
    assert not chart_matches({"metric": "revenue"}, CHART)
    assert not chart_matches({"rows": 3}, CHART)


def test_every_expected_chart_must_be_shown_in_any_order():
    revenue = CHART | {"metric": "revenue"}
    expected = {"charts": [{"metric": "units"}, {"metric": "revenue"}]}
    assert find_problems(expected, AgentAnswer("", [revenue, CHART])) == []
    assert find_problems(expected, AgentAnswer("", [CHART, CHART])) == ["wrong chart"]
    assert find_problems(expected, AgentAnswer("", [CHART]))
    assert find_problems({"charts": []}, AgentAnswer("", [CHART]))


def test_follow_up_gets_the_history_and_can_fail_the_question(monkeypatch):
    histories = []

    def fake_agent(question, history):
        histories.append(list(history))
        return AgentAnswer("5", [])

    monkeypatch.setattr(run_evals, "run_agent", fake_agent)
    follow_up = {"question": "q2", "answer": "6", "numbers": [6]}
    question = {"question": "q1", "answer": "5", "numbers": [5], "follow_up": follow_up}
    status, report = run_evals.run_question(question)
    assert status == "fail"
    assert "missing number 6" in report
    assert histories[1] == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "5"},
    ]


def test_agent_error_and_review_are_reported(monkeypatch):
    def broken_agent(question, history):
        raise RuntimeError("no connection")

    question = {"question": "q", "answer": "no", "review": "Refuses."}
    monkeypatch.setattr(run_evals, "run_agent", broken_agent)
    status, report = run_evals.run_question(question)
    assert status == "fail"
    assert "no connection" in report
    monkeypatch.setattr(run_evals, "run_agent", lambda q, h: AgentAnswer("no", []))
    assert run_evals.run_question(question)[0] == "review"
