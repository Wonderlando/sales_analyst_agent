import pytest
import yaml

from evals import run_evals
from evals.run_evals import CHECKS, QUESTIONS, find_problems, has_name, has_number

FIELDS = {"question", "answer", "follow_up"} | CHECKS.keys()


def all_turns():
    for question in yaml.safe_load(QUESTIONS.read_text()) or []:
        while question:
            yield question
            question = question.get("follow_up")


def test_reference_answers_pass_their_own_checks():
    for turn in all_turns():
        assert turn.keys() <= FIELDS, turn
        assert any(turn.get(field) for field in CHECKS), turn
        assert find_problems(turn, turn["answer"]) == [], turn


@pytest.mark.parametrize(
    "text", ["$42,416,456.61", "**$42.4M**", "42.42 million", "$42,416,457 in 2015."]
)
def test_accepts_exact_and_rounded_numbers(text):
    assert has_number(text, 42416456.61)


@pytest.mark.parametrize("text", ["$42.5M", "$40M", "42.4", "$42,416,999", "ITEM_42416457", ""])
def test_rejects_wrong_numbers(text):
    assert not has_number(text, 42416456.61)


@pytest.mark.parametrize("text", ["Revenue fell 5.2%.", "The change was -5.2%."])
def test_negative_numbers_match_without_their_sign(text):
    assert has_number(text, -5.2)


def test_names_match_whole_words_and_alternatives():
    assert has_name("It was **CA_1**.", "CA_1")
    assert not has_name("It was CA_10.", "CA_1")
    assert not has_name("I can calculate", ["CA", "California"])
    assert has_name("in california", ["CA", "California"])


def test_every_check_runs_on_every_value(monkeypatch):
    monkeypatch.setitem(CHECKS, "excludes", lambda text, expected: expected not in text)
    expected = {"numbers": [5, 6], "names": ["CA"], "excludes": ["sorry", "TX"]}
    assert find_problems(expected, "Sorry, TX sold 5.") == [
        "failed numbers check: 6",
        "failed names check: CA",
        "failed excludes check: TX",
    ]


def test_follow_up_gets_the_history_and_can_fail_the_question(monkeypatch):
    histories = []

    def fake_agent(question, history):
        histories.append(list(history))
        return "5"

    monkeypatch.setattr(run_evals, "run_agent", fake_agent)
    follow_up = {"question": "q2", "answer": "6", "numbers": [6]}
    question = {"question": "q1", "answer": "5", "numbers": [5], "follow_up": follow_up}
    passed, report = run_evals.run_question(question)
    assert not passed
    assert "failed numbers check: 6" in report
    assert histories[1] == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "5"},
    ]


def test_agent_error_fails_the_question(monkeypatch):
    def broken_agent(question, history):
        raise RuntimeError("no connection")

    monkeypatch.setattr(run_evals, "run_agent", broken_agent)
    passed, report = run_evals.run_question({"question": "q", "answer": "5", "numbers": [5]})
    assert not passed
    assert "no connection" in report


@pytest.fixture
def questions_file(monkeypatch, tmp_path):
    path = tmp_path / "questions.yaml"
    monkeypatch.setattr(run_evals, "QUESTIONS", path)
    return path


@pytest.mark.parametrize(("correct", "exit_code"), [(4, 0), (3, 1)])
def test_exit_code_depends_on_the_minimum_score(monkeypatch, questions_file, correct, exit_code):
    numbers = [5] * correct + [6] * (5 - correct)
    questions = [{"question": "q", "answer": str(n), "numbers": [n]} for n in numbers]
    questions_file.write_text(yaml.safe_dump(questions))
    monkeypatch.setattr(run_evals, "run_agent", lambda question, history: "5")
    monkeypatch.setattr(run_evals, "MIN_SCORE", 0.8)
    assert run_evals.main() == exit_code


def test_no_questions_warns_and_fails(questions_file):
    questions_file.write_text("# nothing yet\n")
    with pytest.warns(UserWarning, match="no questions"):
        assert run_evals.main() == 1
