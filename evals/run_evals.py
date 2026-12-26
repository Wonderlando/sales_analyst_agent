"""Ask the agent every question in questions.yaml and score its answers.

Uses the real model, so each run costs API credits.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from pathlib import Path

import yaml
from openai import OpenAIError

from agent.loop import AgentAnswer, run_agent
from agent.tools import DATA_DIR, load_data

QUESTIONS = Path(__file__).with_name("questions.yaml")
WORKERS = 4

NUMBER = re.compile(
    r"(?<![\w.,])(\d[\d,]*)(\.\d+)?\s*(thousand|million|billion|[kmb])?\b", re.IGNORECASE
)
SCALES = {"k": 1e3, "t": 1e3, "m": 1e6, "b": 1e9}


def has_number(text: str, expected: float) -> bool:
    """True if text contains expected, exactly or correctly rounded to within 1%."""
    for whole, fraction, suffix in NUMBER.findall(text):
        scale = SCALES[suffix[0].lower()] if suffix else 1
        error = abs(float(whole.replace(",", "") + fraction) * scale - expected)
        last_digit = scale / 10 ** max(len(fraction) - 1, 0)
        if error <= last_digit / 2 + 1e-6 and error <= expected * 0.01:
            return True
    return False


def has_name(text: str, name: str | list[str]) -> bool:
    options = name if isinstance(name, list) else [name]
    return any(re.search(rf"(?<!\w){re.escape(o)}(?!\w)", text, re.IGNORECASE) for o in options)


def _same_row(expected: dict, row: dict) -> bool:
    return all(
        abs(row[k] - v) < 0.01 if isinstance(v, (int, float)) else row[k] == v
        for k, v in expected.items()
    )


def chart_matches(expected: dict, chart: dict) -> bool:
    for field, want in expected.items():
        if field == "rows":
            ok = len(chart["data"]) == want
        elif field == "data":
            # A chart grouped differently has other columns, so it cannot match.
            same_columns = all(row.keys() == want[0].keys() for row in chart["data"])
            ok = same_columns and all(any(_same_row(w, r) for r in chart["data"]) for w in want)
        else:
            ok = chart[field] in (want if isinstance(want, list) else [want])
        if not ok:
            return False
    return True


def find_problems(expected: dict, answer: AgentAnswer) -> list[str]:
    """Return what is wrong with an answer, or an empty list if it passes."""
    problems = [
        f"missing number {n:,}"
        for n in expected.get("numbers", [])
        if not has_number(answer.text, n)
    ]
    problems += [
        f"missing name {n}" for n in expected.get("names", []) if not has_name(answer.text, n)
    ]
    if "charts" in expected:
        want = expected["charts"]
        if len(want) != len(answer.charts):
            problems.append(f"expected {len(want)} chart(s), got {len(answer.charts)}")
        elif not any(all(map(chart_matches, want, p)) for p in permutations(answer.charts)):
            problems.append("wrong chart")
    return problems


def describe(turn: dict, answer: AgentAnswer) -> str:
    lines = [f"Q: {turn['question']}", f"A: {answer.text}"]
    for chart in answer.charts:
        details = {k: v for k, v in chart.items() if k != "data"}
        lines.append(f"Chart: {details}, {len(chart['data'])} rows")
    return "\n".join(lines)


def run_question(question: dict) -> tuple[str, str]:
    """Return pass, review or fail, and a report."""
    history, report = [], []
    status = "pass"
    turn = question
    while turn:
        try:
            answer = run_agent(turn["question"], history)
        except (OpenAIError, RuntimeError) as error:  # carry on with the other questions
            return "fail", "\n".join([*report, f"Q: {turn['question']}", f"Error: {error!r}"])
        report.append(describe(turn, answer))
        if problems := find_problems(turn, answer):
            status = "fail"
            report += [f"Problem: {p}" for p in problems]
            report.append(f"Expected: {turn['answer']}")
        elif "review" in turn and status == "pass":
            status = "review"
        if "review" in turn:
            report.append(f"Look for: {turn['review']}")
        history += [
            {"role": "user", "content": turn["question"]},
            {"role": "assistant", "content": answer.text},
        ]
        turn = turn.get("follow_up")
    return status, "\n".join(report)


def main() -> None:
    questions = yaml.safe_load(QUESTIONS.read_text())
    load_data(DATA_DIR)  # once, before the threads start
    counts = dict.fromkeys(["pass", "review", "fail"], 0)
    with ThreadPoolExecutor(WORKERS) as pool:
        for question, (status, report) in zip(
            questions, pool.map(run_question, questions), strict=True
        ):
            counts[status] += 1
            print(f"[{status.upper()}] {question['question']}", flush=True)
            if status != "pass":
                print(f"{report}\n")
    print(
        f"\n{counts['pass']} passed, {counts['fail']} failed, "
        f"{counts['review']} to review, out of {len(questions)}"
    )


if __name__ == "__main__":
    main()
