"""Ask the agent every question in questions.yaml and score its answers.

Uses the real model, so each run costs API credits.
"""

import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from openai import OpenAIError

from agent.loop import run_agent

QUESTIONS = Path(__file__).with_name("questions.yaml")
MIN_SCORE = 0.8  # Lowest passing share of correct answers, from 0 to 1
WORKERS = 4

NUMBER = re.compile(
    r"(?<![\w.,])(\d[\d,]*)(\.\d+)?\s*(thousand|million|billion|[kmb])?\b", re.IGNORECASE
)
SCALES = {"k": 1e3, "t": 1e3, "m": 1e6, "b": 1e9}


def has_number(text: str, expected: float) -> bool:
    """True if text contains expected, exactly or correctly rounded to within 1%.

    Signs are ignored, because "fell by 5" and "-5" can both be right.
    """
    expected = abs(expected)
    for whole, fraction, suffix in NUMBER.findall(text):
        scale = SCALES[suffix[0].lower()] if suffix else 1
        error = abs(float(whole.replace(",", "") + fraction) * scale - expected)
        last_digit = scale / 10 ** max(len(fraction) - 1, 0)
        if error <= last_digit / 2 + 1e-6 and error <= expected * 0.01:
            return True
    return False


def has_name(text: str, expected: str | list[str]) -> bool:
    """True if text contains expected as whole words. A list means any one of them."""
    options = expected if isinstance(expected, list) else [expected]
    return any(re.search(rf"(?<!\w){re.escape(o)}(?!\w)", text, re.IGNORECASE) for o in options)


# Maps a field in questions.yaml to the check run on each value listed under it. To add a check,
# write a function that takes the answer and one value and returns True if the answer passes.
CHECKS = {
    "numbers": has_number,
    "names": has_name,
}


def find_problems(expected: dict, answer: str) -> list[str]:
    """Return what is wrong with an answer, or an empty list if it passes."""
    return [
        f"failed {field} check: {value}"
        for field, check in CHECKS.items()
        for value in expected.get(field, [])
        if not check(answer, value)
    ]


def run_question(question: dict) -> tuple[bool, str]:
    """Ask a question and its follow-ups. Return whether all passed, and a report."""
    history, report = [], []
    passed = True
    turn = question
    while turn:
        report.append(f"Q: {turn['question']}")
        try:
            answer = run_agent(turn["question"], history)
        except (OpenAIError, RuntimeError) as error:  # carry on with the other questions
            return False, "\n".join([*report, f"Error: {error!r}"])
        report.append(f"A: {answer}")
        if problems := find_problems(turn, answer):
            passed = False
            report += [f"Problem: {p}" for p in problems]
            report.append(f"Expected: {turn['answer']}")
        history += [
            {"role": "user", "content": turn["question"]},
            {"role": "assistant", "content": answer},
        ]
        turn = turn.get("follow_up")
    return passed, "\n".join(report)


def main() -> int:
    """Return 0 if the score reaches MIN_SCORE, otherwise 1."""
    questions = yaml.safe_load(QUESTIONS.read_text())
    if not questions:
        warnings.warn("evals/questions.yaml has no questions yet, so no evals were run")
        return 1
    passes = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for question, (passed, report) in zip(
            questions, pool.map(run_question, questions), strict=True
        ):
            passes += passed
            print(f"[{'PASS' if passed else 'FAIL'}] {question['question']}", flush=True)
            if not passed:
                print(f"{report}\n")
    score = passes / len(questions)
    print(f"\n{passes} of {len(questions)} passed: score {score:.2f}, minimum {MIN_SCORE}")
    return 0 if score >= MIN_SCORE else 1


if __name__ == "__main__":
    sys.exit(main())
