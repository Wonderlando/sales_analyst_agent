# Agent Template

A starting point for an LLM agent that answers questions by calling tools, with a chat UI and
scored evals.

**Core rule:** every number in an answer comes from a tool result, never from the LLM itself.

## Starting a new agent

1. `pyproject.toml`: set the name and description
2. `agent/prompts.py`: fill in the role, audience, `DEFINITIONS` and `DATA`. `pytest` warns until
   you do
3. `agent/tools.py`: replace the example `add` tool. Each tool needs a function, an entry in
   `TOOLS` and an entry in `_FUNCTIONS`
4. `tests/test_tools.py`: replace the `add` tests with tests for your tools
5. `app.py`: set the title and the input placeholder
6. `evals/questions.yaml`: add questions with expected answers, and set `MIN_SCORE` in
   `evals/run_evals.py`. The evals workflow fails until there are questions
7. `.env`: add `PARLEY_API_KEY=<your key>`. On GitHub, add it as a repository secret for the evals
   workflow, plus a step in `evals.yml` that fetches any data the tools need
8. `README.md`: rewrite it for your agent
9. This file: rewrite the introduction, add a Data section (sources, columns, pitfalls) and delete
   this checklist

## Layout

- `agent/loop.py`: `run_agent()`, the LLM tool loop
- `agent/tools.py`: tools the agent calls to get exact results
- `agent/prompts.py`: system prompt, with the definitions and a description of the data
- `.claude/skills/fix-eval/SKILL.md`: how to diagnose and fix a failing eval
- `evals/questions.yaml`: example questions and expected answers
- `evals/run_evals.py`: runs the questions through the agent and scores them
- `.github/workflows/ci.yml`: lint, format check and tests, on pull requests and pushes to `main`
- `.github/workflows/evals.yml`: evals, on pull requests and pushes to `main` that change
  `agent/`, `evals/` or `data/`, or by hand; expects `run_evals.py` to exit non-zero when the
  score is below its `MIN_SCORE`
- `app.py`: Streamlit UI; calls `run_agent()` and holds no agent logic
- `tests/`: unit tests; they use small made-up data and a fake client, never Parley
- `data/`: raw data; create it if you need it. CSVs in it are git-ignored. Read-only: a deny rule
  in `.claude/settings.json` blocks Claude's edits, and `chmod -R a-w data` blocks all writes.
  Run the `chmod` after each download

## Commands

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"   # setup
.venv/bin/python evals/run_evals.py                          # evals; uses Parley credits
.venv/bin/streamlit run app.py                               # UI
.venv/bin/ruff check . && .venv/bin/ruff format --check .    # lint
.venv/bin/pytest                                             # tests
```

Use the `.venv` Python; the system `python` does not have the dependencies.

## LLM

- Provider: MIT's Parley API, an OpenAI-compatible gateway. Use the `openai` SDK, including for
  Claude models, with `base_url="https://parley.api.mit.edu/v1"`
- Key: `PARLEY_API_KEY` in `.env`, loaded with `python-dotenv`. Never read, print or commit that file
- Model: Claude Sonnet 5.6, ID `claude-sonnet-5-6`. Parley accepts it and supports tool calling
