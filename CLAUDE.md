# Agent Template

A starting point for an LLM agent that answers questions by calling tools, with a chat UI and a
place for evals.

**Core rule:** every number in an answer comes from a tool result, never from the LLM itself.

## Starting a new agent

1. `pyproject.toml`: set the name and description
2. `agent/prompts.py`: describe the agent's role, domain and data
3. `agent/tools.py`: replace the example `add` tool. Each tool needs a function, an entry in
   `TOOLS` and an entry in `_FUNCTIONS`
4. `tests/test_tools.py`: replace the `add` tests with tests for your tools
5. `app.py`: set the title and the input placeholder
6. `evals/`: add questions with expected answers, and write the runner
7. This file: rewrite the introduction, add a Data section (sources, columns, pitfalls) and delete
   this checklist

## Layout

- `agent/loop.py`: `run_agent()`, the LLM tool loop
- `agent/tools.py`: tools the agent calls to get exact results
- `agent/prompts.py`: system prompt; later, definitions and example queries
- `.claude/skills/fix-eval/SKILL.md`: how to diagnose and fix a failing eval
- `evals/questions.yaml`: example questions and expected answers
- `evals/run_evals.py`: runs the questions through the agent and scores them
- `.github/workflows/ci.yml`: lint, format check and tests, on pull requests and pushes to `main`
- `.github/workflows/evals.yml`: manual eval run; expects `run_evals.py --min-score X` to exit
  non-zero when the score is below X
- `app.py`: Streamlit UI; calls `run_agent()` and holds no agent logic
- `tests/`: unit tests; they use small made-up data and a fake client, never Parley
- `data/`: raw data; create it if you need it. CSVs in it are git-ignored. Read-only: a deny rule
  in `.claude/settings.json` blocks Claude's edits, and `chmod -R a-w data` blocks all writes.
  Run the `chmod` after each download

The `evals/` files are still empty. Check before assuming something exists.

## Commands

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"   # setup
.venv/bin/python evals/run_evals.py                          # evals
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
