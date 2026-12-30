# Agent Template

A small starting point for an LLM agent that answers questions by calling tools. It comes with a
chat app, scored evaluations and automated checks.

The model interprets the question, picks a tool and explains the result. It is told to take every
number from a tool result and never to estimate or calculate one itself.

The template runs as is, with one example tool that adds two numbers. You replace that tool, the
prompt and the evaluation questions with your own.

## Quickstart

You need Python 3.11 or later and an API key for the model.

**1. Get the code.** Click **Use this template** on GitHub if the button is there, then clone your
new repo. Otherwise, clone this one.

**2. Install.** In the project folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

**3. Add your API key.** Create a file named `.env` in the project folder:

```
PARLEY_API_KEY=your-key-here
```

The template uses Claude Sonnet through [Parley](https://parley.mit.edu), MIT's API gateway, which
needs an MIT account. To use another OpenAI-compatible provider that supports tool calling, change
`BASE_URL` and `MODEL` in [`agent/loop.py`](agent/loop.py) and put that provider's key in the same
variable.

**4. Start the app**

```bash
.venv/bin/streamlit run app.py --server.address localhost
```

Try asking "What is 1234.5 + 678.9?"

## Make it your own

Follow the checklist in [`CLAUDE.md`](CLAUDE.md#starting-a-new-agent). Most of the work is in three
places:

| File | What to change |
|---|---|
| [`agent/tools.py`](agent/tools.py) | Replace the example tool with functions that return exact results from your data |
| [`agent/prompts.py`](agent/prompts.py) | Describe the agent's role, audience, business terms and data |
| [`evals/questions.yaml`](evals/questions.yaml) | Add questions with the answers you expect |

The model can't do its own arithmetic, so give it tools for any differences, percentages or growth
rates it should report.

## How it works

```mermaid
flowchart LR
    U[Question] --> UI[Streamlit chat]
    UI --> L[Agent loop]
    L <-->|messages and tool calls| M[Model]
    L <-->|arguments and results| T[Your tools]
    L -->|answer| UI
```

The loop sends the question and the earlier chat to the model, runs the tools it asks for, and
repeats until the model answers or reaches 10 rounds. If a tool gets bad input, the model sees the
error and can try again.

## Tests and evaluation

```bash
.venv/bin/pytest                      # unit tests: no API key needed
.venv/bin/python evals/run_evals.py   # evaluation: calls the real model and uses API credits
```

`pytest` warns about any part of the prompt that still has its default text.

The evaluation asks the agent each question and checks that the expected numbers and names appear
in its answer. It fails if the share of correct answers is below `MIN_SCORE`, or if there are no
questions yet. To check for something else, add a function to `CHECKS` in
[`evals/run_evals.py`](evals/run_evals.py).

Two GitHub Actions workflows run on pull requests and on pushes to `main`:

- **CI** runs the linter, the format check and the unit tests.
- **Evals** runs the evaluation when `agent/`, `evals/` or `data/` changes. It needs
  `PARLEY_API_KEY` as a repository secret, and fails until you add questions.

CSV files in `data/` are git-ignored. If your tools need them, add a step to
[`evals.yml`](.github/workflows/evals.yml) that downloads them.

## License

[MIT](LICENSE)
