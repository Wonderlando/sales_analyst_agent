# Sales Analyst Agent

An LLM agent that answers sales questions over the M5 (Walmart) dataset. This is analysis of
historical data, not forecasting.

**Core rule:** every number in an answer comes from a tool result, never from the LLM itself.

## Layout

- `agent/loop.py`: `run_agent()`, the LLM tool loop; returns the answer text and any charts
- `agent/tools.py`: tools the agent calls to get exact figures and chart data
- `agent/prompts.py`: system prompt; later, definitions and example queries
- `.claude/skills/fix-eval/SKILL.md`: how to diagnose and fix a failing eval
- `evals/questions.yaml`: example questions and expected answers
- `evals/run_evals.py`: runs the questions through the agent and scores them
- `app.py`: Streamlit chat; calls `run_agent()`, draws charts with Altair, holds no analysis logic
- `tests/`: unit tests; they use small made-up data and a fake client, never Parley
- `data/`: raw CSVs, git-ignored. Read-only: a deny rule in
  `.claude/settings.json` blocks Claude's edits, and `chmod -R a-w data` blocks all writes. Rerun
  the `chmod` after downloading the data again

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

## Data

Source: the Kaggle `m5-forecasting-accuracy` competition.

- `sales_train_evaluation.csv`: 30,490 rows, one per item and store. Columns are `id`, `item_id`,
  `dept_id`, `cat_id`, `store_id`, `state_id`, then daily units sold in `d_1` to `d_1941`
- `calendar.csv`: one row per day. Maps `d` to `date` and `wm_yr_wk`, plus events and SNAP flags
  per state (`snap_CA`, `snap_TX`, `snap_WI`)
- `sell_prices.csv`: weekly price by `store_id`, `item_id` and `wm_yr_wk`

Watch out for:

- There is no revenue column. Revenue is daily units × that week's `sell_price`, joining sales to
  `calendar` on `d`, then to prices on `store_id`, `item_id` and `wm_yr_wk`
- Sales end at `d_1941` (2016-05-22), but the calendar runs 28 days longer. Those later dates have
  no sales data; they are not zero sales
