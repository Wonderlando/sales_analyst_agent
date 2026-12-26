# Sales Analyst Agent

Ask questions about retail sales in plain English and get exact answers about the data with charts.

<p align="center">
  <img src="docs/demo.gif" width="512" alt="The agent charts monthly revenue by state, then answers a follow-up about Texas">
</p>

*Sped up, mostly while the model is thinking.*

> **You:** Did sales drop in 2016?
>
> **Agent:** No. Sales were higher in 2016 than in the same part of 2015, in both revenue and units.
> I compared January 1 to May 22 of each year. [...]
>
> | Jan 1 – May 22 | 2015 | 2016 |
> |---|---|---|
> | Revenue | $15,962,875.10 | $18,835,266.01 |
> | Units | 5,157,426 | 5,982,411 |

*(Shortened from a real answer. )*

**Results:** in the latest evaluation, the agent got 21 of 22 questions right.
[How it was scored](#evaluation)

### Tech stack:

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| Model | Claude Sonnet 5.6, with tool calling |
| Model access | OpenAI Python SDK, through MIT's Parley gateway (OpenAI-compatible) |
| Data | pandas, NumPy |
| App and charts | Streamlit, Altair |
| Testing and code quality | pytest, Streamlit AppTest, Ruff |
| Configuration | python-dotenv for the API key, YAML for the evaluation questions |
| Development | Claude Code, with project instructions, a custom skill for fixing failed evaluations, and rules that block it from reading the API key file or editing the data |

## 1. Quickstart

You need Python 3.11 or later, a free Kaggle account for the data, and an API key for the model.

**1. Install**

```bash
git clone https://github.com/Wonderlando/sales_analyst_agent.git
cd sales_analyst_agent
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

**2. Download the data.** Accept the rules of the
[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
competition on Kaggle, then put these three files in a folder named `data/`:

- `sales_train_evaluation.csv`
- `calendar.csv`
- `sell_prices.csv`

**3. Add your API key.** Create a file named `.env` in the project folder:

```
PARLEY_API_KEY=your-key-here
```

The project uses Claude Sonnet through [Parley](https://parley.mit.edu), MIT's API gateway, which
needs an MIT account. To use another OpenAI-compatible provider that supports tool calling, change
`BASE_URL` and `MODEL` in [`agent/loop.py`](agent/loop.py) and put that provider's key in the same
variable.

**4. Start the app**

```bash
.venv/bin/streamlit run app.py --server.address localhost
```

Some questions to try:

- Which store had the highest revenue in 2015?
- What about in Texas? *(follow-up questions work)*
- Show monthly revenue by state.
- What was the best month for FOODS revenue in Texas?

**Run the checks**

```bash
.venv/bin/pytest                      # unit tests: no data or API key needed
.venv/bin/python evals/run_evals.py   # evaluation: calls the real model and uses API credits
```

## 2. Introduction

What do sales analysts do? Much of the job is business intelligence: working out why certain
products or departments perform the way they do. Getting there often means a lot of tedious work,
such as pulling the same numbers with different filters, checking date ranges and rebuilding
charts. That is a large overhead before any real analysis starts.

LLMs make good assistants here. They are great at turning a plain-English question into a query and
at simple analysis, which can greatly reduce the routine work an analyst has to do.

The model interprets the question, chooses a tool and explains the result. It doesn't write SQL or
run its own code. Instead, it calls a small set of tested functions that do the calculations. If
they can't answer the question, it is told to say so.

## 3. Methods

### Data

The project uses the dataset from the
[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
competition as a stand-in for a company's sales database. It contains real Walmart unit sales. The
competition was about forecasting, but this project only analyzes past sales.

| | |
|---|---|
| **Period** | January 29, 2011 to May 22, 2016 (1,941 days) |
| **Products** | 3,049 items in 7 departments and 3 categories: FOODS, HOBBIES, HOUSEHOLD |
| **Stores** | 10 stores in California, Texas and Wisconsin |
| **Size** | 30,490 item-store series, or about 59 million daily sales figures |

| File | Contents |
|---|---|
| `sales_train_evaluation.csv` | Units sold per item and store, with one column per day |
| `calendar.csv` | The date and Walmart week of each day, plus events and SNAP (food assistance) days |
| `sell_prices.csv` | Weekly price of each item in each store (6.8 million rows) |

Details that affect the answers:

- **Revenue isn't in the data.** It is calculated as daily units × that week's price for the same
  item and store.
- **2011 and 2016 are incomplete.** The agent is told to point this out when it compares years.
- **The calendar runs 28 days past the last sale.** Those days are treated as missing, not as zero
  sales.

### How it works

```mermaid
flowchart LR
    U[Question] --> UI[Streamlit chat]
    UI --> L[Agent loop]
    L <-->|messages and tool calls| M[Claude Sonnet]
    L <-->|arguments and results| T[Tools: pandas and NumPy]
    T --- D[(M5 CSV files)]
    L -->|answer and charts| UI
```

1. The app sends the question, with the earlier questions and answers in the chat, to the agent
   loop.
2. The model receives the system prompt and descriptions of the tools, and asks for the tool calls
   it needs.
3. The loop runs those calls and sends the results back. This repeats until the model answers, up
   to 10 rounds.
4. The app shows the answer and draws any charts.

The loop is written from scratch in [`agent/loop.py`](agent/loop.py), without an agent framework.

### Tools the agent can call

| Tool | What it does |
|---|---|
| `get_sales` | Total units and revenue, with groups ranked by either |
| `get_sales_stats` | Mean, median, standard deviation, minimum and maximum of sales per day, week or month, with the dates of the lowest and highest |
| `make_chart` | Line charts over months or years, and bar charts comparing products, stores, states or years |

All three can filter by item, department, category, store, state and date range, and break results
down by any of those product and store fields. `get_sales` can also group by month or year.

### Keeping answers reliable

- **Calculations stay in code.** The system prompt forbids estimating, recalling or calculating
  figures.
- **Chart data skips the model.** The model picks what to plot, and code supplies the values and
  the title, so the model can't put a made-up number on a chart.
- **Bad tool calls return helpful errors.** An unknown store, for example, returns examples of valid
  ones, so the model can correct itself.
- **Incomplete periods are handled openly.** Statistics leave out incomplete weeks and months and
  list them. Charts leave out incomplete months, and mark incomplete years in the caption.
- **Business terms are defined.** For example, "sales" means both revenue and units unless the user
  asks for one.
- **Ambiguity is stated.** When a question could be read two ways, the agent is told to say which
  reading it used.

### Prompting

The system prompt in [`agent/prompts.py`](agent/prompts.py) sets the role, the scope of the data,
the rules above and the business definitions. Each tool also has a description and a typed JSON
schema, which tell the model when to use it and which values are allowed.

### Evaluation

[`evals/questions.yaml`](evals/questions.yaml) has 22 questions, and
[`evals/run_evals.py`](evals/run_evals.py) sends each one to the real model. Expected values were
calculated separately from the raw CSV files, without using the agent's own code, so a bug in a tool
can't confirm itself.

| Type | Examples | How it is scored |
|---|---|---|
| Numbers and names | Lookups, rankings, averages | Automatically. The right figure must appear, exactly or correctly rounded |
| Charts | Trends, comparisons, top 10 | Automatically. Chart type, metric, grouping and filters must match; some also check the plotted values |
| Follow-ups | "What about units?" | Automatically, on both answers |
| Judgment | Missing cost data, forecasts, dates outside the data, unsupported charts | Read against written criteria |

**Latest result (December 2026, Claude Sonnet 5.6, one run):**

| | Correct |
|---|---|
| Scored automatically | 14 of 15 |
| Read against criteria | 7 of 7 |
| **Total** | **21 of 22** |

The one miss was "How much did revenue grow from 2014 to 2015?". No tool calculates growth yet, so
the agent gave both years' revenue and said it couldn't work out the percentage.

This is a small test set and a single run, and answers can vary between runs. The automatic checks
confirm that the right figures appear, not that every sentence is correct.

### Testing

- **Unit tests (pytest)** cover the tools, the agent loop, the app and the evaluation scoring. They
  use small hand-calculated data and a fake model, so they are fast and free to run.
- **Checks against the raw data:** totals, statistics and chart values were compared with separate
  calculations from the CSV files.
- **Linting and formatting** with Ruff.

### Visualization

Charts are drawn with Altair in the Streamlit app. They have hover details, a table of the data under
each chart, and colorblind-safe palettes for light and dark mode. A chart is limited to 8 colors,
because more are hard to tell apart.

### Performance

Data is loaded once and kept in memory as NumPy arrays of units and prices. On a laptop, loading
takes about 2 seconds, and queries take from under a second to about 2 seconds, not counting the
model's response time.

### Project structure

```
agent/
  loop.py            sends questions to the model and runs the tools it asks for
  tools.py           loads the data, defines the tools and does the calculations
  prompts.py         system prompt and business definitions
evals/
  questions.yaml     22 questions with expected answers
  run_evals.py       runs and scores them
tests/               unit tests
app.py               Streamlit chat and charts
.claude/             Claude Code settings and the fix-eval skill
CLAUDE.md            project instructions for Claude Code
```

### Limitations and next steps

- **Growth rates and percentage shares** aren't supported yet. These come next.
- **It describes what happened, not why.** Events, SNAP days and price changes are in the dataset,
  but no tool uses them yet. They are the natural next step toward explaining performance.
- **Charts** can't show daily or weekly trends.
- **Chats aren't saved.** Refreshing the page clears them.

## License

The code is under the [MIT License](LICENSE). The M5 data isn't included, and is subject to the
competition's rules on Kaggle.
