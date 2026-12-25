"""Tools the agent calls to get exact figures from the M5 data."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ID_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
GROUP_COLUMNS = [*ID_COLUMNS, "year", "month"]
MAX_ROWS = 100
METRICS = ["units", "revenue"]
STATS = ["mean", "median", "std", "min", "max"]
PERIODS = {"day": "D", "week": "W-FRI", "month": "M"}  # Walmart weeks run Saturday to Friday
DAYS_PER_CHUNK = 90
CHART_X = {"line": ["month", "year"], "bar": [*ID_COLUMNS, "year"]}
CHART_LABELS = {
    "item_id": "item",
    "dept_id": "department",
    "cat_id": "category",
    "store_id": "store",
    "state_id": "state",
}
MAX_SERIES = 8  # more colors than this cannot be told apart


@dataclass(frozen=True)
class SalesData:
    ids: pd.DataFrame  # one row per item and store
    dates: pd.DatetimeIndex  # one entry per day with sales data
    weeks: np.ndarray  # for each day, its column in `prices`
    units: np.ndarray  # item-store rows x days
    prices: np.ndarray  # item-store rows x weeks, 0 where the item was not on sale


@lru_cache(maxsize=1)
def load_data(data_dir: Path) -> SalesData:
    sales_path = data_dir / "sales_train_evaluation.csv"
    header = pd.read_csv(sales_path, nrows=0).columns
    days = [c for c in header if c.startswith("d_")]
    dtypes = dict.fromkeys(ID_COLUMNS, "category") | dict.fromkeys(days, "int16")
    sales = pd.read_csv(sales_path, usecols=[*ID_COLUMNS, *days], dtype=dtypes)

    calendar = pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"])
    calendar = calendar.set_index("d").loc[days]
    weeks = pd.Index(calendar["wm_yr_wk"].unique())

    prices = pd.read_csv(data_dir / "sell_prices.csv")
    prices = prices[prices["wm_yr_wk"].isin(weeks)]
    rows = pd.MultiIndex.from_frame(sales[["store_id", "item_id"]].astype(str)).get_indexer(
        pd.MultiIndex.from_frame(prices[["store_id", "item_id"]])
    )
    known = rows >= 0
    price_matrix = np.zeros((len(sales), len(weeks)))
    price_matrix[rows[known], weeks.get_indexer(prices["wm_yr_wk"])[known]] = prices["sell_price"][
        known
    ]

    return SalesData(
        ids=sales[ID_COLUMNS],
        dates=pd.DatetimeIndex(calendar["date"]),
        weeks=weeks.get_indexer(calendar["wm_yr_wk"]),
        units=sales[days].to_numpy(),
        prices=price_matrix,
    )


def _filters(*values: str | None) -> dict[str, str]:
    """Pair values, given in ID_COLUMNS order, with their column and drop the unused ones."""
    pairs = zip(ID_COLUMNS, values, strict=True)
    return {column: value for column, value in pairs if value is not None}


def _select_rows(ids: pd.DataFrame, filters: dict[str, str]) -> np.ndarray:
    mask = np.ones(len(ids), dtype=bool)
    for column, value in filters.items():
        valid = ids[column].cat.categories
        if value not in valid:
            raise ValueError(f"Unknown {column} {value!r}. Examples: {', '.join(valid[:10])}")
        mask &= (ids[column] == value).to_numpy()
    if not mask.any():
        raise ValueError("No products match this combination of filters.")
    return np.flatnonzero(mask)


def _select_days(dates: pd.DatetimeIndex, start: str | None, end: str | None) -> np.ndarray:
    first = pd.Timestamp(start) if start else dates[0]
    last = pd.Timestamp(end) if end else dates[-1]
    days = np.flatnonzero((dates >= first) & (dates <= last))
    if not len(days):
        raise ValueError(
            f"No sales data from {first.date()} to {last.date()}. "
            f"Data covers {dates[0].date()} to {dates[-1].date()}."
        )
    return days


def _check_options(group_by: list[str], allowed: list[str], limit: int) -> None:
    if unknown := set(group_by) - set(allowed):
        raise ValueError(f"Cannot group by {sorted(unknown)}. Choose from {allowed}.")
    if not 1 <= limit <= MAX_ROWS:
        raise ValueError(f"limit must be between 1 and {MAX_ROWS}.")


def _total_sales(
    group_by: list[str], filters: dict[str, str], start_date: str | None, end_date: str | None
) -> tuple[dict, pd.DataFrame]:
    """Return a summary of the selected sales, and their units and revenue per group."""
    data = load_data(DATA_DIR)
    rows = _select_rows(data.ids, filters)
    days = _select_days(data.dates, start_date, end_date)

    # One month at a time, so the full units x price matrix is never in memory at once.
    ids = data.ids.iloc[rows][[c for c in group_by if c in ID_COLUMNS]]
    months = data.dates[days].strftime("%Y-%m")
    parts = []
    for month in months.unique():
        month_days = days[months == month]
        units = data.units[np.ix_(rows, month_days)]
        prices = data.prices[np.ix_(rows, data.weeks[month_days])]
        parts.append(
            ids.assign(
                year=int(month[:4]),
                month=month,
                units=units.sum(axis=1, dtype="int64"),
                revenue=(units * prices).sum(axis=1),
            )
        )
    sales = pd.concat(parts, ignore_index=True)

    summary = {
        "start_date": str(data.dates[days[0]].date()),
        "end_date": str(data.dates[days[-1]].date()),
        "filters": filters,
        "total_units": int(sales["units"].sum()),
        "total_revenue": round(float(sales["revenue"].sum()), 2),
    }
    if not group_by:
        return summary, pd.DataFrame()
    groups = sales.groupby(group_by, observed=True)[["units", "revenue"]].sum().reset_index()
    groups["revenue"] = groups["revenue"].round(2)
    return summary, groups


def get_sales(
    group_by: list[str] | None = None,
    item_id: str | None = None,
    dept_id: str | None = None,
    cat_id: str | None = None,
    store_id: str | None = None,
    state_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    sort_by: str = "revenue",
    limit: int = 20,
) -> dict:
    """Return units and revenue for the selected sales, in total and per group."""
    group_by = group_by or []
    _check_options(group_by, GROUP_COLUMNS, limit)
    if sort_by not in METRICS:
        raise ValueError(f"sort_by must be one of {METRICS}.")

    filters = _filters(item_id, dept_id, cat_id, store_id, state_id)
    result, groups = _total_sales(group_by, filters, start_date, end_date)
    if group_by:
        groups = groups.sort_values(sort_by, ascending=False, kind="stable")
        result["group_count"] = len(groups)
        result["groups"] = groups.head(limit).to_dict("records")
    return result


def _daily_totals(
    data: SalesData, rows: np.ndarray, group_starts: np.ndarray, days: np.ndarray, metric: str
) -> np.ndarray:
    """Return a groups x days matrix. rows must be ordered so that each group is contiguous."""
    chunks = []
    for start in range(0, len(days), DAYS_PER_CHUNK):
        chunk = days[start : start + DAYS_PER_CHUNK]
        values = data.units[np.ix_(rows, chunk)]
        if metric == "revenue":
            values = values * data.prices[np.ix_(rows, data.weeks[chunk])]
        chunks.append(np.add.reduceat(values, group_starts, axis=0, dtype="float64"))
    return np.concatenate(chunks, axis=1)


def _describe(values: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Summarize each row of a groups x periods matrix."""
    return pd.DataFrame(
        {
            "mean": values.mean(axis=1).round(2),
            "median": np.median(values, axis=1).round(2),
            "std": values.std(axis=1, ddof=1).round(2) if len(labels) > 1 else None,
            "min": values.min(axis=1).round(2),
            "min_period": labels[values.argmin(axis=1)],
            "max": values.max(axis=1).round(2),
            "max_period": labels[values.argmax(axis=1)],
        }
    )


def get_sales_stats(
    metric: str,
    period: str,
    group_by: list[str] | None = None,
    item_id: str | None = None,
    dept_id: str | None = None,
    cat_id: str | None = None,
    store_id: str | None = None,
    state_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    sort_by: str = "mean",
    limit: int = 20,
) -> dict:
    """Total the selected sales in each full day, week or month, then summarize those totals."""
    group_by = group_by or []
    _check_options(group_by, ID_COLUMNS, limit)
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}.")
    if period not in PERIODS:
        raise ValueError(f"period must be one of {list(PERIODS)}.")
    if sort_by not in STATS:
        raise ValueError(f"sort_by must be one of {STATS}.")

    data = load_data(DATA_DIR)
    filters = _filters(item_id, dept_id, cat_id, store_id, state_id)
    rows = _select_rows(data.ids, filters)
    days = _select_days(data.dates, start_date, end_date)

    day_codes, periods = pd.factorize(data.dates[days].to_period(PERIODS[period]))
    full_length = (periods.end_time.normalize() - periods.start_time).days + 1
    complete = np.bincount(day_codes) == full_length
    names = periods.strftime("%Y-%m") if period == "month" else periods.start_time.strftime("%F")
    if not complete.any():
        raise ValueError(f"The selected dates do not contain a full {period}.")
    days = days[complete[day_codes]]
    day_codes = day_codes[complete[day_codes]]
    period_starts = np.flatnonzero(np.diff(day_codes, prepend=-1))

    group_starts = np.array([0])
    if group_by:
        ids = data.ids.iloc[rows]
        group_codes = ids.groupby(group_by, observed=True).ngroup().to_numpy()
        order = np.argsort(group_codes, kind="stable")
        rows = rows[order]
        group_starts = np.flatnonzero(np.diff(group_codes[order], prepend=-1))

    daily = _daily_totals(data, rows, group_starts, days, metric)
    totals = np.add.reduceat(daily, period_starts, axis=1)
    labels = np.asarray(names[complete], dtype=object)

    result = {
        "metric": metric,
        "period": period,
        "start_date": str(data.dates[days[0]].date()),
        "end_date": str(data.dates[days[-1]].date()),
        "filters": filters,
        "period_count": len(labels),
        "excluded_incomplete_periods": list(names[~complete]),
        "overall": _describe(totals.sum(axis=0, keepdims=True), labels).to_dict("records")[0],
    }
    if group_by:
        groups = data.ids.iloc[rows[group_starts]][group_by].reset_index(drop=True)
        groups = pd.concat([groups, _describe(totals, labels)], axis=1)
        groups = groups.sort_values(sort_by, ascending=False, kind="stable")
        result["group_count"] = len(groups)
        result["groups"] = groups.head(limit).to_dict("records")
    return result


def _chart_dates(x: str, start: str | None, end: str | None) -> tuple[str, str, str | None]:
    """Return the dates to chart and a note about incomplete periods.

    Incomplete months are left out, since they look like a sudden drop. Incomplete years are
    kept, because there are only six, but noted.
    """
    dates = load_data(DATA_DIR).dates
    days = _select_days(dates, start, end)
    first, last = dates[days[0]], dates[days[-1]]
    note = None
    if x == "month":
        full_first = first if first.is_month_start else first + pd.offsets.MonthBegin()
        full_last = last if last.is_month_end else last - pd.offsets.MonthEnd()
        if full_first > full_last:
            raise ValueError("The selected dates do not contain a full month.")
        if (full_first, full_last) != (first, last):
            note = "Incomplete months left out"
        first, last = full_first, full_last
    elif x == "year":
        partial = {first.year} if not first.is_year_start else set()
        partial |= {last.year} if not last.is_year_end else set()
        if partial:
            note = f"Incomplete: {', '.join(map(str, sorted(partial)))}"
    return str(first.date()), str(last.date()), note


def make_chart(
    chart_type: str,
    metric: str,
    x: str,
    series: str | None = None,
    item_id: str | None = None,
    dept_id: str | None = None,
    cat_id: str | None = None,
    store_id: str | None = None,
    state_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 20,
) -> dict:
    """Return the data and labels for a chart. Drawing it is up to the UI."""
    if chart_type not in CHART_X:
        raise ValueError(f"chart_type must be one of {list(CHART_X)}.")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}.")
    _check_options([x], CHART_X[chart_type], limit)
    if series:
        _check_options([series], [c for c in ID_COLUMNS if c != x], limit)

    group_by = [x, series] if series else [x]
    first, last, note = _chart_dates(x, start_date, end_date)
    filters = _filters(item_id, dept_id, cat_id, store_id, state_id)
    summary, data = _total_sales(group_by, filters, first, last)

    if series and data[series].nunique() > MAX_SERIES:
        raise ValueError(
            f"{data[series].nunique()} values of {series} is too many colors to tell apart. "
            f"Filter to {MAX_SERIES} or fewer, or use a bar chart with x={series}."
        )
    if chart_type == "line" and data[x].nunique() < 2:
        raise ValueError(f"A line chart needs at least two full {x}s.")
    if x in ID_COLUMNS:
        # Largest first, ranked by the total across all series.
        ranked = data.groupby(x, observed=True)[metric].sum().sort_values(ascending=False)
        if len(ranked) > limit:
            note = f"Top {limit} of {len(ranked)}"
            ranked = ranked.head(limit)
        data = data[data[x].isin(ranked.index)]
        data = data.sort_values(x, key=lambda c: ranked.index.get_indexer(c), kind="stable")

    names = [CHART_LABELS.get(column, column) for column in group_by]
    return {
        "chart_type": chart_type,
        "title": f"{metric.capitalize()} by {' and '.join(names)}",
        "metric": metric,
        "x": x,
        "series": series,
        "start_date": summary["start_date"],
        "end_date": summary["end_date"],
        "filters": filters,
        "note": note,
        "data": data[[*group_by, metric]].to_dict("records"),
    }


_FILTER_PROPERTIES = {
    "item_id": {"type": "string", "description": "e.g. FOODS_3_090"},
    "dept_id": {"type": "string", "description": "e.g. FOODS_3"},
    "cat_id": {"type": "string", "enum": ["FOODS", "HOBBIES", "HOUSEHOLD"]},
    "store_id": {"type": "string", "description": "e.g. CA_1"},
    "state_id": {"type": "string", "enum": ["CA", "TX", "WI"]},
    "start_date": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
    "end_date": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
}
_LIMIT_PROPERTY = {
    "type": "integer",
    "minimum": 1,
    "maximum": MAX_ROWS,
    "description": "Most groups to return. Default 20.",
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_sales",
            "description": (
                "Get exact units sold and revenue in US dollars, in total and optionally per "
                "group. Filters combine with AND; leave one out to include everything. The result "
                "gives the date range actually covered, which is shorter than the one requested "
                "if that goes beyond the data. If group_count is larger than the number of groups "
                "returned, only the top groups are shown; the totals still cover all of them."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {
                        "type": "array",
                        "items": {"type": "string", "enum": GROUP_COLUMNS},
                        "description": "Columns to break results down by. month is YYYY-MM.",
                    },
                    **_FILTER_PROPERTIES,
                    "sort_by": {
                        "type": "string",
                        "enum": ["units", "revenue"],
                        "description": "Order groups by this, highest first. Default revenue.",
                    },
                    "limit": _LIMIT_PROPERTY,
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sales_stats",
            "description": (
                "Get the mean, median, sample standard deviation, min and max of sales per day, "
                "week or month, with the period of the min and max. The selected sales are first "
                "added up for each period, so the mean for a state is the whole state's average, "
                "not the average per store or item. Periods with no sales count as zero, "
                "including those before an item was launched. Incomplete weeks and months are "
                "left out and listed in excluded_incomplete_periods. Weeks run Saturday to Friday "
                "and are named by their first day. overall covers everything selected; groups are "
                "each summarized separately, and only the top ones are shown if group_count is "
                "larger than the number returned. Use get_sales for totals."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": METRICS},
                    "period": {"type": "string", "enum": list(PERIODS)},
                    "group_by": {
                        "type": "array",
                        "items": {"type": "string", "enum": ID_COLUMNS},
                        "description": "Columns to break results down by.",
                    },
                    **_FILTER_PROPERTIES,
                    "sort_by": {
                        "type": "string",
                        "enum": STATS,
                        "description": "Order groups by this, highest first. Default mean.",
                    },
                    "limit": _LIMIT_PROPERTY,
                },
                "required": ["metric", "period"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "make_chart",
            "description": (
                "Show the user a chart below your answer. Use line for trends over months or "
                "years, and bar to compare products, stores, states or years. The chart gets its "
                "own data, and you do not see the values: call get_sales for any number you "
                "quote. note says if anything was left out or is incomplete."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chart_type": {"type": "string", "enum": list(CHART_X)},
                    "metric": {"type": "string", "enum": METRICS},
                    "x": {
                        "type": "string",
                        "enum": GROUP_COLUMNS,
                        "description": (
                            f"What to plot against. line: {', '.join(CHART_X['line'])}. "
                            f"bar: {', '.join(CHART_X['bar'])}."
                        ),
                    },
                    "series": {
                        "type": "string",
                        "enum": ID_COLUMNS,
                        "description": (
                            f"Optional: one color per value of this column, up to {MAX_SERIES}."
                        ),
                    },
                    **_FILTER_PROPERTIES,
                    "limit": {
                        **_LIMIT_PROPERTY,
                        "description": "Bar charts: most products or stores to show. Default 20.",
                    },
                },
                "required": ["chart_type", "metric", "x"],
            },
        },
    },
]

_FUNCTIONS = {"get_sales": get_sales, "get_sales_stats": get_sales_stats, "make_chart": make_chart}


class ToolResult(NamedTuple):
    content: str  # JSON for the model
    chart: dict | None = None  # for the UI


def run_tool(name: str, arguments: str) -> ToolResult:
    """Run a tool call from the model. Bad input comes back as an error it can correct."""
    try:
        if name not in _FUNCTIONS:
            raise ValueError(f"Unknown tool {name!r}.")
        result = _FUNCTIONS[name](**json.loads(arguments or "{}"))
    except (TypeError, ValueError) as error:
        return ToolResult(json.dumps({"error": str(error)}))
    if name == "make_chart":
        shown = {k: v for k, v in result.items() if k != "data"}
        return ToolResult(json.dumps({"status": "shown to the user", **shown}), chart=result)
    return ToolResult(json.dumps(result))
