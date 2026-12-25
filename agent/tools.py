"""Tools the agent calls to get exact figures from the M5 data."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ID_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
GROUP_COLUMNS = [*ID_COLUMNS, "year", "month"]
MAX_ROWS = 100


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


def _select_rows(ids: pd.DataFrame, filters: dict[str, str | None]) -> np.ndarray:
    mask = np.ones(len(ids), dtype=bool)
    for column, value in filters.items():
        if value is None:
            continue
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
    if unknown := set(group_by) - set(GROUP_COLUMNS):
        raise ValueError(f"Cannot group by {sorted(unknown)}. Choose from {GROUP_COLUMNS}.")
    if sort_by not in ("units", "revenue"):
        raise ValueError("sort_by must be 'units' or 'revenue'.")
    if not 1 <= limit <= MAX_ROWS:
        raise ValueError(f"limit must be between 1 and {MAX_ROWS}.")

    data = load_data(DATA_DIR)
    filters = {
        "item_id": item_id,
        "dept_id": dept_id,
        "cat_id": cat_id,
        "store_id": store_id,
        "state_id": state_id,
    }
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

    result = {
        "start_date": str(data.dates[days[0]].date()),
        "end_date": str(data.dates[days[-1]].date()),
        "filters": {k: v for k, v in filters.items() if v is not None},
        "total_units": int(sales["units"].sum()),
        "total_revenue": round(float(sales["revenue"].sum()), 2),
    }
    if group_by:
        groups = sales.groupby(group_by, observed=True)[["units", "revenue"]].sum().reset_index()
        groups = groups.sort_values(sort_by, ascending=False, kind="stable")
        groups["revenue"] = groups["revenue"].round(2)
        result["group_count"] = len(groups)
        result["groups"] = groups.head(limit).to_dict("records")
    return result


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
                    "item_id": {"type": "string", "description": "e.g. FOODS_3_090"},
                    "dept_id": {"type": "string", "description": "e.g. FOODS_3"},
                    "cat_id": {"type": "string", "enum": ["FOODS", "HOBBIES", "HOUSEHOLD"]},
                    "store_id": {"type": "string", "description": "e.g. CA_1"},
                    "state_id": {"type": "string", "enum": ["CA", "TX", "WI"]},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
                    "end_date": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
                    "sort_by": {
                        "type": "string",
                        "enum": ["units", "revenue"],
                        "description": "Order groups by this, highest first. Default revenue.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_ROWS,
                        "description": "Most groups to return. Default 20.",
                    },
                },
            },
        },
    }
]

_FUNCTIONS = {"get_sales": get_sales}


def run_tool(name: str, arguments: str) -> str:
    """Run a tool call from the model. Bad input comes back as an error it can correct."""
    try:
        if name not in _FUNCTIONS:
            raise ValueError(f"Unknown tool {name!r}.")
        result = _FUNCTIONS[name](**json.loads(arguments or "{}"))
    except (TypeError, ValueError) as error:
        result = {"error": str(error)}
    return json.dumps(result)
