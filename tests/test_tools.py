import json

import pandas as pd
import pytest

from agent import tools

# Two weeks spanning a month end. The last calendar day has no sales column.
CALENDAR = """date,wm_yr_wk,d
2015-12-30,1,d_1
2015-12-31,1,d_2
2016-01-01,2,d_3
2016-01-02,2,d_4
"""
SALES = """id,item_id,dept_id,cat_id,store_id,state_id,d_1,d_2,d_3
a,FOODS_1_001,FOODS_1,FOODS,CA_1,CA,1,2,3
b,FOODS_1_001,FOODS_1,FOODS,TX_1,TX,0,4,0
c,HOBBIES_1_001,HOBBIES_1,HOBBIES,CA_1,CA,0,0,5
"""
# HOBBIES_1_001 is not on sale in week 1. Rows are deliberately not in sales order.
PRICES = """store_id,item_id,wm_yr_wk,sell_price
CA_1,HOBBIES_1_001,2,10.00
TX_1,FOODS_1_001,1,2.50
TX_1,FOODS_1_001,2,2.50
CA_1,FOODS_1_001,1,2.00
CA_1,FOODS_1_001,2,3.00
"""


@pytest.fixture(autouse=True)
def small_data(tmp_path, monkeypatch):
    (tmp_path / "calendar.csv").write_text(CALENDAR)
    (tmp_path / "sales_train_evaluation.csv").write_text(SALES)
    (tmp_path / "sell_prices.csv").write_text(PRICES)
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)


def call(name, arguments):
    return json.loads(tools.run_tool(name, arguments).content)


def test_totals_use_each_weeks_price():
    result = tools.get_sales()
    assert result["total_units"] == 15
    # CA foods 3*2 + 3*3, TX foods 4*2.5, CA hobbies 5*10
    assert result["total_revenue"] == 75.0
    assert (result["start_date"], result["end_date"]) == ("2015-12-30", "2016-01-01")


def test_filters_combine():
    result = tools.get_sales(cat_id="FOODS", state_id="CA", end_date="2015-12-31")
    assert (result["total_units"], result["total_revenue"]) == (3, 6.0)


def test_groups_by_product_and_time():
    result = tools.get_sales(group_by=["cat_id", "year"])
    assert result["groups"] == [
        {"cat_id": "HOBBIES", "year": 2016, "units": 5, "revenue": 50.0},
        {"cat_id": "FOODS", "year": 2015, "units": 7, "revenue": 16.0},
        {"cat_id": "FOODS", "year": 2016, "units": 3, "revenue": 9.0},
        {"cat_id": "HOBBIES", "year": 2015, "units": 0, "revenue": 0.0},
    ]


def test_limit_keeps_top_groups_and_full_totals():
    result = tools.get_sales(group_by=["cat_id"], sort_by="units", limit=1)
    assert [g["cat_id"] for g in result["groups"]] == ["FOODS"]
    assert (result["group_count"], result["total_units"]) == (2, 15)


@pytest.mark.parametrize(
    "arguments",
    [
        {"store_id": "NY_1"},
        {"state_id": "TX", "cat_id": "HOBBIES"},
        {"start_date": "2016-01-02"},
        {"start_date": "not a date"},
        {"group_by": ["colour"]},
        {"limit": 0},
        {"made_up": 1},
    ],
)
def test_bad_input_is_returned_as_an_error(arguments):
    assert "error" in call("get_sales", json.dumps(arguments))


def test_unknown_tool_and_bad_json_are_returned_as_errors():
    assert "error" in call("nope", "{}")
    assert "error" in call("get_sales", "{")


def test_result_is_json_serialisable():
    result = call("get_sales", '{"group_by": ["store_id", "month"]}')
    assert result["group_count"] == 4


def test_stats_summarize_period_totals():
    # Units per day are 1, 6 and 8 across all products.
    assert tools.get_sales_stats("units", "day")["overall"] == {
        "mean": 5.0,
        "median": 6.0,
        "std": 3.61,
        "min": 1.0,
        "min_period": "2015-12-30",
        "max": 8.0,
        "max_period": "2016-01-01",
    }
    # Revenue per day is 2, 14 and 59.
    assert tools.get_sales_stats("revenue", "day")["overall"]["mean"] == 25.0


def test_stats_group_sort_and_filter():
    result = tools.get_sales_stats("units", "day", group_by=["store_id"], sort_by="max", limit=1)
    assert result["group_count"] == 2
    [top] = result["groups"]
    # CA_1 sells 1, 2 and 8 units.
    assert (top["store_id"], top["mean"], top["median"], top["max"]) == ("CA_1", 3.67, 2.0, 8.0)
    filtered = tools.get_sales_stats("units", "day", store_id="CA_1")
    assert filtered["overall"]["mean"] == 3.67


def write_one_unit_a_day(tmp_path, start, end):
    dates = pd.date_range(start, end)
    days = [f"d_{i + 1}" for i in range(len(dates))]
    calendar = pd.DataFrame({"date": dates, "wm_yr_wk": 1, "d": days})
    calendar.to_csv(tmp_path / "calendar.csv", index=False)
    ids = "FOODS_1_001,FOODS_1,FOODS,CA_1,CA"
    header = f"item_id,dept_id,cat_id,store_id,state_id,{','.join(days)}"
    row = f"{ids},{','.join('1' for _ in days)}"
    (tmp_path / "sales_train_evaluation.csv").write_text(f"{header}\n{row}\n")


@pytest.fixture
def one_unit_a_day(tmp_path):
    """One product selling one unit a day from a Saturday to a Wednesday."""
    write_one_unit_a_day(tmp_path, "2016-01-30", "2016-03-02")


def test_stats_leave_out_incomplete_weeks(one_unit_a_day):
    result = tools.get_sales_stats("units", "week")
    assert result["period_count"] == 4
    assert (result["overall"]["min"], result["overall"]["max"]) == (7.0, 7.0)
    assert result["excluded_incomplete_periods"] == ["2016-02-27"]
    assert (result["start_date"], result["end_date"]) == ("2016-01-30", "2016-02-26")


def test_stats_leave_out_incomplete_months(one_unit_a_day):
    result = tools.get_sales_stats("units", "month")
    assert result["period_count"] == 1
    assert result["overall"]["mean"] == 29.0
    assert result["overall"]["std"] is None
    assert result["excluded_incomplete_periods"] == ["2016-01", "2016-03"]


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"metric": "profit", "period": "day"},
        {"metric": "units", "period": "year"},
        {"metric": "units", "period": "month"},
        {"metric": "units", "period": "day", "group_by": ["month"]},
        {"metric": "units", "period": "day", "sort_by": "units"},
    ],
)
def test_bad_stats_input_is_returned_as_an_error(arguments):
    assert "error" in call("get_sales_stats", json.dumps(arguments))


def test_stats_result_is_json_serialisable():
    arguments = '{"metric": "revenue", "period": "day", "group_by": ["cat_id", "store_id"]}'
    assert call("get_sales_stats", arguments)["group_count"] == 3


def test_bar_chart_ranks_by_total_and_limits():
    chart = tools.make_chart("bar", "units", "cat_id", series="state_id")
    assert chart["title"] == "Units by category and state"
    assert chart["data"] == [
        {"cat_id": "FOODS", "state_id": "CA", "units": 6},
        {"cat_id": "FOODS", "state_id": "TX", "units": 4},
        {"cat_id": "HOBBIES", "state_id": "CA", "units": 5},
    ]
    top = tools.make_chart("bar", "revenue", "cat_id", limit=1)
    assert top["data"] == [{"cat_id": "HOBBIES", "revenue": 50.0}]
    assert top["note"] == "Top 1 of 2"


def test_year_chart_keeps_and_notes_incomplete_years():
    chart = tools.make_chart("line", "units", "year")
    assert chart["data"] == [{"year": 2015, "units": 7}, {"year": 2016, "units": 8}]
    assert chart["note"] == "Incomplete: 2015, 2016"


def test_month_chart_leaves_out_incomplete_months(tmp_path):
    write_one_unit_a_day(tmp_path, "2016-01-30", "2016-04-02")
    chart = tools.make_chart("line", "units", "month")
    assert chart["data"] == [{"month": "2016-02", "units": 29}, {"month": "2016-03", "units": 31}]
    assert (chart["start_date"], chart["end_date"]) == ("2016-02-01", "2016-03-31")
    assert chart["note"] == "Incomplete months left out"


def test_chart_goes_to_the_ui_and_the_model_does_not_see_its_data():
    arguments = '{"chart_type": "bar", "metric": "units", "x": "store_id"}'
    result = tools.run_tool("make_chart", arguments)
    assert result.chart["data"]
    assert "data" not in json.loads(result.content)
    assert tools.run_tool("get_sales", "{}").chart is None


def test_too_many_series_is_an_error(monkeypatch):
    monkeypatch.setattr(tools, "MAX_SERIES", 1)
    with pytest.raises(ValueError, match="too many colors"):
        tools.make_chart("line", "units", "year", series="store_id")


@pytest.mark.parametrize(
    "arguments",
    [
        {"chart_type": "pie", "metric": "units", "x": "year"},
        {"chart_type": "bar", "metric": "profit", "x": "year"},
        {"chart_type": "line", "metric": "units", "x": "store_id"},
        {"chart_type": "bar", "metric": "units", "x": "store_id", "series": "store_id"},
        {"chart_type": "line", "metric": "units", "x": "year", "end_date": "2015-12-31"},
        {"chart_type": "line", "metric": "units", "x": "month"},
    ],
)
def test_bad_chart_input_is_returned_as_an_error(arguments):
    assert "error" in call("make_chart", json.dumps(arguments))
