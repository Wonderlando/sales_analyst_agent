import json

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
    assert "error" in json.loads(tools.run_tool("get_sales", json.dumps(arguments)))


def test_unknown_tool_and_bad_json_are_returned_as_errors():
    assert "error" in json.loads(tools.run_tool("nope", "{}"))
    assert "error" in json.loads(tools.run_tool("get_sales", "{"))


def test_result_is_json_serialisable():
    result = json.loads(tools.run_tool("get_sales", '{"group_by": ["store_id", "month"]}'))
    assert result["group_count"] == 4
