import json

import pytest

from agent import tools


def test_add_returns_the_sum():
    assert json.loads(tools.run_tool("add", '{"a": 2, "b": 3}')) == {"sum": 5}


@pytest.mark.parametrize(
    "arguments",
    [
        {"a": 1},
        {"a": 1, "b": "two"},
        {"a": 1, "b": 2, "made_up": 3},
    ],
)
def test_bad_input_is_returned_as_an_error(arguments):
    assert "error" in json.loads(tools.run_tool("add", json.dumps(arguments)))


def test_unknown_tool_and_bad_json_are_returned_as_errors():
    assert "error" in json.loads(tools.run_tool("nope", "{}"))
    assert "error" in json.loads(tools.run_tool("add", "{"))


def test_every_described_tool_can_be_run():
    assert {tool["function"]["name"] for tool in tools.TOOLS} == set(tools._FUNCTIONS)


def test_failed_lookup_is_returned_as_an_error(monkeypatch):
    monkeypatch.setitem(tools._FUNCTIONS, "add", lambda key: {"known": 1}[key])
    error = json.loads(tools.run_tool("add", '{"key": "missing"}'))["error"]
    assert error == "KeyError: 'missing'"
