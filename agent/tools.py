"""Tools the agent can call. Replace the example tool with your own."""

import json


def add(a: float, b: float) -> dict:
    """Example tool: return the sum of two numbers."""
    return {"sum": a + b}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers and return the exact sum.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number"},
                    "b": {"type": "number", "description": "Second number"},
                },
                "required": ["a", "b"],
            },
        },
    }
]

_FUNCTIONS = {"add": add}


def run_tool(name: str, arguments: str) -> str:
    """Run a tool call from the model. Bad input comes back as an error it can correct."""
    try:
        if name not in _FUNCTIONS:
            raise ValueError(f"Unknown tool {name!r}.")
        result = _FUNCTIONS[name](**json.loads(arguments or "{}"))
    except (LookupError, TypeError, ValueError) as error:
        result = {"error": f"{type(error).__name__}: {error}"}
    return json.dumps(result)
