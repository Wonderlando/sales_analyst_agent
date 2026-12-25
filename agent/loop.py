"""The agent loop: send a question to the model and run the tools it asks for."""

import os
from typing import NamedTuple

from dotenv import load_dotenv
from openai import OpenAI

from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOLS, run_tool

BASE_URL = "https://parley.api.mit.edu/v1"
MODEL = "claude-sonnet-5-6"
MAX_ROUNDS = 10


class AgentAnswer(NamedTuple):
    text: str
    charts: list[dict]


def _make_client() -> OpenAI:
    load_dotenv()
    return OpenAI(api_key=os.environ["PARLEY_API_KEY"], base_url=BASE_URL, timeout=60)


def run_agent(
    question: str, history: list[dict] | None = None, client: OpenAI | None = None
) -> AgentAnswer:
    """Answer a sales question, calling tools as needed.

    history holds the earlier questions and answers as user and assistant messages.
    """
    client = client or _make_client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *(history or []),
        {"role": "user", "content": question},
    ]
    charts = []
    for _ in range(MAX_ROUNDS):
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        message = response.choices[0].message
        if not message.tool_calls:
            return AgentAnswer(message.content or "", charts)
        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [call.model_dump() for call in message.tool_calls],
            }
        )
        for call in message.tool_calls:
            result = run_tool(call.function.name, call.function.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result.content})
            if result.chart:
                charts.append(result.chart)
    raise RuntimeError(f"No answer after {MAX_ROUNDS} rounds of tool calls.")
