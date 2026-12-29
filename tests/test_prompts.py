import warnings

import pytest

from agent import prompts


@pytest.mark.parametrize(
    ("name", "placeholder"),
    [("DEFINITIONS", "TEMPLATE:"), ("DATA", "TEMPLATE:"), ("SYSTEM_PROMPT", "[audience]")],
)
def test_warns_if_default_is_unchanged(name, placeholder):
    """Warns instead of failing, so the unfilled template itself still passes."""
    if placeholder in getattr(prompts, name):
        warnings.warn(f"{name} in agent/prompts.py still has its default text")
