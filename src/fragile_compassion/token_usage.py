"""Token counts read from Inspect's `ModelUsage`, shared by `fc export` and `fc rejudge`."""

from __future__ import annotations

from inspect_ai.model import ModelUsage


def charged_input_tokens(usage: ModelUsage | None) -> int:
    """Every input token a call was charged for. Inspect's `input_tokens` leaves out the tokens a
    provider's prompt cache read or wrote (`ModelUsage`'s docstring gives the full input as
    `input_tokens + input_tokens_cache_read + input_tokens_cache_write`). Claude through
    OpenRouter, for one, writes most of a prompt to its cache and reports a handful of input
    tokens. So they are added back, each at full price in any cost worked out from them, though
    cached ones cost less. No usage counts 0."""
    if usage is None:
        return 0
    cached = (usage.input_tokens_cache_read or 0) + (usage.input_tokens_cache_write or 0)
    return usage.input_tokens + cached
