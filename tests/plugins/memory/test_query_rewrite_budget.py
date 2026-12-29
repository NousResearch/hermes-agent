"""Output budgets for memory retrieval questions (regression for #171982)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from plugins.memory.query_rewrite import rewrite_memory_query


def _response(reason: str, text: str | None):
    choice = SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content=text))
    return SimpleNamespace(choices=[choice])


def test_reasoning_can_exhaust_the_budget_before_the_question(caplog):
    question = "What did the user decide about publishing the dashboard?"
    replies = [_response("length", None), _response("stop", question)]
    with patch("agent.auxiliary_client.call_llm", side_effect=replies) as call:
        assert rewrite_memory_query("How were we going to publish it?") == question

    first, retry = call.call_args_list
    assert first.kwargs["max_tokens"] < retry.kwargs["max_tokens"]
    assert first.kwargs["messages"] == retry.kwargs["messages"]
    assert "finish_reason=length" in caplog.text


@pytest.mark.parametrize(
    ("reason", "text", "expected", "attempts"),
    [
        ("length", "What did the user decide about", "", 2),
        ("stop", "What did the user decide", "What did the user decide?", 1),
        ("stop", None, "", 1),
        ("stop", "Not a retrieval question", "", 1),
    ],
)
def test_only_truncation_retries_and_never_returns_a_partial_question(reason, text, expected, attempts):
    with patch("agent.auxiliary_client.call_llm", return_value=_response(reason, text)) as call:
        assert rewrite_memory_query("How were we going to publish it?") == expected
    assert call.call_count == attempts
