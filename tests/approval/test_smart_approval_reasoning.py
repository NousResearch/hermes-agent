"""The smart-approval guardian asks for its verdict with thinking off, unless the operator chose.

Its budget has to cover a reasoning block AND the one-word answer. A reasoning model left to
think spends the budget on reasoning first: a press reviewer's local Qwen 27B returned 45 empty
verdicts out of 45, and a provider that always emits a thinking block spent all 16 tokens of the
old fixed budget on reasoning, leaving the body empty and every verdict escalating (#117428).
With thinking off, the managed llama-server answers ``APPROVE`` in 4 tokens. An operator who
set ``auxiliary.approval.reasoning_effort`` keeps that setting.
"""

from unittest.mock import MagicMock, patch

import pytest

from agent import auxiliary_client
from approval.smart import _VERDICT_MAX_TOKENS, _smart_approve

LOCAL = "http://127.0.0.1:18434/v1"


def _reply(text):
    return MagicMock(choices=[MagicMock(message=MagicMock(content=text))])


def _verdict_call(task_config):
    """The kwargs the guardian's verdict call passes to the LLM client."""
    with patch("approval.smart._get_auxiliary_task_config", return_value=task_config), \
            patch.object(auxiliary_client, "_get_auxiliary_task_config", return_value=task_config), \
            patch("agent.auxiliary_client.call_llm", return_value=_reply("APPROVE")) as call_llm:
        assert _smart_approve("python -c \"print('hi')\"", "script execution via -c flag") == "approve"
        return call_llm.call_args.kwargs


def _verdict_wire(task_config):
    """The request the guardian's verdict call puts on the wire to a local llama-server."""
    with patch("approval.smart._get_auxiliary_task_config", return_value=task_config), \
            patch.object(auxiliary_client, "_get_auxiliary_task_config", return_value=task_config), \
            patch("agent.auxiliary_client.call_llm", return_value=_reply("APPROVE")) as call_llm:
        assert _smart_approve("python -c \"print('hi')\"", "script execution via -c flag") == "approve"
        sent = call_llm.call_args.kwargs
        return auxiliary_client._build_call_kwargs(
            provider="custom", model="qwen", messages=sent["messages"], temperature=sent["temperature"],
            max_tokens=sent["max_tokens"], extra_body=auxiliary_client._get_task_extra_body("approval"),
            reasoning_config=sent["reasoning_config"], base_url=LOCAL, task="approval")


def test_verdict_goes_out_with_thinking_off():
    assert _verdict_wire({})["reasoning_effort"] == "none"


@pytest.mark.parametrize("task_config", [
    {"reasoning_effort": "high"},
    {"extra_body": {"reasoning": {"enabled": True, "effort": "high"}}},
])
def test_operator_reasoning_setting_wins(task_config):
    assert _verdict_wire(task_config)["reasoning_effort"] == "high"


def test_verdict_budget_leaves_room_for_the_word_after_reasoning():
    """A reasoning block must not be able to eat the whole budget (#117428).

    The old fixed budget of 16 was smaller than a typical reasoning block, so a
    provider that always emits one returned an empty body and every verdict
    escalated. The budget now covers reasoning plus the answer.
    """
    assert _verdict_call({})["max_tokens"] == _VERDICT_MAX_TOKENS
    assert _VERDICT_MAX_TOKENS > 16


def test_operator_can_set_the_verdict_budget():
    assert _verdict_call({"max_tokens": 4096})["max_tokens"] == 4096
