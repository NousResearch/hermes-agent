"""Regression tests for thinking-only recovery and legacy prefill sanitation.

A thinking-only response (reasoning tokens, no visible text) that is NOT a clean
``stop`` (a clean-stop reasoning-only reply is promoted to the answer up front) used to
append an empty assistant turn and re-send. On providers that don't echo reasoning back,
the API copy has its
reasoning fields stripped before ``_drop_thinking_only_and_merge_users`` runs,
so the drop pass used to see a bare ``{"role": "assistant", "content": ""}``
and let it through. Gemini rejects that with

    400 INVALID_ARGUMENT: Requests ending with a model turn are not supported.

classified as non-retryable, so the turn aborts outright.

Unlike the unit tests in ``test_thinking_only_sanitizer.py``, this drives
``run_conversation`` and asserts on the payload actually handed to the client,
so it exercises the API-copy build that decides whether ``_thinking_prefill``
survives as far as the drop pass.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agent.think_scrubber import THINK_TAG_NAMES


@pytest.fixture()
def loop_agent():
    """AIAgent with a mocked OpenAI client, mirroring the fixture in
    ``test_dropped_tool_call_recovery.py``."""
    from run_agent import AIAgent
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent.client = MagicMock()
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.tool_delay = 0
        agent.compression_enabled = False
        agent.save_trajectories = False
        return agent


def _thinking_only_response():
    """Reasoning tokens, no visible text, no clean stop — what triggers the prefill retry."""
    from tests.agent.test_run_agent import _mock_response
    return _mock_response(
        content="",
        finish_reason="tool_calls",
        reasoning="Let me work through the request step by step.",
    )


def _final_response(text="Here is the answer."):
    """An ordinary text turn that ends the loop."""
    from tests.agent.test_run_agent import _mock_response
    return _mock_response(content=text, finish_reason="stop")


def _sent_messages(create_mock, call_index):
    call = create_mock.call_args_list[call_index]
    return call.kwargs.get("messages") or call.args[0].get("messages")


class TestThinkingPrefillTrailingTurn:

    def test_request_after_prefills_does_not_end_on_assistant(self, loop_agent):
        # Two thinking-only responses trigger two recovery retries, then the model
        # finally produces text. The third request is the one that used to go
        # out ending on a model turn.
        loop_agent.client.chat.completions.create.side_effect = [
            _thinking_only_response(),
            _thinking_only_response(),
            _final_response(),
        ]

        with (
            patch.object(loop_agent, "_persist_session"),
            patch.object(loop_agent, "_save_trajectory"),
            patch.object(loop_agent, "_cleanup_task_resources"),
        ):
            loop_agent.run_conversation("do the thing")

        create = loop_agent.client.chat.completions.create
        assert create.call_count >= 3, (
            "Two thinking-only responses should each trigger a recovery retry."
        )

        final_request = _sent_messages(create, 2)
        assert final_request[-1]["role"] != "assistant", (
            "Request ends on a model turn, which Gemini rejects with a "
            "non-retryable 400. The thinking-only prefill stubs must be "
            f"dropped before send. Got roles: {[m['role'] for m in final_request]}"
        )

    def test_prefill_stubs_are_absent_from_the_wire_payload(self, loop_agent):
        """The stubs should be gone entirely, not merely trailed by a nudge."""
        loop_agent.client.chat.completions.create.side_effect = [
            _thinking_only_response(),
            _final_response(),
        ]

        with (
            patch.object(loop_agent, "_persist_session"),
            patch.object(loop_agent, "_save_trajectory"),
            patch.object(loop_agent, "_cleanup_task_resources"),
        ):
            loop_agent.run_conversation("do the thing")

        sent = _sent_messages(loop_agent.client.chat.completions.create, 1)
        empty_assistants = [
            m for m in sent
            if m.get("role") == "assistant" and not (m.get("content") or "").strip()
        ]
        assert not empty_assistants, (
            f"Empty assistant stub(s) reached the wire: {empty_assistants}"
        )

    @pytest.mark.parametrize("stop_after_empty", [False, True], ids=["recovered", "budget-exit"])
    def test_thinking_retry_does_not_append_recovery_rows(self, loop_agent, stop_after_empty):
        """Failed reasoning stays out of live history as well as visible content (#111761)."""
        reasoning = "Let me work through the request step by step."
        loop_agent.client.chat.completions.create.side_effect = [
            _thinking_only_response(),
            _final_response(),
        ]
        if stop_after_empty:
            loop_agent.max_iterations = 1
        with (
            patch.object(loop_agent, "_handle_max_iterations", return_value="Budget exhausted."),
            patch.object(loop_agent, "_persist_session"),
            patch.object(loop_agent, "_save_trajectory"),
            patch.object(loop_agent, "_cleanup_task_resources"),
        ):
            result = loop_agent.run_conversation("do the thing")

        assert loop_agent._empty_response_retry_hint is None
        assert sum(m.get("role") == "user" for m in result["messages"]) == 1
        assert not any(
            m.get("_thinking_prefill") or m.get("_empty_recovery_synthetic")
            for m in result["messages"]
        )
        assert not any(
            reasoning in (m.get("reasoning") or "") or m.get("content") == reasoning
            for m in result["messages"]
        )

    def test_internal_marker_never_reaches_the_wire(self, loop_agent):
        """``_thinking_prefill`` survives the API-copy build on purpose, but the
        transport must still keep it off the wire."""
        loop_agent.client.chat.completions.create.side_effect = [
            _thinking_only_response(),
            _final_response(),
        ]

        with (
            patch.object(loop_agent, "_persist_session"),
            patch.object(loop_agent, "_save_trajectory"),
            patch.object(loop_agent, "_cleanup_task_resources"),
        ):
            loop_agent.run_conversation("do the thing")

        sent = _sent_messages(loop_agent.client.chat.completions.create, 1)
        leaked = [m for m in sent if any(str(k).startswith("_") for k in m)]
        assert not leaked, f"Internal scaffolding keys reached the wire: {leaked}"


_USAGE = {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}


_TOOL_HISTORY = [
    {"role": "user", "content": "look it up"},
    {"role": "assistant", "content": "", "tool_calls": [{
        "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
    }]},
    {"role": "tool", "tool_call_id": "call_1", "content": "42"},
]


@pytest.mark.parametrize("history", [None, _TOOL_HISTORY], ids=["user", "after-tool"])
@pytest.mark.parametrize("usage", [None, _USAGE], ids=["no-usage", "usage"])
@pytest.mark.parametrize("tag", THINK_TAG_NAMES)
def test_inline_reasoning_only_reply_gets_the_reminder(loop_agent, tag, usage, history):
    """Every inline think tag counts as thinking-only, not just ``<think>``.

    Without the reminder the retry resends the identical request (or, after a tool
    result, the generic post-tool nudge); with no usage on the response the
    deterministic-empty guard then ends the turn after two calls."""
    from agent.conversation_loop import _CODEX_INCOMPLETE_NUDGE
    from tests.agent.test_run_agent import _mock_response

    def reply(**kwargs):
        # The model answers once it is told it only reasoned, and not before.
        if _CODEX_INCOMPLETE_NUDGE in str(kwargs["messages"][-1].get("content")):
            return _mock_response(content="Hi!", usage=usage)
        return _mock_response(content=f"<{tag}>planning the reply</{tag}>", usage=usage)

    loop_agent.client.chat.completions.create.side_effect = reply
    with (
        patch("agent.turn_empty_response.interruptible_backoff_sleep", return_value=None),
        patch.object(loop_agent, "_persist_session"),
        patch.object(loop_agent, "_save_trajectory"),
        patch.object(loop_agent, "_cleanup_task_resources"),
    ):
        result = loop_agent.run_conversation("say hi", conversation_history=history)

    assert result["final_response"] == "Hi!"
    assert loop_agent.client.chat.completions.create.call_count == 2
