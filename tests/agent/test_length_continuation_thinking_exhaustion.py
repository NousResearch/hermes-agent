"""Regression tests for thinking-only length truncations.

GLM-5.3-flash on ollama-cloud with reasoning_effort=high can burn the ENTIRE
output cap on reasoning delivered in a separate field and return
finish_reason="length" with NO visible content (verified live: max_tokens=4096
→ completion_tokens=4096, reasoning ~18.5KB, content empty).

The old continuation flow handled this badly:
  1. the empty response was appended as an interim assistant fragment,
     poisoning the transcript until the pre-call sanitizer "healed" it
     (observed 3+ healings per turn);
  2. every continuation re-ran with thinking ON, re-deriving — and re-burning
     — the whole thinking budget against a growing context, so 4 attempts
     still produced nothing and the turn died with
     "Response remained truncated after 4 continuation attempts".

The fix: skip empty interim fragments, and issue the continuation with a
one-shot reasoning-off override so the budget goes to writing the answer.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.think_scrubber import THINK_TAG_NAMES
from hermes_constants import FINISH_REASON_LENGTH


class _AgentStandIn:
    """Minimal agent surface _reasoning_config_for_wire needs."""

    def __init__(self, reasoning_config):
        self.reasoning_config = reasoning_config


class _AbortAgentStandIn:
    """Minimal agent surface ``_abort_reason`` reads for think-block handling."""

    def _has_content_after_think_block(self, text):
        from agent.agent_runtime_helpers import strip_think_blocks

        return bool(text) and bool(strip_think_blocks(self, text).strip())

    def _strip_think_blocks(self, text):
        from agent.agent_runtime_helpers import strip_think_blocks

        return strip_think_blocks(self, text)


class TestThinkingBudgetAbortCoversEveryThinkTag:
    """The truncation abort must recognize every tag in the one think-tag list.

    MiniMax-M3 emits CJK reasoning tags (思考/反思/推理/推敲). When the abort's own
    regex lagged THINK_TAG_NAMES, a reasoning-only ``finish_reason="length"`` response
    was not recognized as thinking-budget exhaustion: the loop burned continuation
    nudges and never surfaced the actionable message. Derive the regex from the list so
    a tag added there is covered here too, and assert the relationship directly.
    """

    @pytest.mark.parametrize("tag", THINK_TAG_NAMES)
    def test_reasoning_only_response_aborts(self, tag):
        from agent.turn_truncation import _abort_reason

        abort = _abort_reason(
            _AbortAgentStandIn(), f"<{tag}>reasoning only, no answer</{tag}>", False
        )
        assert abort is not None, f"{tag!r} must classify as thinking-budget exhaustion"

    def test_visible_answer_does_not_abort(self):
        from agent.turn_truncation import _abort_reason

        assert _abort_reason(_AbortAgentStandIn(), "Here is the actual answer.", False) is None


class TestReasoningOffOneShotOverride:
    def test_flag_consumed_exactly_once(self):
        from agent.chat_completion_helpers import _reasoning_config_for_wire

        agent = _AgentStandIn({"enabled": True, "effort": "high"})
        # Without the flag the reasoning config passes through untouched.
        assert _reasoning_config_for_wire(agent) == {
            "enabled": True,
            "effort": "high",
        }

        agent._ephemeral_reasoning_off = True
        cfg = _reasoning_config_for_wire(agent)
        assert cfg["enabled"] is False
        assert cfg["effort"] == "none"
        assert agent._ephemeral_reasoning_off is False, (
            "The one-shot override must be consumed by the first call."
        )

        # Subsequent calls keep the user's own reasoning config.
        assert _reasoning_config_for_wire(agent) == {
            "enabled": True,
            "effort": "high",
        }

    def test_flag_with_no_user_reasoning_config(self):
        from agent.chat_completion_helpers import _reasoning_config_for_wire

        agent = _AgentStandIn(None)
        agent._ephemeral_reasoning_off = True
        cfg = _reasoning_config_for_wire(agent)
        assert cfg == {"enabled": False, "effort": "none"}

    def test_rejected_disable_resends_users_config_verbatim(self):
        """After a 'reasoning is mandatory' 400 the retry must land on the
        SAME provider cache key as every prior request: the ephemeral
        continuation override is discarded and the user's own config goes
        out unchanged. A config that is itself a disable is omitted."""
        from agent.chat_completion_helpers import _reasoning_config_for_wire

        agent = _AgentStandIn({"enabled": True, "effort": "high"})
        agent._reasoning_disable_rejected = True
        agent._ephemeral_reasoning_off = True
        assert _reasoning_config_for_wire(agent) == {"enabled": True, "effort": "high"}
        assert agent._ephemeral_reasoning_off is False

        agent.reasoning_config = {"enabled": False}
        assert _reasoning_config_for_wire(agent) is None

    def test_mandatory_reasoning_route_steps_a_disable_up_to_the_floor(self):
        """"Reasoning is mandatory ... cannot be disabled" understands the field: the session's
        disable becomes the floor effort (closest to what the user asked for), while a config that
        already reasons still goes out verbatim (cache key preserved)."""
        from agent.auxiliary_reasoning_floor import REASONING_FLOOR_EFFORT
        from agent.chat_completion_helpers import _reasoning_config_for_wire

        agent = _AgentStandIn({"enabled": False})
        agent._reasoning_disable_rejected = True
        agent._reasoning_floor_required = True
        assert _reasoning_config_for_wire(agent) == {"enabled": True, "effort": REASONING_FLOOR_EFFORT}

        agent.reasoning_config = {"enabled": True, "effort": "high"}
        assert _reasoning_config_for_wire(agent) == {"enabled": True, "effort": "high"}


@pytest.fixture()
def loop_agent():
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        a.client = MagicMock()
        a._cached_system_prompt = "You are helpful."
        a._use_prompt_caching = False
        a.compression_enabled = False
        a.save_trajectories = False
        return a


def _thinking_only_length_response():
    """finish_reason='length' with reasoning but zero visible content — the
    live GLM-5.3-flash-on-ollama-cloud shape (normal response id, NOT the
    partial-stream stub)."""
    from tests.agent.test_run_agent import _mock_assistant_msg

    return SimpleNamespace(
        id="chatcmpl-thinking-exhausted",
        model="test/model",
        choices=[SimpleNamespace(
            index=0,
            message=_mock_assistant_msg(content=""),
            finish_reason=FINISH_REASON_LENGTH,
        )],
        usage=None,
    )


def _full_response(content):
    from tests.agent.test_run_agent import _mock_response

    return _mock_response(content=content, finish_reason="stop")


def _truncated_text_response(content):
    from tests.agent.test_run_agent import _mock_response

    return _mock_response(content=content, finish_reason=FINISH_REASON_LENGTH)


def _run(agent, message, history=None):
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation(message, conversation_history=history)


def _no_empty_assistant_rows(messages):
    return [
        m for m in messages
        if m.get("role") == "assistant"
        and not (m.get("content") or "").strip()
        and not m.get("tool_calls")
    ]


class TestThinkingOnlyTruncation:
    def test_retry_after_thinking_only_truncation_completes(self, loop_agent):
        """One thinking-only truncation, then a normal answer: the retry must
        drop thinking (one-shot), boost the output cap, and finish the turn."""
        loop_agent.client.chat.completions.create.side_effect = [
            _thinking_only_length_response(),
            _full_response("Here is the full answer."),
        ]
        result = _run(loop_agent, "write me a long report")

        assert result["completed"] is True
        assert "full answer" in (result["final_response"] or "")
        assert _no_empty_assistant_rows(result["messages"]) == [], (
            "An empty (thinking-only) truncated response must never be "
            "appended to the transcript."
        )

        calls = loop_agent.client.chat.completions.create.call_args_list
        assert len(calls) == 2
        # Continuation retry boosts the output cap (2^1 × 4096 base floor).
        assert calls[1].kwargs.get("max_tokens") == 8192, (
            "The continuation retry must request a larger output budget than "
            "the request that truncated."
        )
        assert loop_agent._ephemeral_reasoning_off is False, (
            "The one-shot reasoning-off override must be consumed by the "
            "continuation call."
        )


    def test_full_ceiling_with_empty_fragments_still_settles(self, loop_agent):
        """All four attempts thinking-only: the turn must exit through the
        ceiling with an actionable final_response, no poisoned transcript,
        and no leaked reasoning-off flag."""
        loop_agent.client.chat.completions.create.side_effect = [
            _thinking_only_length_response() for _ in range(4)
        ]
        result = _run(loop_agent, "write me a long report")

        assert result["completed"] is False
        assert result["partial"] is True
        assert result["final_response"], (
            "An all-empty ceiling exit must still surface a user-facing "
            "message instead of an invisible None."
        )
        assert _no_empty_assistant_rows(result["messages"]) == []
        assert loop_agent._ephemeral_reasoning_off is False, (
            "The ceiling exit must clear the pending one-shot override so the "
            "next turn does not silently lose thinking."
        )

    def test_mixed_fragments_keep_visible_text(self, loop_agent):
        """A visible fragment followed by a thinking-only one: the visible
        text must be stitched, the empty one skipped."""
        loop_agent.client.chat.completions.create.side_effect = [
            _truncated_text_response("visible part one. "),
            _thinking_only_length_response(),
            _full_response("and the ending."),
        ]
        result = _run(loop_agent, "write me a long report")

        assert result["completed"] is True
        assert "visible part one." in (result["final_response"] or "")
        assert "and the ending." in (result["final_response"] or "")
        assert _no_empty_assistant_rows(result["messages"]) == []

class TestReasoningOffReachesTheWire:
    def test_continuation_request_carries_reasoning_off_on_the_wire(self, loop_agent):
        """The flag is only useful if the continuation REQUEST goes out with
        thinking disabled — assert the OpenRouter extra_body, not the flag."""
        loop_agent.reasoning_config = {"enabled": True, "effort": "high"}
        loop_agent._supports_reasoning_extra_body = lambda: True
        loop_agent.client.chat.completions.create.side_effect = [
            _thinking_only_length_response(),
            _full_response("Here is the full answer."),
        ]
        result = _run(loop_agent, "write me a long report")
        assert result["completed"] is True

        calls = loop_agent.client.chat.completions.create.call_args_list
        assert len(calls) == 2
        first = (calls[0].kwargs.get("extra_body") or {}).get("reasoning")
        second = (calls[1].kwargs.get("extra_body") or {}).get("reasoning")
        assert first == {"enabled": True, "effort": "high"}, first
        assert second is not None and second.get("enabled") is False, (
            f"continuation must be sent with thinking off, got {second!r}"
        )

    def test_reasoning_off_is_exactly_one_request_and_prefix_stays_stable(self, loop_agent):
        """Prompt-cache invariant for the override.

        The reasoning parameter is part of the provider's cache key on
        config-sensitive providers (Anthropic renders thinking/effort into
        the prompt; OpenAI lists reasoning.effort as a prefix-affecting
        setting), so the reasoning-off request is a deliberate one-request
        cache miss.  It must stay exactly one request: the request AFTER it
        (a second, visible-text continuation) must go out with the
        configured reasoning again, and the system prompt must be
        byte-identical on every request so the miss never compounds into a
        rebuilt prefix.
        """
        loop_agent.reasoning_config = {"enabled": True, "effort": "high"}
        loop_agent._supports_reasoning_extra_body = lambda: True
        loop_agent.client.chat.completions.create.side_effect = [
            _thinking_only_length_response(),
            _truncated_text_response("PART ONE of the answer"),
            _full_response(" and PART TWO, done."),
        ]
        result = _run(loop_agent, "write me a long report")
        assert result["completed"] is True
        assert "PART ONE" in result["final_response"]
        assert "PART TWO" in result["final_response"]

        calls = loop_agent.client.chat.completions.create.call_args_list
        assert len(calls) == 3
        wire = [
            (c.kwargs.get("extra_body") or {}).get("reasoning") for c in calls
        ]
        assert wire[0] == {"enabled": True, "effort": "high"}, wire
        assert wire[1] == {"enabled": False, "effort": "none"}, wire
        assert wire[2] == {"enabled": True, "effort": "high"}, (
            f"reasoning must be restored on the very next request; got {wire!r}"
        )
        system_prompts = {
            c.kwargs["messages"][0]["content"] for c in calls
            if c.kwargs["messages"][0].get("role") == "system"
        }
        assert len(system_prompts) == 1, (
            "system prompt must be byte-identical across the retry sequence "
            "(the override may only change request parameters, never the prefix)"
        )
        assert loop_agent._ephemeral_reasoning_off is False

    def test_stale_flag_does_not_leak_into_next_turn(self, loop_agent):
        """A flag armed by a previous turn that never reached build_api_kwargs
        (interrupt/error between arm and consume) must not silently strip
        thinking from the next turn's first request."""
        loop_agent.reasoning_config = {"enabled": True, "effort": "high"}
        loop_agent._supports_reasoning_extra_body = lambda: True
        loop_agent._ephemeral_reasoning_off = True  # stale from a prior turn
        loop_agent.client.chat.completions.create.side_effect = [
            _full_response("fresh turn answer."),
        ]
        result = _run(loop_agent, "hello")
        assert result["completed"] is True
        calls = loop_agent.client.chat.completions.create.call_args_list
        first = (calls[0].kwargs.get("extra_body") or {}).get("reasoning")
        assert first == {"enabled": True, "effort": "high"}, first


class TestInlineReasoningOnlyTruncationEndsTheTurn:
    """A ``finish_reason="length"`` reply whose content is only a reasoning block, in any
    ``THINK_TAG_NAMES`` tag, closed or cut off mid-thought, ends at the first call with the
    thinking-budget notice, the handling ``<think>`` already gets, instead of spending the
    continuation nudges with reasoning still on."""

    @pytest.mark.parametrize("closed", [True, False], ids=["closed", "unterminated"])
    @pytest.mark.parametrize("tag", ["think", "thought", "思考", "mm:think"])
    def test_first_call_ends_with_thinking_budget_notice(self, loop_agent, tag, closed):
        body = f"<{tag}>still weighing the options" + (f"</{tag}>" if closed else "")
        loop_agent.client.chat.completions.create.side_effect = [
            _truncated_text_response(body) for _ in range(4)
        ]
        result = _run(loop_agent, "write me a long report")

        assert loop_agent.client.chat.completions.create.call_count == 1
        assert "Thinking Budget Exhausted" in (result["final_response"] or "")
