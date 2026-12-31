"""Regression tests for the post-ceiling session wedge.

A turn that exhausts all 4 length-continuation attempts must leave the
session usable: the next user message issues a fresh upstream request,
inherits no continuation counter, and the partial text that WAS received
is surfaced instead of dropped.
"""

from __future__ import annotations

import json

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_constants import PARTIAL_STREAM_STUB_ID, FINISH_REASON_LENGTH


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


def _stub(content):
    from tests.agent.test_run_agent import _mock_assistant_msg
    return SimpleNamespace(
        id=PARTIAL_STREAM_STUB_ID,
        model="test/model",
        choices=[SimpleNamespace(
            index=0,
            message=_mock_assistant_msg(content=content),
            finish_reason=FINISH_REASON_LENGTH,
        )],
        usage=None,
    )


def _run(agent, message, history=None):
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation(message, conversation_history=history)


class TestContinuationCeilingWedge:
    def _exhaust_ceiling(self, agent):
        agent.client.chat.completions.create.side_effect = [
            _stub("part one "), _stub("part two "),
            _stub("part three "), _stub("part four."),
        ]
        return _run(agent, "write me a long report")

    def test_partial_text_surfaced_at_ceiling(self, loop_agent):
        result = self._exhaust_ceiling(loop_agent)
        assert result["completed"] is False
        assert result["partial"] is True
        assert "part one" in (result["final_response"] or "")
        assert "part four" in (result["final_response"] or "")

    def test_ceiling_replaces_scaffolding_with_settled_turn(self, loop_agent):
        """The persisted tail must not keep the continuation scaffolding.
        Unanswered "continue" nudges make every later turn resume the
        truncated response and re-exhaust the same ceiling."""
        result = self._exhaust_ceiling(loop_agent)
        msgs = result["messages"]

        nudges = [
            m for m in msgs
            if m.get("role") == "user"
            and "Continue exactly where you left off" in (m.get("content") or "")
        ]
        assert nudges == [], (
            "Continuation nudges must not survive the ceiling exit — they "
            "steer every subsequent turn back into the truncated response."
        )

        assistants = [m for m in msgs if m.get("role") == "assistant"]
        assert len(assistants) == 1, (
            "The fragment trail must collapse into one settled assistant turn."
        )
        assert msgs[-1]["role"] == "assistant"
        content = msgs[-1]["content"] or ""
        for part in ("part one", "part two", "part three", "part four"):
            assert part in content, "Stitched partial must keep every fragment."


    def test_continuation_requests_carry_no_marks(self, loop_agent):
        """The scaffolding marks are Hermes bookkeeping. The centrally
        sanitized api_messages must never carry them — only the
        chat-completions transport strips underscore keys, so anthropic
        and bedrock requests would otherwise send them to the provider."""
        from tests.agent.test_run_agent import _mock_response

        seen_api_messages = []
        original = loop_agent._build_api_kwargs

        def _spy(api_messages, tools_for_api=None):
            seen_api_messages.append([dict(m) for m in api_messages if isinstance(m, dict)])
            return original(api_messages, tools_for_api=tools_for_api)

        loop_agent.client.chat.completions.create.side_effect = [
            _stub("part one "), _stub("part two "),
            _mock_response(content="the rest.", finish_reason="stop"),
        ]
        with patch.object(loop_agent, "_build_api_kwargs", side_effect=_spy):
            result = _run(loop_agent, "write me a long report")

        assert result["completed"] is True
        assert len(seen_api_messages) >= 3, "Expected continuation attempts 2+."
        marked = [
            (idx, key)
            for idx, batch in enumerate(seen_api_messages)
            for m in batch
            for key in m
            if str(key).startswith("_length_continuation")
        ]
        assert marked == [], (
            f"Continuation marks leaked into outgoing api_messages: {marked!r}"
        )

    def test_prior_turn_marked_message_survives_later_ceiling(self, loop_agent):
        """A mark that reached disk mid-crash and got reloaded on a PRIOR
        turn's message must never be deleted by a later turn's ceiling
        cleanup — the cleanup is scoped to the current turn."""
        reloaded_history = [
            {"role": "user", "content": "earlier question"},
            {
                "role": "assistant",
                "content": "earlier answer fragment",
                "_length_continuation_fragment": True,
            },
        ]
        loop_agent.client.chat.completions.create.side_effect = [
            _stub("wedge one "), _stub("wedge two "),
            _stub("wedge three "), _stub("wedge four."),
        ]
        result = _run(loop_agent, "another long report", history=reloaded_history)

        assert result["completed"] is False
        prior = [
            m for m in result["messages"]
            if m.get("role") == "assistant"
            and "earlier answer fragment" in (m.get("content") or "")
        ]
        assert len(prior) == 1, (
            "The prior turn's reloaded message must survive the later "
            "turn's ceiling cleanup."
        )

    def test_new_turn_does_not_inherit_continuation_counter(self, loop_agent):
        """A single truncation on the turn AFTER the ceiling must get its
        own full 4-attempt budget, not the exhausted counter."""
        from tests.agent.test_run_agent import _mock_response

        result1 = self._exhaust_ceiling(loop_agent)
        loop_agent.client.chat.completions.create.side_effect = [
            _stub("second turn partial "),
            _mock_response(content="and the rest.", finish_reason="stop"),
        ]
        result2 = _run(loop_agent, "try again", history=result1["messages"])

        assert result2["completed"] is True, (
            "One truncation on a fresh turn must continue (1/4), not fail "
            "with an inherited exhausted counter."
        )
        assert "second turn partial" in result2["final_response"]
        assert "and the rest." in result2["final_response"]

    def test_second_output_limit_cut_asks_for_a_short_finish(self, loop_agent):
        """Asking for "the rest" on every attempt invites another full-length
        answer, which hits the same limit until the attempts run out."""
        from session_rules.turns import is_runtime_user_text
        from tests.agent.test_run_agent import _mock_response

        create = loop_agent.client.chat.completions.create
        create.side_effect = [
            _mock_response(content="Chapter one. ", finish_reason=FINISH_REASON_LENGTH),
            _mock_response(content="Chapter two. ", finish_reason=FINISH_REASON_LENGTH),
            _mock_response(content="The end.", finish_reason="stop"),
        ]
        result = _run(loop_agent, "write me a long report")

        first, second = (call.kwargs["messages"][-1] for call in create.call_args_list[1:])
        assert first["role"] == second["role"] == "user"
        assert "Continue exactly where you left off" in first["content"]
        assert "Continue exactly where you left off" not in second["content"]
        assert "short closing answer" in second["content"]
        # Compaction must not mistake the nudge for something the user typed.
        assert is_runtime_user_text(second["content"])
        # Text that already arrived stays in the reply.
        assert result["completed"] is True
        for part in ("Chapter one.", "Chapter two.", "The end."):
            assert part in result["final_response"]


class TestTruncatedPartJoining:
    """#78577 — loose seams glued text together; #169181 — exact cuts must stay verbatim."""

    def test_glued_parts_get_a_newline(self):
        from agent.conversation_loop import _join_truncated_parts
        assert _join_truncated_parts(
            [("Edited index.html", True), ("Review the 5 changes", False)]
        ) == "Edited index.html\nReview the 5 changes"

    def test_output_limit_cut_inside_json_string_joins_verbatim(self):
        from agent.conversation_loop import _join_truncated_parts
        joined = _join_truncated_parts([('{"value":"abc', False), ('def"}', False)])
        assert json.loads(joined) == {"value": "abcdef"}

    def test_existing_whitespace_is_not_doubled(self):
        from agent.conversation_loop import _join_truncated_parts
        assert _join_truncated_parts([("line one\n", False), ("line two", False)]) == "line one\nline two"
        assert _join_truncated_parts([("word", False), (" next", False)]) == "word next"

    def test_degenerate_inputs(self):
        from agent.conversation_loop import _join_truncated_parts
        assert _join_truncated_parts([]) == ""
        assert _join_truncated_parts([("only", False)]) == "only"
        assert _join_truncated_parts([("a", True), ("", True), ("b", False)]) == "a\nb"
        assert _join_truncated_parts([("a", False), ("", False), ("b", False)]) == "ab"
