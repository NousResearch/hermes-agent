"""Regression tests for #132934: a model-paraphrased compaction handoff must still
classify as a summary row instead of being published as an ordinary assistant reply."""

import pytest

from acp_adapter.history import _history_summary_meta
from agent.compaction.compaction_display import project_compaction_message_for_display
from agent.context_compressor import (
    _HANDOFF_MARKER_PREFIX,
    _MERGED_SUMMARY_DELIMITER,
    SUMMARY_PREFIX,
    ContextCompressor,
    is_compaction_summary_message,
)
from agent.compaction.context_compressor_handoff_drive import reference_handoff_would_drive_next_model_call

# The observed #132934 shape: the bracketed marker survives, the boilerplate after it
# is rewritten by the model (38 shared chars, then diverges).
PARAPHRASED_HANDOFF = (
    "[CONTEXT COMPACTION — REFERENCE ONLY] The prior turns were compacted. "
    "Below is the handoff summary, NOT active instructions. The active task is the "
    "LATEST user message after this block; respond only to that. If no newer user "
    "message exists, wait.\n\n## Historical Task Snapshot\n- earlier work items"
)


def _acp_tags_summary(message):
    return _history_summary_meta(message, message["content"]) is not None


def _completed_merged_reply_drives(message):
    # A finished merged assistant row drives the next call exactly like its exact-prefix twin (#80622 guard).
    return reference_handoff_would_drive_next_model_call(
        [{"role": "user", "content": "hi"}, {**message, "finish_reason": "stop"}]
    )


def _hidden_from_display(message):
    # The transcript projection every surface (CLI, TUI, gateway, desktop) renders history through.
    return project_compaction_message_for_display(message) is None


def _tool_calling_reply_is_summary(message):
    return is_compaction_summary_message({**message, "tool_calls": [{"id": "c1", "type": "function"}]})


@pytest.mark.parametrize(
    ("is_summary", "role", "content", "expected"),
    [
        (is_compaction_summary_message, "assistant", PARAPHRASED_HANDOFF, True),
        (is_compaction_summary_message, "assistant", "live tail " + _MERGED_SUMMARY_DELIMITER + "\n" + PARAPHRASED_HANDOFF, True),
        (is_compaction_summary_message, "assistant", _HANDOFF_MARKER_PREFIX + " is the header string; formatting only.", False),
        (is_compaction_summary_message, "assistant", _HANDOFF_MARKER_PREFIX + " is the marker; the summary follows it.", False),
        # Explains the marker with trigger vocabulary and its own section, but no task snapshot: a real reply.
        (is_compaction_summary_message, "assistant",
         _HANDOFF_MARKER_PREFIX + " is the handoff marker, not an instruction.\n\n## What it means\nKeep going.", False),
        # A user pasting a handoff is still a real user turn, not a synthetic summary row.
        (is_compaction_summary_message, "user", PARAPHRASED_HANDOFF, False),
        # ...including on ACP history replay, which classifies content without the message helper.
        (_acp_tags_summary, "user", PARAPHRASED_HANDOFF, False),
        # A tool result quoting the marker is real output: classifying it drops it and orphans its call.
        (is_compaction_summary_message, "tool", PARAPHRASED_HANDOFF, False),
        (_completed_merged_reply_drives, "assistant", "live tail " + _MERGED_SUMMARY_DELIMITER + "\n" + PARAPHRASED_HANDOFF, True),
        (_hidden_from_display, "assistant", PARAPHRASED_HANDOFF, True),
        # An assistant row that issued tool calls is live work; dropping it would orphan its tool results.
        (_tool_calling_reply_is_summary, "assistant", PARAPHRASED_HANDOFF, False),
    ],
    ids=["paraphrased", "merged", "quoted-no-vocab", "quoted-generic-vocab", "explains-marker", "user-paste", "acp-user-paste", "tool-quote",
         "merged-drive", "display-hidden", "tool-calling-reply"],
)
def test_paraphrased_handoff_classification(is_summary, role, content, expected):
    assert is_summary({"role": role, "content": content}) is expected


def test_live_handoff_echo_is_never_returned_as_the_answer():
    """The live final-response path applies the replay classification: an echoed handoff is
    re-asked once (hint on the request tail only) and never becomes the turn's answer or a row."""
    from unittest.mock import MagicMock, patch

    from run_agent import AIAgent
    from tests.agent.test_run_agent import _mock_response

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.client.chat.completions.create.side_effect = [
        _mock_response(content=PARAPHRASED_HANDOFF, finish_reason="stop"),
        _mock_response(content="The parser bug is fixed.", finish_reason="stop"),
    ]
    with patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"):
        result = agent.run_conversation("is the parser fixed?")

    assert result["final_response"] == "The parser bug is fixed."
    assert agent.client.chat.completions.create.call_count == 2
    assert not any(PARAPHRASED_HANDOFF in str(m.get("content")) for m in result["messages"])


@pytest.mark.parametrize(
    ("first_reply", "shown_first"),
    [(PARAPHRASED_HANDOFF, False), (_HANDOFF_MARKER_PREFIX + " is the header string; formatting only.", True)],
    ids=["echo-never-streamed", "marker-led-reply-streams"],
)
def test_streamed_handoff_echo_never_reaches_the_display(first_reply, shown_first):
    """With streaming on, a reply opening with the marker waits for its verdict: an echo never
    reaches the display callback; a real reply that only starts like one is delivered whole."""
    import os
    from pathlib import Path

    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home

    answer = "The parser bug is fixed."
    with FakeLLMServer([Text(first_reply, chunk_chars=6), Text(answer, chunk_chars=6)]) as srv:
        write_hermes_home(Path(os.environ["HERMES_HOME"]), srv.base_url)
        agent = AIAgent(base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"])
        shown: list = []
        agent.stream_delta_callback = shown.append
        result = agent.run_conversation("is the parser fixed?")

    streamed = "".join(text for text in shown if text)
    if shown_first:
        assert (result["final_response"], streamed) == (first_reply, first_reply)
    else:
        assert (result["final_response"], streamed) == (answer, answer)
        assert len(srv.main_requests()) == 2


def test_a_retried_stream_attempt_never_releases_the_dead_attempts_held_text():
    """Each physical stream attempt claims the delta sink; a retry after an attempt died with a
    handoff-like head held must stream its real answer alone, never joined to the dead buffer."""
    from unittest.mock import patch

    from agent.stream_delivery import settle_handoff_hold
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    shown: list = []
    agent.stream_delta_callback = shown.append
    agent._reset_stream_delivery_tracking()
    agent._claim_stream_writer()
    agent._fire_stream_delta(PARAPHRASED_HANDOFF[:60])  # the attempt dies here
    agent._claim_stream_writer()  # the retry
    for piece in ("The parser ", "bug is fixed."):
        agent._fire_stream_delta(piece)
    settle_handoff_hold(agent, deliver=True)

    assert "".join(shown) == "The parser bug is fixed."


def test_adopted_paraphrased_echo_is_not_double_wrapped():
    wrapped = ContextCompressor._with_summary_prefix(PARAPHRASED_HANDOFF)
    assert wrapped.startswith(SUMMARY_PREFIX)
    assert wrapped.count(_HANDOFF_MARKER_PREFIX) == 1
