"""Regression for #159362: accepted promises have a home across iterative handoffs.

Scripted summaries exercise the real summary transport and iterative state, not
the model's ability to infer completion. Prompt contracts cover the latter's
instructions; live-model quality is outside this deterministic test.
"""

import json

from agent.compaction.context_compressor import (
    COMPRESSED_SUMMARY_HAS_USER_TURN_KEY,
    COMPRESSED_SUMMARY_METADATA_KEY,
    ContextCompressor,
    _SUMMARY_END_MARKER,
)
from agent.conversation_loop import _should_skip_model_call_for_reference_handoff
from tests.fakes.fake_llm_provider import Text


def test_pending_promises_cross_two_summaries_without_becoming_a_trigger(fake_llm):
    compressor = ContextCompressor(model="test", quiet_mode=True, config_context_length=100_000)
    turns = [
        {"role": "user", "content": "Prepare the table, chart and CSV."},
        {"role": "assistant", "content": "I will deliver the table, chart and CSV next."},
        {"role": "user", "content": "First, what is two plus two?"},
        {"role": "assistant", "content": "Four."},
    ]
    first_body = (
        "## Open Commitments\n- pending: table\n- pending: chart\n- pending: CSV\n\n"
        "## Completed Actions\n1. Answered the arithmetic question: four."
    )
    fake_llm.push_aux(Text(first_body))
    first = compressor._generate_summary(turns)
    assert first is not None and first_body in first
    first_request = fake_llm.aux_requests()[-1]
    instructions = first_request["messages"][0]["content"]
    assert "## Open Commitments" in instructions
    assert "do not infer a promise from an earlier user ask alone" in instructions
    assert "I will deliver the table, chart and CSV next." in json.dumps(first_request)

    updates = [
        {"role": "user", "content": "Cancel the chart; I still need the table and CSV."},
        {"role": "assistant", "content": "Here is the table. The CSV is still pending."},
    ]
    second_body = (
        "## Open Commitments\n- pending: CSV\n\n"
        "## Completed Actions\n1. Delivered the table; answered the arithmetic question.\n\n"
        "## Key Decisions\nThe user cancelled the chart."
    )
    fake_llm.push_aux(Text(second_body))
    second = compressor._generate_summary(updates)
    assert second is not None and second_body in second
    second_request = fake_llm.aux_requests()[-1]
    dispatched = json.dumps(second_request)
    assert first_body.replace("\n", "\\n") in dispatched
    assert "Cancel the chart; I still need the table and CSV." in dispatched
    assert "remove each only when the turns establish completion or cancellation" in dispatched
    assert compressor._previous_summary is not None and second_body in compressor._previous_summary

    handoff = {
        "role": "user", "content": second + "\n\n" + _SUMMARY_END_MARKER,
        COMPRESSED_SUMMARY_METADATA_KEY: True, COMPRESSED_SUMMARY_HAS_USER_TURN_KEY: True,
    }
    assert _should_skip_model_call_for_reference_handoff([handoff], "") is True
    history = [handoff, {"role": "user", "content": "Continue the CSV."}]
    assert _should_skip_model_call_for_reference_handoff(history, "Continue the CSV.") is False


def test_fallback_does_not_promote_answered_user_asks_into_commitments():
    compressor = ContextCompressor(model="test", quiet_mode=True, config_context_length=100_000)
    summary = compressor._build_static_fallback_summary([
        {"role": "user", "content": "What is two plus two?"},
        {"role": "assistant", "content": "Four."},
        {"role": "user", "content": "Now inspect the CSV."},
    ])
    assert "## Open Commitments" not in summary
    assert "Four." in summary
