"""Completed Responses reasoning items supply only the text missing from live deltas."""

from types import SimpleNamespace

import pytest

from agent.codex_runtime import _consume_codex_event_stream


@pytest.mark.parametrize(
    "deltas, parts, backfill",
    [
        ([], ["Inspect the request.", "Check the files."], ["Inspect the request.\n\nCheck the files."]),
        (["Inspect the ", "request."], ["Inspect the request."], []),
        (["Inspect the request."], ["Inspect the request. Then check the files."], [" Then check the files."]),
        (["Inspect the "], ["Inspect the request."], ["request."]),
    ],
)
def test_completed_reasoning_backfills_only_missing_text(deltas, parts, backfill):
    item = SimpleNamespace(
        type="reasoning",
        summary=[SimpleNamespace(type="summary_text", text=text) for text in parts],
    )
    events = [
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta=text, summary_index=0)
        for text in deltas
    ]
    events.append(SimpleNamespace(type="response.output_item.done", item=item))
    events.append(SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed")))
    seen = []
    _consume_codex_event_stream(events, model="gpt-5-codex", on_reasoning_delta=seen.append)
    assert seen == deltas + backfill


@pytest.mark.parametrize(
    "deltas, backfill",
    [
        (["Inspect.", "Check files."], []),
        (["Inspect."], ["\n\nCheck files."]),
        (["Inspect.", "Check"], [" files."]),
    ],
)
def test_unindexed_reasoning_deltas_have_no_summary_part_separator(deltas, backfill):
    events = [{"type": "response.reasoning_text.delta", "delta": text} for text in deltas]
    item = {"type": "reasoning", "summary": [{"text": "Inspect."}, {"text": "Check files."}]}
    events.append({"type": "response.output_item.done", "item": item})
    events.append({"type": "response.completed", "response": {"status": "completed"}})
    seen = []
    _consume_codex_event_stream(events, model="gpt-5-codex", on_reasoning_delta=seen.append)
    assert seen == deltas + backfill


def test_completed_reasoning_baseline_resets_per_item():
    # An identical summary on a second item must survive, even across an intervening tool call.
    events = [
        {"type": "response.reasoning_summary_text.delta", "delta": "First thought.", "summary_index": 1},
        {"type": "response.output_item.done", "item": {"type": "reasoning", "summary": [{"text": "First thought."}]}},
        {"type": "response.output_item.done", "item": {"type": "function_call", "name": "terminal"}},
        {"type": "response.output_item.done", "item": {"type": "reasoning", "text": "First thought."}},
        {"type": "response.reasoning_summary_text.delta", "delta": "Next.", "summary_index": 0},
        {"type": "response.output_item.done", "item": {"type": "reasoning", "text": "Next."}},
        {"type": "response.output_item.done", "item": {"type": "message", "text": "Visible answer."}},
        {"type": "response.completed", "response": {"status": "completed"}},
    ]
    seen = []
    _consume_codex_event_stream(events, model="gpt-5-codex", on_reasoning_delta=seen.append)
    assert seen == ["First thought.", "First thought.", "Next."]
