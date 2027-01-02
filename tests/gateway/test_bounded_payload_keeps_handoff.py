"""A turn clipped to the message limit still carries what the dropped rows were compacted into."""

import random

import pytest

from session_rules.turns import COMPRESSED_SUMMARY_METADATA_KEY, SUMMARY_PREFIX


def _round(i, **extra):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "t", "arguments": "{}"}}], **extra},
            {"role": "tool", "tool_call_id": f"c{i}", "content": "ok"}]


_SUMMARY = {"content": SUMMARY_PREFIX + "\nNever merge without asking.", COMPRESSED_SUMMARY_METADATA_KEY: True}
_CHECKPOINT = {"codex_reasoning_items": [{"type": "compaction", "encrypted_content": "opaque"}]}
_HEADS = {
    "summary as a user row": [{"role": "user", **_SUMMARY}],
    "summary on an assistant row with tool calls": [{"role": "user", "content": "request"}, *_round("s", **_SUMMARY)],
    "summary merged into a tool result": [{"role": "user", "content": "request"}, _round("m")[0], {**_round("m")[1], **_SUMMARY}],
    "provider checkpoint": [{"role": "user", "content": "request"}, *_round("n", **_CHECKPOINT)],
}


def _is_handoff(row):
    return COMPRESSED_SUMMARY_METADATA_KEY in row or "codex_reasoning_items" in row


def _assert_well_formed(rows, bounded, limit):
    """What every clipped turn owes the model: the newest request, the newest work, whole tool rounds."""
    assert len(bounded) <= limit and bounded[-1] is rows[-1] and bounded[0]["role"] == "user"
    request = [row for row in rows if row["role"] == "user"][-1]
    assert any(row is request for row in bounded)
    called = [c["id"] for row in bounded for c in row.get("tool_calls") or ()]
    assert called == [row["tool_call_id"] for row in bounded if row["role"] == "tool"]


@pytest.mark.parametrize("notice_every", [10, 7, 1000], ids=["several user rows", "odd spacing", "one long tool loop"])
@pytest.mark.parametrize("head", _HEADS.values(), ids=_HEADS)
def test_clipped_payload_keeps_the_handoff_the_request_and_recent_work(head, notice_every):
    from gateway.run_turn_hygiene import bound_model_input_without_hygiene

    rows = list(head)
    for i in range(60):
        rows += ([{"role": "user", "content": f"notice {i}"}] if i % notice_every == 0 else []) + _round(i)
    bounded = bound_model_input_without_hygiene(rows, 50)

    handoff = next(row for row in head if _is_handoff(row))
    assert any(row is handoff for row in bounded)
    _assert_well_formed(rows, bounded, 50)
    assert len(bounded) >= 45, "the room is used for recent work"


@pytest.mark.parametrize("head", _HEADS.values(), ids=_HEADS)
def test_no_cut_position_loses_the_handoff(head):
    """Every limit, so the cut lands before, on and after the handoff, wherever it sits in the chat."""
    from gateway.run_turn_hygiene import bound_model_input_without_hygiene

    for before in range(4):
        rows = [row for i in range(before) for row in ({"role": "user", "content": f"old {i}"}, *_round(f"b{i}"))]
        rows += [*head, *(row for i in range(4) for row in ({"role": "user", "content": f"new {i}"}, *_round(i)))]
        handoff = next(row for row in rows if _is_handoff(row))
        for limit in range(8, len(rows)):
            bounded = bound_model_input_without_hygiene(rows, limit)
            assert any(row is handoff for row in bounded), (before, limit)
            _assert_well_formed(rows, bounded, limit)


def test_any_mix_of_summary_checkpoint_and_rounds_keeps_the_newest_summary():
    """Random histories: summary first, then checkpoints anywhere, including on large parallel rounds."""
    from gateway.run_turn_hygiene import bound_model_input_without_hygiene

    rng = random.Random(64)
    for case in range(400):
        rows = [{"role": "user", **_SUMMARY}]
        while len(rows) < 90:
            if rng.random() < 0.15:
                rows.append({"role": "user", "content": f"message {len(rows)}"})
            calls = [{"id": f"c{len(rows)}-{n}", "type": "function", "function": {"name": "t", "arguments": "{}"}}
                     for n in range(rng.choice([1, 1, 3, 30]))]
            rows.append({"role": "assistant", "content": "", "tool_calls": calls, **(_CHECKPOINT if rng.random() < 0.05 else {})})
            rows += [{"role": "tool", "tool_call_id": call["id"], "content": "ok"} for call in calls]
        limit = rng.choice([40, 64, 80])
        bounded = bound_model_input_without_hygiene(rows, limit)
        if bounded is rows:
            continue
        assert any(row is rows[0] for row in bounded), f"case {case}: summary lost"
        if len(rows) - max(i for i, row in enumerate(rows) if row["role"] == "assistant") < limit - 2:
            _assert_well_formed(rows, bounded, limit)
        tail = rows[len(rows) - limit // 2:]
        checkpoint = next((row for row in reversed(tail) if "codex_reasoning_items" in row), None)
        assert checkpoint is None or any(row is checkpoint for row in bounded), f"case {case}: recent checkpoint lost"
