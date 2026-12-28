"""A turn clipped to the message limit still carries what the dropped rows were compacted into."""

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


@pytest.mark.parametrize("head", _HEADS.values(), ids=_HEADS)
def test_clipped_payload_keeps_the_handoff_and_stays_well_formed(head):
    from gateway.run_turn_hygiene import bound_model_input_without_hygiene

    rows = list(head)
    for i in range(60):
        rows += ([{"role": "user", "content": f"notice {i}"}] if i % 10 == 0 else []) + _round(i)
    bounded = bound_model_input_without_hygiene(rows, 50)

    handoff = next(row for row in head if COMPRESSED_SUMMARY_METADATA_KEY in row or "codex_reasoning_items" in row)
    assert any(row is handoff for row in bounded)
    assert len(bounded) <= 50 and bounded[-1] is rows[-1] and bounded[0]["role"] == "user"
    called = [c["id"] for row in bounded for c in row.get("tool_calls") or ()]
    assert called == [row["tool_call_id"] for row in bounded if row["role"] == "tool"]
