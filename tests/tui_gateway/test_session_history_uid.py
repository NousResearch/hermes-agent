"""``_history_to_messages`` wire emission of durable ``message_uid`` (regression for #155151)."""

from __future__ import annotations

import json

from agent.context_compressor import (
    HISTORICAL_TASK_HEADING,
    SUMMARY_PREFIX,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
)
from tui_gateway import server
from tui_gateway.contracts.common import TranscriptMessage


def test_history_to_messages_emits_message_uid_when_present_and_omits_when_absent():
    history = [
        {"role": "user", "content": "check logs", "message_uid": "uid-u1", "_row_id": 10},
        {
            "role": "assistant",
            "content": "",
            "message_uid": "uid-a1",
            "_row_id": 11,
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "app.log"})},
                }
            ],
        },
        {"role": "tool", "content": "ok", "tool_call_id": "call_1", "message_uid": "uid-t1", "_row_id": 12},
        {"role": "assistant", "content": "all clear", "message_uid": "uid-a2", "_row_id": 13},
        {"role": "user", "content": "no uid row"},
        {"role": "assistant", "content": "blank uid row", "message_uid": ""},
        {"role": "user", "content": "none uid row", "message_uid": None},
    ]

    projected = server._history_to_messages(history)

    assert len(projected) == 6
    assert projected[0]["message_uid"] == "uid-u1"
    assert projected[0]["row_id"] == 10
    assert projected[1]["role"] == "tool"
    assert projected[1]["message_uid"] == "uid-t1"
    assert projected[2]["message_uid"] == "uid-a2"
    assert projected[2]["row_id"] == 13
    assert "message_uid" not in projected[3]
    assert "message_uid" not in projected[4]
    assert "message_uid" not in projected[5]

    # Every projected row validates against the OpenModel wire contract.
    for row in projected:
        validated = TranscriptMessage.model_validate(row)
        assert validated.role == row["role"]


def test_history_to_messages_preserves_message_uid_on_unwrapped_compaction_carrier():
    carrier = (
        f"{_MERGED_PRIOR_CONTEXT_HEADER}\n"
        "carried answer\n\n"
        f"{_MERGED_SUMMARY_DELIMITER}\n\n"
        f"{SUMMARY_PREFIX}\n\n"
        f"{HISTORICAL_TASK_HEADING}\nold work\n\n"
        f"{_SUMMARY_END_MARKER}"
    )

    projected = server._history_to_messages(
        [{"role": "assistant", "content": carrier, "message_uid": "uid-carrier", "_row_id": 42}]
    )

    assert projected == [{"role": "assistant", "text": "carried answer", "row_id": 42, "message_uid": "uid-carrier"}]
    TranscriptMessage.model_validate(projected[0])
