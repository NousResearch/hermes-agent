"""Unit tests for ``agent.compaction.row_kinds``."""

from __future__ import annotations

from agent.compaction.row_kinds import RowKind, classify_row, is_real_user_message
from agent.conversation_compression import _is_real_user_message
from session_rules.turns import COMPRESSED_SUMMARY_METADATA_KEY


def test_classify_row_covers_all_standard_roles():
    assert classify_row({"role": "system", "content": "sys"}) is RowKind.SYSTEM
    assert classify_row({"role": "tool", "tool_call_id": "c1", "content": "ok"}) is RowKind.TOOL_RESULT
    assert classify_row({"role": "user", "content": "hello"}) is RowKind.USER_REAL
    assert classify_row({"role": "user", "content": "   "}) is RowKind.BLANK_USER
    assert classify_row({"role": "assistant", "content": "answer"}) is RowKind.ASSISTANT_VISIBLE
    assert classify_row({"role": "assistant", "content": [{"type": "text", "text": "part"}]}) is RowKind.ASSISTANT_VISIBLE
    assert classify_row({"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]}) is RowKind.ASSISTANT_TOOL_CALL
    assert classify_row({"role": "assistant", "content": ""}) is RowKind.ASSISTANT_EMPTY
    assert classify_row("not a dict") is RowKind.OTHER
    assert classify_row({"role": "developer", "content": "x"}) is RowKind.OTHER


def test_classify_row_recognizes_context_summary_and_scaffolding():
    summary_msg = {
        "role": "user",
        "content": "[CONTEXT SUMMARY] Earlier turns were compacted.",
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }
    assert classify_row(summary_msg) is RowKind.CONTEXT_SUMMARY
    assert not is_real_user_message(summary_msg)
    assert not _is_real_user_message(summary_msg)

    # A user pasting a summary-like phrase without summary metadata stays a real user turn (#132934).
    pasted = {
        "role": "user",
        "content": "[CONTEXT COMPACTION — REFERENCE ONLY] quoting this line",
    }
    assert classify_row(pasted) is RowKind.USER_REAL
    assert is_real_user_message(pasted) is True

    scaffold_msg = {
        "role": "user",
        "content": "internal notice",
        "_todo_snapshot_synthetic": True,
    }
    assert classify_row(scaffold_msg) is RowKind.SYNTHETIC_USER
    assert not is_real_user_message(scaffold_msg)
    assert not _is_real_user_message(scaffold_msg)


def test_is_real_user_message_matches_conversation_compression():
    real = {"role": "user", "content": "fix the bug"}
    assert is_real_user_message(real) is True
    assert _is_real_user_message(real) is True
    assert is_real_user_message({"role": "user", "content": ""}) is False
    assert _is_real_user_message({"role": "user", "content": ""}) is False
