"""Compaction markers are boundaries only on their own line (#165277).

The summary end marker and the merged-summary delimiter are emitted on their own
lines, so a marker quoted mid-line (log excerpt, code span) is summary data: every
reader must keep it, and the real boundaries must still cut.
"""

import sqlite3
from typing import Any
from unittest.mock import patch

import pytest

from agent.context_compressor import (
    _INFLIGHT_TASK_REPLAY_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    COMPRESSED_SUMMARY_METADATA_KEY,
    SUMMARY_PREFIX,
    ContextCompressor,
)
from agent.micro_compaction import MicroCompactionMixin
from persistence.sqlite.conversation._store import sql_common
from session_rules import turns


def _make_compressor() -> ContextCompressor:
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="test", quiet_mode=True, protect_first_n=2, protect_last_n=2)
    compressor.tail_token_budget = 500
    return compressor


def _preview(content: str) -> tuple[bool, str]:
    """(eligible, raw preview) of a first-user row, read through the session-list SQL."""
    eligible, preview = sqlite3.connect(":memory:").execute(
        f"SELECT {sql_common._PREVIEW_ELIGIBLE_SQL}, {sql_common._PREVIEW_RAW_SELECT}"
        " FROM (SELECT ? AS content, NULL AS display_kind) m", (content,),
    ).fetchone()
    return bool(eligible), preview.strip() if eligible else ""


@pytest.mark.parametrize("quoted", [_SUMMARY_END_MARKER, _MERGED_SUMMARY_DELIMITER])
def test_quoted_marker_is_data_and_real_boundaries_still_cut(quoted: str) -> None:
    body = SUMMARY_PREFIX + "\n## A\ntext\n## B\nquotes `" + quoted + "` in a code span\n## C\nlast section"
    stored = body + "\n\n" + _SUMMARY_END_MARKER

    # Every reader keeps the whole stored summary.
    assert ContextCompressor._strip_summary_prefix(stored).endswith("last section")
    assert MicroCompactionMixin._rolling_summary_from_marker(stored).endswith("last section")
    assert turns.classify_summary_content(stored) == "standalone"
    assert turns._strip_context_summary_handoff_message({"role": "user", "content": stored}) is None
    assert turns._handoff_only_content(stored) == stored
    assert _preview(stored) == (False, "")

    # The real boundaries of both carrier layouts still separate summary from live content.
    compressor = _make_compressor()
    merged = {"role": "assistant", "content": "prior reply"}
    compressor._merge_summary_into_tail_row(merged, body, "assistant", False)
    assert turns.classify_summary_content(merged["content"]) == "merged"
    assert turns._strip_context_summary_handoff_message(merged)["content"] == "prior reply"
    assert turns._handoff_only_content(merged["content"]) == stored
    assert _preview(merged["content"]) == (True, "prior reply")

    leading = {"role": "user", "content": "live ask"}
    compressor._merge_summary_into_tail_row(leading, body, "user", True)
    assert turns._strip_context_summary_handoff_message(leading)["content"] == "live ask"
    assert turns._handoff_only_content(leading["content"]) == stored
    assert _preview(leading["content"]) == (True, "live ask")


def test_quoted_end_marker_does_not_suppress_restatement() -> None:
    """A carrier quoting the end marker is not already actionable: the live request is re-appended."""
    carrier = {
        "role": "assistant",
        "content": SUMMARY_PREFIX + "\n## Summary\nQuoting `" + _SUMMARY_END_MARKER + "` inline.\n\n" + _SUMMARY_END_MARKER,
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }
    compressed: list[dict[str, Any]] = [
        {"role": "system", "content": "You are Hermes."},
        carrier,
        {"role": "assistant", "content": "step 0",
         "tool_calls": [{"id": "c0", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c0", "content": "tool output 0"},
    ]
    out = _make_compressor()._reappend_inflight_user_task(compressed, {"role": "user", "content": "do_the_thing"})
    assert [m for m in out if m is not carrier and _INFLIGHT_TASK_REPLAY_HEADER in str(m.get("content"))]

    # Leading layout: a live request ENDING with the marker text is still after the
    # real boundary, so the carrier is already actionable and nothing is re-appended.
    leading = {"role": "user", "content": "Inspect this delimiter: " + _SUMMARY_END_MARKER}
    _make_compressor()._merge_summary_into_tail_row(leading, SUMMARY_PREFIX + "\n## S\nx", "user", True)
    before = leading["content"]
    out = _make_compressor()._reappend_inflight_user_task(
        [{"role": "system", "content": "You are Hermes."}, leading], {"role": "user", "content": "do_the_thing"})
    assert len(out) == 2 and out[1]["content"] == before
