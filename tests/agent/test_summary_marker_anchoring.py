"""Marker-boundary anchoring for compaction summaries (#165277).

The summary end marker and the merged-summary delimiter are emitted on their
own lines, so only a line-start match may claim the boundary: a marker quoted
mid-line (log excerpt, code span) is data, not a boundary. The carrier check
instead reads the LAST occurrence, so a quoted marker cannot suppress the
in-flight restatement (worst case: a visible duplicated restatement rather
than a silent no-op).
"""

from typing import Any
from unittest.mock import patch

from agent.context_compressor import (
    _INFLIGHT_TASK_REPLAY_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    COMPRESSED_SUMMARY_METADATA_KEY,
    SUMMARY_PREFIX,
    ContextCompressor,
)
from agent.micro_compaction import MicroCompactionMixin


def _headings_after_strip(quoted: str) -> list[str]:
    body = "\n".join(
        [
            "## A",
            "text",
            "## B",
            "a sentence that quotes `" + quoted + "` in a code span",
            "## C",
            "text",
            "## D",
            "text",
            "## E",
            "text",
        ]
    )
    out = ContextCompressor._strip_summary_prefix(
        "intro\n\n" + body + "\n\n" + _SUMMARY_END_MARKER
    )
    return [line for line in out.splitlines() if line.startswith("## ")]


def test_quoted_markers_survive_the_strip():
    """The issue's repro: quoted markers must not truncate the summary."""
    assert _headings_after_strip("the marker") == ["## A", "## B", "## C", "## D", "## E"]
    assert _headings_after_strip(_SUMMARY_END_MARKER) == ["## A", "## B", "## C", "## D", "## E"]
    assert _headings_after_strip(_MERGED_SUMMARY_DELIMITER) == ["## A", "## B", "## C", "## D", "## E"]


def test_real_boundaries_still_trim():
    """Line-anchored matching keeps the normal cuts: merged prior-tail is
    dropped at the delimiter line, live tail after the end marker is cut."""
    merged = (
        "prior tail content\n\n"
        + _MERGED_SUMMARY_DELIMITER
        + "\n\n## Body\ntext\n\n"
        + _SUMMARY_END_MARKER
    )
    assert ContextCompressor._strip_summary_prefix(merged) == "## Body\ntext"
    tailed = "## Body\ntext\n\n" + _SUMMARY_END_MARKER + "\nlive tail"
    assert ContextCompressor._strip_summary_prefix(tailed) == "## Body\ntext"


def _make_compressor() -> ContextCompressor:
    with patch(
        "agent.context_compressor.get_model_context_length", return_value=100_000
    ):
        compressor = ContextCompressor(
            model="test",
            quiet_mode=True,
            protect_first_n=2,
            protect_last_n=2,
        )
    compressor.tail_token_budget = 500
    return compressor


def _text(message: dict[str, Any]) -> str:
    content = message.get("content")
    return content if isinstance(content, str) else ""


def test_quoted_marker_does_not_suppress_restatement():
    """A quoted end marker mid-carrier must not read as already-actionable:
    the live request is still re-appended after the real (last) marker."""
    carrier = {
        "role": "assistant",
        "content": (
            SUMMARY_PREFIX
            + "\n## Summary\nran steps.\nQuoting `"
            + _SUMMARY_END_MARKER
            + "` inline.\n\n"
            + _SUMMARY_END_MARKER
        ),
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }
    compressed = [
        {"role": "system", "content": "You are Hermes."},
        carrier,
        {
            "role": "assistant",
            "content": "step 0",
            "tool_calls": [{"id": "c0", "function": {"name": "terminal", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "tool output 0"},
    ]
    inflight = {"role": "user", "content": "ANCHOR_JOB_PROMPT_do_the_thing"}

    out = _make_compressor()._reappend_inflight_user_task(compressed, inflight)
    replays = [
        m
        for m in out
        if m is not carrier and _INFLIGHT_TASK_REPLAY_HEADER in _text(m)
    ]
    assert len(replays) == 1, "expected the live request to be restated"


def test_rolling_summary_ignores_quoted_marker():
    """Micro-compaction resume keeps text quoting the end marker inline."""
    content = (
        "## Historical Task Snapshot\n"
        "decisions: kept\n"
        "note quoting `" + _SUMMARY_END_MARKER + "` inline\n"
        "more context\n\n"
        + _SUMMARY_END_MARKER
        + "\n"
    )
    recovered = MicroCompactionMixin._rolling_summary_from_marker(content)
    assert "more context" in recovered
    assert recovered.endswith("more context")
