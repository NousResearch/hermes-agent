"""Honest order for rows older than the summary they are folded into.

The first compaction keeps the opening rows verbatim ahead of its summary. The second folds those
rows too, so they reach the summarizer after a summary that may already record their correction.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

_BEFORE_SUMMARY_KEY = "_before_previous_summary"  # summarizer-window copies only; never assembled or stored
BEFORE_SUMMARY_LABEL = "[OLDER THAN PREVIOUS SUMMARY]"
AFTER_SUMMARY_LABEL = "[NEWER THAN PREVIOUS SUMMARY]"
OLD_QUOTE_LABEL = "[SENT BEFORE AN EARLIER SUMMARY]"  # stays true when the quote itself is folded again
BEFORE_SUMMARY_RULE = (
    f"{BEFORE_SUMMARY_LABEL} applies only to the marked record, never to subsequent unmarked turns. "
    "That record predates the previous summary. Keep what still holds, but where it conflicts with the previous summary or a later turn, it loses."
)


def is_before_summary(message: dict[str, Any]) -> bool:
    return bool(message.get(_BEFORE_SUMMARY_KEY))


def _timestamp(message: dict[str, Any]) -> Optional[float]:
    value = message.get("timestamp")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def mark_rows_before_summary(rows: Sequence[Optional[dict[str, Any]]], summary: dict[str, Any]) -> list:
    """Mark copies of the *rows* standing ahead of *summary*. A row stamped later than the summary is newer
    (a re-inserted request), and without a user row the lead may be tail tool calls: both stay unmarked."""
    if not any(row and row.get("role") == "user" for row in rows):
        return list(rows)
    limit = _timestamp(summary)
    return [
        row if row is None or (limit is not None and (_timestamp(row) or 0) > limit)
        else {**row, _BEFORE_SUMMARY_KEY: True}
        for row in rows
    ]


def label_records_before_summary(turns: Sequence[dict[str, Any]], records: Sequence[str]) -> list[str]:
    """Label the serialized *records* (1:1 with *turns*) of marked rows after their role prefix, and the first
    newer row: adjacent user rows are merged, so an unlabelled correction would read as part of the old turn."""
    out, was_before = [], False
    for turn, record in zip(turns, records):
        before = is_before_summary(turn)
        if before or was_before:
            label = BEFORE_SUMMARY_LABEL if before else AFTER_SUMMARY_LABEL
            record = record.replace("]: ", f"]: {label} ", 1)
        out.append(record)
        was_before = before
    return out


def format_user_quotes(heading: str, collected: Sequence[str]) -> str:
    """Keep the precedence rule local to the historical quotes it qualifies."""
    if not collected:
        return ""
    return (
        "\n\n" + heading + "\n"
        + "\n\n".join(collected)
        + "\n(Every real user message from the compacted region, quoted "
        "verbatim. These are the user's actual words and override any "
        "paraphrase of them above"
        + (f", except that a quote under {OLD_QUOTE_LABEL} loses to any later change recorded above"
           if any(block.startswith(OLD_QUOTE_LABEL) for block in collected) else "")
        + ".)"
    )
