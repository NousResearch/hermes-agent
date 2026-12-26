"""Rule text and helpers for the compaction summarizer prompt.

Epistemic stance: compression sheds qualifier words first ("probably", "I suspect", "unconfirmed"),
which either hardens an untested hypothesis into a fact the resumed agent acts on, or drops it and
loses the investigative thread. Asking for stance as an explicit labelled field rather than an inline aside
keeps it through compression (arXiv:2608.06953). Both strings are interpolated into the summarizer
prompt only (never the system prompt or the persisted handoff prefix), so the cached prefix is
untouched; f-string interpolation does not re-parse them, so braces in them are safe.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

from agent.compaction.compression_marker import elide
from session_rules.turns import _HISTORICAL_TASK_SECTION_RE

UNVERIFIED_SECTION_HEADING = "## Unverified / Working Hypotheses"

EPISTEMIC_STANCE_RULE = (
    "Never restate an uncertain claim (suspicion, hypothesis, unverified inference) as fact: list "
    f'each under {UNVERIFIED_SECTION_HEADING} as "UNVERIFIED: <claim> — <basis>". '
)

UNVERIFIED_HYPOTHESES_SECTION = f"""

{UNVERIFIED_SECTION_HEADING}
[UNVERIFIED: <claim> — <basis so far>, one per line. If none, write "None."]"""


def _today_for_prompt() -> str:
    """Date-only (user tz) for temporal anchoring; "" when the clock fails. Cache-safe: the summary is outside the prefix."""
    try:
        # Date-only granularity matches system_prompt.py:337 (PR #20451) and the user's configured timezone
        # via hermes_time.now(). The compaction summary is a mid-conversation message that is NOT part of
        # the cached prefix, so a date here never affects prompt-cache stability. Resolved defensively — a
        # clock failure must never block compaction.
        from hermes_time import now as _hermes_now
        return _hermes_now().strftime("%Y-%m-%d")
    except Exception:  # pragma: no cover - clock resolution is best-effort
        return ""


# Order of rows older than the summary they are folded into. The first compaction keeps the opening rows
# verbatim ahead of its summary; the second folds those rows too, so they reach the summarizer after a
# summary that may already record their correction.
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


def format_user_quotes(heading: str, collected: Sequence[str], opening_only: bool = False) -> str:
    """The quoted user messages with the precedence rule that fits them."""
    if not collected:
        return ""
    if opening_only:
        note = "Only the opening user messages, shortened. Each still applies unless a later change is recorded above."
    else:
        note = ("Every real user message from the compacted region, quoted verbatim. These are the user's actual words "
                "and override any paraphrase of them above")
        if any(block.startswith(OLD_QUOTE_LABEL) for block in collected):
            note += f", except that a quote under {OLD_QUOTE_LABEL} loses to any later change recorded above"
        note += "."
    return "\n\n" + heading + "\n" + "\n\n".join(collected) + f"\n({note})"


def carried_task(previous_summary: Optional[str]) -> str:
    """The task the previous summary recorded, for a fallback whose window holds no newer request."""
    if not previous_summary:
        return ""
    match = _HISTORICAL_TASK_SECTION_RE.search(previous_summary)
    task = match.group(0).partition("\n")[2].strip() if match else ""
    return elide(task, 1_400) or "No newer request in the compacted turns; see the previous summary below."
