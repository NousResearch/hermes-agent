"""Client-facing projection helpers for model-only compaction carriers."""

from __future__ import annotations

import json
import re

from typing import Any, Dict, Optional

from agent.context_compressor import _LEAN_RECOVERY_HEADING, _LEAN_USER_MESSAGES_HEADING, ContextCompressor
from session_rules.turns import flatten_message_text, is_compaction_summary_message, shown_without_replay_frame
from session_rules.turns import _COMPACTION_INTERNAL_FIELDS, is_compression_continuation_marker


def project_compaction_message_for_display(message: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Return authentic transcript content, or ``None`` for a row only the model reads (a pure
    handoff, the continuation marker).

    Model-facing recovery history retains the complete carrier. Display
    projections instead remove the handoff, inherited tool state, and internal
    reasoning while preserving any real prior-tail content or live user ask
    embedded in the carrier.
    """
    if not isinstance(message, dict) or is_compression_continuation_marker(message):
        return None
    if not is_compaction_summary_message(message):
        return shown_without_replay_frame(message, message.copy())

    projected = ContextCompressor._strip_context_summary_handoff_message(message)
    if projected is None:
        return None

    projected = shown_without_replay_frame(message, projected.copy())
    for key in _COMPACTION_INTERNAL_FIELDS:
        projected.pop(key, None)
    # A safety-refused ask embedded in a composite carrier keeps its ``content_refused`` tag through
    # the unwrap, or a reopened chat would redraw it as an ordinary user bubble with no refused notice
    # (#149708 review): the model-facing handoff is gone, the user's live ask survives as a greyed
    # refused block. A carrier that already names its producer notice kind keeps it too.
    from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND
    from gateway.response_filters import PRODUCER_NOTICE_DISPLAY_KINDS
    kind = projected.get("display_kind")
    if kind == CONTENT_REFUSED_DISPLAY_KIND or kind in PRODUCER_NOTICE_DISPLAY_KINDS:
        return projected
    projected.pop("display_kind", None)
    # The compressor merges the summary into the tail row when no standalone summary row can
    # alternate. When that tail was a producer notice, its ``display_kind`` sidecar never reached the
    # carrier, and the unwrapped envelope would paint as a user message: name its kind again. Persistence
    # marks most such carriers ``hidden`` (``session_persistence._summary_display_kind``: the tail is no
    # user turn), so only a muted delivery, which also files itself ``diagnostic``, stays hidden.
    notice = (producer_notice_display(flatten_message_text(projected.get("content")))
              if projected.get("role") == "user" else None)
    if notice is not None:
        if kind == "hidden" and _metadata_dict(projected.get("display_metadata")).get(
                "notification_category") == "diagnostic":
            projected["display_kind"] = kind
            return projected
        projected["display_kind"], label = notice
        projected["display_metadata"] = {**_metadata_dict(projected.get("display_metadata")), **label}
    return projected


# The envelopes ``agent.completion_notices.rendering`` writes, matched on their whole title line and
# fixed intro so a user's own text that merely starts with a producer tag stays a user row.
_DELEGATION_TITLE = re.compile(
    r"\[ASYNC DELEGATION (BATCH COMPLETE|COMPLETE|TASK FAILED) — ([^\]\n]*)\]\n"
    r"(?:A background fan-out unit you dispatched earlier — (?:group '(.*)' \((\d{1,6})|(\d{1,6})) subagent\(s\)\)? — "
    r"|A background subagent you dispatched earlier has finished\."
    r"|One subagent in a background fan-out you dispatched has failed )")
_DELEGATION_TASK_HEADER = re.compile(
    r"^--- [✓✗⚠] TASK (\d{1,6})/(\d{1,6})(?:: ([\s\S]*?))?  \(status=([^,)\n]*)([^\n]*)\) ---$", re.MULTILINE)
# Goal and context are caller text and come first; the batch's role line and a single task's status line
# are the producer's own, with a shape free text does not take, so parsing starts there.
_DELEGATION_GOAL = re.compile(r"^(?:Original goal|Task): ([\s\S]*?)\n(?=Context you provided: |Toolsets: |Role: |Status: )",
                              re.MULTILINE)
_BATCH_ROLE_LINE = re.compile(r"^Role: [^\n]*   Total duration: \S+s$", re.MULTILINE)
_DELEGATION_STATUS = re.compile(
    r"^Status: (\S+)(?:   API calls: \S+)?   Duration: \S+s( \[TRUNCATED: hit max_iterations[^\n]*)?$", re.MULTILINE)
_PROCESS_COMPLETION = re.compile(
    r"\[IMPORTANT: Background process \S+ (.+?) \(exit code ([^,)\n]+)(?:, SIGTERM)?\)\.\n"
    r"(?:(?:Started by subagent |Handed off to you by a subagent before it finished\. Purpose: )[\s\S]*?\n)??"
    r"Command: ([\s\S]*?)\nOutput:\n[\s\S]*\]\s*\Z")
_PROCESS_BATCH = re.compile(
    r"\[IMPORTANT: ([2-9]|[1-9]\d{1,3}) background processes completed\. Treat these results as one batch and give one consolidated "
    r"response; preserve failures and actionable results\.\]\n\n\[IMPORTANT: Background process [\s\S]*\]\s*\Z")


def _metadata_dict(metadata: Any) -> dict[str, Any]:
    """A row's display metadata as a dict; stored rows may still carry it as JSON text."""
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return {}
    return metadata if isinstance(metadata, dict) else {}


def producer_notice_display(text: str) -> Optional[tuple[str, dict[str, Any]]]:
    """``(display_kind, display_metadata)`` for a producer notice envelope, else ``None``.

    The labels come from the producers' own helpers, rebuilt from the envelope's headers, so a
    recovered row reads as the original notice did. Anything else, a user's ask included, is ``None``.
    """
    from agent.completion_notices.rendering import (
        PROCESS_COMPLETE_DISPLAY_KIND, async_delegation_display_text, process_completion_display_text)
    if title := _DELEGATION_TITLE.match(text):
        if (event := _delegation_event(text, title)) is None:
            return None
        # The counts as ``gateway.wake._delegation_display_metadata`` files them (a single task has no results).
        results = event.get("results") or []
        task_count = len(results) or 1
        done = sum(1 for r in results if r.get("status") in {"completed", "success"})
        failed = sum(1 for r in results if r.get("status") in {"failed", "error"})
        metadata = {"display_text": async_delegation_display_text(event), "delegation_id": title.group(2).split(",")[0],
                    "task_count": task_count, "completed_count": done or task_count - failed, "failed_count": failed}
        if title.group(1) == "TASK FAILED":  # an early warning, as ``gateway.wake`` files it
            metadata["notification_category"] = "diagnostic"
        return "async_delegation_complete", metadata
    if not text.rstrip().endswith("]"):  # every process envelope closes its bracket; spare the regexes
        return None
    if batch := _PROCESS_BATCH.match(text):
        # Several completions are labelled by their count alone (``process_completion_display_text``).
        return PROCESS_COMPLETE_DISPLAY_KIND, {"display_text": process_completion_display_text([{}] * int(batch.group(1)))}
    if completion := _PROCESS_COMPLETION.match(text):
        return PROCESS_COMPLETE_DISPLAY_KIND, {"display_text": process_completion_display_text([_process_event(completion)])}
    return None


def _delegation_event(text: str, title: re.Match) -> Optional[dict[str, Any]]:
    """The event a delegation envelope was rendered from, or ``None`` when the producer's own lines
    (the batch's role line, a task's status line) are missing: then a user pasted the title and intro."""
    group, group_size, size = title.group(3), title.group(4), title.group(5)
    if title.group(1) == "BATCH COMPLETE":
        if (role_line := _BATCH_ROLE_LINE.search(text, title.end())) is None:
            return None
        results = _batch_results(text, role_line.end(), int(group_size or size or 0))
        if results:
            return {"results": results, **({"group": group} if group is not None else {})}
        # A batch that failed before any child reported writes only an ERROR section.
        return {"status": "failed" if "\n--- ERROR ---\n" in text else "completed",
                **({"group": group} if group is not None else {})}
    statuses = list(_DELEGATION_STATUS.finditer(text, title.end()))
    if title.group(1) == "COMPLETE":
        # Caller-supplied context may contain a full Status/Duration line. Only the producer's
        # own status, immediately followed by its result separator, determines the card label.
        status = next((match for match in statuses if text.startswith("\n--- RESULT ---", match.end())), None)
    else:
        # A failed task's status line is followed only by its one-line error and transcript path,
        # so the last one is the producer's; a multi-line goal before it can hold another.
        status = statuses[-1] if statuses else None
    if status is None:
        return None
    goal = _DELEGATION_GOAL.search(text, title.end(), status.end())
    return {"goal": goal.group(1) if goal else "", "status": status.group(1), "truncated": bool(status.group(2))}


def _batch_results(text: str, start: int, unit: int) -> list[dict[str, Any]]:
    """The task headers the producer wrote: every one names the call's task count and they run in
    task order. Quoted headers (a recovery transcript tail, a child's summary) are skipped by taking
    the in-order run of one count that fills the unit, else the longest such run."""
    headers = _DELEGATION_TASK_HEADER.findall(text, start)
    best: list[dict[str, Any]] = []
    for total in dict.fromkeys(count for _index, count, *_rest in headers):
        results, last = [], 0
        for index, count, goal, status, rest in headers:
            if count == total and int(index) > last and len(results) < unit:
                last = int(index)
                results.append({"task_index": last - 1, "goal": goal, "status": status, "truncated": "TRUNCATED" in rest})
        if len(results) == unit:
            return results
        best = max(best, results, key=len)
    return best


def _process_event(completion: re.Match) -> dict[str, Any]:
    from agent.completion_notices.rendering import _REASON_STATUS
    status, exit_code, command = completion.groups()
    reason = "killed" if status.startswith("terminated by ") else next(
        (key for key, value in _REASON_STATUS.items() if value == status), "exited")
    return {"completion_reason": reason, "exit_code": int(exit_code) if re.fullmatch(r"-?[0-9]{1,10}", exit_code)
            else exit_code, "command": command}



# Lean-mode sections written for the model, not for a reader: the compacted turns' user messages
# quoted again, and the footer naming ``session_search`` (``ContextCompressor._augment_summary_lean``).
_MODEL_ONLY_SECTIONS = (_LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING)
_HISTORICAL_ONLY_LINE = "Historical only; newer protected-tail messages after this summary win."
_COMPACTED_COUNT = re.compile(r"The (\d+) compacted message\(s\) remain fully preserved")


def compaction_summary(message: Any) -> Optional[dict[str, Any]]:
    """What a compaction handoff tells a reader: ``{summary, compacted_messages}``, or ``None`` for any
    other message. ``summary`` is the summary as the compressor wrote it, without the model-facing
    preamble and end marker, prior-tail content or live ask merged into the carrier, the lean
    sections above and the snapshot's ranking line; ``compacted_messages`` is the count the recovery
    footer names (``None`` when it has none)."""
    if not is_compaction_summary_message(message):
        return None
    text = ContextCompressor._strip_summary_prefix(flatten_message_text(message.get("content")))
    sections = {}
    for heading in _MODEL_ONLY_SECTIONS:
        start = text.find(heading)
        if start >= 0:
            end = text.find("\n## ", start + len(heading))
            sections[heading] = text[start:end if end >= 0 else len(text)]
            text = text[:start] + (text[end + 1:] if end >= 0 else "")
    # The footer's count, never one a quoted user message happens to spell out (the quotes are cut first).
    counts = _COMPACTED_COUNT.findall(sections.get(_LEAN_RECOVERY_HEADING, text))
    text = "\n".join(line for line in text.splitlines() if line.strip() != _HISTORICAL_ONLY_LINE)
    return {"summary": re.sub(r"\n{3,}", "\n\n", text).strip(),
            "compacted_messages": int(counts[-1]) if counts else None}
