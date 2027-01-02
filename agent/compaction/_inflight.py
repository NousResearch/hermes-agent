"""In-flight user-task window matching and summary-carrier restatement helpers."""

from __future__ import annotations

import copy
from collections.abc import Collection
from typing import Any, Optional

from agent.compaction.attempt import _append_text_to_content, _request_text_as_typed, _restated_request_text
from agent.compaction.row_kinds import is_real_user_message, request_behind_summary
from session_rules import turns as _turns
from session_rules.turns import (
    _INFLIGHT_TASK_REPLAY_HEADER,
    carry_summary_into_replay_sidecars,
    record_absorbed_message,
)

Message = dict[str, Any]


def is_inflight_ask_row(compressor: Any, msg: Message) -> bool:
    """True when *msg* holds an actionable user ask or a carrier restating/leading one."""
    return (
        (compressor._is_actionable_user_turn(msg) and is_real_user_message(msg))
        or compressor._has_merged_inflight_replay(msg)
        or request_behind_summary(msg) is not None
    )


def restated_inflight_for_window(
    compressor: Any,
    canonical_messages: list[Message],
    compress_start: int,
    tail_start: int,
    summary_indices: Collection[int] = (),
) -> Optional[Message]:
    """The in-flight user row inside the summarized window that ``_finalize_compressed`` will restate after
    this summary, else ``None``. Rows kept in the head or protected tail stay out of scope so an earlier
    answered turn with identical text is never excluded from ``turns_to_summarize``."""
    inflight_row = compressor._find_inflight_user_task(canonical_messages)
    if inflight_row is None or compressor._task_for_restatement(canonical_messages, inflight_row) is not inflight_row:
        return None
    inflight_idx = next((i for i, m in enumerate(canonical_messages) if m is inflight_row), -1)
    if inflight_idx < 0 or inflight_idx >= tail_start:
        return None
    if inflight_idx < compress_start and inflight_idx not in summary_indices:
        return None
    return inflight_row


def _matches_restated_row(row: Any, restated: Message, target: Message, target_uid: Optional[str], target_text: str) -> bool:
    if row is restated:
        return True
    if not (isinstance(row, dict) and row.get("role") == "user"):
        return False
    if row == restated or row == target:
        return True
    row_uid = _turns.message_uid_or_none(row)
    if target_uid and row_uid:
        return row_uid == target_uid
    if not target_text or _restated_request_text(row.get("content")) != target_text:
        return False
    target_ts, row_ts = target.get("timestamp"), row.get("timestamp")
    return target_ts is None or row_ts is None or row_ts == target_ts


def exclude_restated_inflight_row(turns_to_summarize: list[Message], restated: Optional[Message]) -> list[Message]:
    """*turns_to_summarize* without the row *restated* names (its last matching copy).

    ``_scan_window_handoffs`` unwraps a previous summary carrier and strips/adds transient compaction
    markers, so matching checks unwrapped form, durable ``message_uid``, and normalized request text."""
    if restated is None:
        return turns_to_summarize
    target = (
        _turns._strip_context_summary_handoff_message(restated)
        if isinstance(restated, dict) and _turns._is_context_summary_message(restated)
        else restated
    )
    if not isinstance(target, dict):
        return turns_to_summarize
    target_uid = _turns.message_uid_or_none(target) or _turns.message_uid_or_none(restated)
    target_text = _restated_request_text(target.get("content"))
    for idx in range(len(turns_to_summarize) - 1, -1, -1):
        if _matches_restated_row(turns_to_summarize[idx], restated, target, target_uid, target_text):
            return [*turns_to_summarize[:idx], *turns_to_summarize[idx + 1:]]
    return turns_to_summarize


def inflight_task_text(inflight: Message) -> str:
    """Typed request text from *inflight*, unwrapping any summary carrier wrapper first."""
    content = inflight.get("content")
    if _turns._is_context_summary_message(inflight):
        unwrapped = _turns._strip_context_summary_handoff_message(inflight)
        content = None if unwrapped is None else unwrapped.get("content")
    return _request_text_as_typed(content) if _restated_request_text(content) else ""


def merge_restated_onto_carrier(
    carrier: Message,
    carrier_text: str,
    live_at: int,
    task_text: str,
    inflight: Message,
    insert_after_end_marker: Any,
) -> None:
    """Attach the framed restatement to *carrier* after ``_SUMMARY_END_MARKER`` and record its uid."""
    restated_block = _INFLIGHT_TASK_REPLAY_HEADER + "\n" + task_text
    restated = "\n\n" + restated_block
    if carrier_text[live_at:].strip():
        # Scaffolding (e.g. a stale todo snapshot) follows the marker: insert ahead of it so
        # ``carrier_restates_inflight_request`` holds immediately and the todo pass can strip it cleanly.
        inserted = insert_after_end_marker(carrier.get("content"), restated_block)
        carrier["content"] = inserted if inserted is not None else _append_text_to_content(carrier.get("content"), restated)
    else:
        carrier["content"] = _append_text_to_content(carrier.get("content"), restated)
    carry_summary_into_replay_sidecars(carrier, suffix=restated)
    record_absorbed_message(carrier, inflight)


def prepare_summary_worker_inputs(
    compressor: Any, worker: Any, working: list[Message], messages: list[Message], start: int, end: int,
) -> list[Message]:
    """Build *worker*'s summary turns and bind ``_restated_inflight_row`` identically to ``compress()``."""
    from agent.compaction.attempt import summary_view

    canonical = compressor._drop_blank_echoes(messages)
    source = summary_view(working, canonical, start, end)
    scan = worker._scan_window_handoffs(source, start, end, source[start:end])
    worker._restated_inflight_row = copy.deepcopy(
        restated_inflight_for_window(worker, canonical, start, scan.tail_start, scan.summary_indices)
    )
    return copy.deepcopy(scan.turns_to_summarize)
