"""What a compacted transcript must keep: the latest human intent and the just-delivered reply.

- User-turn anchor: the latest human intent (a real user row or a busy-steer marker) survives a compaction
  without breaking role alternation; scoped-twin stamping keeps the persisted set from doubling.
- Reply anchor: the just-delivered assistant reply stays live across a compaction commit (#118900), and no
  continuation marker follows a finished reply.

Sibling of ``agent/compaction/conversation_compression.py`` (the facade). The facade late-imports this module at its
call sites; this module must never import the facade at module level (import cycle).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from itertools import chain, groupby
from typing import Any, Literal, Optional

from agent.compaction._scaffolding import _SYNTHETIC_USER_FLAGS, _message_text
from agent.compaction.host_defaults import attempt_in_place, attempt_recorded, compacted_in_place
from agent.compaction.row_kinds import is_real_user_message as _is_real_user_message, request_behind_summary
from agent.message_metadata import data_use_requirement, stamp_data_use
from agent.model_metadata import estimate_messages_tokens_rough, estimate_request_tokens_rough, message_token_weights
from agent.turn_surface_tools import request_tools
from session_rules.turns import (
    _strip_context_summary_handoff_message,
    coalesce_tool_call_id,
    is_compaction_summary_message,
    message_uid_or_none,
    split_user_originated_turn,
    tool_call_id_variants,
    tool_result_id_variants,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# User-turn anchor and scoped-twin stamping
# ---------------------------------------------------------------------------

def conversation_history_after_compression(
    agent: Any, messages: list, previous_history: Optional[list] = None
) -> Optional[list]:
    """Return the correct flush baseline after a compression boundary.
    Session rotation returns ``None`` so the child gets the full compacted list. In-place compaction returns a
    shallow copy of the already-persisted rows (else the identity flush re-appends them). Aborted/no-op
    attempts keep the baseline: marking all persisted drops unflushed turns; clearing re-appends rows."""
    in_place = attempt_in_place(agent) if attempt_recorded(agent) else bool(compacted_in_place(agent))
    if in_place is True:
        return list(messages)
    return None if in_place is False else previous_history


def _role(message: Any) -> Optional[str]:
    return message.get("role") if isinstance(message, dict) else None


def _has_text(message: Any) -> bool:
    return bool(_message_text(message).strip())


def _compressed_has_busy_steer(messages: list) -> bool:
    """Whether *messages* already carries a steer marker in a ``role=tool`` row.
    Steers are now their own ``role=user`` rows; older transcripts hold them inside tool results. Only tool rows
    count, so a summary merely quoting the marker text is not mistaken for live intent."""
    from agent.prompt_builder import STEER_MARKER_CLOSE, STEER_MARKER_OPEN

    texts = (_message_text(msg) for msg in messages if _role(msg) == "tool")
    return any(STEER_MARKER_OPEN in text and STEER_MARKER_CLOSE in text for text in texts)


def _replace_message_content(message: dict, content: Any) -> None:
    """Rewrite message content without allowing an old API sidecar to replay."""
    from session_rules.turn_spans import rewrite_user_content
    rewrite_user_content(message, content)  # also keeps a merged row's constituent layout when it still holds


# Compaction re-injects the todo list verbatim but prunes skills to markers, so
# couple them: tell the model to reload pruned skills BEFORE acting on tasks.
# Lives after TODO_INJECTION_HEADER so it strips with the snapshot next time.
_PRUNED_SKILL_RELOAD_NOTICE_HEADER = "[Skills pruned during compression — reload before acting on these tasks]"


def _pruned_skill_reload_notice(compressed: list) -> str:
    """Reload notice for skills whose bodies were pruned, or ``""``.
    Scans ``[SKILL_PRUNED: ...]`` markers in the post-compression transcript; first-seen order, deduplicated,
    capped at ``_MAX_PRUNED_SKILL_MARKERS``."""
    from agent.compaction.context_compressor import _MAX_PRUNED_SKILL_MARKERS, _extract_pruned_skill_names

    found = dict.fromkeys(name for row in compressed for name in _extract_pruned_skill_names(_message_text(row)))
    if not found:
        return ""
    calls = "; ".join(f"skill_view(name='{name}')" for name in list(found)[:_MAX_PRUNED_SKILL_MARKERS])
    return (
        f"{_PRUNED_SKILL_RELOAD_NOTICE_HEADER}\n"
        "The task list above crossed the compression boundary verbatim, but "
        "the skill instructions that governed it were pruned. Before "
        f"executing any preserved task that depends on these skills, reload "
        f"them first: {calls}. After reloading, re-check that each pending "
        "task is still justified — findings recorded before the boundary may have invalidated it."
    )


def _merge_anchor_into_user_message(target: dict, anchor: dict) -> None:
    """Fold the human anchor into an existing user-role scaffolding turn.
    Used only when any insertion would create consecutive user turns. Anchor text leads, scaffolding follows,
    and synthetic flags are cleared."""
    from session_rules.turns import record_absorbed_message

    contents = (anchor.get("content"), target.get("content"))
    if any(isinstance(content, list) for content in contents):
        merged: Any = [
            part for content in contents
            for part in (content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}])
        ]
    else:
        merged = "\n\n".join(str(content or "") for content in contents).strip()
    _replace_message_content(target, merged)
    for flag in _SYNTHETIC_USER_FLAGS:
        target.pop(flag, None)
    # The anchor's text leads the composite, so the fold keeps the anchor's uid and records the
    # scaffolding turn's (merge witness).
    record_absorbed_message(target, anchor, dropped_leads=True)


CompressedUserTurnOutcome = Literal[
    "inserted", "merged", "already_present", "nothing_in_flight", "placeholder_appended"]


def _insert_real_user_anchor(messages: list, anchor: dict) -> CompressedUserTurnOutcome:
    """Insert the latest human turn without breaking role alternation."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, ContextCompressor

    # Preferred slot: the summary boundary, the first assistant row not preceded by a user turn.
    slot = next((i for i, message in enumerate(messages)
                 if _role(message) == "assistant" and (i == 0 or _role(messages[i - 1]) != "user")), None)
    tail = messages[-1] if messages else None
    # Else append, unless the transcript ends on a user turn. Never merge into a summary: its prefix must stay at
    # message start for summary detection; repair_message_sequence merges adjacent user turns summary-first.
    if slot is None and (_role(tail) != "user" or ContextCompressor._is_context_summary_content(_message_text(tail))):
        slot = len(messages)
    if slot is not None:
        anchor[_DB_PERSISTED_MARKER] = True
        messages.insert(slot, anchor)
        return "inserted"
    # Trailing user-role scaffolding (e.g. the todo snapshot): merge instead
    # of inserting a consecutive same-role message (#55677 strict templates).
    _merge_anchor_into_user_message(messages[-1], anchor)
    messages[-1][_DB_PERSISTED_MARKER] = True
    return "merged"


def _ensure_compressed_has_user_turn(original_messages: list, compressed: list) -> CompressedUserTurnOutcome:
    """Preserve human intent, not merely a synthetic user-role placeholder.

    The dicts in ``compressed`` become the live message list after ``archive_and_compact`` wrote them, so every
    row placed here carries the persisted stamp: without it the next flush re-INSERTs the whole transcript (#98450)."""
    from agent.compaction.context_compressor import ContextCompressor, _fresh_compaction_message_copy
    from session_rules.turns import steer_marker_text

    if any(map(_is_real_user_message, compressed)) or _compressed_has_busy_steer(compressed):
        return "already_present"
    if any(map(ContextCompressor._has_merged_inflight_replay, compressed)):
        # The in-flight request was restated onto the summary carrier (#100818); an anchor would duplicate it.
        return "already_present"
    # A request behind the new summary (#176268) is the live intent only while nothing newer was said: a newer
    # user turn or tool-row steer the engine dropped is still restored below.
    behind = [(_message_text(row).strip(), message_uid_or_none(row))
              for row in map(request_behind_summary, compressed) if row]

    def carried(text: str, uid: Optional[str] = None) -> bool:
        # The same turn: equal message_uid when both rows carry one, since the same words said again later are a
        # new turn; else equal text (a tool-row steer, or a row a third-party engine wrote afresh, has no uid).
        return any(uid == row_uid if uid and row_uid else text.strip() == row_text for row_text, row_uid in behind)

    # One reversed scan over BOTH kinds of intent-bearing row, a real user turn or a steer inside a tool result:
    # scanning steer then user would let an older consumed steer outrank a newer request (#100053).
    for message in reversed(original_messages):
        if _is_real_user_message(message):
            text, uid, anchor = _message_text(message), message_uid_or_none(message), _fresh_compaction_message_copy(message)
        elif behind and request_behind_summary(message):
            return "already_present"  # the newest intent is an older summary's request; the new one carries it on
        elif _role(message) == "tool" and (text := steer_marker_text(_message_text(message)) or ""):
            uid, anchor = None, {"role": "user", "content": text}
        else:
            continue
        return "already_present" if carried(text, uid) else _insert_real_user_anchor(compressed, anchor)
    return "already_present" if behind else _continuation_marker_outcome(original_messages, compressed)


def _stamp_scoped_twins(targets: list, source: dict, *, exact_counts_stamped: bool = False) -> None:
    """Stamp ``_db_persisted`` on every unstamped scoped twin of ``source`` in ``targets``: same role and content,
    and the same timestamp where both rows carry one.
    Exact-timestamp twins are preferred: when the source carries a timestamp and any exact twin was stamped
    (or, with ``exact_counts_stamped``, merely exists), the broad scoped pass is skipped so a content-equal
    old duplicate is left alone."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER

    stamp = source.get("timestamp")
    twins = [
        t for t in targets
        if isinstance(t, dict) and t.get("role") == source.get("role") and t.get("content") == source.get("content")
        and (stamp is None or t.get("timestamp") in (None, stamp))
    ]
    exact = [] if stamp is None else [t for t in twins if t.get("timestamp") == stamp]
    preferred = exact and (exact_counts_stamped or any(not t.get(_DB_PERSISTED_MARKER) for t in exact))
    for target in exact if preferred else twins:
        if not target.get(_DB_PERSISTED_MARKER):
            target[_DB_PERSISTED_MARKER] = True


# ---------------------------------------------------------------------------
# Reply anchor: the just-delivered assistant reply stays live across a compaction commit
# ---------------------------------------------------------------------------

def _durable_row_id(message: Any) -> Optional[int]:
    rid = message.get("_row_id") if isinstance(message, dict) else None
    return rid if isinstance(rid, int) and not isinstance(rid, bool) else None


def _row_ids(message: dict) -> frozenset:
    return _tool_call_ids(message) | frozenset(filter(None, (_tool_result_id(message),)))


def _latest_reply_region(
    original_messages: list, compressed: list, span_end: int, *, reused_ids: frozenset, span_start: int = 0,
) -> tuple[int, int]:
    """Bounds ``[start, end)`` in ``compressed`` where surviving rows of the latest reply may sit."""

    def last_break(end: int, floor: int, stops: Callable[[Any], bool]) -> int:
        """Just past the last row of ``compressed[floor:end]`` that *stops* the walk back, else *floor*."""
        return next((pos + 1 for pos in range(end - 1, floor - 1, -1) if stops(compressed[pos])), floor)

    def standalone_summary(row: Any) -> bool:
        return isinstance(row, dict) and is_compaction_summary_message(row) and _strip_context_summary_handoff_message(row) is None

    followers = [row for row in original_messages[span_end + 1:] if isinstance(row, dict)]
    folded_before = not any(map(is_compaction_summary_message, followers))
    floor = last_break(len(compressed), 0, standalone_summary) if folded_before else 0
    slot = _reply_insertion_index(followers, compressed, reused_ids=reused_ids, min_pos=floor)
    end = len(compressed) if slot is None else slot
    end = last_break(end, floor, lambda row: _role(row) != "user" or _is_real_user_message(row))
    if slot == len(compressed) and end > floor and _is_real_user_message(compressed[end - 1]) and (
        any(map(_is_real_user_message, followers))
        or (end - 2 >= floor and _follows_latest_reply(original_messages, compressed, end - 1, span_start, span_end, reused_ids))
    ):
        end -= 1
    start = last_break(end, floor, lambda row: _role(row) not in ("assistant", "tool")
                       or _strip_context_summary_handoff_message(row) is None)
    return start, end


def _follows_latest_reply(
    original_messages: list, compressed: list, pos: int, span_start: int, span_end: int, reused_ids: frozenset,
) -> bool:
    """Whether the trailing real user row at *pos* bounds the latest reply although no real user row followed it in
    the original: the row is no earlier prompt, and the row before it has positive evidence of being the reply's
    closer (its durable row id, or a closer text no earlier turn holds)."""
    row, prev, closer = compressed[pos], compressed[pos - 1], original_messages[span_end]
    earlier = original_messages[:span_start]
    if any(_role(o) == "user" and _same_visible_content(row, o, _message_text(o).strip()) for o in earlier):
        return False
    if not _row_matches_original(prev, closer, reused_ids=reused_ids):
        return False
    closer_rid, closer_text = _durable_row_id(closer), _message_text(closer).strip()
    return (closer_rid is not None and _durable_row_id(prev) == closer_rid) or not any(
        _role(o) == "assistant" and _same_visible_content(o, closer, closer_text) for o in earlier)


def _reply_turn_start_candidates(
    messages: list, end_pos: int, is_summary: Any, *,
    lower_bound: int = 0, is_real_user: Any = None,
) -> list[int]:
    """Visible text-bearing assistant rows in the same logical reply turn as ``end_pos``, earliest first."""
    starts = [end_pos]
    if is_real_user is not None and sum(1 for m in messages[end_pos + 1:] if is_real_user(m)) > 1:
        return starts
    for i in range(end_pos - 1, lower_bound - 1, -1):
        role = _role(messages[i])
        if role not in ("assistant", "tool") or is_summary(messages[i]):
            break
        if role == "assistant":
            if _role(messages[i + 1]) == "assistant":
                break
            if _has_text(messages[i]):
                starts.insert(0, i)
    return starts


def _row_matches_original(candidate: Any, orig_row: dict, *, reused_ids: frozenset) -> bool:
    """True when ``candidate`` in ``compressed`` is a surviving twin of ``orig_row``."""
    if not isinstance(candidate, dict) or candidate.get("role") != orig_row.get("role"):
        return False
    # Unwrap a merged summary handoff so a tail row that absorbed the summary counts as present.
    unwrapped = _strip_context_summary_handoff_message(candidate)
    if unwrapped is None:
        return False
    cand_rid, orig_rid = _durable_row_id(candidate), _durable_row_id(orig_row)
    if cand_rid is not None and orig_rid is not None:
        return cand_rid == orig_rid
    match orig_row.get("role"):
        case "assistant":
            cand_ids, orig_ids = _tool_call_ids(unwrapped), _tool_call_ids(orig_row)
            ids_agree = cand_ids == orig_ids and not orig_ids & reused_ids
            orig_text = _message_text(orig_row).strip()
            if orig_ids and not orig_text:
                return ids_agree
            # Reused ids cannot tell two rounds apart: only the text decides then.
            return bool(cand_ids) == bool(orig_ids) and (ids_agree or bool(orig_ids & reused_ids)) and (
                _same_visible_content(unwrapped, orig_row, orig_text))
        case "tool":
            orig_tid = _tool_result_id(orig_row)
            return bool(orig_tid) and orig_tid not in reused_ids and _tool_result_id(unwrapped) == orig_tid
        case _:
            return False


def _is_valid_reply_slice(rows: list[dict]) -> bool:
    """True when ``rows`` starts on assistant, keeps strict assistant alternation, and closes every tool group."""
    pending_calls: list[frozenset[str]] = []
    prev_role: Optional[str] = None
    for row in rows:
        role = row.get("role")
        if role == "assistant" and prev_role != "assistant" and not pending_calls:
            pending_calls = [tool_call_id_variants(tc) for tc in (row.get("tool_calls") or ())]
        elif role == "tool":
            result_ids = tool_result_id_variants(row.get("tool_call_id"))
            answered = next((ids for ids in pending_calls if ids & result_ids), None)
            if answered is None:
                return False
            pending_calls.remove(answered)
        else:
            return False
        prev_role = role
    return bool(rows) and not pending_calls


_SkipReason = Literal["reused_ids", "alternation", "shrink"]
_SKIP_LOG: dict[_SkipReason, tuple[int, str]] = {
    "reused_ids": (
        logging.WARNING,
        "Compression: engine folded away the just-delivered assistant reply and the surviving tool "
        "rounds reuse tool-call ids, so its slot cannot be located; not reinserting it (session=%s).",
    ),
    "alternation": (
        logging.WARNING,
        "Compression: engine folded away the just-delivered assistant reply and left a non-matching "
        "assistant row at its slot; not reinserting it to keep strict role alternation (session=%s).",
    ),
    "shrink": (
        logging.INFO,
        "Compression: not reinserting the just-delivered assistant reply; it would stop this "
        "compaction from shrinking the transcript (session=%s).",
    ),
}


def _log_skip_reason(reason: Optional[_SkipReason], session_id: Optional[str]) -> None:
    if reason is not None:
        level, message = _SKIP_LOG[reason]
        logger.log(level, message, session_id or "none")


def _slice_refusal(
    rows: list[dict], compressed: list, index: int, *, unusable_ids: frozenset, rough_in: int,
) -> Optional[_SkipReason]:
    """Why the reply slice *rows* may not go to ``compressed[index]``; None when it may. It must never create
    assistant;assistant, land inside a tool group, or stop the compaction from shrinking the transcript."""
    if any(_row_ids(row) & unusable_ids for row in rows):
        return "reused_ids"
    left = _role(compressed[index - 1]) if index > 0 else None
    right = _role(compressed[index]) if index < len(compressed) else None
    if (
        not _is_valid_reply_slice(rows) or left == "assistant" or right == "tool"
        or rows[-1].get("role") == right == "assistant"
    ):
        return "alternation"
    rough_out = estimate_messages_tokens_rough(compressed)
    return "shrink" if rough_out < rough_in < rough_out + estimate_messages_tokens_rough(rows) else None


def _insert_missing_reply_slice(
    original_messages: list, compressed: list, start: int, end: int, *,
    reused_ids: frozenset, rough_in: int, session_id: Optional[str], min_pos: int = 0,
) -> list[dict]:
    """Reinsert the earliest valid, shrink-safe suffix of ``original_messages[start:end]``."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, _fresh_compaction_message_copy

    index = _reply_insertion_index(original_messages[end:], compressed, reused_ids=reused_ids, min_pos=min_pos)
    if index is None:
        _log_skip_reason("reused_ids", session_id)
        return []
    reuse_survives = any(isinstance(m, dict) and _row_ids(m) & reused_ids for m in compressed)
    skipped: Optional[_SkipReason] = None
    for cand_start in range(start, end):
        if _role(original_messages[cand_start]) != "assistant" or not _has_text(original_messages[cand_start]):
            continue
        anchors = [_fresh_compaction_message_copy(m) for m in original_messages[cand_start:end]]
        for anchor in anchors:  # before weighing: the estimate counts the marker
            anchor[_DB_PERSISTED_MARKER] = True
        refusal = _slice_refusal(
            anchors, compressed, index, unusable_ids=reused_ids if reuse_survives else frozenset(), rough_in=rough_in)
        if refusal is not None:
            skipped = refusal
            continue
        if (
            index < len(compressed) and (request := request_behind_summary(compressed[index]))
            and (summary := split_user_originated_turn(compressed[index])[0])
        ):
            # Summary and request share the row that opens the transcript. A reply in front of it would lead with an
            # assistant row, which strict providers reject (#144167): put the reply between the two instead.
            stamp_data_use(summary, sorted(data_use_requirement([compressed[index]])))
            compressed[index:index + 1] = [summary, *anchors, request]
        else:
            compressed[index:index] = anchors
        _log_skip_reason(skipped, session_id)
        return anchors
    _log_skip_reason(skipped, session_id)
    return []


def _reply_replay_floor(
    messages: list, compressed: list, missing_runs: list[tuple[int, int]], span_end: int, rough_in: int,
    *, agent: Any, system_message: str,
) -> int:
    """Limit replay of folded tool rounds to half the available savings (#173645).

    Charge only missing rows, newest first, across all gaps in the previous reply. Its final
    answer still gets the ordinary shrink guard even if it alone exceeds this budget. The slice
    validator picks the next complete assistant/tool group at or beyond the floor.
    """
    # Preflight can run before the follow-up calls any tools. Look at what would be
    # restored, since the compressor may have deliberately split a large tool turn.
    if not any(row.get("tool_calls") for start, end in missing_runs for row in messages[start:end]):
        return 0
    # An over-threshold input can save half its excess and still trigger another compaction.
    # Spend at most half the space left before the trigger, including the current prompt and schemas.
    ceiling = rough_in
    compressor = agent.context_compressor if agent is not None else None
    threshold = compressor.threshold_tokens if compressor is not None else None
    if isinstance(threshold, int) and threshold > 0:
        overhead = estimate_request_tokens_rough(
            [], system_prompt=agent._cached_system_prompt or system_message,
            tools=request_tools(agent, agent.tools) or None,
        )
        ceiling = min(ceiling, threshold - overhead)
    remaining = (ceiling - estimate_messages_tokens_rough(compressed)) // 2
    for start, end in reversed(missing_runs):
        weights = list(message_token_weights(messages[start:end]))
        for index in range(end - 1, start - 1, -1):
            remaining -= weights[index - start]
            if remaining < 0:
                return min(index + 1, span_end)
    return 0


def _missing_reply_runs(
    original_messages: list, span: range, reply_region: list, reused_ids: frozenset,
) -> list[tuple[int, int]]:
    """``[start, end)`` of each run of *span* rows that ``reply_region`` lost and that holds visible reply text."""

    def is_missing(i: int) -> bool:
        return not any(_row_matches_original(row, original_messages[i], reused_ids=reused_ids) for row in reply_region)

    runs = [list(run) for missing, run in groupby(span, key=is_missing) if missing]
    return [(run[0], run[-1] + 1) for run in runs
            if any(_role(original_messages[i]) == "assistant" and _has_text(original_messages[i]) for i in run)]


def _ensure_compressed_keeps_last_assistant_reply(
    original_messages: list, compressed: list, *, session_id: Optional[str] = None, agent: Any = None, system_message: str = "",
) -> Optional[list[dict]]:
    """Keep the latest delivered reply live across compaction (#118900, #166356).

    Covers both single-row replies and multi-row replies (``[assistant text A + tool_call][tool]...[assistant text B]``)
    so an engine folding away earlier visible rows of the just-delivered turn cannot silently drop them from the
    active set. Runs FIRST at the commit boundary, enforces strict role alternation, atomic tool groups, and the
    commit-site shrink guard (falling back to a later visible suffix when the full turn would exceed the replay budget).

    Returns the list of exact dicts placed into ``compressed`` (the caller names them as carried rows at commit),
    or ``None`` when nothing was reinserted.
    """
    last = len(original_messages) - 1
    span_end = next((i for i in range(last, -1, -1) if _is_finished_reply(original_messages[i])), None)
    if span_end is None:
        return None
    span_start = _reply_turn_start_candidates(
        original_messages, span_end, is_compaction_summary_message, is_real_user=_is_real_user_message,
    )[0]
    reused_ids = _reused_tool_call_ids(original_messages)
    region_start, region_end = _latest_reply_region(
        original_messages, compressed, span_end, reused_ids=reused_ids, span_start=span_start,
    )
    missing_runs = _missing_reply_runs(
        original_messages, range(span_start, span_end + 1), compressed[region_start:region_end], reused_ids)
    if not missing_runs:
        return None

    # When only the handoff survived, reserve the follow-up before pricing old tool rounds.
    # Otherwise the user anchor can land between a replayed result and its closing answer.
    # An idle /compress ends on the reply itself: its request must be anchored first too, or it
    # lands after the answer.
    if (compressed and _role(compressed[-1]) == "user" and is_compaction_summary_message(compressed[-1])
            and (span_end == last or _is_real_user_message(original_messages[-1]))):
        _ensure_compressed_has_user_turn(original_messages, compressed)

    rough_in = estimate_messages_tokens_rough(original_messages)
    floor = _reply_replay_floor(
        original_messages, compressed, missing_runs, span_end, rough_in, agent=agent, system_message=system_message,
    )
    reinserted: list[dict] = []
    for run_start, run_end in reversed(missing_runs):
        if run_end <= floor:
            break
        reinserted[:0] = _insert_missing_reply_slice(
            original_messages, compressed, max(run_start, floor), run_end,
            reused_ids=reused_ids, rough_in=rough_in, session_id=session_id, min_pos=region_start,
        )
    return reinserted or None


def _is_finished_reply(message: Any) -> bool:
    """An assistant row that answered: visible text, no pending tool calls, not a summary."""
    return (
        _role(message) == "assistant" and not message.get("tool_calls")
        and not is_compaction_summary_message(message) and _has_text(message)
    )


def _is_todo_snapshot_row(message: Any) -> bool:
    """A user row holding only a todo snapshot. Judged by content: the runtime flag is not stored, so a
    chat read back from the store carries the row without it."""
    from agent.compaction._scaffolding import _strip_stale_todo_snapshot, _todo_snapshot_is_only_content

    if _role(message) != "user":
        return False
    content = message.get("content")
    stripped = _strip_stale_todo_snapshot(content)
    return stripped != content and _todo_snapshot_is_only_content(content, stripped)


def _continuation_marker_outcome(
    original_messages: list, compressed: list,
) -> Literal["nothing_in_flight", "placeholder_appended"]:
    """``_ensure_compressed_has_user_turn`` when no human turn is left to restore.

    The continuation marker keeps a user-role row in front of a model call that is about to run on
    the compacted transcript. A transcript that ended on a finished assistant reply (text, no pending
    tool calls: the rule ``ContextCompressor._find_inflight_user_task`` reads as "no request is still
    owed an answer") was compacted between turns, and the next model call follows a user-role row of
    its own. A marker there opens that message for the model ("no human user turn was available",
    then what the human typed) and sits in the transcript as a message nobody sent, so none is added.
    """
    from agent.compaction.context_compressor import COMPRESSION_CONTINUATION_USER_CONTENT
    from agent.message_metadata import append_message

    for message in reversed(original_messages):
        if _is_finished_reply(message):
            return "nothing_in_flight"
        # Passed over: an empty assistant row, and saved todo state a previous compaction put after the reply.
        empty_reply = _role(message) == "assistant" and not (message.get("tool_calls") or is_compaction_summary_message(message))
        if not empty_reply and not _is_todo_snapshot_row(message):
            break
    append_message(compressed, {"role": "user", "content": COMPRESSION_CONTINUATION_USER_CONTENT})
    return "placeholder_appended"


def _same_visible_content(left: dict, right: dict, right_text: str) -> bool:
    """Visible-content equality: normalized text when either side has any, else raw ``content``.

    A conforming engine may hand a row back whitespace-stripped or with parts-list
    content re-rendered as a string; raw ``==`` would treat that as a different row
    (the twin check would insert a duplicate, the follower scan would miss its slot).
    ``left`` is the per-candidate row and is flattened here; ``right_text`` is the
    caller's row flattened once per scan rather than once per candidate.
    """

    left_text = _message_text(left).strip()
    if left_text or right_text:
        return left_text == right_text
    return left.get("content") == right.get("content")


def _tool_call_ids(message: dict) -> frozenset:
    """Pairing ids of an assistant row's tool calls, keyed the way the pre-call sanitizer
    keys them (``call_id`` before ``id``, composite ``call|item`` split): Codex rows carry
    ``id=fc_…`` AND ``call_id=call_…`` and their results pair on the latter."""
    return frozenset(filter(None, map(coalesce_tool_call_id, message.get("tool_calls") or ())))


def _tool_result_id(message: dict) -> str:
    """The ``tool_call_id`` of a ``tool`` row under the same normalisation as ``_tool_call_ids``."""
    return coalesce_tool_call_id({"id": message.get("tool_call_id")})


def _reused_tool_call_ids(messages: list) -> frozenset:
    """Tool-call ids that more than one assistant row in ``messages`` uses.

    ``tool_call_id`` is not unique in practice: llama.cpp emits one constant id for
    every call it ever returns, and other providers reuse ``call_0`` per turn (see
    ``_dedupe_tool_call_ids``). Such ids cannot locate a specific row.
    """
    counts = Counter(call_id for message in messages if _role(message) == "assistant" for call_id in _tool_call_ids(message))
    return frozenset(call_id for call_id, count in counts.items() if count > 1)


def _same_identity(message: dict, follower: dict) -> bool:
    """Whether *message* is *follower* by durable row id, or by uid (an adopted parent has no row ids)."""
    rid, uid = _durable_row_id(follower), message_uid_or_none(follower)
    if rid is not None:
        return _durable_row_id(message) == rid
    return uid is not None and message_uid_or_none(message) == uid


def _same_round(message: dict, follower: dict, follower_text: str) -> bool:
    """Whether *message* is *follower* by tool-call ids, else visible content.

    Tool rounds carry no visible text: a tool-call assistant has ``content None`` and tool results repeat
    ("ok", "{}"), so content equality binds to whichever such row sits LAST (mid-turn compaction keeps the whole
    current tool chain). The call ids are unique per round."""
    for ids in (_tool_call_ids, _tool_result_id if follower.get("role") == "tool" else _tool_call_ids):
        if ids(message) or ids(follower):
            return ids(message) == ids(follower)
    return _same_visible_content(message, follower, follower_text)


def _follower_slot(follower: dict, compressed: list, min_pos: int) -> Optional[int]:
    """The LAST position from *min_pos* on whose row is *follower*: by identity, else by round or content."""
    is_summary = is_compaction_summary_message(follower)
    text, rid = _message_text(follower).strip(), _durable_row_id(follower)
    rows = [(pos, compressed[pos]) for pos in range(len(compressed) - 1, min_pos - 1, -1)
            if isinstance(compressed[pos], dict) and compressed[pos].get("role") == follower.get("role")]

    def unmerged(row: dict) -> Optional[dict]:
        return row if is_summary else _strip_context_summary_handoff_message(row)

    named = (pos for pos, row in rows if _same_identity(row, follower) and unmerged(row) is not None)
    alike = (pos for pos, row in rows if (rid is None or _durable_row_id(row) in (None, rid))
             and (own := unmerged(row)) is not None and _same_round(own, follower, text))
    return next(chain(named, alike), None)


def _reply_insertion_index(
    followers: list, compressed: list, *, reused_ids: frozenset = frozenset(), min_pos: int = 0,
) -> Optional[int]:
    """Chronologically correct slot for the dropped reply inside ``compressed``.

    ``followers`` are the ORIGINAL rows after the reply (the next user turn, its
    tool rounds, ...). The slot is just before the surviving row that originally
    followed it: the LAST match in ``compressed`` on role + normalized text
    (a first-match scan binds to an older identical "ok"/"thanks" twin and
    resurfaces the reply mid-history; raw ``==`` misses a follower the engine
    re-rendered from a parts list). When no follower survives but the original
    had a real user turn after the reply, the reply must still never land after
    a trailing REAL user row — that is the turn the loop is about to answer, and
    an ``assistant`` tail would present the old reply as its answer — so it goes
    right before that row instead (user-role scaffolding such as a todo snapshot
    or handoff row is not that turn; the reply goes after it and the user-turn
    anchor places the real turn behind the reply). No followers at all
    (idle/maintenance compaction right after the reply) → the reply is genuinely
    the tail.

    Tool rounds whose ids the transcript reuses (``reused_ids``) are not usable
    anchors: the id would bind to whichever round happens to sit last and put the
    reply mid-chain. Such followers are passed over in favour of the remaining
    real followers; when none locates the slot and a reused-id round survives in
    ``compressed``, the placement is unknown and ``None`` is returned (skip).
    """
    followers = [f for f in followers if isinstance(f, dict)]
    usable = [f for f in followers if not _row_ids(f) & reused_ids]
    slot = next((pos for f in usable if (pos := _follower_slot(f, compressed, min_pos)) is not None), None)
    if slot is not None:
        return slot
    if len(usable) < len(followers) and any(isinstance(m, dict) and _row_ids(m) & reused_ids for m in compressed[min_pos:]):
        return None
    awaiting_answer = len(compressed) > min_pos and _is_real_user_message(compressed[-1])
    return len(compressed) - 1 if awaiting_answer and any(map(_is_real_user_message, followers)) else len(compressed)
