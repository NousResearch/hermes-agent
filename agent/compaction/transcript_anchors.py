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
import re
from typing import Any, Literal, Optional

from agent.compaction._scaffolding import _SYNTHETIC_USER_FLAGS, _message_text
from agent.compaction.host_defaults import attempt_in_place, attempt_recorded, compacted_in_place
from agent.compaction.row_kinds import is_real_user_message as _row_is_real_user_message, request_behind_summary
from agent.message_metadata import data_use_requirement, stamp_data_use
from agent.model_metadata import estimate_messages_tokens_rough, estimate_request_tokens_rough, message_token_weights
from agent.turn_surface_tools import request_tools
from session_rules.turns import (
    _STEER_MARKER_LEAD,
    STEER_MARKER_CLOSE,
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
    if attempt_recorded(agent):
        boundary = attempt_in_place(agent)
        if boundary is True:
            return list(messages)
        if boundary is False:
            return None
        return previous_history
    if compacted_in_place(agent):
        return list(messages)
    return None


def _is_real_user_message(message: Any) -> bool:
    """Distinguish human intent from user-role runtime scaffolding."""
    return _row_is_real_user_message(message)


# A delivered marker opens on a line of its own, in whatever wording its version used; a mention inside a line does not.
_STEER_OPENING_LINE_RE = re.compile(r"^" + re.escape(_STEER_MARKER_LEAD) + r".*\]$", re.MULTILINE)
# The budget notices the agent loop adds to the newest tool row, each one line; it once added them after a steer.
_BUDGET_NOTICES_RE = re.compile(
    r"(?:\n{1,2}\[SYSTEM NOTICE — (?:run time budget nearly exhausted|iteration budget checkpoint)\] [^\n]*)*")


def _tool_row_steer_text(message: Any) -> Optional[str]:
    """The user's words in a busy steer delivered inside a ``role=tool`` row, else None.
    Steer follow-ups are now their own ``role=user`` rows (caught by ``_is_real_user_message``); transcripts
    persisted before that hold them at the very end of a tool result, so only a marker block that closes the row,
    budget notices aside, counts. Anywhere else it is text the tool returned, e.g. another session's steer quoted
    by ``session_search`` (#161043). New results cannot hold the marker at all (``agent.steer_marker``)."""
    if not isinstance(message, dict) or message.get("role") != "tool":
        return None
    text = _message_text(message).rstrip()
    end = text.rfind(STEER_MARKER_CLOSE)
    if end == -1 or not _BUDGET_NOTICES_RE.fullmatch(text, end + len(STEER_MARKER_CLOSE)):
        return None
    # Skip earlier complete quotes, whose closing marker starts a line, but keep marker mentions inside the final steer.
    previous = text.rfind("\n" + STEER_MARKER_CLOSE, 0, end)
    opening = _STEER_OPENING_LINE_RE.search(text, previous + 1, end)
    return text[opening.end():end].strip() or None if opening else None


def _compressed_has_busy_steer(messages: list) -> bool:
    """Whether *messages* already carries a delivered steer in a ``role=tool`` row.
    Only tool rows count, so a summary merely quoting the marker text is not mistaken for live intent."""
    return any(_tool_row_steer_text(msg) for msg in messages)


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
    names: list = []
    for message in compressed:
        if not isinstance(message, dict):
            continue
        for name in _extract_pruned_skill_names(_message_text(message)):
            if name not in names:
                names.append(name)
    del names[_MAX_PRUNED_SKILL_MARKERS:]
    if not names:
        return ""
    calls = "; ".join(f"skill_view(name='{name}')" for name in names)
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
    anchor_content = anchor.get("content")
    target_content = target.get("content")
    if isinstance(anchor_content, list) or isinstance(target_content, list):

        def _parts(content: Any) -> list:
            return list(content) if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]

        _replace_message_content(target, _parts(anchor_content) + _parts(target_content))
    else:
        merged = f"{anchor_content or ''}\n\n{target_content or ''}".strip()
        _replace_message_content(target, merged)
    for flag in _SYNTHETIC_USER_FLAGS:
        target.pop(flag, None)
    # The anchor's text leads the composite, so the fold keeps the anchor's uid and records the
    # scaffolding turn's (merge witness).
    from session_rules.turns import record_absorbed_message

    record_absorbed_message(target, anchor, dropped_leads=True)


CompressedUserTurnOutcome = Literal[
    "inserted", "merged", "already_present", "nothing_in_flight", "placeholder_appended"]


def _insert_real_user_anchor(messages: list, anchor: dict) -> CompressedUserTurnOutcome:
    """Insert the latest human turn without breaking role alternation."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, ContextCompressor

    def _role(msg: Any) -> Optional[str]:
        return msg.get("role") if isinstance(msg, dict) else None

    def _place(index: int) -> CompressedUserTurnOutcome:
        anchor[_DB_PERSISTED_MARKER] = True
        messages.insert(index, anchor)
        return "inserted"

    # Preferred anchor: the summary boundary — first assistant message not preceded
    # by a user turn. Left neighbour is then non-user, right is an assistant.
    for index, message in enumerate(messages):
        if _role(message) == "assistant" and (index == 0 or _role(messages[index - 1]) != "user"):
            return _place(index)
    # Every assistant is user-preceded (or there are none). Appending is safe whenever the transcript does not already
    # end with a user turn. Never merge into a summary either: its prefix must stay at message start for summary
    # detection; repair_message_sequence merges adjacent user turns summary-first.
    if (
        not messages
        or _role(messages[-1]) != "user"
        or ContextCompressor._is_context_summary_content(_message_text(messages[-1]))
    ):
        return _place(len(messages))
    # Trailing user-role scaffolding (e.g. the todo snapshot): merge instead
    # of inserting a consecutive same-role message (#55677 strict templates).
    _merge_anchor_into_user_message(messages[-1], anchor)
    messages[-1][_DB_PERSISTED_MARKER] = True
    return "merged"


def _ensure_compressed_has_user_turn(original_messages: list, compressed: list) -> CompressedUserTurnOutcome:
    """Preserve human intent, not merely a synthetic user-role placeholder."""
    if any(_is_real_user_message(message) for message in compressed) or _compressed_has_busy_steer(compressed):
        return "already_present"
    # Post-commit contract (#98450): archive_and_compact just durably
    # wrote every dict in `compressed` as the new active set, but compress() returned marker-swept COPIES
    # (_strip_persistence_markers, #57491). These exact dict instances become the live message list the
    # caller keeps, so without the stamp the next _persist_session → _flush_messages_to_session_db_unlocked
    # walk treats the whole compacted transcript as unpersisted and re-INSERTs it — the live set doubles on
    # every compaction (~58K → ~512K tokens in production).
    from agent.compaction.context_compressor import ContextCompressor, _fresh_compaction_message_copy
    if any(ContextCompressor._has_merged_inflight_replay(message) for message in compressed):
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
    # One reversed scan over BOTH kinds: scanning steer then user would let an older
    # consumed steer outrank a newer real user request and replay it.
    # One reversed positional scan: the anchor is whichever intent-bearing row is LAST in the original
    # transcript — a real ``role=user`` turn or a steer marker riding inside a ``role=tool`` result. See
    # #100053.
    for message in reversed(original_messages):
        if _is_real_user_message(message):
            if carried(_message_text(message), message_uid_or_none(message)):
                return "already_present"
            return _insert_real_user_anchor(compressed, _fresh_compaction_message_copy(message))
        if behind and request_behind_summary(message):
            return "already_present"  # the newest intent is an older summary's request; the new one carries it on
        steer_text = _tool_row_steer_text(message)
        if steer_text:
            if carried(steer_text):
                return "already_present"
            return _insert_real_user_anchor(compressed, {"role": "user", "content": steer_text})
    if behind:
        return "already_present"
    return _continuation_marker_outcome(original_messages, compressed)


def _messages_match_scoped_identity(left: Any, right: Any) -> bool:
    """Compare the live turn identity we care about for rotation stamping."""
    if (
        not isinstance(left, dict)
        or not isinstance(right, dict)
        or left.get("role") != right.get("role")
        or left.get("content") != right.get("content")
    ):
        return False
    left_timestamp = left.get("timestamp")
    right_timestamp = right.get("timestamp")
    if left_timestamp is not None and right_timestamp is not None:
        return left_timestamp == right_timestamp
    return True


def _stamp_scoped_twins(targets: list, source: dict, *, exact_counts_stamped: bool = False) -> None:
    """Stamp ``_db_persisted`` on every unstamped scoped twin of ``source`` in ``targets``.
    Exact-timestamp twins are preferred: when the source carries a timestamp and any exact twin was stamped
    (or, with ``exact_counts_stamped``, merely exists), the broad scoped pass is skipped so a content-equal
    old duplicate is left alone."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    source_timestamp = source.get("timestamp")
    exact_hit = False
    if source_timestamp is not None:
        for target in targets:
            if (
                not isinstance(target, dict)
                or target.get("timestamp") != source_timestamp
                or not _messages_match_scoped_identity(target, source)
            ):
                continue
            if target.get(_DB_PERSISTED_MARKER):
                exact_hit = exact_hit or exact_counts_stamped
                continue
            target[_DB_PERSISTED_MARKER] = True
            exact_hit = True
        if exact_hit:
            return
    for target in targets:
        if (
            isinstance(target, dict)
            and not target.get(_DB_PERSISTED_MARKER)
            and _messages_match_scoped_identity(target, source)
        ):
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

    followers = original_messages[span_end + 1:]
    summary_floor = 0
    if not any(isinstance(f, dict) and is_compaction_summary_message(f) for f in followers):
        for pos in range(len(compressed) - 1, -1, -1):
            msg = compressed[pos]
            if (
                isinstance(msg, dict)
                and is_compaction_summary_message(msg)
                and _strip_context_summary_handoff_message(msg) is None
            ):
                summary_floor = pos + 1
                break
    tail_end = _reply_insertion_index(followers, compressed, reused_ids=reused_ids, min_pos=summary_floor)
    region_end = len(compressed) if tail_end is None else tail_end
    while (
        region_end > summary_floor
        and isinstance(compressed[region_end - 1], dict)
        and compressed[region_end - 1].get("role") == "user"
        and not _is_real_user_message(compressed[region_end - 1])
    ):
        region_end -= 1
    # Without a real user follower, keep a trailing real user row as a boundary unless the row right before it
    # has positive evidence of being the latest reply's closer (matching durable row id, or a unique closer
    # text not seen in earlier turns) and the trailing row is not an earlier prompt.
    if tail_end == len(compressed) and region_end > summary_floor and _is_real_user_message(compressed[region_end - 1]):
        if any(_is_real_user_message(f) for f in followers):
            region_end -= 1
        elif region_end - 2 >= summary_floor:
            prev, closer = compressed[region_end - 2], original_messages[span_end]
            prompts = [o for o in original_messages[:span_start] if isinstance(o, dict) and o.get("role") == "user"]
            is_prompt = any(_same_visible_content(compressed[region_end - 1], o, _message_text(o).strip()) for o in prompts)
            closer_rid, closer_text = _durable_row_id(closer), _message_text(closer).strip()
            unique_closer = not any(
                isinstance(o, dict) and o.get("role") == "assistant" and _same_visible_content(o, closer, closer_text)
                for o in original_messages[:span_start]
            )
            if (
                not is_prompt
                and _row_matches_original(prev, closer, reused_ids=reused_ids)
                and ((closer_rid is not None and _durable_row_id(prev) == closer_rid) or unique_closer)
            ):
                region_end -= 1
    region_start = summary_floor
    for pos in range(region_end - 1, summary_floor - 1, -1):
        msg = compressed[pos]
        if (
            not isinstance(msg, dict)
            or msg.get("role") not in ("assistant", "tool")
            or _strip_context_summary_handoff_message(msg) is None
        ):
            region_start = pos + 1
            break
    return region_start, region_end


def _reply_turn_start_candidates(
    messages: list, end_pos: int, is_summary: Any, *,
    lower_bound: int = 0, is_real_user: Any = None,
) -> list[int]:
    """Visible text-bearing assistant rows in the same logical reply turn as ``end_pos``, earliest first."""

    if is_real_user is not None and sum(1 for m in messages[end_pos + 1:] if is_real_user(m)) > 1:
        return [end_pos]
    starts = [end_pos]
    for i in range(end_pos - 1, lower_bound - 1, -1):
        msg = messages[i]
        if not isinstance(msg, dict):
            break
        role = msg.get("role")
        if role not in ("assistant", "tool") or is_summary(msg):
            break
        if role == "assistant":
            if messages[i + 1].get("role") == "assistant":
                break
            if _message_text(msg).strip():
                starts.insert(0, i)
    return starts


def _row_matches_original(candidate: Any, orig_row: dict, *, reused_ids: frozenset) -> bool:
    """True when ``candidate`` in ``compressed`` is a surviving twin of ``orig_row``."""

    orig_role = orig_row.get("role")
    if not isinstance(candidate, dict) or candidate.get("role") != orig_role:
        return False
    # Unwrap a merged summary handoff so a tail row that absorbed the summary counts as present.
    unwrapped = _strip_context_summary_handoff_message(candidate)
    if unwrapped is None:
        return False
    cand_rid, orig_rid = _durable_row_id(candidate), _durable_row_id(orig_row)
    if cand_rid is not None and orig_rid is not None:
        return cand_rid == orig_rid
    if orig_role == "assistant":
        cand_ids, orig_ids = _tool_call_ids(unwrapped), _tool_call_ids(orig_row)
        if bool(cand_ids) != bool(orig_ids):
            return False
        if orig_ids and not (orig_ids & reused_ids) and cand_ids != orig_ids:
            return False
        orig_text = _message_text(orig_row).strip()
        if orig_text or not orig_ids:
            return _same_visible_content(unwrapped, orig_row, orig_text)
        return bool(orig_ids) and not (orig_ids & reused_ids) and cand_ids == orig_ids
    if orig_role == "tool":
        orig_tid = _tool_result_id(orig_row)
        return bool(orig_tid) and orig_tid not in reused_ids and _tool_result_id(unwrapped) == orig_tid
    return False


def _is_valid_reply_slice(rows: list[dict]) -> bool:
    """True when ``rows`` starts on assistant, keeps strict assistant alternation, and closes every tool group."""
    if not rows or rows[0].get("role") != "assistant":
        return False
    pending_calls: list[frozenset[str]] = []
    prev_role: Optional[str] = None
    for row in rows:
        role = row.get("role")
        if role == "assistant":
            if pending_calls or prev_role == "assistant":
                return False
            pending_calls = [tool_call_id_variants(tc) for tc in (row.get("tool_calls") or ())]
        elif role == "tool":
            result_ids = tool_result_id_variants(row.get("tool_call_id"))
            match = next((i for i, call_ids in enumerate(pending_calls) if call_ids & result_ids), None)
            if match is None:
                return False
            pending_calls.pop(match)
        else:
            return False
        prev_role = role
    return not pending_calls


def _slot_allows_slice(compressed: list, index: int, anchors: list[dict]) -> bool:
    """Boundary alternation check: never create assistant;assistant or land inside a tool group."""
    left = compressed[index - 1] if index > 0 else None
    right = compressed[index] if index < len(compressed) else None
    left_role = left.get("role") if isinstance(left, dict) else None
    right_role = right.get("role") if isinstance(right, dict) else None
    if left_role == "assistant" or right_role == "tool":
        return False
    return not (anchors[-1].get("role") == "assistant" and right_role == "assistant")


def _log_skip_reason(reason: Optional[str], session_id: Optional[str]) -> None:
    sid = session_id or "none"
    if reason == "reused_ids":
        logger.warning(
            "Compression: engine folded away the just-delivered assistant reply and the surviving tool "
            "rounds reuse tool-call ids, so its slot cannot be located; not reinserting it (session=%s).", sid,
        )
    elif reason == "alternation":
        logger.warning(
            "Compression: engine folded away the just-delivered assistant reply and left a non-matching "
            "assistant row at its slot; not reinserting it to keep strict role alternation (session=%s).", sid,
        )
    elif reason == "shrink":
        logger.info(
            "Compression: not reinserting the just-delivered assistant reply; it would stop this "
            "compaction from shrinking the transcript (session=%s).", sid,
        )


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
    compressed_has_reused = bool(reused_ids) and any(
        isinstance(m, dict) and _row_ids(m) & reused_ids for m in compressed
    )
    cand_starts = [
        i for i in range(start, end)
        if isinstance(original_messages[i], dict)
        and original_messages[i].get("role") == "assistant"
        and _message_text(original_messages[i]).strip()
    ]
    skip_reason: Optional[str] = None
    for cand_start in cand_starts:
        slice_orig = original_messages[cand_start:end]
        if compressed_has_reused and any(_row_ids(m) & reused_ids for m in slice_orig):
            skip_reason = "reused_ids"
            continue
        if not _is_valid_reply_slice(slice_orig):
            skip_reason = "alternation"
            continue
        anchors = [_fresh_compaction_message_copy(m) for m in slice_orig]
        if not _slot_allows_slice(compressed, index, anchors):
            skip_reason = "alternation"
            continue
        rough_out = estimate_messages_tokens_rough(compressed)
        if rough_out < rough_in < rough_out + estimate_messages_tokens_rough(anchors):
            skip_reason = "shrink"
            continue
        for anchor in anchors:
            anchor[_DB_PERSISTED_MARKER] = True
        if (
            index < len(compressed) and (request := request_behind_summary(compressed[index]))
            and (summary := split_user_originated_turn(compressed[index])[0])
        ):
            # Summary and request share the row that opens the transcript. A reply in front of it would lead with an
            # assistant row, which strict providers reject (#144167): put the reply between the two instead.
            stamp_data_use(summary, sorted(data_use_requirement([compressed[index]])))
            compressed[index:index + 1] = [summary, request]
            index += 1
        compressed[index:index] = anchors
        if cand_start > start and skip_reason:
            _log_skip_reason(skip_reason, session_id)
        return anchors
    _log_skip_reason(skip_reason, session_id)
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
    if not any(
        isinstance(messages[i], dict) and messages[i].get("tool_calls")
        for start, end in missing_runs for i in range(start, end)
    ):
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

    span_end = -1
    for i in range(len(original_messages) - 1, -1, -1):
        message = original_messages[i]
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if message.get("tool_calls") or is_compaction_summary_message(message):
            continue
        if _message_text(message).strip():
            span_end = i
            break
    if span_end < 0:
        return None

    span_start = _reply_turn_start_candidates(
        original_messages, span_end, is_compaction_summary_message, is_real_user=_is_real_user_message,
    )[0]
    reused_ids = _reused_tool_call_ids(original_messages)
    region_start, region_end = _latest_reply_region(
        original_messages, compressed, span_end, reused_ids=reused_ids, span_start=span_start,
    )
    reply_region = compressed[region_start:region_end]
    present = [
        any(_row_matches_original(m, original_messages[i], reused_ids=reused_ids) for m in reply_region)
        for i in range(span_start, span_end + 1)
    ]
    missing_runs: list[tuple[int, int]] = []
    pos = span_start
    while pos <= span_end:
        if present[pos - span_start]:
            pos += 1
            continue
        run_end = pos + 1
        while run_end <= span_end and not present[run_end - span_start]:
            run_end += 1
        if any(
            isinstance(original_messages[j], dict)
            and original_messages[j].get("role") == "assistant"
            and _message_text(original_messages[j]).strip()
            for j in range(pos, run_end)
        ):
            missing_runs.append((pos, run_end))
        pos = run_end
    if not missing_runs:
        return None

    # When only the handoff survived, reserve the follow-up before pricing old tool rounds.
    # Otherwise the user anchor can land between a replayed result and its closing answer.
    # An idle /compress ends on the reply itself: its request must be anchored first too, or it
    # lands after the answer.
    if (compressed and isinstance(compressed[-1], dict) and compressed[-1].get("role") == "user"
            and is_compaction_summary_message(compressed[-1])
            and (_is_real_user_message(original_messages[-1]) or span_end == len(original_messages) - 1)):
        _ensure_compressed_has_user_turn(original_messages, compressed)

    rough_in = estimate_messages_tokens_rough(original_messages)
    floor = _reply_replay_floor(
        original_messages, compressed, missing_runs, span_end, rough_in, agent=agent, system_message=system_message,
    )
    reinserted: list[dict] = []
    for run_start, run_end in reversed(missing_runs):
        if run_end <= floor:
            break
        added = _insert_missing_reply_slice(
            original_messages, compressed, max(run_start, floor), run_end,
            reused_ids=reused_ids, rough_in=rough_in, session_id=session_id, min_pos=region_start,
        )
        if added:
            reinserted = [*added, *reinserted]
    return reinserted or None


def _is_todo_snapshot_row(message: Any) -> bool:
    """A user row holding only a todo snapshot. Judged by content: the runtime flag is not stored, so a
    chat read back from the store carries the row without it."""
    from agent.compaction._scaffolding import _strip_stale_todo_snapshot, _todo_snapshot_is_only_content

    if not isinstance(message, dict) or message.get("role") != "user":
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
    from session_rules.turns import is_compaction_summary_message

    for message in reversed(original_messages):
        if _is_todo_snapshot_row(message):
            # Saved todo state a previous compaction put after the reply: it asks for nothing.
            continue
        if (
            not isinstance(message, dict) or message.get("role") != "assistant"
            or message.get("tool_calls") or is_compaction_summary_message(message)
        ):
            break
        if _message_text(message).strip():
            return "nothing_in_flight"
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
    seen: dict = {}
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant":
            for call_id in _tool_call_ids(message):
                seen[call_id] = seen.get(call_id, 0) + 1
    return frozenset(call_id for call_id, count in seen.items() if count > 1)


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
    ambiguous = False
    for follower in followers:
        follower_role, follower_text = follower.get("role"), _message_text(follower).strip()
        follower_rid = _durable_row_id(follower)
        follower_call_ids = _tool_call_ids(follower)
        if _row_ids(follower) & reused_ids:
            ambiguous = ambiguous or any(
                isinstance(m, dict) and _row_ids(m) & reused_ids for m in compressed[min_pos:]
            )
            continue
        follower_uid = message_uid_or_none(follower)  # an adopted parent has no row ids; its uids still name each row
        if follower_rid is not None or follower_uid is not None:
            for pos in range(len(compressed) - 1, min_pos - 1, -1):
                message = compressed[pos]
                if (
                    isinstance(message, dict)
                    and message.get("role") == follower_role
                    and (_durable_row_id(message) == follower_rid if follower_rid is not None
                         else message_uid_or_none(message) == follower_uid)
                    and (is_compaction_summary_message(follower) or _strip_context_summary_handoff_message(message) is not None)
                ):
                    return pos
        for pos in range(len(compressed) - 1, min_pos - 1, -1):
            message = compressed[pos]
            if not isinstance(message, dict) or message.get("role") != follower_role:
                continue
            message_rid = _durable_row_id(message)
            if follower_rid is not None and message_rid is not None and message_rid != follower_rid:
                continue
            if not is_compaction_summary_message(follower):
                unwrapped = _strip_context_summary_handoff_message(message)
                if unwrapped is None:
                    continue
                message = unwrapped
            # Tool rounds carry no visible text: a tool-call assistant has ``content None``
            # and tool results repeat ("ok", "{}"), so content equality binds to whichever
            # such row sits LAST (mid-turn compaction keeps the whole current tool chain).
            # The call ids are unique per round; match on those instead.
            message_call_ids = _tool_call_ids(message)
            if follower_call_ids or message_call_ids:
                if message_call_ids == follower_call_ids:
                    return pos
                continue
            if follower_role == "tool" and (_tool_result_id(follower) or _tool_result_id(message)):
                if _tool_result_id(message) == _tool_result_id(follower):
                    return pos
                continue
            if _same_visible_content(message, follower, follower_text):
                return pos
    if ambiguous:
        return None
    if (
        followers
        and any(_is_real_user_message(f) for f in followers)
        and len(compressed) > min_pos
        and _is_real_user_message(compressed[-1])
    ):
        return len(compressed) - 1
    return len(compressed)
