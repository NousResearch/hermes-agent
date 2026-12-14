"""What a compaction commit owes a just-delivered assistant reply: keep it live (#118900), and put no
continuation marker after it.

Sibling of ``agent/conversation_compression.py`` (the facade). The facade
late-imports this module at its call sites; this
module must never import the facade at module level (import cycle).
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Optional

from agent.model_metadata import estimate_messages_tokens_rough
from session_rules.turns import (
    MODEL_ONLY_DISPLAY_METADATA_KEY,
    _is_codex_interim,
    _strip_context_summary_handoff_message,
    coalesce_tool_call_id,
    drop_stale_api_content,
    is_compaction_summary_message,
    message_uid_or_none,
    record_absorbed_message,
    tool_call_id_variants,
    tool_result_id_variants,
)

logger = logging.getLogger(__name__)


def _durable_row_id(message: Any) -> Optional[int]:
    rid = message.get("_row_id") if isinstance(message, dict) else None
    return rid if isinstance(rid, int) and not isinstance(rid, bool) else None


def _row_ids(message: dict) -> frozenset:
    return _tool_call_ids(message) | frozenset(filter(None, (_tool_result_id(message),)))


def _latest_reply_region(
    original_messages: list, compressed: list, span_end: int, *, reused_ids: frozenset, span_start: int = 0,
) -> tuple[int, int]:
    """Bounds ``[start, end)`` in ``compressed`` where surviving rows of the latest reply may sit."""
    from agent.conversation_compression import _is_real_user_message, _message_text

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
    from agent.conversation_compression import _message_text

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
            if messages[i + 1].get("role") == "assistant" or msg.get("display_kind") == "hidden":
                break
            if _message_text(msg).strip():
                starts.insert(0, i)
    return starts


def _row_matches_original(candidate: Any, orig_row: dict, *, reused_ids: frozenset) -> bool:
    """True when ``candidate`` in ``compressed`` is a surviving twin of ``orig_row``."""
    from agent.conversation_compression import _message_text

    orig_role = orig_row.get("role")
    if not isinstance(candidate, dict) or candidate.get("role") != orig_role:
        return False
    if orig_row.get("display_kind") != "hidden" and candidate.get("display_kind") == "hidden":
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


def _log_skip_reason(reason: Optional[str], session_id: Optional[str], *, reply_uid: str = "none") -> None:
    sid = session_id or "none"
    if reason == "reused_ids":
        logger.warning(
            "Compression: engine folded away the just-delivered assistant reply and the surviving tool "
            "rounds reuse tool-call ids, so its slot cannot be located; not reinserting it "
            "(session=%s, reply=%s, neighbour=tool_call).", sid, reply_uid,
        )
    elif reason == "alternation":
        logger.warning(
            "Compression: engine folded away the just-delivered assistant reply and left a non-matching "
            "assistant row at its slot; not reinserting it to keep strict role alternation "
            "(session=%s, reply=%s).", sid, reply_uid,
        )
    elif reason == "shrink":
        logger.info(
            "Compression: not reinserting the just-delivered assistant reply; it would stop this "
            "compaction from shrinking the transcript (session=%s).", sid,
        )


def _insert_missing_reply_slice(
    original_messages: list, compressed: list, start: int, end: int, *,
    reused_ids: frozenset, rough_in: int, session_id: Optional[str], min_pos: int = 0,
    can_absorb: bool = False, older_end: Optional[int] = None,
) -> list[dict]:
    """Reinsert the earliest valid, shrink-safe suffix of ``original_messages[start:end]``."""
    from agent.context_compressor import _DB_PERSISTED_MARKER, _fresh_compaction_message_copy
    from agent.conversation_compression import _message_text

    reply_row = original_messages[end - 1]
    reply_uid = message_uid_or_none(reply_row) or "none"
    index = _reply_insertion_index(original_messages[end:], compressed, reused_ids=reused_ids, min_pos=min_pos)
    if index is None:
        _log_skip_reason("reused_ids", session_id, reply_uid=reply_uid)
        return []
    compressed_has_reused = bool(reused_ids) and any(
        isinstance(m, dict) and _row_ids(m) & reused_ids for m in compressed
    )
    cand_starts = [
        i for i in range(start, end)
        if isinstance(original_messages[i], dict)
        and original_messages[i].get("role") == "assistant"
        and original_messages[i].get("display_kind") != "hidden"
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
        if _reply_would_block_shrinking(rough_in, compressed, anchors):
            skip_reason = "shrink"
            continue
        for anchor in anchors:
            anchor[_DB_PERSISTED_MARKER] = True
        compressed[index:index] = anchors
        if cand_start > start and skip_reason:
            _log_skip_reason(skip_reason, session_id, reply_uid=reply_uid)
        return anchors
    if (
        can_absorb
        and skip_reason == "alternation"
        and _absorb_into_assistant_neighbour(
            original_messages, compressed, index, end - 1, _message_text(reply_row).strip(),
            rough_in=rough_in, older_end=older_end if older_end is not None else end - 1,
            session_id=session_id,
        )
    ):
        return []
    _log_skip_reason(skip_reason, session_id, reply_uid=reply_uid)
    return []


def _ensure_compressed_keeps_last_assistant_reply(
    original_messages: list, compressed: list, *, session_id: Optional[str] = None,
) -> Optional[list[dict]]:
    """Keep all visible rows of the latest delivered assistant reply live across compaction (#118900, #166356).

    Covers both single-row replies and multi-row replies (``[assistant text A + tool_call][tool]...[assistant text B]``)
    so an engine folding away earlier visible rows of the just-delivered turn cannot silently drop them from the
    active set. Runs FIRST at the commit boundary, enforces strict role alternation, atomic tool groups, and the
    commit-site shrink guard (falling back to a later visible suffix when the full turn would prevent shrinking).
    When the only slot for the final reply sits adjacent to an older assistant reply kept by the engine, the row is
    never added as a peer (strict alternation beats recovery) and its delivered text is merged into that older row
    instead (``_absorb_into_assistant_neighbour``, #144546).

    Returns the list of exact dicts placed into ``compressed`` (the caller names them as carried rows at commit),
    or ``None`` when nothing was reinserted.
    """
    from agent.conversation_compression import _is_real_user_message, _message_text

    span_end = -1
    for i in range(len(original_messages) - 1, -1, -1):
        message = original_messages[i]
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        # A muted diagnostic can persist nonempty assistant text that nobody was shown.
        if message.get("display_kind") == "hidden":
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
            and original_messages[j].get("display_kind") != "hidden"
            and _message_text(original_messages[j]).strip()
            for j in range(pos, run_end)
        ):
            missing_runs.append((pos, run_end))
        pos = run_end
    if not missing_runs:
        return None

    rough_in = estimate_messages_tokens_rough(original_messages)
    reinserted: list[dict] = []
    for run_start, run_end in reversed(missing_runs):
        added = _insert_missing_reply_slice(
            original_messages, compressed, run_start, run_end,
            reused_ids=reused_ids, rough_in=rough_in, session_id=session_id, min_pos=region_start,
            can_absorb=(run_end - 1 == span_end), older_end=span_start,
        )
        if added:
            reinserted = [*added, *reinserted]
    return reinserted or None


def _absorb_into_assistant_neighbour(
    original_messages: list, compressed: list, index: int, reply_pos: int, reply_text: str,
    *, rough_in: int, older_end: int, session_id: Optional[str] = None,
) -> bool:
    """Carry the delivered reply INSIDE the assistant row that took its slot (#144546).

    The slot cannot hold the reply as a peer row: an assistant neighbour would make the compacted
    transcript assistant;assistant, and strict alternation is the invariant every provider path
    relies on. Dropping the reply instead loses text the user has already read, so the ONE row that
    can safely absorb it does: an OLDER reply the engine kept, sitting just before the slot, with
    the delivered text appended (the reply is the newest visible assistant row of the original
    transcript, so it belongs after that row). Row count, role shapes and chronology are unchanged.

    The neighbour must be an older reply in fact, not just by role: its visible text has to match an
    assistant row that precedes the reply in ``original_messages``. That is what keeps the compaction
    handoff row (the engine's summary standing in for the whole folded region) and any engine-invented
    text out of this path — folding a reply into the summary would rewrite the handoff itself.

    Not mergeable, and logged as before: a tool-call neighbour (that row owns an atomic call group,
    and it can sit on either side of the slot), a compaction summary row, a hidden diagnostic row,
    and an assistant neighbour on the FOLLOWING side (nothing after the slot is older than the reply).
    The no-growth pre-check applies here too, charged what the merge adds to that row: a compaction
    that stops shrinking is refused at the commit site.

    The merge lands on a copy that replaces the neighbour in ``compressed``: an engine's kept row can be
    the live original, which must stay as stored if this compaction is refused later. The copy is
    ``model_only`` for display, as micro-compaction's user-turn join is: both source rows stay in
    display history, so showing the join too would paint the reply twice.

    Returns True when an assistant row holds the slot (absorbed, or skipped for a reason logged
    here), False when the slot is free of assistant neighbours.
    """
    pos = next(
        (
            candidate
            for candidate in (index - 1, index)
            if 0 <= candidate < len(compressed)
            and isinstance(compressed[candidate], dict)
            and compressed[candidate].get("role") == "assistant"
        ),
        None,
    )
    if pos is None:
        return False
    neighbour = compressed[pos]
    reply_row = original_messages[reply_pos]
    reply_uid = message_uid_or_none(reply_row) or "none"
    kind = _neighbour_kind(neighbour, pos != index - 1, original_messages[:older_end])
    if kind:
        logger.warning(
            "Compression: engine folded away the just-delivered assistant reply and left a non-matching "
            "assistant row at its slot; not reinserting it to keep strict role alternation "
            "(session=%s, reply=%s, neighbour=%s).",
            session_id or "none", reply_uid, kind,
        )
        return True
    merged = dict(neighbour)
    if not _append_text_to_row(merged, reply_text):
        logger.warning(
            "Compression: engine folded away the just-delivered assistant reply and the assistant row at "
            "its slot carries no visible text to merge into; not reinserting it "
            "(session=%s, reply=%s, neighbour=empty).",
            session_id or "none", reply_uid,
        )
        return True
    drop_stale_api_content(merged)
    merged["display_metadata"] = {**(merged.get("display_metadata") or {}), MODEL_ONLY_DISPLAY_METADATA_KEY: True}
    if _reply_would_block_shrinking(rough_in, compressed, [merged], replaced=neighbour):
        logger.info(
            "Compression: not carrying the just-delivered assistant reply into the compacted transcript; "
            "it would stop this compaction from shrinking it (session=%s).", session_id or "none",
        )
        return True
    record_absorbed_message(merged, reply_row)
    compressed[pos] = merged
    logger.info(
        "Compression: engine folded away the just-delivered assistant reply; merged it into the assistant "
        "row at its slot instead of adding a peer (session=%s, reply=%s).", session_id or "none", reply_uid,
    )
    return True


def _neighbour_kind(neighbour: dict, following: bool, older_messages: list) -> Optional[str]:
    """Name an unmergeable neighbour without changing its provider-owned replay state."""
    from agent.conversation_compression import _message_text

    if following:
        return "following"
    if neighbour.get("tool_calls"):
        return "tool_call"
    if is_compaction_summary_message(neighbour):
        return "summary"
    if _is_codex_interim(neighbour):
        return "codex"
    if neighbour.get("display_kind") == "hidden":
        return "hidden"
    older_reply_texts = {
        _message_text(message).strip()
        for message in older_messages
        if isinstance(message, dict)
        and message.get("role") == "assistant"
        and not message.get("tool_calls")
        and message.get("display_kind") != "hidden"
    }
    text = _message_text(neighbour).strip()
    if text not in older_reply_texts:
        return "paraphrase" if text else "empty"
    return None


def _append_text_to_row(row: dict, text: str) -> bool:
    """Append ``text`` to ``row``'s visible content, preserving its shape.

    Parts-list content stays a parts list (the engine's own rendering survives); a plain string
    gains a blank-line-separated block. Returns False — the caller logs and keeps the old skip —
    when the row carries nothing visible to merge into, so an unexpected content shape is never
    overwritten.
    """
    content = row.get("content")
    if isinstance(content, str) and content.strip():
        row["content"] = f"{content.rstrip()}\n\n{text}"
        return True
    if isinstance(content, list) and content:
        row["content"] = [*content, {"type": "text", "text": text}]
        return True
    return False


def _reply_would_block_shrinking(
    rough_in: int, compressed: list, anchors: list[dict], *, replaced: Optional[dict] = None,
) -> bool:
    """True when carrying the reply would stop this compaction from shrinking the transcript.

    Measured with the same rough estimate as the commit-site no-growth guard and mirroring its
    comparison (it refuses only on ``>``, so exact break-even is still accepted). The estimate is a
    per-row sum, so the reply's cost is added to the candidate rather than re-estimating the whole
    transcript; a merge passes the row its replacement swaps out, so only the growth of that row counts.
    """
    rough_out = estimate_messages_tokens_rough(compressed)
    added = estimate_messages_tokens_rough(anchors) - estimate_messages_tokens_rough([replaced] if replaced else [])
    return rough_out < rough_in < rough_out + added


def _is_todo_snapshot_row(message: Any) -> bool:
    """A user row holding only a todo snapshot. Judged by content: the runtime flag is not stored, so a
    chat read back from the store carries the row without it."""
    from agent.conversation_compression_scaffolding import _strip_stale_todo_snapshot, _todo_snapshot_is_only_content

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
    from agent.context_compressor import COMPRESSION_CONTINUATION_USER_CONTENT
    from agent.conversation_compression import _message_text
    from agent.message_metadata import append_message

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
    from agent.conversation_compression import _message_text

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
    from agent.conversation_compression import _is_real_user_message, _message_text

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
        if follower_rid is not None:
            for pos in range(len(compressed) - 1, min_pos - 1, -1):
                message = compressed[pos]
                if (
                    isinstance(message, dict)
                    and message.get("role") == follower_role
                    and _durable_row_id(message) == follower_rid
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
