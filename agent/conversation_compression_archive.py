"""Exact held-row coverage for an in-place archive.

A watermark cap archives every active row up to the newest id the caller held.
That deletes a gap below that id, and a trailing unpersisted turn makes the cap
fall back to the lease watermark. When the caller can name the rows the
compressor actually held, the commit archives those and clones the rest.
"""

from __future__ import annotations

import contextlib
import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from persistence.conversation.messages import HeldCoverage, HeldMessage, NewMessage, Watermark, stamp_live
from persistence.core.identity import MessageId, SessionId
from session_rules.turns import MERGED_DURABLE_ROWS, OWN_ROW, RETIRED_DURABLE_ROWS, RETIRED_ROW, UNNAMED_DURABLE_ROWS


ABSORBED_ROW_IDS = "_absorbed_row_ids"
# (model-facing text, transcript text): set by gateway replay and on the turn's staged user dict.
GATEWAY_TIMESTAMP_RENDERING = "_gateway_timestamp_rendering"


def compaction_storage_message(message: dict[str, Any]) -> dict[str, Any]:
    """Project the gateway's explicitly rendered view back to transcript text."""
    rendering = message.get(GATEWAY_TIMESTAMP_RENDERING)
    if rendering is None:
        return message
    rendered, original = rendering
    content = message.get("content")
    stored = message.copy()
    stored.pop(GATEWAY_TIMESTAMP_RENDERING)
    if isinstance(content, str) and content.count(rendered) == 1:
        stored["content"] = content.replace(rendered, original, 1)
        # A folded handoff can suppress re-rendering when the row is replayed.
        if content != rendered and not stored.get("api_content"):
            stored["api_content"] = content
    return stored


def _positive_id(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def held_message(message: dict[str, Any]) -> HeldMessage:
    """One live message dict as the held record the store compares against its row.

    Reads what the store's held compare and coverage proof read off the dict, the repair's markers
    included: a missing or blank role is ``unknown``, ``tool_calls`` given as JSON text is decoded
    (undecodable text is empty), and a key of the wrong type is left unset.
    """
    from agent.context_compressor import _DB_PERSISTED_MARKER

    message = compaction_storage_message(message)
    role, tool_call_id = message.get("role"), message.get("tool_call_id")
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, str):
        try:
            tool_calls = json.loads(tool_calls)
        except (ValueError, RecursionError):
            tool_calls = []
    timestamp, row_id = message.get("timestamp"), _positive_id(message.get("_row_id"))
    snapshot, uid = message.get("_db_row_snapshot"), message.get("message_uid")
    absorbed = message.get(ABSORBED_ROW_IDS)
    merged, retired = message.get(MERGED_DURABLE_ROWS), message.get(RETIRED_DURABLE_ROWS)
    call_ids = message.get("tool_call_ids")
    return HeldMessage(
        role=role if isinstance(role, str) and role else "unknown", content=message.get("content"),
        tool_call_id=tool_call_id if isinstance(tool_call_id, str) else None,
        tool_calls=tuple(tool_calls) if isinstance(tool_calls, (list, tuple)) else (),
        timestamp=float(timestamp) if isinstance(timestamp, float) else (
            timestamp if type(timestamp) is int else None),
        row_id=None if row_id is None else MessageId(int(row_id)),
        persisted=bool(message.get(_DB_PERSISTED_MARKER)),
        db_row_snapshot=snapshot if isinstance(snapshot, str) else None,
        message_uid=uid if isinstance(uid, str) and uid else None,
        absorbed_row_ids=tuple(
            MessageId(int(i)) for i in (absorbed if isinstance(absorbed, (list, tuple)) else ())
            if _positive_id(i) is not None),
        merged_durable_rows=merged if type(merged) is int and merged > 0 else 0,
        retired_durable_rows=tuple(
            held_message(row) for row in (retired if isinstance(retired, (list, tuple)) else ()) if isinstance(row, dict)),
        tool_call_ids=tuple(call_ids) if isinstance(call_ids, (list, tuple)) else (),
        own_row=bool(message.get(OWN_ROW)), retired_row=bool(message.get(RETIRED_ROW)))


@contextlib.contextmanager
def post_commit_annotations():
    """Only guard live row annotations, never the write. The transcript is already durable:
    let the caller mark it persisted for the next flush and adopt the child on rotation."""
    try:
        yield
    except Exception:
        logging.getLogger(__name__).warning("Compaction committed but row annotation failed", exc_info=True)


def commit_compaction(
    session_db: Any, persistence: Any, session_id: str, compacted_messages: list[dict[str, Any]], **kwargs: Any,
) -> None:
    """``archive_and_compact(session_id, compacted_messages, **kwargs)``: ``MessageRepository.compact`` on the
    storage interface handle *persistence*, which stamps each dict with the row state the commit gave it as
    the store's own writer does, else the method of *session_db*, a client of the file's owner. Held dicts
    become held records; a ``None`` ``covered_ids`` keeps the watermark path."""
    # A replay notice has no original to rewind or copy. The surviving partial
    # batch regenerates its notice on the next read. Keep the caller's view intact.
    def projected(m):
        return isinstance(m, dict) and m.get("_projected_orphan")

    if any(map(projected, compacted_messages)):
        start = max(0, len(compacted_messages) - kwargs.get("tail_count", 0))
        kwargs["tail_count"] = kwargs.get("tail_count", 0) - sum(
            bool(projected(m)) for m in compacted_messages[start:])
        compacted_messages = [m for m in compacted_messages if not projected(m)]
    for key in ("held_for_cas", "carried_messages"):
        if kwargs.get(key):
            kwargs[key] = [m for m in kwargs[key] if not projected(m)]
    # Transcript-only writes must still bind to adapters predating the prompt keyword.
    system_prompt = kwargs.pop("system_prompt", None)
    prompt = {} if system_prompt is None else {"system_prompt": system_prompt}
    if persistence is None:
        session_db.archive_and_compact(session_id, compacted_messages, **kwargs, **prompt)
        return

    def held(key: str) -> Optional[tuple[HeldMessage, ...]]:
        messages = kwargs.get(key)
        return None if messages is None else tuple(held_message(m) for m in messages if isinstance(m, dict))

    watermark, covered_ids = kwargs.get("watermark"), kwargs.get("covered_ids")
    result = persistence.messages.compact(
        SessionId(session_id), [NewMessage.from_live(compaction_storage_message(m)) for m in compacted_messages],
        watermark=None if watermark is None else Watermark(MessageId(int(watermark)) if watermark else None),
        carried_tail_count=kwargs.get("tail_count", 0), lock_holder=kwargs.get("lock_holder"),
        model_config_patch=kwargs.get("model_config_patch"), carried=held("carried_messages") or (),
        coverage=None if covered_ids is None else HeldCoverage(
            covered_ids=tuple(MessageId(int(i)) for i in covered_ids), unresolved=held("unresolved_held") or ()),
        held_for_cas=held("held_for_cas"), **prompt)
    with post_commit_annotations():
        stamp_live(compacted_messages, result)


def held_archive_coverage(
    messages: Sequence[Any], verbatim_tail: Optional[Sequence[Any]] = None,
) -> tuple[list[int], list[dict[str, Any]]]:
    """``(covered ids, unresolved dicts)`` from the history the compressor was handed.

    A positive ``_row_id`` is covered, including ids a repair merged into that dict.
    A dict with no id is unresolved: the commit matches one durable row, and a
    marker-less miss is an unpersisted turn rather than a reason to archive the
    lease watermark.
    """
    covered: list[int] = []
    unresolved: list[dict[str, Any]] = []
    for batch in (messages or (), verbatim_tail or ()):
        for message in batch:
            # Replay-only notices skip the append scan but have no durable row to claim.
            if not isinstance(message, dict) or message.get("_projected_orphan"):
                continue
            row_id = _positive_id(message.get("_row_id"))
            if row_id is None:
                unresolved.append(message)
            else:
                covered.append(row_id)
            for absorbed in message.get(ABSORBED_ROW_IDS) or ():
                absorbed_id = _positive_id(absorbed)
                if absorbed_id is not None:
                    covered.append(absorbed_id)
    return list(dict.fromkeys(covered)), unresolved


def newest_exact_held_id(
    messages: Sequence[Any], verbatim_tail: Optional[Sequence[Any]] = None,
) -> Optional[int]:
    """Newest held id that still names the row the compressor saw.

    A head row counts only while it still carries the persist marker. A ``here N``
    tail is marker-swept copies; its id counts when the copy kept one.
    """
    from agent.context_compressor import _DB_PERSISTED_MARKER

    exact: list[int] = []
    for message in messages or ():
        if not isinstance(message, dict) or not message.get(_DB_PERSISTED_MARKER):
            continue
        row_id = _positive_id(message.get("_row_id"))
        if row_id is not None:
            exact.append(row_id)
    for message in verbatim_tail or ():
        if isinstance(message, dict):
            row_id = _positive_id(message.get("_row_id"))
            if row_id is not None:
                exact.append(row_id)
    return max(exact) if exact else None


def coverage_for_commit(
    session_db: Any, session_id: str, messages: Sequence[Any],
    verbatim_tail: Optional[Sequence[Any]] = None, *, persistence: Any = None,
) -> tuple[Optional[list[int]], Optional[list[dict[str, Any]]]]:
    """Coverage to pass into ``archive_and_compact``, or ``(None, None)`` to keep the watermark.

    ``None`` when the newest exact held row is already inactive (another compaction
    won: archiving only the held ids would clone the winner), when nothing held
    is a durable row, or when a held dict counts more rows than it can name: naming
    the rest would clone those behind the running turn. A trailing unpersisted turn
    does not take this branch: the rows above it stay unnamed and are cloned.
    The rows a dict names in ``RETIRED_DURABLE_ROWS`` join the unresolved set, so a
    dropped row does not throw away the coverage of everything else: the watermark
    would also archive rows another surface appended that the compressor never saw.
    ``persistence`` is the storage interface handle the liveness read goes through when the store has one.
    """
    from agent.context_compressor import _DB_PERSISTED_MARKER

    newest = newest_exact_held_id(messages, verbatim_tail)
    if persistence is not None:
        if newest is not None and persistence.messages.message_role(session_id, MessageId(newest)) is None:
            return None, None
    else:
        role_of = getattr(session_db, "get_message_role", None)
        if newest is not None and callable(role_of) and role_of(session_id, newest) is None:
            return None, None
    covered, unresolved = held_archive_coverage(messages, verbatim_tail)
    retired: list[dict[str, Any]] = []
    for message in unresolved:
        named = [row for row in message.get(RETIRED_DURABLE_ROWS) or () if isinstance(row, dict)]
        if int(message.get(UNNAMED_DURABLE_ROWS) or 0) > sum(1 for row in named if not row.get(OWN_ROW)):
            return None, None
        retired.extend({**row, _DB_PERSISTED_MARKER: True, RETIRED_ROW: True} for row in named)
    unresolved = [*unresolved, *retired]
    marked = [
        message for message in unresolved
        if isinstance(message, dict) and message.get(_DB_PERSISTED_MARKER)
    ]
    if not covered and not marked:
        return None, None
    return covered, unresolved


def supports_rotation_exclusions(session_db: Any) -> bool:
    """True when *session_db* accepts ``excluded_tail_ids`` / ``excluded_tail_uids`` on rotation publish."""
    from agent.runtime_session_store import RuntimeSessionStore
    return not isinstance(session_db, RuntimeSessionStore) or session_db.publish_excluded_tail_ids


def stamp_unflushed_uids(messages: Sequence[Any]) -> tuple[str, ...]:
    """Stamp a durable ``message_uid`` onto every unflushed dict in *messages* before the pre-publish
    flush runs, returning their sorted UIDs for ``excluded_tail_uids``."""
    from session_rules.turns import stamp_message_uid

    uids: list[str] = []
    for msg in messages or ():
        if isinstance(msg, dict) and not msg.get("_projected_orphan") and msg.get("_row_id") is None:
            uids.append(stamp_message_uid(msg))
    return tuple(sorted(set(uids)))


def prepare_rotation_tail(messages: Sequence[Any], active_watermark_fn: Any, session_db: Any) -> tuple[bool, tuple[str, ...], Optional[int]]:
    """Pre-flush setup: stamp unflushed UIDs on new owners, or read legacy ceiling on older owners."""
    import contextlib

    supports = supports_rotation_exclusions(session_db)
    if supports:
        return True, stamp_unflushed_uids(messages), None
    ceiling = None
    with contextlib.suppress(Exception):
        ceiling = active_watermark_fn()
    return False, (), ceiling


def rotation_tail_terms(
    messages: Sequence[Any], compressed: Sequence[Any], *, watermark: Optional[int],
    pre_flush_ceiling: Optional[int], excluded_tail_uids: Sequence[str] = (),
    supports_exclusions: Optional[bool] = None, session_db: Any = None,
) -> dict[str, Any]:
    """Tail-cloning kwargs for ``publish_compression_child``: unbounded concurrent-tail cloning with
    exact own-row ``excluded_tail_ids`` and pre-minted ``excluded_tail_uids`` whenever the owner
    supports exclusions (so unacknowledged flushes — including persist-override and summarized rows —
    are never duplicated without stranding competing appends), else the legacy pre-flush ceiling."""
    if supports_exclusions is None:
        supports_exclusions = supports_rotation_exclusions(session_db)
    if supports_exclusions:
        covered, _ = held_archive_coverage(messages, compressed)
        own = () if watermark is None else tuple(sorted(i for i in covered if i > watermark))
        uids = tuple(sorted({str(u) for u in excluded_tail_uids if u}))
        return {
            "watermark": watermark,
            "watermark_ceiling": None,
            "excluded_tail_ids": own,
            **({"excluded_tail_uids": uids} if uids else {}),
        }
    return {
        "watermark": watermark if pre_flush_ceiling is not None else None,
        "watermark_ceiling": pre_flush_ceiling,
    }
