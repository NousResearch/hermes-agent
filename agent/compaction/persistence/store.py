"""Compaction persistence: durable store reads, archive rows, checkpoint gate and held watermarks.

One module that no release or canary shipped, so a process that outlived ``hermes update`` never gets
a stale copy of it through an old path's shim. Importing it loads only the standard library: every
first-party dependency is imported inside the function that uses it.

Every read and write goes through the storage interface handle (``store`` / ``persistence``) when the session store
has one, else through ``session_db``, a client of the file's owner (a managed worker's, the classic CLI's).
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import json
import logging
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from persistence.conversation.messages import HeldMessage

# Log-record parity with the origin module.
logger = logging.getLogger("agent.compaction.conversation_compression")

_Message = dict[str, Any]  # a message, or a store row, as the loaders hand it out

UNREAD_ROWS_BLOCK = "unread_rows"  # why a turn with ``_compaction_put_off`` does not compact
ABSORBED_ROW_IDS = "_absorbed_row_ids"


def _positive_id(value: object) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


# --- durable cooldown snapshot and rollback -------------------------------------------------------


def _durable_binding(compressor: Any) -> tuple[Any, Any, Any]:
    """``(session store, writer handle, session id)`` the compressor is bound to, read off the instance, never a
    class default; ``(None, None, None)`` for an unbound one, which has no durable row to mutate or restore."""
    from agent.agent_init_session import writer_interface
    values = vars(compressor)
    session_db, session_id = values.get("_session_db"), values.get("_session_id")
    if session_db is None or not session_id:
        return None, None, None
    return session_db, writer_interface(values.get("_persistence"), session_db), session_id


def _restore_cooldown_row(session_db: Any, store: Any, session_id: str, state: Optional[_Message]) -> None:
    """Put back the exact raw row; the store verifies the read-back and failures propagate."""
    from agent.compaction.protocols import CooldownRowRestorer, class_provides
    if state is not None and store is not None:
        from persistence.conversation.messages import CooldownSnapshot
        store.messages.restore_compression_cooldown(
            session_id, CooldownSnapshot(state["session_exists"], state["cooldown_until"], state["error"]))
    elif state is not None and class_provides(session_db, CooldownRowRestorer):
        type(session_db).restore_compression_failure_cooldown_row(session_db, session_id, copy.deepcopy(state))
    else:
        raise RuntimeError("exact compression cooldown rollback API is unavailable")


def _rollback_durable_cooldown(
    compressor: Any, snapshot: _Message, authoritative: Optional[bool], durable_state: Optional[_Message]
) -> None:
    """Recreate/clear the durable cooldown row from the attempt snapshot.
    Authoritative captures restore the exact raw row; otherwise deadline/error are re-derived best-effort."""
    session_db, store, session_id = _durable_binding(compressor)
    if session_db is None:
        return
    if authoritative is True:
        _restore_cooldown_row(session_db, store, session_id, durable_state)
        return
    from agent.compaction.conversation_compression import _swallow
    from agent.compaction.protocols import CooldownClearer, CooldownRecorder, class_provides
    with _swallow('compression cooldown persistence rollback failed', exc_info=True):
        remaining = float(snapshot["_summary_failure_cooldown_until"] or 0.0) - time.monotonic()
        until, error = time.time() + remaining, snapshot.get("_last_summary_error")
        if remaining > 0:
            if store is not None:
                store.messages.record_compression_cooldown(session_id, until, error)
            elif class_provides(session_db, CooldownRecorder):
                type(session_db).record_compression_failure_cooldown(session_db, session_id, until, error)
        elif store is not None:
            store.messages.clear_compression_cooldown(session_id)
        elif class_provides(session_db, CooldownClearer):
            type(session_db).clear_compression_failure_cooldown(session_db, session_id)


def _read_cooldown_row(session_db: Any, store: Any, session_id: str) -> Optional[_Message]:
    """The raw persisted row (the active getter filters expired ones), or None when the store cannot read it."""
    from agent.compaction.protocols import CooldownRowReader, class_provides
    if store is not None:
        raw = store.messages.read_compression_cooldown_snapshot(session_id)
        return {"session_exists": raw.present, "cooldown_until": raw.until, "error": raw.error}
    if not class_provides(session_db, CooldownRowReader):
        return None
    row = type(session_db).get_compression_failure_cooldown_row(session_db, session_id)
    if not isinstance(row, dict):
        raise TypeError("raw compression cooldown snapshot must be a mapping")
    return row


def _capture_authoritative_cooldown_under_lease(
    compressor: Any, attempt_snapshot: _Message
) -> tuple[Optional[bool], Optional[_Message]]:
    """Refresh and snapshot built-in durable cooldown state under the lease.
    Third-party compressors are not invoked: plugin code must not run under the lease. Returns ``False`` on
    durable read failure (rollback must not mistake unknown state for an empty row) and ``None`` when the
    legacy API is absent."""
    try:
        from agent.compaction.context_compressor import ContextCompressor
        if not isinstance(compressor, ContextCompressor):
            return None, None
        session_db, store, session_id = _durable_binding(compressor)
        if session_db is None:
            return None, None
        durable_state = _read_cooldown_row(session_db, store, session_id)
        if durable_state is None:
            return False, None
        ContextCompressor.get_active_compression_failure_cooldown(compressor, refresh=True)
    except Exception as exc:
        logger.debug("authoritative compression cooldown capture failed: %s", exc)
        return False, None
    authoritative = compressor._last_cooldown_refresh_was_authoritative
    if authoritative is not True:
        return authoritative, None
    from agent.compaction.attempt import _COMPRESSOR_COOLDOWN_STATE_FIELDS
    values = vars(compressor)
    attempt_snapshot.update(
        {name: copy.deepcopy(values[name]) for name in _COMPRESSOR_COOLDOWN_STATE_FIELDS if name in values})
    return True, copy.deepcopy(durable_state)


# --- unseen rows and committed history ------------------------------------------------------------


def _row_key(message: _Message) -> str:
    """What the commit matches a row without a name by (``retired_row_payload``), as a comparable value."""
    from session_rules.turns import retired_row_payload
    payload = retired_row_payload(message)
    return json.dumps({**payload, "content": payload["content"] or None}, sort_keys=True, default=str)


@dataclass(frozen=True, slots=True)
class _HeldClaim:
    """The stored rows one held dict stands for."""

    named: set[int]  # by id or ``message_uid``, folded rows included
    alike: Counter[str]  # by loaded fields only (``_row_key``), as the commit matches them
    own_row: Optional[int]
    certain: bool  # False when the dict stands for a row nothing identifies


def _held_claim(m: _Message, rows: dict[int, _Message], by_uid: dict[str, int]) -> _HeldClaim:
    from session_rules.turns import (
        ABSORBED_MESSAGE_UIDS, MERGED_DURABLE_ROWS, OWN_ROW, RETIRED_DURABLE_ROWS, UNNAMED_DURABLE_ROWS, uid_list,
    )
    own = m["_row_id"] if m.get("_row_id") in rows else by_uid.get(m.get("message_uid", ""))
    folded = {r for r in m.get(ABSORBED_ROW_IDS) or () if r in rows}
    folded |= {by_uid[uid] for uid in uid_list(m.get(ABSORBED_MESSAGE_UIDS)) if uid in by_uid}
    retired = [r for r in m.get(RETIRED_DURABLE_ROWS) or () if isinstance(r, dict)]
    dropped = [r for r in retired if not r.get(OWN_ROW)]
    alike = Counter(map(_row_key, dropped)) - Counter(_row_key(rows[r]) for r in folded)
    if own is None and not (m.get("_row_id") or m.get("message_uid")):  # else its own row is gone
        alike[_row_key(next((r for r in retired if r.get(OWN_ROW)), m))] += 1
    merged = int(m.get(MERGED_DURABLE_ROWS) or 1) - 1
    certain = (merged <= sum(rows[r].get("role") == "user" for r in folded)
               and int(m.get(UNNAMED_DURABLE_ROWS) or 0) <= len(dropped))
    return _HeldClaim(folded if own is None else {own, *folded}, alike, own, certain)


def _name_held_rows(messages: list, rows: dict[int, _Message], saved_row: int) -> tuple[set[int], bool]:
    """``(ids of ``rows`` the held list stands for, certain)``. Not ``certain`` when a dict stands for a row nothing
    identifies, or when more rows look alike than the list holds: one of them may be another writer's."""
    by_uid = {row["message_uid"]: row_id for row_id, row in rows.items() if row.get("message_uid")}
    claims = [_held_claim(m, rows, by_uid) for m in messages if isinstance(m, dict) and not m.get("_projected_orphan")]
    if all(claim.own_row in (None, saved_row) for claim in claims):
        return set(rows), True  # a client-managed history without row names: covered, as ever
    held = {saved_row}.union(*(claim.named for claim in claims))
    certain = all(claim.certain for claim in claims)
    alike: dict[str, list[int]] = {}
    for row_id, row in rows.items():
        alike.setdefault(_row_key(row), []).append(row_id)
    wanted: Counter[str] = Counter()
    for claim in claims:
        wanted.update(claim.alike)
    for key, count in wanted.items():
        unnamed = [r for r in alike.get(key, ()) if r not in held]
        if key not in alike or len(unnamed) > count:
            certain = False
        else:
            held.update(unnamed)
    return held, certain


def _cover_unseen_rows(agent: Any, lease: Any, messages: list) -> bool:
    """Whether this pass may commit: keep rows another writer added between this turn's history load and the
    early save of its input (a mirrored cron delivery), which the held list does not have.

    Such a row sits below the saved input, so no watermark separates the two. The in-place commit takes the
    exact ids it covers (``lease.covered_ids``) and re-appends every other row. False when a row's owner cannot
    be told: compaction is put off for the whole turn, because its later passes run after the turn-start mark
    is gone. The next turn loads the row with its history."""
    saved_sid, saved_row = vars(agent).get("_input_saved_for_compaction") or (None, None)
    if saved_sid is None or saved_sid != lease.sid or lease.db is None:
        return True
    try:
        rows = (_read_conversation(lease.store, lease.sid, include_row_ids=True) if lease.store is not None
                else lease.db.get_messages_as_conversation(lease.sid, include_row_ids=True))
    except Exception as exc:  # health: allow BLE001 -- unread rows are never archived; the caller releases the lease
        logger.warning("compression skipped: rows of session=%s could not be read (%s)", lease.sid, exc)
        return _put_compaction_off(agent)
    ids = {rid: m for m in rows if isinstance(rid := m.get("_row_id"), int)}
    if not isinstance(saved_row, int) or saved_row not in ids:
        return True  # an earlier in-place pass replaced it, and that commit already kept such rows
    known = {row_id: m for row_id, m in ids.items() if row_id <= saved_row}
    held, certain = _name_held_rows(messages, known, saved_row)
    if max(known.keys() - {saved_row}, default=saved_row) in held:
        return True  # nothing landed right before the save
    if not certain:
        logger.info("compression deferred: session=%s has rows this turn may not have read", lease.sid)
        return _put_compaction_off(agent)
    lease.covered_ids = sorted(held)
    return True


def _put_compaction_off(agent: Any) -> bool:
    """No automatic compaction for the rest of this turn (``_bind_turn_identity`` lifts it). Always False."""
    agent._compaction_put_off = True
    agent._compression_blocked_transient = UNREAD_ROWS_BLOCK
    return False


def _active_watermark(store: Any, session_db: Any, session_id: str) -> int:
    """MAX(id) of the session's active rows (0 when none)."""
    if store is not None:
        return int(store.messages.active_watermark(session_id).last_active or 0)
    return session_db.get_active_message_watermark(session_id)


def _read_conversation(store: Any, session_id: str, *, include_row_ids: bool = False) -> list[_Message]:
    """The session's active conversation as message dicts, read through the writer handle ``store``."""
    from persistence.conversation.messages import ConversationRequest
    return [message.as_openai_message() for message in store.messages.read_conversation(
        session_id, ConversationRequest(include_row_ids=include_row_ids))]


def _row_is_live(session_db: Any, persistence: Any, session_id: str, row_id: int) -> bool:
    if persistence is None:
        return session_db.get_message_role(session_id, row_id) is not None
    from persistence.core.identity import MessageId
    return persistence.messages.message_role(session_id, MessageId(row_id)) is not None


def forget_replaced_usage(agent: Any) -> None:
    """The provider's last token counts describe a history the model no longer gets: estimate until the next reply.
    The usage anchor's structural check would fail closed anyway; its base snapshot is dropped explicitly."""
    from agent.compaction.context_accounting import set_usage_anchor
    compressor = agent.context_compressor
    compressor.last_prompt_tokens = -1
    compressor.last_completion_tokens = 0
    compressor.awaiting_real_usage_after_compression = True
    set_usage_anchor(agent, None)


def _replay_prefix(prefix: list, messages: list, summaries: set) -> list:
    """Drop observed chatter the gateway moved into the turn's own block, unless the row now holds a summary (*summaries*)."""
    from session_rules.turns import MESSAGE_UID
    kept = summaries | {m[MESSAGE_UID] for m in messages if m.get(MESSAGE_UID)}
    return [m for m in prefix if not m.get("observed") or m.get(MESSAGE_UID) in kept]


def release_to_committed_history(agent: Any, lease: Any, messages: list) -> list:
    """Release ``lease`` and return what a running turn goes on with once another holder's in-place commit made its
    ``messages`` outdated: the session's live rows before this turn, then the turn's own dicts (a stored row has no
    attachments). Kept on the outdated list, every later pass of the turn is refused too, and an overflow ends as
    ``compression_exhausted``: the gateway resets a chat that is already short.

    ``messages`` itself unless there is such a commit (``held_history_predates_commit``: the commit may keep the row
    count, so the row the turn starts at proves nothing) and the live rows from the turn's input on are exactly the
    turn's own: a row not saved yet, another writer's row, a summary merged into one of them (it keeps the row's uid,
    and the turn's own dict lacks it), an unreadable store, or no turn at all (manual ``/compress`` reports a no-op)."""
    from agent.message_metadata import DB_ROW_SNAPSHOT
    from persistence.core.errors import PersistenceError
    from session_rules.turns import MESSAGE_UID, turn_row_index

    try:
        turn_uid = vars(agent).get("_current_turn_message_uid")
        start = turn_row_index(messages, turn_uid)
        if (start < 0 or lease.store is None or agent._active_session_turn_lease_holder is None
                or vars(agent).get("_compaction_put_off") is True
                or not held_history_predates_commit(lease.sid, messages, persistence=lease.store)):
            return messages
        live = _read_conversation(lease.store, lease.sid, include_row_ids=True)
        summaries = {row.message_uid for row in lease.store.messages.read_transcript(lease.sid) if row.compressed_summary}
    except PersistenceError as exc:
        logger.warning("committed history of session %s could not be read (%s)", lease.sid, type(exc).__name__)
        return messages
    finally:
        lease.release()
    at, own = turn_row_index(live, turn_uid), messages[start:]
    own_uids = [m.get(MESSAGE_UID) for m in own]
    if at < 0 or [m.get(MESSAGE_UID) for m in live[at:]] != own_uids or not summaries.isdisjoint(own_uids):
        return messages
    logger.info("compression: session=%s was compacted by another holder; the turn goes on with that history "
                "(%d -> %d msgs)", lease.sid, len(messages), len(live))
    forget_replaced_usage(agent)
    agent._last_compression_attempt_in_place = agent._last_compaction_in_place = True  # flush and gateway baselines
    # The commit re-inserted the turn's rows: each dict takes the id and version stamp of its live row.
    stamps = [{key: row[key] for key in ("_row_id", DB_ROW_SNAPSHOT) if key in row} for row in live[at:]]
    return [*_replay_prefix(live[:at], messages, summaries), *({**m, **stamp} for m, stamp in zip(own, stamps))]


# --- exact held-row coverage of an in-place archive -----------------------------------------------
# A watermark cap archives every active row up to the newest id the caller held. That deletes a gap below that id,
# and a trailing unpersisted turn makes the cap fall back to the lease watermark. When the caller can name the rows
# the compressor actually held, the commit archives those and clones the rest.


def _text(value: object) -> Optional[str]:
    return value if isinstance(value, str) else None


def _items(value: object) -> tuple:
    return tuple(value) if isinstance(value, (list, tuple)) else ()


def _tool_calls(value: object) -> tuple:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return ()
    return _items(value)


def held_message(message: _Message) -> HeldMessage:
    """One live message dict as the held record the store compares against its row.

    Reads what the store's held compare and coverage proof read off the dict, the repair's markers
    included: a missing or blank role is ``unknown``, ``tool_calls`` given as JSON text is decoded
    (undecodable text is empty), and a key of the wrong type is left unset."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from persistence.conversation.messages import HeldMessage
    from persistence.core.identity import MessageId
    from session_rules.turns import MERGED_DURABLE_ROWS, OWN_ROW, RETIRED_DURABLE_ROWS, RETIRED_ROW

    timestamp, merged = message.get("timestamp"), message.get(MERGED_DURABLE_ROWS)
    row_id = _positive_id(message.get("_row_id"))
    return HeldMessage(
        role=_text(message.get("role")) or "unknown", content=message.get("content"),
        tool_call_id=_text(message.get("tool_call_id")), tool_calls=_tool_calls(message.get("tool_calls")),
        timestamp=float(timestamp) if isinstance(timestamp, float) else (
            timestamp if type(timestamp) is int else None),
        row_id=None if row_id is None else MessageId(int(row_id)),
        persisted=bool(message.get(_DB_PERSISTED_MARKER)),
        db_row_snapshot=_text(message.get("_db_row_snapshot")), message_uid=_text(message.get("message_uid")) or None,
        absorbed_row_ids=tuple(MessageId(int(i)) for i in _items(message.get(ABSORBED_ROW_IDS)) if _positive_id(i)),
        merged_durable_rows=merged if type(merged) is int and merged > 0 else 0,
        retired_durable_rows=tuple(
            held_message(row) for row in _items(message.get(RETIRED_DURABLE_ROWS)) if isinstance(row, dict)),
        tool_call_ids=_items(message.get("tool_call_ids")),
        own_row=bool(message.get(OWN_ROW)), retired_row=bool(message.get(RETIRED_ROW)))


@contextlib.contextmanager
def post_commit_annotations():
    """Only guard live row annotations, never the write. The transcript is already durable:
    let the caller mark it persisted for the next flush and adopt the child on rotation."""
    try:
        yield
    except Exception:
        logging.getLogger(__name__).warning("Compaction committed but row annotation failed", exc_info=True)


def _is_projected(message: object) -> bool:
    """A replay notice: it has no durable row to claim, rewind or copy, and the next read regenerates it."""
    return isinstance(message, dict) and bool(message.get("_projected_orphan"))


def commit_compaction(
    session_db: Any, persistence: Any, session_id: str, compacted_messages: list[_Message], *,
    durable_view: Optional[Callable[[_Message], _Message]] = None, **kwargs: Any,
) -> None:
    """``archive_and_compact(session_id, compacted_messages, **kwargs)``: ``MessageRepository.compact`` on the
    storage interface handle *persistence*, which stamps each dict with the row state the commit gave it as
    the store's own writer does, else the method of *session_db*, a client of the file's owner. Held dicts
    become held records; a ``None`` ``covered_ids`` keeps the watermark path. The caller's lists are kept intact.
    *durable_view* maps a live dict to the one its row is written from (the turn's persist override); row state
    still lands on the live dict."""
    from persistence.conversation.messages import HeldCoverage, NewMessage, Watermark, stamp_live
    from persistence.core.identity import MessageId, SessionId

    if any(map(_is_projected, compacted_messages)):
        start = max(0, len(compacted_messages) - kwargs.get("tail_count", 0))
        kwargs["tail_count"] = kwargs.get("tail_count", 0) - sum(map(_is_projected, compacted_messages[start:]))
        compacted_messages = [m for m in compacted_messages if not _is_projected(m)]
    for key in ("held_for_cas", "carried_messages"):
        if kwargs.get(key):
            kwargs[key] = [m for m in kwargs[key] if not _is_projected(m)]
    # Transcript-only writes must still bind to adapters predating the prompt keyword.
    if kwargs.get("system_prompt", "") is None:
        del kwargs["system_prompt"]
    views = [m if durable_view is None else durable_view(m) for m in compacted_messages]
    if persistence is None:
        session_db.archive_and_compact(session_id, views, **kwargs)
        for message, view in zip(compacted_messages, views):
            if view is not message:  # a writer that stamps its input stamped the copy
                message.update((k, v) for k, v in view.items() if k not in ("content", "api_content"))
        return

    def held(key: str) -> Optional[tuple[HeldMessage, ...]]:
        messages = kwargs.get(key)
        return None if messages is None else tuple(held_message(m) for m in messages if isinstance(m, dict))

    watermark, covered_ids = kwargs.get("watermark"), kwargs.get("covered_ids")
    result = persistence.messages.compact(
        SessionId(session_id), [NewMessage.from_live(m) for m in views],
        watermark=None if watermark is None else Watermark(MessageId(int(watermark)) if watermark else None),
        carried_tail_count=kwargs.get("tail_count", 0), lock_holder=kwargs.get("lock_holder"),
        model_config_patch=kwargs.get("model_config_patch"), carried=held("carried_messages") or (),
        coverage=None if covered_ids is None else HeldCoverage(
            covered_ids=tuple(MessageId(int(i)) for i in covered_ids), unresolved=held("unresolved_held") or ()),
        held_for_cas=held("held_for_cas"), **{k: v for k, v in kwargs.items() if k == "system_prompt"})
    with post_commit_annotations():
        stamp_live(compacted_messages, result)


def _held_dicts(messages: Optional[Iterable[object]], verbatim_tail: Optional[Iterable[object]]) -> Iterator[tuple[dict, bool]]:
    """Every held dict in order, with whether it is a ``here N`` tail copy (marker-swept)."""
    for batch, copied in ((messages, False), (verbatim_tail, True)):
        for message in batch or ():
            if isinstance(message, dict):
                yield message, copied


def _exact_ids(messages: Optional[Sequence[object]], verbatim_tail: Optional[Sequence[object]]) -> list[Optional[int]]:
    """Per held dict, the id that still names the row the compressor saw, else None.

    An id is exact while its dict is unchanged since it was loaded: a dict loaded from the DB is born carrying both
    the id and the persist marker, and a pass that rewrote its content (a repair merge, a context engine that rewrites
    in place) drops the marker and keeps the id. Such a row absorbed later durable rows whose ids are gone from the
    held set, so its id no longer names what the summary covered. ``compress_now`` keeps a ``here N`` copy's id only
    when its source still carried the marker, so those are trusted as given."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    return [_positive_id(m.get("_row_id")) if copied or m.get(_DB_PERSISTED_MARKER) else None
            for m, copied in _held_dicts(messages, verbatim_tail)]


def newest_exact_held_id(messages: Sequence[object], verbatim_tail: Optional[Sequence[object]] = None) -> Optional[int]:
    """Newest held id that still names the row the compressor saw (:func:`_exact_ids`)."""
    return max(filter(None, _exact_ids(messages, verbatim_tail)), default=None)


def held_archive_coverage(
    messages: Sequence[object], verbatim_tail: Optional[Sequence[object]] = None,
) -> tuple[list[int], list[_Message]]:
    """``(covered ids, unresolved dicts)`` from the history the compressor was handed.

    A positive ``_row_id`` is covered, including ids a repair merged into that dict. A dict with no id is
    unresolved: the commit matches one durable row, and a marker-less miss is an unpersisted turn rather than a
    reason to archive the lease watermark."""
    covered: dict[int, None] = {}
    unresolved: list[_Message] = []
    for message, _copied in _held_dicts(messages, verbatim_tail):
        if _is_projected(message):
            continue
        row_id = _positive_id(message.get("_row_id"))
        if row_id is None:
            unresolved.append(message)
        ids = map(_positive_id, (row_id, *(message.get(ABSORBED_ROW_IDS) or ())))
        covered.update(dict.fromkeys(i for i in ids if i is not None))
    return list(covered), unresolved


def coverage_for_commit(
    session_db: Any, session_id: str, messages: Sequence[object],
    verbatim_tail: Optional[Sequence[object]] = None, *, persistence: Any = None,
) -> tuple[Optional[list[int]], Optional[list[_Message]]]:
    """Coverage to pass into ``archive_and_compact``, or ``(None, None)`` to keep the watermark.

    ``None`` when the newest exact held row is already inactive (another compaction won: archiving only the held ids
    would clone the winner), when nothing held is a durable row, or when a held dict counts more rows than it can
    name: naming the rest would clone those behind the running turn. A trailing unpersisted turn does not take this
    branch: the rows above it stay unnamed and are cloned. The rows a dict names in ``RETIRED_DURABLE_ROWS`` join the
    unresolved set, so a dropped row does not throw away the coverage of everything else: the watermark would also
    archive rows another surface appended that the compressor never saw."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.compaction.protocols import MessageRoleReader
    from session_rules.turns import OWN_ROW, RETIRED_DURABLE_ROWS, RETIRED_ROW, UNNAMED_DURABLE_ROWS

    newest = newest_exact_held_id(messages, verbatim_tail)
    readable = persistence is not None or isinstance(session_db, MessageRoleReader)
    if newest is not None and readable and not _row_is_live(session_db, persistence, session_id, newest):
        return None, None
    covered, unresolved = held_archive_coverage(messages, verbatim_tail)
    retired: list[_Message] = []
    for message in unresolved:
        named = [row for row in message.get(RETIRED_DURABLE_ROWS) or () if isinstance(row, dict)]
        if int(message.get(UNNAMED_DURABLE_ROWS) or 0) > sum(not row.get(OWN_ROW) for row in named):
            return None, None
        retired.extend({**row, _DB_PERSISTED_MARKER: True, RETIRED_ROW: True} for row in named)
    unresolved += retired
    if not covered and not any(message.get(_DB_PERSISTED_MARKER) for message in unresolved):
        return None, None
    return covered, unresolved


# --- held-row watermark cap and its lease-less staleness gate (#124102) ---------------------------


def _refuse_rewritten_rows(session_db: Any, persistence: Any, session_id: str, messages: list) -> None:
    """Raise :class:`StaleHeldHistory` when an exact persisted held row now holds something else.

    An in-place prune keeps every row id and activity flag, so the stored payloads are its only trace: publishing the
    held copy would republish the pre-rewrite text over the winner. Compared through the store's row-version CAS /
    loader-lens compare, never raw storage bytes against a loaded view."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, StaleHeldHistory
    from agent.compaction.protocols import RewrittenRowReader
    exact = [m for m, _ in _held_dicts(messages, None) if m.get(_DB_PERSISTED_MARKER) and _positive_id(m.get("_row_id"))]
    if persistence is not None:
        rewritten = persistence.messages.rewritten_held_row_ids(session_id, [held_message(m) for m in exact])
    elif isinstance(session_db, RewrittenRowReader):
        rewritten = session_db.rewritten_held_row_ids(session_id, exact)
    else:
        return
    if rewritten:
        raise StaleHeldHistory(f"held row {min(rewritten)} of session {session_id} was rewritten in place")


def held_archive_watermark(
    session_db: Any, session_id: str, watermark: Optional[int], messages: list, verbatim_tail: Optional[list] = None,
    *, stale_raises: bool = False, persistence: Any = None,
) -> Optional[int]:
    """The in-place archive watermark, capped at the newest durable row the compressor was handed.

    The lease watermark is the newest row in state.db, but a surface compacts the history it holds, and that
    can be older: a Desktop/TUI or CLI ``/compress`` does not hold turns another surface appended to the same
    session since it loaded. Archived under the watermark, those rows would leave every surface's
    history and search, and the summary never saw them. Above the cap they take the concurrent-append path
    instead (cloned after the compacted set).

    Only while the held history is a live prefix of the session: its LAST row names an exact id
    (:func:`_exact_ids`), and that row is still active (after another surface compacted, the held rows are archived
    and every live row would be cloned beside the new summary). A trailing row of unknown provenance may be durable
    under the lease watermark without any stamp (the TUI model-switch marker, written with a bare
    ``append_message``); capped below it, the clone would land beside its own carried copy.

    *stale_raises*: the newest exact held row being inactive means another compaction already committed.
    Under the in-place lease that cannot overlap a live compaction, so the lease watermark is returned; a
    lease-less caller (prune) passes ``True`` and gets :class:`StaleHeldHistory` instead, because for it the
    fallback would publish a stale generation beside the winner. It also gets the in-place rewrites an id/activity
    check cannot see (:func:`_refuse_rewritten_rows`), checked first so that an unstamped trailing message cannot
    suppress them for the durable prefix."""
    if watermark is None:
        return None
    from agent.compaction.context_compressor import StaleHeldHistory
    ids = _exact_ids(messages, verbatim_tail)
    if stale_raises and any(ids):
        _refuse_rewritten_rows(session_db, persistence, session_id, messages)
    if not ids or ids[-1] is None:
        return watermark
    newest_held = max(filter(None, ids))
    # A lease-less caller checks liveness even when nothing was appended: a commit-time re-check against a
    # watermark read before the slow step never sees newest_held < watermark, yet the winner may have landed.
    if newest_held >= watermark and not stale_raises:
        return watermark
    if _row_is_live(session_db, persistence, session_id, newest_held):
        return min(newest_held, watermark)
    if stale_raises:
        raise StaleHeldHistory(f"held row {newest_held} of session {session_id} is no longer active")
    return watermark


def held_history_predates_commit(
    session_id: str, messages: list, verbatim_tail: Optional[list] = None, *, persistence: Any = None,
) -> bool:
    """True when a compaction committed after this history was loaded (#134239).

    Checked under the in-place lease before the summary call, where :func:`held_archive_watermark`'s
    "cannot overlap" premise fails: a contender that queued behind the lease still holds the history it
    loaded before the winner committed, and summarizing it would publish a summary of the pre-commit
    transcript over the winner's. Stale when some held row was archived AND the session has a live
    compaction summary the held history does not name: a current holder names the live summary (a load
    stamps its id, a commit stamps fresh ids) and holds no archived row. Whether the held tip is live does
    not matter (the turn may have flushed a row after the commit). A deleted row with no newer summary is
    not a commit, and a locally repaired row (a merge) is not either, so neither blocks compaction.
    Held rows are matched by exact row id and by ``message_uid``: the gateway's live-replay loader
    stamps no row ids, but every load restores each row's uid and every flush stamps one. Unknown
    provenance (neither, or a handle without the storage interface) stays fresh. A failed store read
    proves nothing either way, so it answers stale: the caller releases its lease and skips this
    cycle rather than unwinding with the lock held or summarizing what it could not check."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from persistence.core.errors import PersistenceError
    from session_rules.turns import _loaded_view_content

    rows = [m for m, _copied in _held_dicts(messages, verbatim_tail)]
    loaded = [m for m in rows if m.get(_DB_PERSISTED_MARKER)]
    named = {row_id for m in rows if (row_id := _positive_id(m.get("_row_id")))}
    exact = {row_id for m in loaded if (row_id := _positive_id(m.get("_row_id")))}
    uids = {uid for m in loaded if (uid := _text(m.get("message_uid")))}
    if persistence is None or not (exact or uids):
        return False
    # A summary merged into a tail row keeps that row's uid (with a fresh row id), so a held uid names the
    # live summary only when the held copy also carries the summary's text, stored or as a load returns it.
    held = {m["message_uid"]: m.get("content") for m in rows if m.get("message_uid") in uids}
    try:
        archived = bool(exact) and not exact <= set(persistence.messages.active_message_ids(session_id))
        transcript = persistence.messages.read_transcript(session_id)
        if not archived and uids <= {row.message_uid for row in transcript}:
            return False
        return any(row.compressed_summary and row.id not in named
                   and held.get(row.message_uid) not in (row.content, _loaded_view_content(row.role, row.content))
                   for row in transcript)
    except PersistenceError as exc:
        logger.warning("held-history check for session %s failed (%s); skipping this compression cycle",
                       session_id, type(exc).__name__)
        return True


def held_watermark(agent: Any, watermark: Optional[int], messages: list, verbatim_tail: Optional[list]) -> Optional[int]:
    """The in-place commit's cap; see :func:`held_archive_watermark`."""
    from agent.agent_init_session import agent_interface
    return held_archive_watermark(agent._session_db, agent.session_id, watermark, messages, verbatim_tail,
                                  persistence=agent_interface(agent))


# --- fail-closed pre-compress checkpoint gate -----------------------------------------------------


class CompressionCheckpointUnavailable(RuntimeError):
    """Raised when required durable pre-compress checkpointing is unavailable."""


# Shared by the startup warning and the compress-time block, so operators see the same recovery path.
_CHECKPOINT_REQUIRED_REMEDIATION = (
    "set compression.checkpoint_required: false, or switch to a memory "
    "provider that implements checkpoint API v2"
)


def _active_memory_provider_label(agent: Any) -> str:
    """Human-readable active provider name, or an explicit none sentinel."""
    from agent.memory_manager import MemoryManager
    from agent.memory_provider import MemoryProvider
    manager = agent._memory_manager
    providers = manager.providers if isinstance(manager, MemoryManager) else ()
    names = [_text(provider.name) for provider in providers if isinstance(provider, MemoryProvider)]
    return ", ".join(name.strip() for name in names if name and name.strip()) or "no active provider"


def _checkpoint_blocked(reason: str) -> CompressionCheckpointUnavailable:
    return CompressionCheckpointUnavailable(
        f"BLOCKED_MISSING_PREREQUISITE: required pre-compress checkpoint unavailable: {reason}"
    )


def _checkpoint_incapable(reason: str) -> CompressionCheckpointUnavailable:
    """Capability refusal: the gate can never pass with this provider set, so the
    message carries the config-level way out. Transient checkpoint failures keep
    the plain form — there the provider is capable and the right move is a retry."""
    return _checkpoint_blocked(f"{reason}. Recover by {_CHECKPOINT_REQUIRED_REMEDIATION}")


def _warn_checkpoint_required_without_capable_provider(agent: Any) -> None:
    """Startup warning when fail-closed compress will block (init itself must not refuse). A failed capability
    probe is only logged at DEBUG: a broken provider must not crash agent construction or read as incapable."""
    from agent.memory_provider import PRE_COMPRESS_CHECKPOINT_API_VERSION
    from agent.memory_manager import MemoryManager
    if agent.compression_checkpoint_required is not True:
        return
    manager = agent._memory_manager
    try:
        if isinstance(manager, MemoryManager) and manager.supports_pre_compress_checkpoint(PRE_COMPRESS_CHECKPOINT_API_VERSION):
            return
    except Exception as exc:
        logger.debug("checkpoint-required capability probe failed; init continues: %s", exc, exc_info=True)
        return
    logger.warning(
        "compression.checkpoint_required is enabled but the active memory "
        "provider (%s) does not implement checkpoint API v%s. Compress will "
        "fail closed. Recover by %s.",
        _active_memory_provider_label(agent), PRE_COMPRESS_CHECKPOINT_API_VERSION, _CHECKPOINT_REQUIRED_REMEDIATION,
    )


def _refuse_checkpoint_required_on_codex_app_server(checkpoint_required: bool, api_mode: str | None) -> None:
    """Fail closed at init: the codex app-server compacts its own thread without a truthful
    pre-compaction boundary (default "native" mode), so a required checkpoint can't be
    guaranteed — the compress_context() guard alone cannot cover native turns."""
    if checkpoint_required and api_mode == "codex_app_server":
        raise RuntimeError(
            "BLOCKED_MISSING_PREREQUISITE: compression.checkpoint_required "
            "is incompatible with the codex_app_server API mode: the codex "
            "agent compacts its own thread without a truthful pre-compaction "
            "transcript boundary, so a required pre-compress checkpoint "
            "cannot be guaranteed. Disable compression.checkpoint_required "
            "or use a non-app-server API mode."
        )


def checkpoint_required_from_config() -> bool:
    """Whether ``compression.checkpoint_required`` is armed, for sites that decide before an agent exists.

    The fork sites need the answer before the child is built: the child arms the gate inside its own
    init from the same ``load_config_readonly()`` call, so parent and child answer from one source and
    a fork is given a provider exactly when it would refuse to compact without one. An unreadable
    config reads as "not armed", matching ``init_agent``."""
    from utils import is_truthy_value
    try:
        from hermes_cli.config import load_config_readonly
        compression = (load_config_readonly() or {}).get("compression") or {}
    except Exception:  # health: allow BLE001 -- an unreadable config reads as not armed, like init_agent
        return False
    return isinstance(compression, dict) and is_truthy_value(compression.get("checkpoint_required"), default=False)


# Warn once per authority per process: a process that loaded the old module before ``hermes update``
# keeps its record, so the warning is not repeated after the update.
_checkpoint_gate_warned: set[str] = next(
    (
        module.__dict__["_checkpoint_gate_warned"]
        for module in map(sys.modules.get, (
            "agent.compaction.conversation_compression_checkpoint", "agent.conversation_compression_checkpoint",
        ))
        if module is not None and isinstance(module.__dict__.get("_checkpoint_gate_warned"), set)
    ),
    set(),
)


def _record_checkpoint_gate_suppression(agent: Any, authority: str) -> None:
    """Count a lossy authority the armed gate withheld; warn once per process per authority (the suppression itself
    is re-evaluated on every call). The line names the availability trade: with every other reclamation path
    withheld, a checkpoint outage halts the session."""
    agent._checkpoint_gate_suppression_count = agent._checkpoint_gate_suppression_count + 1
    if authority in _checkpoint_gate_warned:
        return
    _checkpoint_gate_warned.add(authority)
    logger.warning(
        "compression.checkpoint_required is enabled: %s is withheld so the checkpoint-gated "
        "compressor stays the only lossy authority. If the checkpoint provider is unavailable, "
        "compaction fails closed and the session halts instead of compacting unarchived context.",
        authority,
    )


@runtime_checkable
class _ToolResultPruner(Protocol):
    """The ``ContextEngine`` prune hook alone: the gate judges any engine-shaped object that occupies it."""

    def prune_tool_results_only(self, messages: list[_Message], *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class _ProactivePrunePredicate(Protocol):
    """The built-in's own prune precondition (``ContextCompressor.would_proactively_prune``)."""

    def would_proactively_prune(self, current_tokens: Optional[int] = None) -> bool: ...


def _prune_would_have_run(compressor: Any, current_tokens: int) -> bool:
    """Only a prune that would have run is a withheld authority.

    The built-in answers via ``would_proactively_prune()``. An engine that overrides
    ``prune_tool_results_only`` owns its trigger policy, so occupying the hook is the
    precondition; the inherited ABC no-op is not an authority. A raising predicate reads as
    "would have run": the call was withheld either way. A hosted engine (``plugins.isolation:
    host``) is not counted: its methods are all proxies, so an override can't be told from the no-op."""
    from agent.context_engine import ContextEngine
    from hermes_cli.plugin_host import is_hosted_object
    prune = compressor.prune_tool_results_only if isinstance(compressor, _ToolResultPruner) else None
    if (not callable(prune) or getattr(prune, "__func__", None) is ContextEngine.prune_tool_results_only
            or is_hosted_object(compressor)):
        return False
    try:
        return not isinstance(compressor, _ProactivePrunePredicate) or bool(
            compressor.would_proactively_prune(current_tokens))
    except Exception:
        logger.debug("would_proactively_prune() failed; counting the withheld prune", exc_info=True)
        return True


# Row-kind markers releases v0.21.6..v1.1.1 import from ``agent.conversation_compression_archive``, which
# re-exported them from ``session_rules.turns``; resolved on first use so importing this module stays light.
_REEXPORTS: dict[str, str] = dict.fromkeys(
    ("MERGED_DURABLE_ROWS", "OWN_ROW", "RETIRED_DURABLE_ROWS", "RETIRED_ROW", "UNNAMED_DURABLE_ROWS"),
    "session_rules.turns")


def __getattr__(name: str) -> Any:
    module = _REEXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
