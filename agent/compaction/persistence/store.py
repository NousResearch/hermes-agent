"""Compaction persistence: durable store reads, archive rows, checkpoint gate and held watermarks.

One module that no release or canary shipped, so a process that outlived ``hermes update`` never gets
a stale copy of it through an old path's shim. Importing it loads only the standard library: every
first-party dependency is imported inside the function that uses it.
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
from typing import TYPE_CHECKING, Any, Optional, Protocol, Sequence, runtime_checkable

if TYPE_CHECKING:
    from persistence.conversation.messages import HeldMessage


# --- conversation_compression_store ---------------------------------------------------------------
# Compression's reads and writes of the session store outside the compaction commit, for
# ``agent.compaction.conversation_compression``: the durable cooldown snapshot and its rollback, the unseen-row cover and the
# transcript reads, each through the store's interface handle when it has one. ``conversation_compression`` imports
# every name it calls.

# Log-record parity with the origin module.
logger = logging.getLogger("agent.compaction.conversation_compression")

UNREAD_ROWS_BLOCK = "unread_rows"  # why a turn with ``_compaction_put_off`` does not compact


def _compressor_interface(compressor: Any) -> Any:
    """The writer handle bound beside the compressor's store (read off the instance, never a class default)."""
    from agent.agent_init_session import writer_interface
    values = vars(compressor)
    return writer_interface(values.get("_persistence"), values.get("_session_db"))


def _rollback_durable_cooldown(
    compressor: Any, snapshot: dict[str, Any], authoritative: Optional[bool], durable_state: Optional[dict[str, Any]]
) -> None:
    """Recreate/clear the durable cooldown row from the attempt snapshot.
    Authoritative captures use the exact raw-row restore API (verifies read-back, propagates failure); the
    legacy path re-derives deadline/error best-effort."""
    session_db = vars(compressor).get("_session_db")
    session_id = vars(compressor).get("_session_id")
    if session_db is None or not session_id:
        return
    store = _compressor_interface(compressor)
    if authoritative is True and store is not None:
        if durable_state is None:
            raise RuntimeError("exact compression cooldown rollback API is unavailable")
        from persistence.conversation.messages import CooldownSnapshot
        store.messages.restore_compression_cooldown(session_id, CooldownSnapshot(
            durable_state["session_exists"], durable_state["cooldown_until"], durable_state["error"]))
        return
    from agent.compaction.protocols import CooldownClearer, CooldownRecorder, CooldownRowRestorer, class_provides
    if authoritative is True:
        if not class_provides(session_db, CooldownRowRestorer) or durable_state is None:
            raise RuntimeError("exact compression cooldown rollback API is unavailable")
        type(session_db).restore_compression_failure_cooldown_row(session_db, session_id, copy.deepcopy(durable_state))
        return
    from agent.compaction.conversation_compression import _swallow
    with _swallow('compression cooldown persistence rollback failed', exc_info=True):
        deadline = float(snapshot["_summary_failure_cooldown_until"] or 0.0)
        remaining = max(0.0, deadline - time.monotonic())
        if remaining > 0 and store is not None:
            store.messages.record_compression_cooldown(
                session_id, time.time() + remaining, snapshot.get("_last_summary_error"))
        elif remaining > 0:
            if class_provides(session_db, CooldownRecorder):
                type(session_db).record_compression_failure_cooldown(
                    session_db, session_id, time.time() + remaining, snapshot.get("_last_summary_error"))
        elif store is not None:
            store.messages.clear_compression_cooldown(session_id)
        elif class_provides(session_db, CooldownClearer):
            type(session_db).clear_compression_failure_cooldown(session_db, session_id)


def _capture_authoritative_cooldown_under_lease(
    compressor: Any, attempt_snapshot: dict[str, Any]
) -> tuple[Optional[bool], Optional[dict[str, Any]]]:
    """Refresh and snapshot built-in durable cooldown state under the lease.
    Third-party compressors are not invoked: plugin code must not run under the lease. Returns ``False`` on
    durable read failure (rollback must not mistake unknown state for an empty row) and ``None`` when the
    legacy API is absent."""
    try:
        from agent.compaction.context_compressor import ContextCompressor
        if not isinstance(compressor, ContextCompressor):
            return None, None
        values = vars(compressor)
        session_db = values.get("_session_db")
        session_id = values.get("_session_id")
        if session_db is None or not session_id:
            # Unbound compressors have no durable row to mutate or restore.
            return None, None
        # Read the raw persisted row: the active getter filters expired rows and is not a lossless rollback snapshot.
        store = _compressor_interface(compressor)
        if store is not None:
            raw = store.messages.read_compression_cooldown_snapshot(session_id)
            durable_state = {"session_exists": raw.present, "cooldown_until": raw.until, "error": raw.error}
        else:
            from agent.compaction.protocols import CooldownRowReader, class_provides
            if not class_provides(session_db, CooldownRowReader):
                return False, None
            durable_state = type(session_db).get_compression_failure_cooldown_row(session_db, session_id)
        if not isinstance(durable_state, dict):
            raise TypeError("raw compression cooldown snapshot must be a mapping")
        ContextCompressor.get_active_compression_failure_cooldown(compressor, refresh=True)
    except Exception as exc:
        logger.debug("authoritative compression cooldown capture failed: %s", exc)
        return False, None
    authoritative = compressor._last_cooldown_refresh_was_authoritative
    if authoritative is not True:
        return authoritative, None
    values = vars(compressor)
    from agent.compaction.attempt import _COMPRESSOR_COOLDOWN_STATE_FIELDS
    for name in _COMPRESSOR_COOLDOWN_STATE_FIELDS:
        if name in values:
            attempt_snapshot[name] = copy.deepcopy(values[name])
    return True, copy.deepcopy(durable_state)


def _row_key(message: dict[str, Any]) -> str:
    """What the commit matches a row without a name by (``retired_row_payload``), as a comparable value."""
    from session_rules.turns import retired_row_payload

    payload = retired_row_payload(message)
    return json.dumps({**payload, "content": payload["content"] or None}, sort_keys=True, default=str)


def _name_held_rows(messages: list, rows: dict[int, dict[str, Any]], saved_row: int) -> tuple[set[int], bool]:
    """``(ids of ``rows`` the held list stands for, certain)``.

    A dict names its row by id or ``message_uid``, and the rows folded into it the same way. One it cannot name
    is matched by its loaded fields, as the commit does. Not ``certain`` when a dict stands for a row nothing
    identifies, or when more rows look alike than the list holds: one of them may be another writer's."""
    from session_rules.turns import (
        ABSORBED_MESSAGE_UIDS,
        MERGED_DURABLE_ROWS,
        OWN_ROW,
        RETIRED_DURABLE_ROWS,
        UNNAMED_DURABLE_ROWS,
        uid_list,
    )

    by_uid = {row["message_uid"]: row_id for row_id, row in rows.items() if row.get("message_uid")}
    held, certain, loaded = {saved_row}, True, False
    claims: Counter[str] = Counter()
    for m in messages:
        if not isinstance(m, dict) or m.get("_projected_orphan"):
            continue
        own = m["_row_id"] if m.get("_row_id") in rows else by_uid.get(m.get("message_uid"))
        nameless = own is None and not (m.get("_row_id") or m.get("message_uid"))  # else its own row is gone
        loaded = loaded or own not in (None, saved_row)
        folded = {r for r in m.get(ABSORBED_ROW_IDS) or () if r in rows}
        folded |= {by_uid[uid] for uid in uid_list(m.get(ABSORBED_MESSAGE_UIDS)) if uid in by_uid}
        held |= folded if own is None else {own, *folded}
        retired = [r for r in m.get(RETIRED_DURABLE_ROWS) or () if isinstance(r, dict)]
        merged = int(m.get(MERGED_DURABLE_ROWS) or 1) - 1
        dropped = [r for r in retired if not r.get(OWN_ROW)]
        if merged > sum(rows[r].get("role") == "user" for r in folded) or int(m.get(UNNAMED_DURABLE_ROWS) or 0) > len(dropped):
            certain = False
        named = Counter(_row_key(rows[r]) for r in folded)
        claims.update(Counter(map(_row_key, dropped)) - named)
        if nameless:
            claims[_row_key(next((r for r in retired if r.get(OWN_ROW)), m))] += 1
    if not loaded:
        return set(rows), True  # a client-managed history without row names: covered, as ever
    alike: dict[str, list[int]] = {}
    for row_id, row in rows.items():
        alike.setdefault(_row_key(row), []).append(row_id)
    for key, count in claims.items():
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
    below = sorted(row_id for row_id in known if row_id != saved_row)
    if not below or below[-1] in held:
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
    """MAX(id) of the session's active rows (0 when none), through ``store`` when given, else ``session_db``."""
    if store is not None:
        return int(store.messages.active_watermark(session_id).last_active or 0)
    return session_db.get_active_message_watermark(session_id)


def _read_conversation(store: Any, session_id: str, *, include_row_ids: bool = False) -> list[dict[str, Any]]:
    """The session's active conversation as message dicts, read through the writer handle ``store``."""
    from persistence.conversation.messages import ConversationRequest
    return [message.as_openai_message() for message in store.messages.read_conversation(
        session_id, ConversationRequest(include_row_ids=include_row_ids))]


def forget_replaced_usage(agent: Any) -> None:
    """The provider's last token counts describe a history the model no longer gets: estimate until the next reply.
    The usage anchor's structural check would fail closed anyway; its base snapshot is dropped explicitly."""
    from agent.compaction.context_accounting import set_usage_anchor

    compressor = agent.context_compressor
    compressor.last_prompt_tokens = -1
    compressor.last_completion_tokens = 0
    compressor.awaiting_real_usage_after_compression = True
    set_usage_anchor(agent, None)


def _replay_prefix(prefix: list, messages: list) -> list:
    """The gateway may have moved observed chatter into the current message's context-only block."""
    from session_rules.turns import MESSAGE_UID

    held = {m[MESSAGE_UID] for m in messages if m.get(MESSAGE_UID)}
    return [m for m in prefix if not m.get("observed") or m.get(MESSAGE_UID) in held]


def release_to_committed_history(agent: Any, lease: Any, messages: list) -> list:
    """Release ``lease`` and return what a running turn goes on with once another holder's in-place commit made its
    ``messages`` outdated: the session's live rows before this turn, then the turn's own dicts (a stored row has no
    attachments). Kept on the outdated list, every later pass of the turn is refused too, and an overflow ends as
    ``compression_exhausted``: the gateway resets a chat that is already short.

    The commit may keep the row count (one huge reply became one summary row), so the row the turn starts at proves
    nothing: ``held_history_predates_commit`` does.

    ``messages`` itself unless there is such a commit and the live rows from the turn's input on are exactly the turn's own: a row not saved yet,
    another writer's row, a summary merged into one of them (it keeps the row's uid, and the turn's own dict lacks
    it), an unreadable store, or no turn at all (manual ``/compress`` reports a no-op)."""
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
    if at < 0 or [m.get(MESSAGE_UID) for m in live[at:]] != [m.get(MESSAGE_UID) for m in own] or any(
            m.get(MESSAGE_UID) in summaries for m in own):
        return messages
    logger.info("compression: session=%s was compacted by another holder; the turn goes on with that history "
                "(%d -> %d msgs)", lease.sid, len(messages), len(live))
    forget_replaced_usage(agent)
    agent._last_compression_attempt_in_place = agent._last_compaction_in_place = True  # flush and gateway baselines
    # The commit re-inserted the turn's rows: each dict takes the id and version stamp of its live row.
    stamps = [{key: row[key] for key in ("_row_id", DB_ROW_SNAPSHOT) if key in row} for row in live[at:]]
    return [*_replay_prefix(live[:at], messages), *({**m, **stamp} for m, stamp in zip(own, stamps))]


# --- conversation_compression_archive -------------------------------------------------------------
# Exact held-row coverage for an in-place archive.
#
# A watermark cap archives every active row up to the newest id the caller held.
# That deletes a gap below that id, and a trailing unpersisted turn makes the cap
# fall back to the lease watermark. When the caller can name the rows the
# compressor actually held, the commit archives those and clones the rest.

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
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from persistence.conversation.messages import HeldMessage
    from persistence.core.identity import MessageId
    from session_rules.turns import (
        MERGED_DURABLE_ROWS,
        OWN_ROW,
        RETIRED_DURABLE_ROWS,
        RETIRED_ROW,
    )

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
    from persistence.conversation.messages import (
        HeldCoverage,
        NewMessage,
        Watermark,
        stamp_live,
    )
    from persistence.core.identity import MessageId, SessionId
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
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER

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
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from persistence.core.identity import MessageId
    from session_rules.turns import (
        OWN_ROW,
        RETIRED_DURABLE_ROWS,
        RETIRED_ROW,
        UNNAMED_DURABLE_ROWS,
    )

    newest = newest_exact_held_id(messages, verbatim_tail)
    if persistence is not None:
        if newest is not None and persistence.messages.message_role(session_id, MessageId(newest)) is None:
            return None, None
    else:
        from agent.compaction.protocols import MessageRoleReader
        if (newest is not None and isinstance(session_db, MessageRoleReader)
                and session_db.get_message_role(session_id, newest) is None):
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


# --- conversation_compression_checkpoint ----------------------------------------------------------
# Fail-closed pre-compress checkpoint gate for ``agent.compaction.conversation_compression``.
#
# The refusal type, its remediation text and the startup warning for
# ``compression.checkpoint_required`` (``conversation_compression`` re-exports the refusal
# helpers), plus the record for lossy authorities outside compression the armed gate withholds.



class CompressionCheckpointUnavailable(RuntimeError):
    """Raised when required durable pre-compress checkpointing is unavailable."""


# Shared by the startup warning and compress-time block so operators see the
# same recovery path: disable the fail-closed flag, or switch providers.
_CHECKPOINT_REQUIRED_REMEDIATION = (
    "set compression.checkpoint_required: false, or switch to a memory "
    "provider that implements checkpoint API v2"
)


def _active_memory_provider_label(agent: Any) -> str:
    """Human-readable active provider name, or an explicit none sentinel."""
    from agent.memory_manager import MemoryManager
    from agent.memory_provider import MemoryProvider
    memory_manager = agent._memory_manager
    if not isinstance(memory_manager, MemoryManager):
        return "no active provider"
    names: list[str] = []
    for provider in memory_manager.providers:
        if isinstance(provider, MemoryProvider):
            name = provider.name
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
    return ", ".join(names) if names else "no active provider"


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
    """Startup warning when fail-closed compress will block (init itself must not refuse).

    Capability-probe exceptions are suppressed so a broken provider cannot crash
    agent construction.
    Probe failures log at DEBUG so a flaky probe can be diagnosed without
    refusing init or emitting the incapable-provider WARNING.
    """
    from agent.memory_provider import PRE_COMPRESS_CHECKPOINT_API_VERSION
    from agent.memory_manager import MemoryManager
    if agent.compression_checkpoint_required is not True:
        return
    memory_manager = agent._memory_manager
    if isinstance(memory_manager, MemoryManager):
        try:
            if bool(memory_manager.supports_pre_compress_checkpoint(PRE_COMPRESS_CHECKPOINT_API_VERSION)):
                return
        except Exception as exc:
            logger.debug(
                "checkpoint-required capability probe failed; init continues: %s",
                exc,
                exc_info=True,
            )
            return

    logger.warning(
        "compression.checkpoint_required is enabled but the active memory "
        "provider (%s) does not implement checkpoint API v%s. Compress will "
        "fail closed. Recover by %s.",
        _active_memory_provider_label(agent),
        PRE_COMPRESS_CHECKPOINT_API_VERSION,
        _CHECKPOINT_REQUIRED_REMEDIATION,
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
    """Count a lossy authority the armed gate withheld; warn once per process per authority.

    The suppression itself is re-evaluated on every call, only the log is deduplicated (per
    authority, so an operator sees which path was lost). The line names the availability
    trade: with every other reclamation path withheld, a checkpoint outage halts the session.
    """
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

    def prune_tool_results_only(self, messages: list[dict[str, Any]], *args: Any, **kwargs: Any) -> Any: ...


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
    host``) is not counted: its methods are all proxies, so an override can't be told from the no-op.
    """
    from agent.context_engine import ContextEngine
    from hermes_cli.plugin_host import is_hosted_object

    if not isinstance(compressor, _ToolResultPruner):
        return False
    prune = compressor.prune_tool_results_only
    if not callable(prune) or getattr(prune, "__func__", None) is ContextEngine.prune_tool_results_only:
        return False
    if is_hosted_object(compressor):
        return False
    if not isinstance(compressor, _ProactivePrunePredicate):
        return True
    try:
        return bool(compressor.would_proactively_prune(current_tokens))
    except Exception:
        logger.debug("would_proactively_prune() failed; counting the withheld prune", exc_info=True)
        return True


# --- conversation_compression_watermark -----------------------------------------------------------
# The held-row watermark cap and its lease-less staleness gate (#124102).
#
# Split out of :mod:`agent.compaction.conversation_compression` (FILE_LINES ratchet): the watermark math the
# in-place compaction commit and the proactive prune share. The origin module
# imports :func:`held_watermark` (the agent-bound wrapper) from here.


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

    Only while the held history is a live prefix of the session: its LAST row names an exact ``_row_id``, and
    that row is still active (after another surface compacted, the held rows are archived and every live row
    would be cloned beside the new summary). An id is exact while its dict is unchanged since it was loaded: a
    dict loaded from the DB is born carrying both the id and the persist marker, and a pass that rewrote its
    content drops the marker and keeps the id (the user/assistant merges in ``repair_message_sequence``, or a
    context engine that rewrites in place). Such a row absorbed later durable rows whose ids are gone from the
    held set, so its id no longer names what the summary covered: capped there, those rows would be cloned
    live beside a summary that already contains them. A trailing row of unknown provenance may be durable
    under the lease watermark without any stamp (the TUI model-switch marker, written with a bare
    ``append_message``); capped below it, the clone would land beside its own carried copy. A ``here N`` tail
    is marker-swept copies, so ``compress_now`` keeps a copy's id only when its source still carried the
    marker; their ids are trusted as given.

    *stale_raises*: the newest exact held row being inactive means another compaction already committed.
    Under the in-place lease that cannot overlap a live compaction, so the lease watermark is returned; a
    lease-less caller (prune) passes ``True`` and gets :class:`StaleHeldHistory` instead,
    because for it the fallback would publish a stale generation beside the winner. It also catches the
    generation change an id/activity check cannot see: an in-place prune rewrites a row's body under its
    own id, so ``stale_raises`` additionally compares each exact persisted held row against its stored
    payload (through the store's row-version CAS / loader-lens compare — never raw storage bytes against
    a loaded view). That comparison runs for every exact persisted held row, so an unstamped trailing
    message (which caps the watermark through the early return below) cannot suppress it for the durable
    prefix.

    *persistence* is the storage interface handle both store reads go through when the store has one.
    """
    if watermark is None:
        return None
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, StaleHeldHistory

    def _exact_id(m: dict, copied: bool) -> Optional[int]:
        rid = m.get("_row_id")
        if not isinstance(rid, int) or isinstance(rid, bool) or rid <= 0:
            return None
        return rid if copied or m.get(_DB_PERSISTED_MARKER) else None

    ids = [_exact_id(m, False) for m in messages if isinstance(m, dict)]
    ids += [_exact_id(m, True) for m in (verbatim_tail or ()) if isinstance(m, dict)]
    held = [rid for rid in ids if rid is not None]
    if stale_raises and held:
        # An IN-PLACE commit (the proactive prune) keeps every row id and activity flag, so the liveness
        # check below cannot see it. The stored payloads are the only trace: a held row whose active row
        # now holds something else belongs to a generation this caller never saw, and publishing the held
        # copy would republish the pre-rewrite text over the winner (#124102). Runs before the
        # trailing-row early return: an unstamped trailing message may cap the watermark, but it must not
        # suppress the version check for the durable prefix this caller does hold exactly.
        exact = [m for m in messages if isinstance(m, dict) and _exact_id(m, False) is not None]
        if persistence is not None:
            rewritten = persistence.messages.rewritten_held_row_ids(session_id, [held_message(m) for m in exact])
        else:
            from agent.compaction.protocols import RewrittenRowReader
            rewritten = (session_db.rewritten_held_row_ids(session_id, exact)
                         if isinstance(session_db, RewrittenRowReader) else None)
        if rewritten:
            raise StaleHeldHistory(
                f"held row {min(rewritten)} of session {session_id} was rewritten in place")
    if not ids or ids[-1] is None:
        return watermark
    newest_held = max(held)
    # A lease-less caller checks liveness even when nothing was appended: a commit-time re-check against a
    # watermark read before the slow step never sees newest_held < watermark, yet the winner may have landed.
    if newest_held >= watermark and not stale_raises:
        return watermark
    if persistence is not None:
        from persistence.core.identity import MessageId
        role = persistence.messages.message_role(session_id, MessageId(newest_held))
    else:
        role = session_db.get_message_role(session_id, newest_held)
    if role is None:
        if stale_raises:
            raise StaleHeldHistory(f"held row {newest_held} of session {session_id} is no longer active")
        return watermark
    return min(newest_held, watermark)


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
    cycle rather than unwinding with the lock held or summarizing what it could not check.
    """
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from persistence.core.errors import PersistenceError
    from session_rules.turns import _loaded_view_content

    rows = [m for m in (*messages, *(verbatim_tail or ())) if isinstance(m, dict)]
    named = {m["_row_id"] for m in rows if isinstance(m.get("_row_id"), int) and not isinstance(m["_row_id"], bool)}
    exact = {m["_row_id"] for m in rows if m.get(_DB_PERSISTED_MARKER) and m.get("_row_id") in named}
    uids = {m["message_uid"] for m in rows
            if m.get(_DB_PERSISTED_MARKER) and isinstance(m.get("message_uid"), str) and m["message_uid"]}
    if persistence is None or not (exact or uids):
        return False
    # A summary merged into a tail row keeps that row's uid (with a fresh row id), so a held uid names the
    # live summary only when the held copy also carries the summary's text, stored or as a load returns it.
    held = {m["message_uid"]: m.get("content") for m in rows if m.get("message_uid") in uids}

    try:
        archived = bool(exact) and not exact <= set(persistence.messages.active_message_ids(session_id))
        transcript = persistence.messages.read_transcript(session_id)
        archived = archived or not uids <= {row.message_uid for row in transcript if row.message_uid}
        if not archived:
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


# Row-kind markers releases v0.21.6..v1.1.1 import from ``agent.conversation_compression_archive``, which
# re-exported them from ``session_rules.turns``; resolved on first use so importing this module stays light.
_REEXPORTS: dict[str, str] = {
    name: "session_rules.turns"
    for name in ("MERGED_DURABLE_ROWS", "OWN_ROW", "RETIRED_DURABLE_ROWS", "RETIRED_ROW", "UNNAMED_DURABLE_ROWS")
}


def __getattr__(name: str) -> Any:
    module = _REEXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
