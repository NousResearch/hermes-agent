"""Compression's reads and writes of the session store outside the compaction commit, for
``agent.conversation_compression``: the durable cooldown snapshot and its rollback, the rotated-parent and
deliberate-end checks, the orphaned-parent reopen, the active watermark and transcript reads, each through the store's
interface handle when it has one. ``conversation_compression`` imports every name it calls.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from collections import Counter
from typing import Any, Optional

# Log-record parity with the origin module.
logger = logging.getLogger("agent.conversation_compression")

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
    if authoritative is True:
        restorer = getattr(type(session_db), "restore_compression_failure_cooldown_row", None)
        if not callable(restorer) or durable_state is None:
            raise RuntimeError("exact compression cooldown rollback API is unavailable")
        restorer(session_db, session_id, copy.deepcopy(durable_state))
        return
    from agent.conversation_compression import _swallow
    with _swallow('compression cooldown persistence rollback failed', exc_info=True):
        deadline = float(snapshot["_summary_failure_cooldown_until"] or 0.0)
        remaining = max(0.0, deadline - time.monotonic())
        if remaining > 0 and store is not None:
            store.messages.record_compression_cooldown(
                session_id, time.time() + remaining, snapshot.get("_last_summary_error"))
        elif remaining > 0:
            recorder = getattr(type(session_db), "record_compression_failure_cooldown", None)
            if callable(recorder):
                recorder(session_db, session_id, time.time() + remaining, snapshot.get("_last_summary_error"))
        elif store is not None:
            store.messages.clear_compression_cooldown(session_id)
        else:
            clearer = getattr(type(session_db), "clear_compression_failure_cooldown", None)
            if callable(clearer):
                clearer(session_db, session_id)


def _capture_authoritative_cooldown_under_lease(
    compressor: Any, attempt_snapshot: dict[str, Any]
) -> tuple[Optional[bool], Optional[dict[str, Any]]]:
    """Refresh and snapshot built-in durable cooldown state under the lease.
    Third-party compressors are not invoked: plugin code must not run under the lease. Returns ``False`` on
    durable read failure (rollback must not mistake unknown state for an empty row) and ``None`` when the
    legacy API is absent."""
    try:
        from agent.context_compressor import ContextCompressor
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
            raw_reader = getattr(type(session_db), "get_compression_failure_cooldown_row", None)
            if not callable(raw_reader):
                return False, None
            durable_state = raw_reader(session_db, session_id)
        if not isinstance(durable_state, dict):
            raise TypeError("raw compression cooldown snapshot must be a mapping")
        ContextCompressor.get_active_compression_failure_cooldown(compressor, refresh=True)
    except Exception as exc:
        logger.debug("authoritative compression cooldown capture failed: %s", exc)
        return False, None
    authoritative = getattr(compressor, "_last_cooldown_refresh_was_authoritative", None)
    if authoritative is not True:
        return authoritative, None
    values = vars(compressor)
    from agent.conversation_compression import _COMPRESSOR_COOLDOWN_STATE_FIELDS
    for name in _COMPRESSOR_COOLDOWN_STATE_FIELDS:
        if name in values:
            attempt_snapshot[name] = copy.deepcopy(values[name])
    return True, copy.deepcopy(durable_state)


def _session_was_rotated_by_compression(session_db: Any, session_id: str, store: Any = None) -> bool:
    """Return whether another path already rotated this compression parent (read through ``store``, the writer
    handle beside ``session_db``, when given)."""
    if store is not None:
        record = store.sessions.list_row(session_id)  # every turn start: no usage flush, no prompt JOIN
        return bool(record and record.ended_at is not None and record.end_reason == "compression")
    getter = getattr(type(session_db), "get_session", None)
    if not callable(getter):
        return False
    session = getter(session_db, session_id)
    return bool(session and session.get("ended_at") is not None and session.get("end_reason") == "compression")


def _held_rows(agent: Any, lease: Any, messages: list, durable: Any) -> tuple[Any, int]:
    """``durable`` (the rows of ``lease.sid``, with ids) as far as this turn's list reaches, and how many of its
    rows are the input this turn saved early itself (``save_input_before_compaction``).

    After that save the held list ends in an exact row: the input, or the last row of the handoff an earlier
    pass published. A newer row was appended meanwhile by another writer, such as a mirrored cron delivery.
    The lease watermark is capped below it, so publication clones it after the handoff instead of leaving it in
    the closed parent, and no summary or request of this turn reads it.

    The saved input is not growth by another writer: counting it would swap the live list, whose current message
    still holds its image parts, for the stored text of a history that repair had only made one row shorter. It
    counts only in the session it was saved in, by its row id: a later pass's child holds it under another id."""
    saved_sid, saved_row = vars(agent).get("_input_saved_for_compaction") or (None, None)
    if saved_sid is None or not isinstance(durable, list):
        return durable, 0
    if lease.watermark is not None:
        from agent.conversation_compression_watermark import held_watermark as _held_watermark
        cap = lease.watermark = _held_watermark(agent, lease.watermark, messages, None)
        durable = [m for m in durable if not isinstance(m.get("_row_id"), int) or m["_row_id"] <= cap]
    return durable, sum(saved_sid == lease.sid and m.get("_row_id") == saved_row for m in durable)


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
    from agent.conversation_compression_archive import ABSORBED_ROW_IDS
    from session_rules.turns import (
        ABSORBED_MESSAGE_UIDS, MERGED_DURABLE_ROWS, OWN_ROW, RETIRED_DURABLE_ROWS, UNNAMED_DURABLE_ROWS, uid_list,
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


def _cover_unseen_rows(agent: Any, lease: Any, messages: list, in_place: bool) -> tuple[bool, bool]:
    """``(in_place, safe)`` for this pass: keep rows another writer added between this turn's history load and
    the early save of its input (a mirrored cron delivery), which the held list does not have.

    Such a row sits below the saved input, so no watermark separates the two: a rotated child gets one id range,
    and would drop the row or copy the input twice. The in-place commit takes the exact ids it covers and
    re-appends every other row, so this pass commits in place whatever the configured mode, and the next pass
    is back to it. A finished exchange is not kept unread: a rotating pass adopts it as before.
    ``safe`` is False when a row's owner cannot be told: compaction is put off for the whole turn, because its
    later passes run after the turn-start mark is gone. The next turn loads the row with its history."""
    saved_sid, saved_row = vars(agent).get("_input_saved_for_compaction") or (None, None)
    if saved_sid is None or saved_sid != lease.sid or lease.db is None:
        return in_place, True
    try:
        rows = (_read_conversation(lease.store, lease.sid, include_row_ids=True) if lease.store is not None
                else lease.db.get_messages_as_conversation(lease.sid, include_row_ids=True))
    except Exception as exc:  # health: allow BLE001 -- unread rows are never archived; the caller releases the lease
        logger.warning("compression skipped: rows of session=%s could not be read (%s)", lease.sid, exc)
        return in_place, _put_compaction_off(agent)
    ids = {rid: m for m in rows if isinstance(rid := m.get("_row_id"), int)}
    if not isinstance(saved_row, int) or saved_row not in ids:
        return in_place, True  # an earlier in-place pass replaced it, and that commit already kept such rows
    known = {row_id: m for row_id, m in ids.items() if row_id <= saved_row}
    held, certain = _name_held_rows(messages, known, saved_row)
    below = sorted(row_id for row_id in known if row_id != saved_row)
    if not below or below[-1] in held:
        return in_place, True  # nothing landed right before the save
    if not certain:
        logger.info("compression deferred: session=%s has rows this turn may not have read", lease.sid)
        return in_place, _put_compaction_off(agent)
    if not in_place:
        newest = max((row_id for row_id in below if row_id in held), default=0)
        roles = [ids[row_id].get("role") for row_id in below if row_id > newest]
        if "user" in roles and "assistant" in roles[roles.index("user"):]:
            return False, True  # a turn another surface finished: ``_adopt_grown_durable_parent`` reads it in order
    lease.covered_ids = sorted(held)
    return True, True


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
    from agent.usage_anchor import set_usage_anchor

    compressor = agent.context_compressor
    compressor.last_prompt_tokens = -1
    compressor.last_completion_tokens = 0
    compressor.awaiting_real_usage_after_compression = True
    set_usage_anchor(agent, None)


def release_to_committed_history(agent: Any, lease: Any, messages: list) -> list:
    """Release ``lease`` and return what a running turn goes on with once another holder's in-place commit made its
    ``messages`` outdated: the session's live rows before this turn, then the turn's own dicts (a stored row has no
    attachments). Kept on the outdated list, every later pass of the turn is refused too, and an overflow ends as
    ``compression_exhausted``: the gateway resets a chat that is already short.

    ``messages`` itself unless the live rows from the turn's input on are exactly the turn's own: a row not saved yet,
    another writer's row, a summary merged into one of them (it keeps the row's uid, and the turn's own dict lacks
    it), an unreadable store, or no turn at all (manual ``/compress`` reports a no-op)."""
    from agent.message_metadata import DB_ROW_SNAPSHOT
    from persistence.core.errors import PersistenceError
    from session_rules.turns import MESSAGE_UID, turn_row_index

    try:
        turn_uid = vars(agent).get("_current_turn_message_uid")
        start = turn_row_index(messages, turn_uid)
        if (start < 0 or lease.store is None or getattr(agent, "_active_session_turn_lease_holder", None) is None
                or vars(agent).get("_compaction_put_off") is True):
            return messages
        live = _read_conversation(lease.store, lease.sid, include_row_ids=True)
        summaries = {row.message_uid for row in lease.store.messages.read_transcript(lease.sid) if row.compressed_summary}
    except PersistenceError as exc:
        logger.warning("committed history of session %s could not be read (%s)", lease.sid, type(exc).__name__)
        return messages
    finally:
        lease.release()
    at, own = turn_row_index(live, turn_uid), messages[start:]
    if not 0 <= at < start or [m.get(MESSAGE_UID) for m in live[at:]] != [m.get(MESSAGE_UID) for m in own] or any(
            m.get(MESSAGE_UID) in summaries for m in own):
        return messages
    logger.info("compression: session=%s was compacted by another holder; the turn goes on with that history "
                "(%d -> %d msgs)", lease.sid, len(messages), len(live))
    forget_replaced_usage(agent)
    agent._last_compression_attempt_in_place = agent._last_compaction_in_place = True  # flush and gateway baselines
    # The commit re-inserted the turn's rows: each dict takes the id and version stamp of its live row.
    stamps = [{key: row[key] for key in ("_row_id", DB_ROW_SNAPSHOT) if key in row} for row in live[at:]]
    return [*live[:at], *({**m, **stamp} for m, stamp in zip(own, stamps))]


class RetainedTail(list):
    """The exchanges ``/compress here N`` keeps verbatim, as ``compress_now`` hands them to ``_compress_context``.
    ``adopted_parent`` is the explicit adoption state: ``None`` while the list holds the caller's copies, else the
    session whose stored rows a rotation re-cut it from (``_adopted_head``). While the agent is still on that session
    nothing was published, and the list, not the caller's tail, follows the head handed back.

    A re-cut list holds stored rows, so its media are the stored text markers: that is what the child stores, a
    resume replays and the memory commit reads. ``live_media`` keeps the caller's attachments by row identity, and
    only ``with_live_media`` puts them back, on the history ``compress_now`` returns to the open chat."""
    adopted_parent: Optional[str] = None
    live_media: Optional[dict] = None

    @staticmethod
    def memory_input(head: list, tail: Optional[list]) -> list:
        """A re-cut parent held the late appends and retained rows as well as the summary input."""
        if isinstance(tail, RetainedTail) and tail.adopted_parent is not None:
            return [*head, *copy.deepcopy(tail)]
        return head

    @property
    def starts_with_media(self) -> bool:
        """The first stored marker still represents a live attachment at the join."""
        return bool(self and self.live_media and _row_identity(self[0]) in self.live_media)

    def with_live_media(self, rows: list) -> list:
        """``rows`` with each kept row's original attachment in place of its stored marker, once per row."""
        pending = dict(self.live_media or {})
        restored = []
        for row in rows:
            key = _row_identity(row) if isinstance(row, dict) else None
            if key in pending:
                row = {**row, "content": copy.deepcopy(pending.pop(key))}
            restored.append(row)
        return restored


def _row_identity(row: dict) -> tuple:
    from session_rules.turns import ABSORBED_MESSAGE_UIDS, message_uid_or_none, uid_list
    return row.get("role"), message_uid_or_none(row), tuple(uid_list(row.get(ABSORBED_MESSAGE_UIDS)))


def _stored_form(role: Any, content: Any) -> Any:
    """``content`` as storing it and reading it back yields: images and audio become their text markers, lone
    surrogates become U+FFFD, and user/assistant text is sanitized and stripped on load. A live row the session
    flushed unedited equals its row."""
    from agent.message_sanitization import _sanitize_surrogates
    from session_rules.turns import _durable_content, _loaded_view_content, decode_content
    durable = _durable_content(content)
    if isinstance(durable, str):
        durable = _sanitize_surrogates(durable)
    return _loaded_view_content(role, decode_content(durable))


def _replay_view(row: dict, owned_calls: set, content: Any = None) -> Optional[tuple]:
    """What a kept row says to the model and which stored rows it names: role, content in its stored form (or
    ``content`` when given), tool pairing, each tool call's id/name/arguments, its identities, and whether it is a
    replay-only notice. ``None`` for a notice naming no call in the tail (replay drops it)."""
    from session_rules.recovery import is_projected_orphan
    from session_rules.turns import ABSORBED_MESSAGE_UIDS, message_uid_or_none, uid_list

    notice = is_projected_orphan(row)
    if notice and row.get("tool_call_id") not in owned_calls:
        return None
    calls = tuple((c.get("id"), (c.get("function") or {}).get("name"), (c.get("function") or {}).get("arguments"))
                  for c in row.get("tool_calls") or () if isinstance(c, dict))
    text = _stored_form(row.get("role"), row.get("content") if content is None else content)
    return (row.get("role"), text, row.get("tool_call_id"), calls, message_uid_or_none(row),
            tuple(uid_list(row.get(ABSORBED_MESSAGE_UIDS))), notice)


def _adopted_head(adopted: list, verbatim_tail: Optional[list], parent_session_id: str) -> list:
    """The part of an adopted durable parent to summarize. ``/compress here N`` hands rotation only the head, so the
    parent always looks grown and also carries the kept exchanges: cut it at the earliest row naming a kept row by
    ``message_uid`` or an absorbed uid (a resume merge may sit on either side) and make everything from there, later
    appends included, the tail. Only when the parent's rows from there, projected the way a resume projects
    stored rows (merges, UNKNOWN notices for interrupted calls), open with exactly the kept rows: text, tool call
    arguments and notices alike. A merge naming a row never stored, any edit, a receipt or turn stored since the
    tail was loaded that changes its projection, or a row with no identity leaves the parent whole (a repeat beats
    a lost row). The new tail is that projection, so its notices survive; its rows keep their stored markers (they
    are the parent's rows), so an exit that publishes nothing hands them back once, never beside the caller's
    copies."""
    if not isinstance(verbatim_tail, RetainedTail) or not verbatim_tail:
        return adopted
    from session_rules.recovery import is_projected_orphan
    from session_rules.turns import ABSORBED_MESSAGE_UIDS, message_uid_or_none, repair_message_sequence, uid_list

    def _uids(row: dict) -> set:
        return {message_uid_or_none(row), *uid_list(row.get(ABSORBED_MESSAGE_UIDS))} - {None}

    at = {uid: i for i, row in reversed(list(enumerate(adopted))) for uid in _uids(row)}
    named = [_uids(row) for row in verbatim_tail if not is_projected_orphan(row)]
    if not named or not all(uids and uids <= at.keys() for uids in named):
        return adopted
    if not (cut := min(at[u] for uids in named for u in uids)):
        return adopted
    owned = {c.get("id") for row in verbatim_tail for c in row.get("tool_calls") or () if isinstance(c, dict)}
    # Compare the held snapshot before adding late rows. A late user turn would otherwise merge
    # into the unanswered prompt; a receipt would replace its call's projected UNKNOWN notice.
    last = max(at[u] for uids in named for u in uids) + 1
    projected = copy.deepcopy(adopted[cut:last])
    repair_message_sequence(None, projected, store_read=True)

    def _views(rows: list) -> list:
        return [(row, view) for row in rows if (view := _replay_view(row, owned)) is not None]

    def _same(held_view: tuple, stored: tuple) -> bool:
        # A persist override stores the clean prompt and keeps the bytes the live row still holds as api_content.
        row, view = stored
        return held_view == view or ("api_content" in row and held_view == _replay_view(row, owned, row["api_content"]))

    held = _views(verbatim_tail)
    stored = _views(projected)
    if len(stored) != len(held) or not all(_same(view, entry) for (_, view), entry in zip(held, stored)):
        return adopted
    # Storage replaces media with text markers. A matching marker proves the cut, not that the open chat should
    # discard the original attachment, but the re-cut rows are what the child stores and memory reads: keep the
    # markers here and the live attachment (a part list or a tool's ``_multimodal`` envelope) beside them.
    live_media = {
        _row_identity(saved): copy.deepcopy(live["content"])
        for (live, _), (saved, _) in zip(held, stored) if not isinstance(live.get("content"), (str, type(None)))}
    # Resolve a contiguous receipt run together with its calls, re-projected from the stored rows (a projection
    # already merged and noticed would lose an unanswered call). The ordinary replay code owns alias matching,
    # occurrence IDs and result ordering; repairing the run alone loses receipts.
    from session_rules.recovery import tool_run_end
    end = tool_run_end(adopted, last)
    if end != last:
        projected = copy.deepcopy(adopted[cut:end])
        repair_message_sequence(None, projected, store_read=True)
    later = copy.deepcopy(adopted[end:])
    repair_message_sequence(None, later, store_read=True)
    tail = [*projected, *later]

    def _inventory(rows: list) -> tuple:
        calls = {c.get("id") for row in rows for c in row.get("tool_calls") or () if isinstance(c, dict)}
        receipts = [message_uid_or_none(row) or (row.get("tool_call_id"), str(row.get("content")))
                    for row in rows if row.get("role") == "tool" and not is_projected_orphan(row)]
        return calls, receipts

    # A call or receipt stored from the cut on that this projection drops (a result past a later turn, say)
    # leaves the parent whole: the summary then reads it, and a repeat beats a lost row.
    (source_calls, source_receipts), (kept_calls, kept_receipts) = _inventory(adopted[cut:]), _inventory(tail)
    if not (source_calls <= kept_calls and len(kept_receipts) >= len(source_receipts)
            and set(source_receipts) <= set(kept_receipts)):
        return adopted
    verbatim_tail.live_media = live_media
    verbatim_tail[:] = tail
    verbatim_tail.adopted_parent = parent_session_id
    return adopted[:cut]


def _reopen_orphaned_parent(session_db: Any, session_id: str, store: Any = None) -> None:
    """Reopen a compression-ended parent that has no continuation and no lease holder."""
    orphan_reopener = getattr(type(session_db), "reopen_orphaned_compression_session", None)
    if store is None and not callable(orphan_reopener):
        return
    try:
        if store is not None:
            reopened = store.lineage.reopen_orphaned_compression(session_id)
        else:
            assert callable(orphan_reopener)
            reopened = orphan_reopener(session_db, session_id)
        if reopened:
            logger.warning("compression recovery: reopened orphaned session=%s with no continuation", session_id)
    except Exception as exc:
        logger.warning("orphaned compression session reopen failed for %s: %s", session_id, exc)


def _parent_deliberately_ended(session_db: Any, session_id: str, store: Any = None) -> bool:
    """True when the parent row was ended by a non-automatic reason. Fails OPEN: an
    unreadable row must not turn a cheap guard into a new way to lose compression."""
    reader = getattr(session_db, "get_session", None)
    if store is None and not callable(reader):
        return False
    try:
        from persistence.conversation.sessions import is_automatic_end_reason
        if store is not None:
            record = store.sessions.get(session_id)
            ended_at, end_reason = (None, None) if record is None else (record.ended_at, record.end_reason)
        else:
            assert callable(reader)
            row = reader(session_id) or {}
            ended_at, end_reason = row.get("ended_at"), row.get("end_reason")
        return ended_at is not None and not is_automatic_end_reason(end_reason)
    except Exception:  # health: allow BLE001 -- the guard fails open: an unreadable row never blocks compression
        return False
