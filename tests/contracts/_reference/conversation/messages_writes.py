"""Transcript writes of the in-memory message reference: appends, detached results, replace, in-place row edits, reactions and the compression-failure cooldown."""

from __future__ import annotations

import copy
import time
from dataclasses import replace
from typing import Any, Callable, Mapping, Optional, Sequence

from persistence import CooldownRestoreRefused, ProfileScope, RowVisibility
from persistence.conversation.messages import (
    BatchAppendProgress,
    BatchAppendResult,
    CooldownSnapshot,
    DelegationDelivery,
    DeleteMessageScope,
    DeleteMessagesResult,
    MarkerPurgeReport,
    NewMessage,
    Reaction,
    ReplaceMode,
    ReplaceResult,
    RowDisposition,
    RowOutcome,
    RowUids,
    UnseenReaction,
)
from persistence.core.identity import JsonValue, MessageId, SessionId
from session_rules.turns import TYPED_ASK

from . import _turn_policy as policy
from .messages_base import MessageBase
from .transcript_store import (
    _LIVE_MISSING_METADATA,
    _METADATA_FIELDS,
    _IDENTITY_FIELDS,
    _OWNED_FIELDS,
    _Cooldown,
    _decoded_row,
    _payload,
    _row_outcome,
    _row_snapshot,
    _stamp_tool_call_uids,
    _stored_content,
    _StoredRow,
    _Transcript,
    compression_ancestors,
    insert_rows,
    resume_lineage,
    row_stamp,
    rows_of,
)
from .messages_compact import row_identity

_DELIVERY_KINDS = ("async_delegation_complete", "hidden")


def _resolve_target(target: _StoredRow, message: NewMessage) -> RowOutcome:
    """One batch row resolved onto the stored row it names (``agent.transcript_repair.resolve_and_repair_transcript_batch``)."""
    message = copy.deepcopy(message)
    if message.db_row_snapshot is not None:
        if _row_snapshot(target.message) != message.db_row_snapshot:
            # Another writer changed the payload after the caller's flush: adopt its durable version, write nothing.
            return _row_outcome(target, RowDisposition.ADOPTED, _decoded_row(target.message))
        # Still what the caller committed: the caller's owned payload wins; the stored timestamp, other writers' metadata and the identity columns the caller does not carry stay.
        kept = {name: getattr(target.message, name) for name in _METADATA_FIELDS}
        kept.update({name: getattr(message, name) or getattr(target.message, name) for name in _IDENTITY_FIELDS})
        # The typed-ask stamp names the content it was taken from: new content the caller sends without it removes it.
        stamped = kept["display_metadata"] or {}
        if (stamped.get(TYPED_ASK) is not None and _payload(message).content != target.message.content
                and (message.display_metadata or {}).get(TYPED_ASK) is None):
            kept["display_metadata"] = {k: v for k, v in stamped.items() if k != TYPED_ASK} or None
        target.message = replace(_payload(message, keep_reasoning=message.role == "assistant"), role=target.message.role,
                                 timestamp=target.message.timestamp, **kept)
        lent: dict[str, JsonValue] = {name: getattr(target.message, name) for name in _LIVE_MISSING_METADATA
                                      if getattr(message, name) is None and getattr(target.message, name) is not None}
        return _row_outcome(target, RowDisposition.REPAIRED, {**lent, "_metadata_only": True} if lent else None)
    if message.role == "assistant" and policy.is_content_blank(target.message.content):
        # The provider streamed nothing before the first flush: fill the blank row's content in place, counters untouched.
        target.message = replace(target.message, content=message.content)
        return _row_outcome(target, RowDisposition.REPAIRED)
    if message.role == "assistant":
        # A concurrent winner already holds content the model saw: adopt its content only, never overwrite.
        return _row_outcome(target, RowDisposition.ADOPTED, {"content": target.message.content, "_content_only": True})
    return _row_outcome(target, RowDisposition.REPAIRED)


def _merge_patch(target: Mapping[str, JsonValue], patch: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """*patch* merged into *target* as a JSON merge patch (RFC 7396, SQLite's ``json_patch``): its keys win, a ``None`` value removes the key, nested objects merge."""
    merged = dict(target)
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, Mapping):
            merged[key] = _merge_patch(merged[key] if isinstance(merged.get(key), Mapping) else {}, value)
        else:
            merged[key] = value
    return merged


def _repair_target(transcript: _Transcript, message: NewMessage) -> Optional[_StoredRow]:
    """The same-role row ``message.repair_target`` names: itself while active, else the one active clone a compaction made of it, else the addressed row; ``None`` inserts fresh."""
    if message.repair_target is None:
        return None
    original = transcript.find(int(message.repair_target))
    if original is None or original.message.role != message.role:
        return None
    if original.visibility is RowVisibility.ACTIVE:
        return original
    clones = [r for r in transcript.rows if r.visibility is RowVisibility.ACTIVE and r.id != original.id and r.message == original.message]
    return clones[0] if len(clones) == 1 else original


# What a restore may leave off a copy of a stored row: the row's value stands in for a falsy one.
_RESTORE_MAY_OMIT = ("token_count", "compressed_summary", "tool_call_uids", "absorbed_message_uids")
# The columns a restored copy must replay exactly: the owned payload, its uid maps and the replay sidecars.
_REPLAY_FIELDS = (*_OWNED_FIELDS, "tool_call_uids", "absorbed_message_uids", "api_content", "codex_reasoning_items")


def _same_as_stored(message: NewMessage, stored: NewMessage) -> bool:
    """``message`` stored now would replay exactly as ``stored`` (``resolve_and_repair_transcript_batch``'s ``_same_as_stored``): the stored content seen as a load returns it, and the stored values standing in for what a restore may leave off."""
    candidate = _payload(message, keep_reasoning=message.role == "assistant")
    standing_in = {name: getattr(stored, name) for name in _RESTORE_MAY_OMIT if not getattr(message, name)}
    if candidate.content == _stored_content(policy.loaded_view(stored.role, stored.content)):
        standing_in["content"] = stored.content
    candidate = replace(candidate, **standing_in)
    return all(getattr(candidate, name) == getattr(stored, name) for name in _REPLAY_FIELDS)


def _restored_row(transcript: _Transcript, message: NewMessage) -> Optional[_StoredRow]:
    """The active row a restored batch row is a copy of (the durable-uid guard of ``resolve_and_repair_transcript_batch``): a ``restored_from_store`` row without a row address or version whose uid names an active row it replays exactly like; the newest active row of its role with that uid stands for it. ``None`` inserts fresh."""
    if not message.restored_from_store or message.repair_target is not None or message.db_row_snapshot is not None or not message.message_uid:
        return None
    active = [row for row in transcript.rows if row.visibility is RowVisibility.ACTIVE and row.message.message_uid == message.message_uid]
    if not any(_same_as_stored(message, row.message) for row in active):
        return None
    same_role = [row for row in active if row.message.role == message.role]
    return same_role[-1] if same_role else None


_DELETE_BOOKKEEPING_ROLES = ("system", "session_meta")


def _ref_row_tc_ids(row: _StoredRow) -> set[str]:
    ids: set[str] = set()
    for tc in row.message.tool_calls:
        if isinstance(tc, Mapping):
            raw_id = tc.get("id")
            if isinstance(raw_id, str) and raw_id:
                ids.add(raw_id)
    return ids


def _ref_row_uids(row: _StoredRow) -> set[str]:
    uids_set: set[str] = set()
    if row.message.message_uid:
        uids_set.add(row.message.message_uid)
    for absorbed in row.message.absorbed_message_uids:
        if absorbed:
            uids_set.add(absorbed)
    return uids_set


def _ref_expand_delete_ids(rows: list[_StoredRow], seed_ids: set[int]) -> set[int]:
    del_ids: set[int] = set(seed_ids)
    tc_ids: set[str] = set()
    uids: set[str] = set()
    row_tc_map: dict[int, set[str]] = {
        int(r.id): _ref_row_tc_ids(r) for r in rows if r.message.role == "assistant"
    }
    changed = True
    while changed:
        changed = False
        for r in rows:
            rid = int(r.id)
            if rid not in del_ids:
                continue
            r_uids = _ref_row_uids(r)
            if not r_uids.issubset(uids):
                uids.update(r_uids)
                changed = True
            if r.message.role == "assistant":
                r_tcs = row_tc_map.get(rid, set())
                if not r_tcs.issubset(tc_ids):
                    tc_ids.update(r_tcs)
                    changed = True
            elif r.message.role == "tool" and r.message.tool_call_id and r.message.tool_call_id not in tc_ids:
                tc_ids.add(r.message.tool_call_id)
                changed = True
        for r in rows:
            rid = int(r.id)
            if rid in del_ids:
                continue
            if r.message.message_uid and r.message.message_uid in uids:
                del_ids.add(rid)
                changed = True
                continue
            if r.message.role == "assistant":
                r_tcs = row_tc_map.get(rid, set())
                if r_tcs and (r_tcs & tc_ids):
                    del_ids.add(rid)
                    tc_ids.update(r_tcs)
                    changed = True
            elif r.message.role == "tool" and r.message.tool_call_id and r.message.tool_call_id in tc_ids:
                del_ids.add(rid)
                changed = True
    return del_ids


def _ref_is_exchange_boundary_row(row: _StoredRow) -> bool:
    return row.message.role in _DELETE_BOOKKEEPING_ROLES or bool(row.message.compressed_summary)


def _ref_select_exchange_ids(owner_rows: list[_StoredRow], target_row: _StoredRow) -> set[int]:
    if _ref_is_exchange_boundary_row(target_row):
        return {int(target_row.id)}
    partition = [
        r for r in owner_rows
        if (r.visibility is RowVisibility.ACTIVE) == (target_row.visibility is RowVisibility.ACTIVE)
    ]
    target_idx = next(i for i, r in enumerate(partition) if int(r.id) == int(target_row.id))
    start = target_idx
    while start > 0 and partition[start].message.role != "user":
        if _ref_is_exchange_boundary_row(partition[start - 1]):
            break
        start -= 1
    end = target_idx + 1
    while (
        end < len(partition)
        and partition[end].message.role != "user"
        and not _ref_is_exchange_boundary_row(partition[end])
    ):
        end += 1
    return {int(partition[i].id) for i in range(start, end)}


def _ref_collect_new_uids(rows: list[_StoredRow], delete_ids: set[int], seen_uids: set[str]) -> set[str]:
    new_uids: set[str] = set()
    for r in rows:
        if int(r.id) not in delete_ids:
            continue
        for uid in _ref_row_uids(r):
            if uid not in seen_uids:
                seen_uids.add(uid)
                new_uids.add(uid)
    return new_uids


def _prestamped(messages: Sequence[NewMessage]) -> list[NewMessage]:
    """Tool-call uids stamped over the whole batch before it is chunked, so a result pairs with its call across a chunk boundary."""
    index: dict[str, str] = {}
    return [_stamp_tool_call_uids(message, index) for message in messages]


class MessageWritesMixin(MessageBase):
    """Appends, detached results, replace, row edits, reactions and the cooldown."""

    def append(self, session_id: SessionId, message: NewMessage, *,
               turn_lease_holder: Optional[str] = None, turn_lease_ttl_seconds: float = 300.0) -> MessageId:
        scope = self._backend.scope
        # Only the fields ``append_message`` takes are stored: given tool-call uids, absorbed uids and ``data_use`` are dropped.
        message = replace(message, tool_call_uids=None, tool_call_uid=None, absorbed_message_uids=(), data_use=())
        with self._write_transaction(scope):
            self._write_guards(scope, session_id, turn_lease_holder=turn_lease_holder, ttl=turn_lease_ttl_seconds)
            return MessageId(insert_rows(self._ns(scope), self._created(scope, session_id), [message], keep_reasoning=True)[0].id)

    def append_batch(self, session_id: SessionId, messages: Sequence[NewMessage], *,
                     turn_lease_holder: Optional[str] = None, chunk_rows: Optional[int] = None,
                     turn_lease_ttl_seconds: float = 300.0) -> BatchAppendResult:
        scope = self._backend.scope
        if not messages:
            return BatchAppendResult(outcomes=())
        stamped, chunks = list(messages), [messages]
        if chunk_rows is not None and len(messages) > chunk_rows:
            stamped = _prestamped(messages)
            chunks = [stamped[start:start + chunk_rows] for start in range(0, len(stamped), chunk_rows)]
        outcomes: list[RowOutcome] = []
        try:
            for chunk in chunks:
                with self._write_transaction(scope):
                    outcomes.extend(self._append_chunk(scope, session_id, chunk, turn_lease_holder, turn_lease_ttl_seconds))
        except BaseException as exc:
            committed = [RowUids(o.message_uid, o.tool_call_uids, o.tool_call_uid) for o in outcomes]
            pending = [RowUids(m.message_uid, m.tool_call_uids, m.tool_call_uid) for m in stamped[len(outcomes):]]
            exc.batch_progress = BatchAppendProgress(outcomes=tuple(outcomes), uids=(*committed, *pending))  # type: ignore[attr-defined]
            raise
        return BatchAppendResult(outcomes=tuple(outcomes))

    def _append_chunk(self, scope: ProfileScope, session_id: SessionId, messages: Sequence[NewMessage], turn_lease_holder: Optional[str],
                      ttl: float) -> list[RowOutcome]:
        """One batch transaction: the guards, every row resolved onto the row it names, then the fresh rows inserted in batch order."""
        self._write_guards(scope, session_id, turn_lease_holder=turn_lease_holder, ttl=ttl)
        transcript = self._created(scope, session_id)
        resolved: list[Optional[RowOutcome]] = []
        fresh: list[NewMessage] = []
        for message in messages:
            target = _repair_target(transcript, message)
            if target is None and (restored := _restored_row(transcript, message)) is not None:
                # The writer's own durable row handed back: nothing is written.
                resolved.append(_row_outcome(restored, RowDisposition.REPAIRED))
                continue
            if target is None:
                resolved.append(None)
                fresh.append(message)
                continue
            calls_before, payload_before = len(target.message.tool_calls), target.message
            resolved.append(_resolve_target(target, message))
            if target.message is not payload_before:
                self._bump_transcript_revision(scope, session_id)
            if target.visibility is RowVisibility.ACTIVE:
                # A rewrite in place is not an insert: the counters keep the calls they counted.
                transcript.counter_skew_tool_calls += calls_before - len(target.message.tool_calls)
        inserted = iter(insert_rows(self._ns(scope), transcript, fresh))
        return [outcome if outcome is not None else _row_outcome(next(inserted), RowDisposition.APPENDED) for outcome in resolved]

    def _append_detached(self, scope: ProfileScope, session_id: SessionId, content: str, display_kind: str, metadata: Mapping[str, JsonValue],
                         match: Callable[[NewMessage], bool]) -> MessageId:
        """A result that arrived between turns recorded once as a user row (``SessionDetachedResultsMixin._append_detached_result``): a row ``match`` finds in the session or its compression ancestors, any visibility, is returned instead; a new insert refuses under a live turn lease or on a session closed by compression."""
        for _sid, row in rows_of(self._backend, scope, compression_ancestors(self._backend, scope, str(session_id))):
            if match(row.message):
                return MessageId(row.id)
        message = NewMessage(role="user", content=content, timestamp=time.time(), display_kind=display_kind, display_metadata=dict(metadata))
        with self._write_transaction(scope):
            self._write_guards(scope, session_id, reject_live=("turn",))
            return MessageId(insert_rows(self._ns(scope), self._created(scope, session_id), [message], keep_reasoning=True)[0].id)

    def _attempt_request(self, session_id: SessionId, message_uid: str) -> Optional[_StoredRow]:
        transcript = self._transcript(self._backend.scope, session_id)
        if transcript is None:
            return None
        return next((r for r in reversed(transcript.active())
                     if r.message.role == "assistant" and r.message.message_uid == message_uid), None)

    def record_tool_attempt(self, session_id: SessionId, *, message_uid: str, call_id: str, call_uid: str,
                            attempt_uid: str, turn_lease_holder: str) -> bool:
        if not all((message_uid, call_id, call_uid, attempt_uid, turn_lease_holder)):
            return False
        scope = self._backend.scope
        with self._write_transaction(scope):
            self._write_guards(scope, session_id, turn_lease_holder=turn_lease_holder, insert=False)
            row = self._attempt_request(session_id, message_uid)
            if row is None or (row.message.tool_call_uids or {}).get(call_id) != call_uid:
                return False
            attempts = row.tool_attempts.setdefault(call_uid, set())
            if attempt_uid in attempts:
                return False
            attempts.add(attempt_uid)
            return True

    def tool_attempt_counts(self, session_id: SessionId, message_uid: str) -> dict[str, int]:
        row = self._attempt_request(session_id, message_uid)
        return {} if row is None else {uid: len(attempts) for uid, attempts in row.tool_attempts.items()}

    def append_delegation_delivery(self, session_id: SessionId, delivery: DelegationDelivery) -> MessageId:
        scope = self._backend.scope
        delegation_id, notice = delivery.identity
        kind = "hidden" if delivery.metadata.get("presentation_suppressed") else "async_delegation_complete"

        def match(message: NewMessage) -> bool:
            meta = message.display_metadata or {}
            stored_notice = meta.get("delivery_notice")
            return (message.display_kind in _DELIVERY_KINDS and meta.get("delegation_id") == delegation_id
                    and ("" if stored_notice is None else stored_notice) == notice)

        return self._append_detached(scope, session_id, delivery.content, kind, delivery.metadata, match)

    def append_completion_note(self, session_id: SessionId, admission_id: str, content: str, display_kind: str,
                               metadata: Mapping[str, JsonValue]) -> MessageId:
        scope = self._backend.scope
        return self._append_detached(scope, session_id, content, display_kind, {**metadata, "completion_admission": admission_id},
                                     lambda message: (message.display_metadata or {}).get("completion_admission") == admission_id)

    def replace_transcript(self, session_id: SessionId, messages: Sequence[NewMessage], mode: ReplaceMode, *,
                           reject_active_turn_lease: bool = False) -> ReplaceResult:
        scope = self._backend.scope
        with self._write_transaction(scope):
            self._write_guards(scope, session_id, reject_live=("compaction", "turn") if reject_active_turn_lease else (), insert=bool(messages))
            transcript = self._created(scope, session_id)
            # Every mode ends with the store's absolute counter SET over the rows left active.
            transcript.recount()
            kept: list[_StoredRow] = []
            if mode is ReplaceMode.DESTRUCTIVE:
                transcript.rows = []
            elif mode is ReplaceMode.PRESERVE_EXISTING_ARCHIVE:
                transcript.rows = [r for r in transcript.rows if r.visibility is not RowVisibility.ACTIVE]
            else:
                live = transcript.active()
                for row, message in zip(live, messages):
                    m = row.message
                    if row_identity(m.role, m.content, m.tool_call_id, m.tool_calls) != row_identity(message.role, message.content, message.tool_call_id, message.tool_calls):
                        break
                    kept.append(row)
                for row in live[len(kept):]:
                    row.visibility = RowVisibility.REWOUND
            inserted = insert_rows(self._ns(scope), transcript, messages[len(kept):])
        # A kept row is stamped with only its stored id and uid: its stamp has no snapshot.
        return ReplaceResult(rows=(*(replace(row_stamp(row), db_row_snapshot=None) for row in kept), *(row_stamp(row) for row in inserted)))

    def clear_transcript(self, session_id: SessionId) -> None:
        transcript = self._transcript(self._backend.scope, session_id)
        if transcript is not None:
            transcript.rows = []
            transcript.recount()

    def _find_delete_owner(
        self, scope: ProfileScope, lineage_ids: list[str], message_id: int,
    ) -> tuple[Optional[str], Optional[_Transcript], list[_StoredRow], Optional[_StoredRow]]:
        for seg_sid in lineage_ids:
            seg_tx = self._transcript(scope, SessionId(seg_sid))
            if seg_tx is None:
                continue
            seg_rows = sorted(seg_tx.rows, key=lambda r: int(r.id))
            found = next((r for r in seg_rows if int(r.id) == message_id), None)
            if found is not None:
                return seg_sid, seg_tx, seg_rows, found
        return None, None, [], None

    def _propagate_deleted_uids(
        self, scope: ProfileScope, lineage_ids: list[str], initial_uids: set[str], total_deleted_ids: set[int],
    ) -> None:
        seen_uids = set(initial_uids)
        pending_uids = set(initial_uids)
        while pending_uids:
            uid_set = set(pending_uids)
            pending_uids.clear()
            for seg_sid in lineage_ids:
                seg_tx = self._transcript(scope, SessionId(seg_sid))
                if seg_tx is None:
                    continue
                seg_rows = sorted(seg_tx.rows, key=lambda r: int(r.id))
                seg_seed = {
                    int(r.id) for r in seg_rows if r.message.message_uid and r.message.message_uid in uid_set
                }
                if not seg_seed:
                    continue
                seg_del = _ref_expand_delete_ids(seg_rows, seg_seed)
                seg_tx.rows = [r for r in seg_tx.rows if int(r.id) not in seg_del]
                seg_tx.recount()
                self._bump_transcript_revision(scope, SessionId(seg_sid))
                total_deleted_ids.update(seg_del)
                pending_uids.update(_ref_collect_new_uids(seg_rows, seg_del, seen_uids))

    def delete_message(self, session_id: SessionId, message_id: MessageId, *,
                       scope: DeleteMessageScope = DeleteMessageScope.MESSAGE,
                       reject_active_turn_lease: bool = True,
                       reject_active_compression_lock: bool = True) -> DeleteMessagesResult:
        p_scope = self._backend.scope
        reject_live: tuple[str, ...] = tuple(
            k for k, on in (("compaction", reject_active_compression_lock), ("turn", reject_active_turn_lease)) if on
        )
        with self._write_transaction(p_scope):
            self._write_guards(p_scope, session_id, reject_live=reject_live, insert=False)
            transcript = self._transcript(p_scope, session_id)
            if transcript is None or not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0:
                return DeleteMessagesResult(deleted_ids=(), remaining_message_count=0, has_compressed_summary=False)
            lineage_ids = list(reversed(resume_lineage(self._backend, p_scope, str(session_id))))
            if str(session_id) not in lineage_ids:
                lineage_ids = [str(session_id), *lineage_ids]

            owner_sid, owner_tx, owner_rows, target_row = self._find_delete_owner(p_scope, lineage_ids, int(message_id))
            if target_row is None or owner_tx is None or owner_sid is None:
                active = transcript.active()
                return DeleteMessagesResult(
                    deleted_ids=(),
                    remaining_message_count=len(active),
                    has_compressed_summary=any(r.message.compressed_summary for r in active),
                )

            initial_ids = (
                _ref_select_exchange_ids(owner_rows, target_row)
                if scope is DeleteMessageScope.EXCHANGE
                else {int(target_row.id)}
            )
            owner_delete_ids = _ref_expand_delete_ids(owner_rows, initial_ids)
            owner_tx.rows = [r for r in owner_tx.rows if int(r.id) not in owner_delete_ids]
            owner_tx.recount()
            self._bump_transcript_revision(p_scope, SessionId(owner_sid))

            total_deleted_ids: set[int] = set(owner_delete_ids)
            deleted_uids = _ref_collect_new_uids(owner_rows, owner_delete_ids, set())
            if deleted_uids:
                self._propagate_deleted_uids(p_scope, lineage_ids, deleted_uids, total_deleted_ids)

            remaining = transcript.active()
            return DeleteMessagesResult(
                deleted_ids=tuple(MessageId(i) for i in sorted(total_deleted_ids)),
                remaining_message_count=len(remaining),
                has_compressed_summary=any(r.message.compressed_summary for r in remaining),
            )

    def _active_row(self, scope: ProfileScope, session_id: SessionId, message_id: MessageId, role: Optional[str] = None) -> Optional[_StoredRow]:
        row = self._row_in_session(scope, session_id, message_id)
        if row is None or row.visibility is not RowVisibility.ACTIVE or (role is not None and row.message.role != role):
            return None
        return row

    def set_user_message_content(self, session_id: SessionId, message_id: MessageId, content: JsonValue, display_metadata: Optional[Mapping[str, JsonValue]] = None) -> bool:
        scope = self._backend.scope
        row = self._active_row(scope, session_id, message_id, "user")
        if row is None:
            return False
        if display_metadata is None:
            row.message = replace(row.message, content=_payload(replace(row.message, content=content)).content)
        else:
            merged = _merge_patch(row.message.display_metadata or {}, display_metadata)
            stored = _payload(replace(row.message, content=content, display_metadata=merged))
            row.message = replace(row.message, content=stored.content, display_metadata=stored.display_metadata, api_content=None)
        self._bump_transcript_revision(scope, session_id)
        return True

    def deactivate_message(self, session_id: SessionId, message_id: MessageId) -> bool:
        scope = self._backend.scope
        row = self._row_in_session(scope, session_id, message_id)
        if row is None:
            return False
        if row.visibility is RowVisibility.ACTIVE:
            self._deactivate(scope, session_id, row)
        return True

    def _deactivate(self, scope: ProfileScope, session_id: SessionId, row: _StoredRow) -> None:
        """Mark one active row rewound; the store's UPDATE touches no counter, so the counters still include the row and its calls."""
        row.visibility = RowVisibility.REWOUND
        transcript = self._created(scope, session_id)
        transcript.counter_skew_messages += 1
        transcript.counter_skew_tool_calls += len(row.message.tool_calls)

    def deactivate_messages_by_display_kind(self, session_id: SessionId, display_kind: str) -> int:
        scope = self._backend.scope
        transcript = self._transcript(scope, session_id)
        if transcript is None or not display_kind:
            return 0
        matched = [row for row in transcript.active() if row.message.display_kind == display_kind]
        for row in matched:
            self._deactivate(scope, session_id, row)
        return len(matched)

    def pending_reply_holds(self, session_id: SessionId) -> tuple[tuple[str, str], ...]:
        transcript = self._transcript(self._backend.scope, session_id)
        owners = {(row.message.display_metadata['pending_silence_turn'], row.message.display_metadata['silence_admission_id'])
                  for row in transcript.rows if row.visibility is not RowVisibility.REWOUND
                  and row.message.role == 'assistant' and row.message.display_kind == 'hidden'
                  and row.message.display_metadata
                  and isinstance(row.message.display_metadata.get('pending_silence_turn'), str)
                  and isinstance(row.message.display_metadata.get('silence_admission_id'), str)} if transcript else set()
        return tuple(sorted(owners))

    def settle_reply_visibility(self, session_id: SessionId, message_id: MessageId | None, *, turn_id: str, hidden: bool) -> bool:
        scope = self._backend.scope
        transcript = self._transcript(scope, session_id)
        rows = [row for row in transcript.rows if row.visibility is not RowVisibility.REWOUND
                and row.message.role == 'assistant' and (message_id is None or row.id == message_id)
                and turn_id in ((row.message.display_metadata or {}).get('pending_silence_turn'),
                                (row.message.display_metadata or {}).get('settled_silence_turn'))] if transcript else []
        kind = 'hidden' if hidden else None
        if not rows or not turn_id:
            return False
        for row in rows:
            metadata = row.message.display_metadata or {}
            if metadata.get('pending_silence_turn') == turn_id:
                if row.message.display_kind != 'hidden':
                    return False
            elif metadata.get('settled_silence_turn') != turn_id or row.message.display_kind != kind:
                return False
        for row in rows:
            metadata = dict(row.message.display_metadata or {})
            metadata.pop('pending_silence_turn', None)
            metadata['settled_silence_turn'] = turn_id
            row.message = replace(row.message, display_kind=kind, display_metadata=metadata)
        self._bump_transcript_revision(scope, session_id)
        return True

    def set_latest_matching_message_display_kind(self, session_id: SessionId, *, role: str, content: str, display_kind: Optional[str],
                                                 display_metadata: Optional[Mapping[str, JsonValue]] = None) -> bool:
        scope = self._backend.scope
        transcript = self._transcript(scope, session_id)
        if transcript is None or not session_id or not content or not (display_kind or display_metadata):
            return False
        stored = _payload(NewMessage(role=role, content=content)).content
        for row in reversed(transcript.active()):
            if row.message.role == role and row.message.content == stored:
                metadata = copy.deepcopy(dict(display_metadata)) if display_metadata else None
                row.message = replace(row.message, display_kind=display_kind or row.message.display_kind,
                                      display_metadata=metadata)
                self._bump_transcript_revision(scope, session_id)
                return True
        return False

    def merge_message_display_metadata(self, session_id: SessionId, message_id: MessageId, *,
                                       display_kind: Optional[str],
                                       display_metadata: Optional[Mapping[str, JsonValue]] = None) -> bool:
        scope = self._backend.scope
        row = self._active_row(scope, session_id, message_id)
        if row is None or not (display_kind or display_metadata):
            return False
        merged = _merge_patch(row.message.display_metadata or {}, display_metadata or {})
        stored = _payload(replace(row.message, display_metadata=merged or None))
        row.message = replace(row.message, display_kind=display_kind or row.message.display_kind,
                              display_metadata=stored.display_metadata)
        self._bump_transcript_revision(scope, session_id)
        return True

    def set_latest_user_api_content(self, session_id: SessionId, content: JsonValue, api_content: str) -> bool:
        scope = self._backend.scope
        transcript = self._transcript(scope, session_id)
        newest = next((row for row in reversed(transcript.active()) if row.message.role == "user"), None) if transcript else None
        return newest is not None and self._stamp_api_content(scope, session_id, newest, content, api_content)

    def set_message_api_content(self, session_id: SessionId, message_id: MessageId, content: JsonValue, api_content: str) -> bool:
        scope = self._backend.scope
        row = self._active_row(scope, session_id, message_id, "user")
        return row is not None and self._stamp_api_content(scope, session_id, row, content, api_content)

    def _stamp_api_content(self, scope: ProfileScope, session_id: SessionId, row: _StoredRow, content: JsonValue, api_content: str) -> bool:
        """Stamp the sidecar when the row still holds ``content`` as the store compares it (both sides encoded)."""
        if row.message.content != _payload(NewMessage(role="user", content=content)).content:
            return False
        row.message = replace(row.message, api_content=api_content)
        self._bump_transcript_revision(scope, session_id)
        return True

    def purge_stale_tool_call_markers(self, *, dry_run: bool = False, backup: bool = True) -> MarkerPurgeReport:
        scope = self._backend.scope
        owned = sorted(
            ((sid, row) for sid, transcript in self._ns(scope)["transcripts"].items() for row in transcript.rows
             if row.message.role == "assistant" and row.message.tool_calls and isinstance(row.message.content, str)
             and policy.STALE_TOOL_CALL_MARKER_RE.fullmatch(row.message.content.strip())),
            key=lambda pair: pair[1].id)
        matches = [row for _sid, row in owned]
        if not dry_run:
            for sid, row in owned:
                row.message = replace(row.message, content="")
                self._bump_transcript_revision(scope, SessionId(sid))
        # No physical snapshot facility on this backend: ``backup_path`` is None whatever ``backup`` says.
        return MarkerPurgeReport(dry_run=dry_run, rows_affected=len(matches), row_ids=tuple(MessageId(r.id) for r in matches), backup_path=None)

    def _visible_lineage_row(self, scope: ProfileScope, session_id: SessionId, message_id: MessageId) -> Optional[_StoredRow]:
        """The row a client can see under the session's display resume: an active or compaction-archived row of any segment of its resume lineage (``SessionMessagesMixin._reaction_row_query``)."""
        for _sid, row in rows_of(self._backend, scope, resume_lineage(self._backend, scope, str(session_id))):
            if row.id == int(message_id):
                return row if row.visibility is not RowVisibility.REWOUND else None
        return None

    def set_reaction(self, session_id: SessionId, message_id: MessageId, emoji: Optional[str], *, author: str) -> Optional[tuple[Reaction, ...]]:
        scope = self._backend.scope
        row = self._visible_lineage_row(scope, session_id, message_id) if session_id else None
        if row is None:
            return None
        previous = next((r for r in row.reactions if r.get("author") == author), None)
        kept = [r for r in row.reactions if r.get("author") != author]
        if emoji and (previous is None or previous.get("emoji") != emoji):
            kept.append({"emoji": emoji, "author": author, "at": time.time()})
        row.reactions = kept
        # A display_metadata rewrite moves the owning segment's transcript revision, as the store's trigger does.
        owner = next(sid for sid, candidate in rows_of(self._backend, scope, resume_lineage(self._backend, scope, str(session_id)))
                     if candidate is row)
        self._bump_transcript_revision(scope, SessionId(owner))
        return tuple(Reaction(emoji=str(r.get("emoji") or ""), author=str(r.get("author") or ""), at=float(r.get("at") or 0.0), seen=bool(r.get("seen")))
                     for r in kept)

    def take_unseen_reactions(self, session_id: SessionId, *, author: str = "user") -> tuple[UnseenReaction, ...]:
        scope = self._backend.scope
        if not session_id:
            return ()
        taken: list[UnseenReaction] = []
        for sid, row in rows_of(self._backend, scope, resume_lineage(self._backend, scope, str(session_id))):
            if row.visibility is RowVisibility.REWOUND or not row.reactions:
                continue
            marked: list[dict[str, Any]] = []
            for reaction in row.reactions:
                if reaction.get("author") == author and not reaction.get("seen"):
                    content = row.message.content
                    taken.append(UnseenReaction(row_id=MessageId(row.id), role=row.message.role, emoji=str(reaction.get("emoji") or ""),
                                                text=content if isinstance(content, str) else ""))
                    reaction = {**reaction, "seen": True}
                marked.append(reaction)
            if marked != row.reactions:
                row.reactions = marked
                self._bump_transcript_revision(scope, SessionId(sid))
        return tuple(taken)

    def _cooldowns(self, scope: ProfileScope) -> dict[str, _Cooldown]:
        cooldowns: dict[str, _Cooldown] = self._ns(scope)["cooldowns"]
        return cooldowns

    def record_compression_cooldown(self, session_id: SessionId, until: float, error: Optional[str] = None) -> None:
        scope = self._backend.scope
        if not session_id or str(session_id) not in self._sessions(scope):
            return
        record = self._cooldowns(scope).setdefault(str(session_id), _Cooldown())
        if record.until is None or not record.until > until:
            record.until = until
        record.error = error

    def clear_compression_cooldown(self, session_id: SessionId) -> None:
        scope = self._backend.scope
        record = self._cooldowns(scope).get(str(session_id))
        if record is not None:
            record.until = record.error = None

    def restore_compression_cooldown(self, session_id: SessionId, snapshot: CooldownSnapshot) -> None:
        scope = self._backend.scope
        present = str(session_id) in self._sessions(scope)
        if not snapshot.present:
            if present:
                raise CooldownRestoreRefused(session_id, "cannot restore absent compression cooldown row: session now exists")
            return
        if not present:
            return
        self._cooldowns(scope)[str(session_id)] = _Cooldown(until=snapshot.until, error=snapshot.error)
