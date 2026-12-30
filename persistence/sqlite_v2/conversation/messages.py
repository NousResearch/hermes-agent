"""The sqlite-v2 ``messages`` repository: the transcript verbs over the log.

A transcript row is a ``messages`` entry with its parts (``_parts``); rewrites, deactivations and covers are entries
too, so no row is ever updated. Reads go through ``_messages_rows`` (one statement per page), writes through
``_messages_append`` and ``_messages_edits``; the whole-transcript rewrites (replace, compact, prune, rewind) and the
display-index reads live in ``_messages_transcript``. ``read_snapshot`` pins one read transaction for the calling
thread: every read of this repository inside the block runs on it.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import sqlite3
import threading
from contextlib import ExitStack, contextmanager
from itertools import islice
from typing import Any, ContextManager, Iterator, Mapping, Optional, Sequence

from persistence import MessageId, RowVisibility, SessionId
from persistence.conversation.messages import (
    AnchoredView, AnchoredWindow, BatchAppendResult, CompressionCooldown, ConversationMessage, ConversationPeer,
    ConversationRequest, ConversationRevision, CooldownSnapshot, DelegationDelivery, MessageRecord,
    MessageStorageState, NewMessage, PromptPage, PrUrlHit, Reaction, ReadCheck, ResumeConversations, ResumeTooLarge,
    SessionTimeline, TranscriptCursor, TranscriptPage, TranscriptRead, TranscriptRow, TranscriptView, UnseenReaction,
    Watermark,
)
from persistence.core.identity import JsonValue
from session_rules.media import ARCHIVE_POINTER_MARKERS
from session_rules.turns import repair_message_sequence

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from .._lineage import MAX_DEPTH
from . import _messages_edits as edits
from . import _messages_reads as reads
from ._lineage_graph import compression_tips
from ._messages_append import append_batch
from ._messages_display import display_set, model_only, replay_filters
from ._messages_joins import mark_live_replies
from ._messages_rows import SEQ_MAX, Row, display_index, load_ids, load_page, on_display
from ._messages_transcript import TranscriptVerbs
from ._messages_wire import conversation, message_record, openai_messages
from ._paging import (
    _resume_chain, is_plain_tool_output, later_prompts, live_uids, present, prompt_preview, read_display_message,
    read_page, read_timeline, recall_walk, twin_snapshot,
)
from ._parts import CONTENT_SLOT, _decode_content as decode_content

__all__ = ["SQLiteV2MessageRepository"]

logger = logging.getLogger("hermes_state")

_VIEW = {TranscriptView.ACTIVE: "active", TranscriptView.DISPLAY: "display", TranscriptView.ALL: "all"}
_pinned = threading.local()


class SQLiteV2MessageRepository(TranscriptVerbs):
    """See ``persistence.conversation.messages.MessageRepository`` for each verb's contract."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store

    # ---------------------------------------------------------------- plumbing

    @contextmanager
    def _read(self, *, snapshot: bool = True) -> Iterator[Any]:
        """A read connection: the thread's pinned snapshot inside ``read_snapshot``, else a fresh one, holding one
        read transaction across its statements with ``snapshot`` (a single-statement read needs none)."""
        holder = self._store.holder()
        pinned = getattr(_pinned, "conns", {}).get(id(holder))
        if pinned is not None:
            yield pinned
            return
        with holder.read(snapshot=snapshot) as conn:
            yield conn

    def _holder(self) -> Any:
        return self._store.holder()

    def _rows(self, conn: Any, session_id: str, view: str, *, lineage: bool, display: bool = False) -> list[Row]:
        """Every row of the session (with ``lineage``, of its resume lineage, as a ``display`` read walks it) in
        ``view``, in id order."""
        chain = reads.resume_chain(conn, session_id, display=display) if lineage else [session_id]
        rows: list[Row] = []
        for sid in chain:
            rows += load_page(conn, sid, view=view)[0]
        rows.sort(key=lambda row: row.id)
        return rows

    # ---------------------------------------------------------------- appends

    def append(self, session_id: SessionId, message: NewMessage, *, turn_lease_holder: Optional[str] = None,
               turn_lease_ttl_seconds: float = 300.0) -> MessageId:
        with translated():
            result = append_batch(self._holder(), str(session_id), [message], lease_holder=turn_lease_holder or None,
                                  chunk_rows=None, ttl_s=turn_lease_ttl_seconds, single=True)
        return result.outcomes[0].id

    def append_batch(self, session_id: SessionId, messages: Sequence[NewMessage], *,
                     turn_lease_holder: Optional[str] = None, chunk_rows: Optional[int] = None,
                     turn_lease_ttl_seconds: float = 300.0) -> BatchAppendResult:
        with translated():
            return append_batch(self._holder(), str(session_id), messages, lease_holder=turn_lease_holder or None,
                                chunk_rows=chunk_rows, ttl_s=turn_lease_ttl_seconds)

    def append_delegation_delivery(self, session_id: SessionId, delivery: DelegationDelivery) -> MessageId:
        delegation_id, notice = delivery.identity
        with translated():
            return edits.append_once(self._holder(), str(session_id), edits.delivery_message(delivery),
                                     ("$.delegation_id", delegation_id, "$.delivery_notice", notice))

    def append_completion_note(self, session_id: SessionId, admission_id: str, content: str, display_kind: str,
                               metadata: Mapping[str, JsonValue]) -> MessageId:
        meta = {**dict(metadata), "completion_admission": admission_id}
        message = NewMessage("user", content, display_kind=display_kind, display_metadata=meta)
        with translated():
            return edits.append_once(self._holder(), str(session_id), message,
                                     ("$.completion_admission", admission_id, "$.completion_admission", admission_id))

    def clear_transcript(self, session_id: SessionId) -> None:
        with translated():
            edits.clear_transcript(self._holder(), str(session_id))

    # ---------------------------------------------------------------- single-row writes

    def set_user_message_content(self, session_id: SessionId, message_id: MessageId, content: JsonValue,
                                 display_metadata: Optional[Mapping[str, JsonValue]] = None) -> bool:
        with translated():
            return edits.set_user_content(self._holder(), str(session_id), int(message_id), content, display_metadata)

    def deactivate_message(self, session_id: SessionId, message_id: MessageId) -> bool:
        with translated():
            return edits.deactivate(self._holder(), str(session_id), int(message_id))

    def deactivate_messages_by_display_kind(self, session_id: SessionId, display_kind: str) -> int:
        with translated():
            return edits.deactivate_by_display_kind(self._holder(), str(session_id), display_kind)

    def record_tool_attempt(self, session_id: SessionId, *, message_uid: str, call_id: str, call_uid: str,
                            attempt_uid: str, turn_lease_holder: str) -> bool:
        with translated():
            return edits.record_tool_attempt(self._holder(), str(session_id), message_uid=message_uid, call_id=call_id,
                                             call_uid=call_uid, attempt_uid=attempt_uid,
                                             lease_holder=turn_lease_holder)

    def tool_attempt_counts(self, session_id: SessionId, message_uid: str) -> dict[str, int]:
        with translated(), self._read() as conn:
            return edits.tool_attempt_counts(conn, str(session_id), message_uid)

    def merge_message_display_metadata(self, session_id: SessionId, message_id: MessageId, *,
                                       display_kind: Optional[str],
                                       display_metadata: Optional[Mapping[str, JsonValue]] = None) -> bool:
        with translated():
            return edits.merge_display_metadata(self._holder(), str(session_id), message_id, display_kind=display_kind,
                                                display_metadata=display_metadata)

    def pending_reply_holds(self, session_id: SessionId) -> tuple[tuple[str, str], ...]:
        with translated(), self._read() as conn:
            return edits.pending_reply_holds(conn, str(session_id))

    def settle_reply_visibility(self, session_id: SessionId, message_id: Optional[MessageId], *, turn_id: str,
                                hidden: bool) -> bool:
        with translated():
            return edits.settle_reply_visibility(self._holder(), str(session_id),
                                                 None if message_id is None else int(message_id),
                                                 turn_id=turn_id, hidden=hidden)

    def set_latest_matching_message_display_kind(self, session_id: SessionId, *, role: str, content: str,
                                                 display_kind: Optional[str],
                                                 display_metadata: Optional[Mapping[str, JsonValue]] = None) -> bool:
        with translated():
            return edits.set_display_kind(self._holder(), str(session_id), role=role, content=content,
                                          display_kind=display_kind, display_metadata=display_metadata)

    def set_latest_user_api_content(self, session_id: SessionId, content: JsonValue, api_content: str) -> bool:
        with translated():
            return edits.set_api_content(self._holder(), str(session_id), content, api_content)

    def set_message_api_content(self, session_id: SessionId, message_id: MessageId, content: JsonValue,
                                api_content: str) -> bool:
        with translated():
            return edits.set_api_content(self._holder(), str(session_id), content, api_content,
                                         message_id=int(message_id))

    def record_compression_cooldown(self, session_id: SessionId, until: float, error: Optional[str] = None) -> None:
        try:
            with translated():
                edits.record_cooldown(self._holder(), str(session_id), until, error)
        except Exception:
            logger.warning("sqlite-v2 record_compression_cooldown failed for %s", session_id, exc_info=True)

    def clear_compression_cooldown(self, session_id: SessionId) -> None:
        try:
            with translated():
                edits.clear_cooldown(self._holder(), str(session_id))
        except Exception:
            logger.warning("sqlite-v2 clear_compression_cooldown failed for %s", session_id, exc_info=True)

    def restore_compression_cooldown(self, session_id: SessionId, snapshot: CooldownSnapshot) -> None:
        with translated():
            edits.restore_cooldown(self._holder(), str(session_id), snapshot)

    def set_reaction(self, session_id: SessionId, message_id: MessageId, emoji: Optional[str], *,
                     author: str) -> Optional[tuple[Reaction, ...]]:
        with translated():
            return edits.set_reaction(self._holder(), str(session_id), int(message_id), emoji, author=author)

    def take_unseen_reactions(self, session_id: SessionId, *, author: str = "user") -> tuple[UnseenReaction, ...]:
        if not session_id:
            return ()
        with translated():
            return edits.take_unseen(self._holder(), str(session_id), author=author)

    # ---------------------------------------------------------------- transcript reads

    def read_transcript(self, session_id: SessionId,
                        request: TranscriptRead = TranscriptRead()) -> tuple[TranscriptRow, ...]:
        return self.read_transcript_page(session_id, request).rows

    def read_transcript_page(self, session_id: SessionId, request: TranscriptRead = TranscriptRead()) -> TranscriptPage:
        # A single-session page is one statement (its spilled bodies, read after, never change): no transaction.
        with translated(), self._read(snapshot=twin_snapshot(request)) as conn:
            if request.include_lineage and request.view is not TranscriptView.ALL and request.limit != 0:
                carried = _lineage_carried_page(conn, str(session_id), request)
                if carried is not None:
                    return carried
            return read_page(conn, str(session_id), request)

    def read_session_timeline(self, session_id: SessionId, *, limit: int = 500,
                              after_row_id: int = 0) -> SessionTimeline:
        with translated(), self._read() as conn:
            chain = _resume_chain(conn, str(session_id))[1]
            return read_timeline(conn, chain, limit=limit, after_row_id=after_row_id, carried=_carried_rows(conn, chain))

    def read_later_prompts(self, session_id: SessionId, message_id: MessageId, *,
                           limit: int) -> tuple[MessageRecord, ...]:
        with translated(), self._read() as conn:
            found = later_prompts(conn, str(session_id), int(message_id), limit=limit)
        return tuple(dataclasses.replace(message_record(row), content=words) for row, words in found)

    def read_prompt_page(self, session_id: SessionId, row_id: MessageId, *, limit: int = 120,
                         tool_preview_chars: Optional[int] = None,
                         extra_whole_tool_names: frozenset[str] = frozenset()) -> Optional[PromptPage]:
        with translated(), self._read() as conn:
            return _prompt_page(conn, str(session_id), int(row_id), limit=limit, preview=tool_preview_chars,
                                extra_whole=extra_whole_tool_names)

    def read_display_message(self, session_id: SessionId, message_id: MessageId, *,
                             include_lineage: bool = True) -> Optional[TranscriptRow]:
        with translated(), self._read() as conn:
            return read_display_message(conn, str(session_id), message_id, include_lineage=include_lineage)

    def active_message_ids(self, session_id: SessionId) -> tuple[MessageId, ...]:
        with translated(), self._read(snapshot=False) as conn:
            return tuple(MessageId(i) for i in reads.active_ids(conn, str(session_id)))

    def active_watermark(self, session_id: SessionId) -> Watermark:
        with translated(), self._read(snapshot=False) as conn:
            ids = reads.active_ids(conn, str(session_id))
        return Watermark(MessageId(max(ids)) if ids else None)

    def count_all(self) -> int:
        with translated(), self._read(snapshot=False) as conn:
            return reads.count_all(conn)

    def display_count(self, session_id: SessionId) -> int:
        with translated(), self._read(snapshot=False) as conn:
            return reads.display_count(conn, str(session_id))

    def conversation_revision(self, session_id: SessionId, *, include_lineage: bool = False) -> ConversationRevision:
        with translated(), self._read(snapshot=include_lineage) as conn:
            return reads.conversation_revision(conn, str(session_id), include_lineage=include_lineage)

    def read_conversation(self, session_id: SessionId,
                          request: ConversationRequest = ConversationRequest()) -> tuple[ConversationMessage, ...]:
        return self._conversation(session_id, request, across_overflow=True)

    def _conversation(self, session_id: SessionId, request: ConversationRequest, *,
                      across_overflow: bool) -> tuple[ConversationMessage, ...]:
        """``read_conversation``; without ``across_overflow`` a display read stops at an overflow reset, as a worker's
        history read does."""
        view = _VIEW[request.view]
        # One page statement per segment: a single session's read is one statement and needs no transaction.
        with translated(), self._read(snapshot=request.include_lineage) as conn:
            if view == "display":                        # every visibility, deduped to one row per message
                rows = display_set(self._rows(conn, str(session_id), "all", lineage=request.include_lineage,
                                              display=across_overflow))
            else:
                rows = self._rows(conn, str(session_id), view, lineage=request.include_lineage)
        return conversation(_replay(
            rows, session_id=str(session_id), include_row_ids=request.include_row_ids,
            repair_alternation=request.repair_alternation, ancestors=request.include_lineage,
            snapshot=request.repair_alternation and not request.include_row_ids))

    def read_resume_conversations(self, session_id: SessionId) -> ResumeConversations:
        return self._read_resume(str(session_id), with_prefix=False)

    def read_resume_with_prefix(self, session_id: SessionId) -> ResumeConversations:
        return self._read_resume(str(session_id), with_prefix=True)

    def _read_resume(self, session_id: str, *, with_prefix: bool) -> ResumeConversations:
        """The resume projections from one lineage read; with ``with_prefix`` also ``ancestor_prefix`` (the lineage's
        display history before the session's own rows, as ``ancestor_display_prefix`` reads it), decoded on its
        own so editing it leaves ``display`` as read."""
        own: Optional[tuple[str, int]] = None
        with translated(), self._read() as conn:
            tip = reads.resume_chain(conn, session_id)[-1]
            rows = self._rows(conn, session_id, "all", lineage=True, display=True)
            if with_prefix:
                from ._session_rows import read_rows
                from .lineage import resume_lineage_in
                found = read_rows(conn, [session_id]) if len(resume_lineage_in(conn, session_id, display=True)) > 1 else []
                own = (found[0]["sid"], int(found[0]["first_seq"])) if found else None
        model = [row for row in rows if row.session_id == tip and row.visibility is RowVisibility.ACTIVE
                 and row.role != "session_meta"]
        shown = display_set(rows)

        def display(rows: Sequence[Row]) -> tuple[ConversationMessage, ...]:
            return conversation(_replay(rows, session_id=session_id, include_row_ids=True, repair_alternation=False,
                                        ancestors=True))

        prefix: Optional[tuple[ConversationMessage, ...]] = None
        if with_prefix:
            by_id = {row.id: row for row in rows}
            prefix = () if own is None else tuple(
                dataclasses.replace(m, row_id=None) for m in display([_redecoded(row) for row in shown])
                if m.row_id is not None and not ((r := by_id.get(int(m.row_id))) is not None
                                                 and r.session_id == own[0] and r.seq >= own[1]))
        return ResumeConversations(
            model=conversation(_replay(model, session_id=session_id, include_row_ids=True, repair_alternation=True,
                                       ancestors=False)),
            display=display(shown), ancestor_prefix=prefix)

    def assert_resume_safe(self, session_id: SessionId, *, max_messages: int, tip_only: bool = False) -> int:
        if max_messages < 0:
            raise ValueError("max_messages must be >= 0")
        if max_messages == 0:
            return 0
        with translated(), self._read(snapshot=not tip_only) as conn:
            count = reads.resume_count(conn, str(session_id), cap=max_messages + 1, tip_only=tip_only)
        if count > max_messages:
            raise ResumeTooLarge(count, max_messages, "in its tip segment" if tip_only else "across its lineage")
        return count

    def nearest_recall_id(self, session_id: SessionId, anchor: MessageId) -> Optional[MessageId]:
        sid, mark = str(session_id), int(anchor)
        with translated(), self._read() as conn:
            seq = reads.anchor_seq(conn, sid, mark)
            found = next((r for r in recall_walk(conn, sid, back=False, seq=seq or 0, first=8) if r.id > mark), None)
            if found is None:
                found = next(recall_walk(conn, sid, back=True, seq=SEQ_MAX, first=1), None)
        return None if found is None else MessageId(found.id)

    def read_around(self, session_id: SessionId, anchor: MessageId, *, window: int = 5,
                    exclude_rewound: bool = False) -> AnchoredWindow:
        with translated(), self._read() as conn:
            around = self._around(conn, str(session_id), int(anchor), window, recall=exclude_rewound)
        if around is None:
            return AnchoredWindow(window=(), before=0, after=0)
        rows, before, after = around
        return AnchoredWindow(window=tuple(message_record(r) for r in rows), before=before, after=after)

    def _around(self, conn: Any, session_id: str, anchor: int, window: int, *,
                recall: bool = False) -> Optional[tuple[list[Row], int, int]]:
        """Up to ``window`` rows of every visibility either side of the anchor (anchor included) and the counts
        strictly before and after it inside that window; None for an anchor outside the session. With ``recall``
        only the rows a recall read shows count (``_paging.recall_rows``), and an anchor it hides reads None."""
        seq = reads.anchor_seq(conn, session_id, anchor)
        if seq is None:
            return None
        if recall:
            later = list(islice(recall_walk(conn, session_id, back=False, seq=seq - 1, first=max(0, window) + 1),
                                max(0, window) + 1))
            if not later or later[0].id != anchor:
                return None
            earlier = (list(islice(recall_walk(conn, session_id, back=True, seq=seq, first=window), window))[::-1]
                       if window > 0 else [])
            return earlier + later, len(earlier), len(later) - 1
        earlier = (load_page(conn, session_id, view="all", latest=True, before=seq, limit=window)[0]
                   if window > 0 else [])
        later = load_page(conn, session_id, view="all", after=seq - 1, limit=max(0, window) + 1)[0]
        return earlier + later, len(earlier), len(later) - 1

    def read_anchored_view(self, session_id: SessionId, anchor: MessageId, *, window: int = 5, bookend: int = 3,
                           keep_roles: Optional[tuple[str, ...]] = ("user", "assistant"),
                           exclude_rewound: bool = False) -> AnchoredView:
        def kept(row: Row) -> bool:
            return keep_roles is None or row.role in keep_roles

        def bookended(row: Row) -> bool:
            content = row.cells.get("content")
            # Text only: structured content never bookends (legacy stores it behind a NUL lead, length 0).
            return kept(row) and isinstance(content, str) and len(content) > 0

        sid = str(session_id)
        with translated(), self._read() as conn:
            around = self._around(conn, sid, int(anchor), window, recall=exclude_rewound)
            if around is None:
                return AnchoredView(window=(), before=0, after=0, bookend_start=(), bookend_end=())
            rows, before, after = around
            start: list[Row] = []
            end: list[Row] = []
            if bookend > 0:
                # Bookends are usually among the first rows either end: read them a few at a time, never a 64-row
                # page per end (each read row is assembled whole).
                if exclude_rewound:
                    forward = recall_walk(conn, sid, back=False, seq=0, first=bookend + 1)
                    backward = recall_walk(conn, sid, back=True, seq=SEQ_MAX, first=bookend + 1)
                else:
                    forward = reads.walk_forward(conn, sid, view="all", first=bookend + 1)
                    backward = reads.walk_back(conn, sid, view="all", first=bookend + 1)
                for row in forward:
                    if row.seq >= rows[0].seq or len(start) == bookend:
                        break
                    if bookended(row):
                        start.append(row)
                for row in backward:
                    if row.seq <= rows[-1].seq or len(end) == bookend:
                        break
                    if bookended(row):
                        end.insert(0, row)
        inside = [r for r in rows if r.id == int(anchor) or kept(r)]
        return AnchoredView(window=tuple(message_record(r) for r in inside), before=before, after=after,
                            bookend_start=tuple(message_record(r) for r in start),
                            bookend_end=tuple(message_record(r) for r in end))

    def find_pr_url_hits(self, session_ids: Sequence[SessionId]) -> tuple[PrUrlHit, ...]:
        with translated(), self._read() as conn:
            rows = reads.pr_url_rows(conn, list(dict.fromkeys(str(s) for s in session_ids)))
        return tuple(PrUrlHit(session_id=SessionId(r.session_id), content=r.cells["content"]) for r in rows)

    def latest_todo_result(self, session_id: SessionId, *, max_chars: int) -> Optional[str]:
        with translated(), self._read() as conn:
            chain = reads.resume_chain(conn, str(session_id))
            newest_first = (row for sid in reversed(chain) for row in reads.walk_back(conn, sid, view="all"))
            return _latest_todo(newest_first, max_chars)

    def latest_conversation_role(self, session_id: SessionId) -> Optional[str]:
        with translated(), self._read() as conn:
            answered, role = reads.latest_role(conn, str(session_id))
            if answered:
                return role
            for row in reads.walk_back(conn, str(session_id), view="active", first=4):
                if row.role not in ("session_meta", "system"):
                    return row.role
        return None

    def latest_dialogue_message(self, session_id: SessionId) -> Optional[str]:
        with translated(), self._read() as conn:
            for row in reads.walk_back(conn, str(session_id), view="active", first=4):
                content = row.cells.get("content")
                if row.role in ("user", "assistant") and isinstance(content, str) and content.strip():
                    return content
        return None

    def message_storage_state(self, message_id: MessageId) -> Optional[MessageStorageState]:
        with translated(), self._read() as conn:
            return reads.storage_state(conn, int(message_id))

    def latest_row_id(self, session_id: SessionId, *, role: str = "user", offset: int = 0,
                      require_text: bool = True) -> Optional[MessageId]:
        if role not in ("user", "assistant") or offset < 0:
            return None
        skipped = 0
        with translated(), self._read() as conn:
            for row in reads.walk_back(conn, str(session_id), view="active", first=4):
                content = row.cells.get("content")
                if row.role != role or (require_text and not (isinstance(content, str) and content.strip())):
                    continue
                if skipped == offset:
                    if model_only(row):
                        original = reads.carried_original(conn, str(session_id), row.seq, row.id)
                        if original is not None:
                            return MessageId(original)
                    return MessageId(row.id)
                skipped += 1
        return None

    def message_role(self, session_id: SessionId, message_id: MessageId) -> Optional[str]:
        with translated(), self._read(snapshot=False) as conn:
            rows = load_ids(conn, str(session_id), [int(message_id)])[0]
        return rows[0].role if rows and rows[0].visibility is RowVisibility.ACTIVE else None

    def resolve_active_row_id(self, session_id: SessionId, message_id: MessageId) -> Optional[MessageId]:
        with translated(), self._read() as conn:
            rows = load_ids(conn, str(session_id), [int(message_id)])[0]
            if not rows:
                return None
            row = rows[0]
            if row.visibility is RowVisibility.ACTIVE:
                return MessageId(row.id)
            uid = row.cells.get("message_uid")
            if not uid:
                return None
            clones = [r for r in reads.uid_rows(conn, str(session_id), uid) if r.visibility is RowVisibility.ACTIVE]
        return MessageId(clones[0].id) if len(clones) == 1 else None

    def has_platform_message_id(self, session_id: SessionId, platform_message_id: str) -> bool:
        with translated(), self._read(snapshot=False) as conn:
            return reads.has_platform_message_id(conn, str(session_id), str(platform_message_id))

    def has_gateway_input_owner(self, session_id: SessionId, owner: str) -> bool:
        with translated(), self._read() as conn:
            return reads.gateway_owner_row(conn, str(session_id), owner, keep=lambda row: (
                not row.cells.get("observed") and row.visibility is not RowVisibility.REWOUND)) is not None

    def gateway_input_owner_row(self, session_id: SessionId, owner: str) -> Optional[MessageId]:
        with translated(), self._read() as conn:
            found = reads.gateway_owner_row(conn, str(session_id), owner, keep=lambda row: (
                not row.cells.get("observed") and row.visibility is RowVisibility.ACTIVE))
        return MessageId(found) if found is not None else None

    def latest_conversation_boundary(self, peer: ConversationPeer) -> Optional[int]:
        if not peer.session_key or not peer.source:
            return None
        with translated(), self._read(snapshot=False) as conn:
            return reads.latest_boundary(conn, peer.source, peer.session_key)

    def read_compression_cooldown(self, session_id: SessionId, at: float) -> Optional[CompressionCooldown]:
        with translated(), self._read(snapshot=False) as conn:
            return reads.cooldown(conn, str(session_id), at)

    def read_compression_cooldown_snapshot(self, session_id: SessionId) -> CooldownSnapshot:
        with translated(), self._read(snapshot=False) as conn:
            return reads.cooldown_snapshot(conn, str(session_id))

    def _stream(self, produce: Any) -> Iterator[Any]:
        """``produce(conn)``'s items, read inside one read snapshot that ends when the iterator is exhausted or
        closed."""
        holder = self._holder()
        with translated(), holder.read(snapshot=True) as conn:
            yield from produce(conn)

    def terminal_tool_call_payloads(self, *, since_ts: float) -> Iterator[tuple[str, str]]:
        return self._stream(lambda conn: reads.terminal_tool_calls(conn, since_ts))

    def blocked_tool_result_payloads(self, *, since_ts: float
                                     ) -> Iterator[tuple[str, str, Optional[str], Optional[str]]]:
        return self._stream(lambda conn: reads.blocked_tool_results(conn, since_ts))

    def has_any_message(self) -> bool:
        with translated(), self._read(snapshot=False) as conn:
            return reads.has_any_message(conn)

    def spillover_reference_rows(self) -> Iterator[tuple[Optional[str], Optional[str]]]:
        return self._stream(lambda conn: reads.spillover_rows(conn, ARCHIVE_POINTER_MARKERS))

    def read_snapshot(self, *, pinned_only: bool = False) -> ContextManager[ReadCheck]:
        return self._snapshot(pinned_only=pinned_only)

    @contextmanager
    def _snapshot(self, *, pinned_only: bool = False) -> Iterator[ReadCheck]:
        """The thread's pinned read transaction. With ``pinned_only``, when no pooled reader is free right now, an
        unpinned check that is always false and never waits (main b3884a82cf6): the caller makes one read of its own,
        which keeps its own pool wait."""
        holder = self._holder()
        conns = getattr(_pinned, "conns", None)
        if conns is None:
            conns = _pinned.conns = {}
        if id(holder) in conns:                              # re-entrant: the outer block's snapshot serves
            yield ReadCheck(lambda: True, pinned=True)
            return
        with translated(), ExitStack() as stack:
            try:
                conn = stack.enter_context(holder.read(snapshot=True, patience_s=0.0 if pinned_only else None))
            except sqlite3.OperationalError:
                if not pinned_only:
                    raise
                conn = None
            if conn is None:
                yield ReadCheck(lambda: False, pinned=False)
                return
            conns[id(holder)] = conn
            try:
                yield ReadCheck(lambda: conn.in_transaction, pinned=True)
            finally:
                conns.pop(id(holder), None)

    def display_index_complete(self, session_id: SessionId) -> bool:
        return True                                          # the log is its own display index: nothing to backfill

    def ensure_display_index(self, session_id: SessionId) -> bool:
        return True


# Whether a segment of the session's resume lineage (the session and the ancestors its continuation links climb to)
# may hold a copy of a row an older segment holds (a compression's handoff or copied tail): a row of the same uid, or,
# as rotations stored them before the uid was carried, of the same clock and role (``display_set`` then compares the
# content); False at once for a session with no ancestor.
_CARRIED_ACROSS = sql_registry.declare(
    "messages.lineage.carried_across", "user read",
    f"""WITH RECURSIVE up(id, depth) AS (
    SELECT ?1, 0
    UNION
    SELECT l.from_session_id, up.depth + 1 FROM up CROSS JOIN links l ON l.session_id = up.id
    WHERE l.kind = 'continuation' AND l.from_session_id IS NOT NULL AND up.depth < {MAX_DEPTH})
SELECT CASE WHEN (SELECT MAX(depth) FROM up) > 0 THEN EXISTS (
    SELECT 1 FROM up c CROSS JOIN messages m INDEXED BY messages_legacy_uid ON m.session_id = c.id
    WHERE m.legacy_uid IS NOT NULL AND EXISTS (
        SELECT 1 FROM up p CROSS JOIN messages o INDEXED BY messages_legacy_uid
            ON o.session_id = p.id AND o.legacy_uid = m.legacy_uid
        WHERE p.depth > c.depth)) OR EXISTS (
    SELECT 1 FROM up c CROSS JOIN messages m ON m.session_id = c.id
    WHERE m.kind IN ('message', 'observation', 'compaction')
    GROUP BY m.created_at, m.role HAVING COUNT(DISTINCT m.session_id) > 1) ELSE 0 END""",
    reason="a recursive climb of one session's continuation links (at most MAX_DEPTH rows); only for a lineage of more "
           "than one segment, its segments' uid index ranges (covering: no row is read), each probing the older "
           "segments' (session_id, legacy_uid) index, then its segments' rows grouped by clock and role",
    expect="USING COVERING INDEX messages_legacy_uid",
)


def _carried_rows(conn: Any, chain: Sequence[str], *, view: TranscriptView = TranscriptView.DISPLAY,
                  positions: Optional[dict[int, int]] = None) -> Optional[tuple[list[Row], dict[int, int]]]:
    """``(rows, first_ids)`` of the resume lineage ``chain`` when its segments carry copies of older segments' rows:
    each message once, as its live copy, in its first row's place, and the id of its first durable row by shown row
    id; None for a lineage without copies."""
    if len(chain) < 2 or not any(conn.execute(_CARRIED_ACROSS, (sid,)).fetchone()[0]
                                 for sid in compression_tips(conn, chain)):
        return None
    active = view is TranscriptView.ACTIVE
    rows = [row for sid in chain for row in load_page(conn, sid, view="active" if active else "all")[0]]
    first_ids: dict[int, int] = {}
    chosen = display_set(rows, first_ids=first_ids, sort_positions=positions, active_only=active)
    return chosen, first_ids


def _lineage_carried_page(conn: Any, session_id: str, request: TranscriptRead) -> Optional[TranscriptPage]:
    """A DISPLAY or ACTIVE page over a resume lineage whose segments carry copies (:func:`_carried_rows`, None without
    copies), paged from the newest or oldest end or before a cursor (its durable row, else its position); the next
    cursor names the page's oldest message by its first durable row."""
    positions: dict[int, int] = {}
    resolved, chain = _resume_chain(conn, session_id, display=request.view is TranscriptView.DISPLAY)
    found = _carried_rows(conn, chain, view=request.view, positions=positions)
    if found is None:
        return None
    chosen, first_ids = found
    if request.omit_tool_outputs:
        chosen = [r for r in chosen if not is_plain_tool_output(r)]
    cursor = request.before_cursor
    if cursor is not None and not cursor.matches_lineage([session_id, resolved, *chain]):
        raise ValueError("transcript cursor belongs to another session")
    limit, offset = request.limit, int(request.offset)
    if cursor is not None:
        target = int(cursor.durable_id)
        end = next((i for i, r in enumerate(chosen) if first_ids.get(r.id, r.id) == target), None)
        if end is None:
            end = next((i for i, r in enumerate(chosen) if positions.get(r.id, r.id) >= cursor.position), len(chosen))
        start = 0 if limit is None else max(0, end - limit)
        page, has_more = chosen[start:end], start > 0
    else:
        page, has_more = _page_with_more(chosen, limit=limit, offset=offset, latest=request.latest)
    next_cursor = None
    if request.latest and has_more and page:
        oldest = page[0].id
        next_cursor = TranscriptCursor.for_lineage(position=int(positions.get(oldest, oldest)),
                                                   durable_id=MessageId(int(first_ids.get(oldest, oldest))),
                                                   view=request.view, lineage_root=SessionId(chain[0]))
    if request.view is TranscriptView.DISPLAY:
        mark_live_replies(conn, page)
    served = present(conn, list(page), preview=request.tool_preview_chars, extra_whole=request.extra_whole_tool_names)
    return TranscriptPage(rows=tuple(served), has_more=has_more, next_cursor=next_cursor)


# The session owning row ?1 and whether its compactions or prunes can have left copies of a message shown twice.
_PROMPT_OWNER = sql_registry.declare(
    "messages.prompt.owner", "user read",
    """SELECT m.session_id, EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits
                                WHERE c.session_id = m.session_id AND c.kind != 'message'
                                  AND c.kind IN ('compaction', 'prune'))
FROM messages m WHERE m.id = ?1""",
)


def _prompt_page(conn: Any, session_id: str, row_id: int, *, limit: int, preview: Optional[int],
                 extra_whole: frozenset[str]) -> Optional[PromptPage]:
    """See ``MessageRepository.read_prompt_page``: the anchor read by id, the page read forward from it across the
    lineage, and the rows before and after it counted on the index. A lineage whose segments carry copies is paged
    over its deduped rows, as its transcript pages are (:func:`_carried_rows`)."""
    _resolved, chain = _resume_chain(conn, session_id)
    carried = _carried_rows(conn, chain)
    if carried is not None:
        shown = carried[0]
        start = next((i for i, row in enumerate(shown) if row.id == row_id), None)
        if start is None or not prompt_preview(shown[start]):
            return None
        page = shown[start:start + limit]
        mark_live_replies(conn, page)
        served = present(conn, page, preview=preview, extra_whole=extra_whole)
        return PromptPage(messages=tuple(served), row_id=MessageId(row_id), limit=limit, returned=len(served),
                          offset=start, total=len(shown), has_older=start > 0, has_newer=start + len(served) < len(shown))
    found = conn.execute(_PROMPT_OWNER, (int(row_id),)).fetchone()
    if found is None or found[0] not in chain:
        return None
    owner = found[0]
    at = chain.index(owner)
    anchors = load_ids(conn, owner, [row_id])[0]
    if not anchors or anchors[0].visibility is RowVisibility.REWOUND or not prompt_preview(on_display(anchors[0])):
        return None
    page = load_page(conn, owner, view="display", after=anchors[0].seq - 1, limit=limit, full=preview is None)[0]
    if not page or page[0].id != anchors[0].id:          # the display does not show it: taken back (main 8128cc95203)
        return None
    own_before = reads.count_view(conn, owner, view="display", before=anchors[0].seq)
    own_total = None
    for sid in chain[at + 1:]:
        if len(page) >= limit:
            break
        page += load_page(conn, sid, view="display", limit=limit - len(page), full=preview is None)[0]
    older = sum(reads.count_view(conn, sid, view="display") for sid in chain[:at])
    before = older + own_before
    total = older + sum(own_total if (own_total is not None and sid == owner) else
                        reads.count_view(conn, sid, view="display") for sid in chain[at:])
    live_uids(conn, page)
    mark_live_replies(conn, page)
    served = present(conn, page, preview=preview, extra_whole=extra_whole)
    return PromptPage(messages=tuple(served), row_id=MessageId(row_id), limit=limit, returned=len(served),
                      offset=before, total=total, has_older=before > 0, has_newer=before + len(served) < total)


def _page_with_more(items: list[Row], *, limit: Optional[int], offset: int, latest: bool) -> tuple[list[Row], bool]:
    """``(page, has_more)`` in chronological order: ``limit`` items past ``offset``, from the newest end when
    ``latest``; a negative limit or offset slices as Python does and reports no more."""
    if limit == 0:
        return [], False
    if (limit is not None and limit < 0) or offset < 0:
        if latest:
            items = items[::-1][offset:]
            return (items if limit is None else items[:limit])[::-1], False
        items = items[offset:]
        return (items if limit is None else items[:limit]), False
    if latest:
        end = max(0, len(items) - offset)
        start = 0 if limit is None else max(0, end - limit)
        return items[start:end], start > 0
    selected = items[offset:] if limit is None else items[offset:offset + limit]
    return selected, limit is not None and (offset + limit) < len(items)


def _redecoded(row: Row) -> Row:
    """``row`` with its content decoded again from its stored part and its tool calls undecoded, so a second replay
    shares no object with the first (legacy decodes the resume prefix on its own)."""
    part = next((p for p in row.parts if p.ordinal == CONTENT_SLOT), None)
    if part is None:
        return row
    cells = {**row.cells, "content": decode_content(part.format, part.full if part.full is not None else part.body)}
    return dataclasses.replace(row, cells=cells, calls=None)


def _replay(rows: Sequence[Row], *, session_id: str, include_row_ids: bool, repair_alternation: bool,
            ancestors: bool, snapshot: bool = False) -> list[dict[str, Any]]:
    """The conversation read's replay dicts of ``rows``: decoded, filtered (``replay_filters``), then repaired when
    asked (summary markers kept for the repair)."""
    out = replay_filters(openai_messages(rows, session_id=session_id, include_row_ids=include_row_ids,
                                         snapshot=snapshot, summary_markers=repair_alternation), ancestors=ancestors)
    if repair_alternation and out:
        repaired = repair_message_sequence(None, out, store_read=True)
        if repaired:
            logger.info("Repaired %d message-alternation violation(s) while restoring session %s", repaired,
                        session_id)
    return out


def _latest_todo(newest_first: Iterator[Row], max_chars: int) -> Optional[str]:
    """The newest paired, valid todo result of at most ``max_chars`` characters, reading a lineage newest first and
    stopping at the answer. A result one of whose later copies (same uid) was removed is skipped, as display reads
    hide it; a result's issuing call is the nearest earlier shown assistant, user or system row."""
    removed: set[str] = set()
    pending: list[Row] = []                               # shown todo results waiting for their prior row
    for row in newest_first:
        uid = row.cells.get("message_uid")
        if row.visibility is RowVisibility.REWOUND:
            if uid:
                removed.add(uid)
            continue
        if row.role in ("assistant", "user", "system"):
            for result in pending:
                if row.role == "assistant" and _issues_todo(row, result.cells["tool_call_id"]) and _valid_todo(result):
                    return result.cells["content"]
            pending = []
        content, call_id = row.cells.get("content"), row.cells.get("tool_call_id")
        if (row.role == "tool" and row.cells.get("tool_name") in ("todo", "todo_list") and call_id
                and isinstance(content, str) and len(content) <= max_chars and not (uid and uid in removed)):
            pending.append(row)
    return None


def _valid_todo(row: Row) -> bool:
    try:
        data = json.loads(row.cells["content"])
        if not isinstance(data, dict) or not isinstance(data.get("todos"), list):
            return False
        int(data.get("revision") or 0)
    except (ValueError, TypeError):
        return False
    return True


def _issues_todo(assistant: Row, call_id: str) -> bool:
    """Whether the assistant row's calls include a todo call (direct, or bridged through ``tool_call``) with
    ``call_id``."""
    for call in reads.json_list(assistant.cells.get("tool_calls")):
        if not isinstance(call, dict) or call.get("id") != call_id:
            continue
        function = call.get("function")
        if not isinstance(function, dict):
            continue
        if function.get("name") in ("todo_list", "todo"):
            return True
        if function.get("name") != "tool_call":
            continue
        arguments = function.get("arguments")
        try:
            arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
        except ValueError:
            continue
        inner = arguments.get("calls") if isinstance(arguments, dict) else None
        if isinstance(inner, list) and any(isinstance(c, dict) and c.get("name") in ("todo_list", "todo")
                                           for c in inner):
            return True
    return False


register_repository("messages", SQLiteV2MessageRepository)
