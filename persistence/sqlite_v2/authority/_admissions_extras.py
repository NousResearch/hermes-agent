"""The SQL-bearing checks an admission write runs before its insert (the queued replacement, the automation supersede,
the API target claim, the ``/retry`` transcript rewrite, the hosted member check, the completion fold) and the
discarded-turn closer settlement and resolution run, all on the caller's open ``state.db`` write transaction.

Transcript writes reuse the messages repository's in-transaction pieces: the rewind (``_rewind_in``), the active-row
replacement (the rewrite's rewind cover or delete plus the append), the edit entry and the entry insert. A replacement
binding is a ``replacement`` receipt keyed ``replacement:<fingerprint>``; an API target's settings stay the
``state_meta`` key ``gateway.api.settings.v1.<session>``.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from persistence.authority.admissions import ActiveReplace, CarrierRewind, RetryRewriteRefused
from persistence.authority.vocabulary import admission_fingerprint
from persistence.conversation.messages import NewMessage
from persistence.core.errors import (
    AuthorityRefusal, PermanentStoreError, StoreReplaced, StoreUnavailable, TransientStoreError,
)
from session_rules.automation import folded_payload
from session_rules.turns import (
    FAILED_TURN_DISPLAY_KIND, PARTIAL_FAILED_TURN_NOTICE, needs_discard_boundary, split_user_originated_turn,
)

from .. import sql_registry
from .._holder import TRANSCRIPT_WRITE_PATIENCE_S
from ..conversation._messages_append import encode
from ..conversation._messages_edits import _content_part, _meta_part
from ..conversation._messages_log import append_edit, fence
from ..conversation._messages_reads import walk_back
from ..conversation._messages_rewrites import _active, _guards, _insert, _RECOUNT, _repeats, _retire, _rewind_in, _rows
from ..conversation._payloads import fill, spill
from ..conversation.lineage import compression_tip_in
from ..ddl.state import receipt_typed, turn_typed
from ..gateway._hosted_store import HostedConnection
from ..gateway.hosted_rooms import _member_authorized_locked
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._admissions_rows import admission, payload_text, physical_target, put_meta, tombstone_row

__all__ = [
    "SET_PAYLOAD",
    "PreparedBoundary",
    "PreparedRewrite",
    "authorize_admission",
    "check_replaced_input",
    "close_discarded_turn",
    "prepare_boundary",
    "prepare_rewrite",
    "replacement_binding",
    "terminal_api_admissions",
]

#: The ``state_meta`` key prefix of an API session's stored turn settings.
API_SETTINGS_PREFIX = "gateway.api.settings.v1."

_CANCEL_ON = sql_registry.declare(
    "admissions.cancel_on_target", "hot write",
    """UPDATE turns SET status = 'terminal', outcome = 'cancelled', settled_at = ?3
WHERE id = ?1 AND session_id = ?2 AND status = 'queued'""")
_CANCEL = sql_registry.declare(
    "admissions.cancel", "hot write",
    "UPDATE turns SET status = 'terminal', outcome = 'cancelled', settled_at = ?2 WHERE id = ?1 AND status = 'queued'")
_BINDING_PUT = sql_registry.declare(
    "admissions.replacement.put", "hot write",
    """INSERT OR REPLACE INTO receipts(key, kind, principal_id, session_id, request_id, result_json, created_at,
    r_session_id, r_lineage, r_target, r_route, r_operation, r_status, r_revision, r_branched)
VALUES (?1, 'replacement', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)""")
_BINDING_GET = sql_registry.declare(
    "admissions.replacement.get", "hot write",
    "SELECT result_json FROM receipts WHERE key = ?1 AND kind = 'replacement'")
_OTHER_API_TARGET = sql_registry.declare(
    "admissions.api.other_target", "hot write",
    "SELECT 1 FROM turns WHERE request_id = ?1 AND principal_id = 'api' AND session_id != ?2 LIMIT 1")
_API_TOMBSTONES = sql_registry.declare(
    "admissions.api.tombstones", "hot read",
    # ``substr(key, 16)`` strips the 15-character ``turn_tombstone:`` prefix.
    """SELECT substr(key, 16), principal_id, session_id, request_id, digest, result_json FROM receipts
WHERE key >= 'turn_tombstone:' AND key < 'turn_tombstone;' AND kind = 'turn_tombstone'
  AND principal_id = 'api' AND request_id = ?1""",
    reason="the retired admissions' tombstone key range (receipts primary key), kept only for the exact-retry horizon; "
           "a client key is checked against it once per API admission",
    expect="SEARCH receipts USING PRIMARY KEY (key>? AND key<?)")
_FOLD_ROW = sql_registry.declare(
    "admissions.fold.row", "hot write",
    "SELECT ordinal, payload_json FROM turns WHERE id = ?1 AND session_id = ?2 AND status = 'queued'")
_FOLD_LATER = sql_registry.declare(
    "admissions.fold.later", "hot write",
    "SELECT id FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status = 'queued' AND ordinal > ?2")
#: Rewrite one row's stored payload (its digest untouched).
SET_PAYLOAD = sql_registry.declare(
    "admissions.payload.set", "hot write",
    "UPDATE turns SET payload_json = ?2, p_platform = ?3, p_no_automation = ?4, p_api_media_type = ?5, p_api_history_type = ?6, "
    "p_att_media_type = ?7, p_native_media_type = ?8 WHERE id = ?1")


# ------------------------------------------------------------------ the queued replacement

def replacement_binding(principal_id: str, session_id: str, request_id: str) -> str:
    """The receipt key binding a replacement's identity to the admission it retired."""
    return "replacement:" + admission_fingerprint(canonical_target=session_id,
                                                  payload={"principal": principal_id, "request": request_id})


def check_replaced_input(conn: Any, admission_id: str, binding: str) -> None:
    """An exact replay of a replacement answers only the request that retired ``admission_id``."""
    saved = conn.execute(_BINDING_GET, (binding,)).fetchone()
    if saved is None or json.loads(saved[0]) != admission_id:
        raise AuthorityRefusal("admission_conflict")


def _retire_replaced(conn: Any, admission_id: str, *, principal_id: str, session_id: str, request_id: str,
                     now: float) -> None:
    row = admission(conn, admission_id)
    if row["status"] != "queued":
        raise AuthorityRefusal("admission_started")
    conn.execute(_CANCEL, (admission_id, now))
    conn.execute(_BINDING_PUT, (replacement_binding(principal_id, session_id, request_id), principal_id, session_id,
                                request_id, json.dumps(admission_id), now, *receipt_typed(admission_id)))


def _cancel_queued_on(conn: Any, admission_id: str, session_id: str, now: float) -> None:
    if conn.execute(_CANCEL_ON, (admission_id, session_id, now)).rowcount != 1:
        raise AuthorityRefusal("stale_generation")


def _fold_queued(conn: Any, admission_id: str, session_id: str, skip: frozenset[str], now: float) -> None:
    """Cancel the folded completion, which must still be the FIFO tail but for ``skip``; it keeps only its own
    identity (``folded_payload``)."""
    row = conn.execute(_FOLD_ROW, (admission_id, session_id)).fetchone()
    if row is None or any(later[0] not in skip for later in conn.execute(_FOLD_LATER, (session_id, row[0]))):
        raise AuthorityRefusal("stale_generation")
    _cancel_queued_on(conn, admission_id, session_id, now)
    folded = folded_payload(json.loads(row[1]))
    conn.execute(SET_PAYLOAD, (admission_id, payload_text(folded), *turn_typed(folded)))


# ------------------------------------------------------------------ the API target claim

def terminal_api_admissions(conn: Any, request_id: str) -> list[Any]:
    """The tombstones of retired API admissions that carried ``request_id``."""
    return [tombstone_row(*found) for found in conn.execute(_API_TOMBSTONES, (request_id,)).fetchall()]


def _claim_api_target(conn: Any, session_id: str, request_id: str, settings: Mapping[str, Any], *,
                      client_key: bool) -> None:
    """One API request id names one target, live or (for a client key) tombstoned; the settings ride the write."""
    if conn.execute(_OTHER_API_TARGET, (request_id, session_id)).fetchone() is not None:
        raise AuthorityRefusal("admission_conflict")
    if client_key and any(row["session_id"] != session_id for row in terminal_api_admissions(conn, request_id)):
        raise AuthorityRefusal("admission_conflict")
    put_meta(conn, API_SETTINGS_PREFIX + session_id, payload_text(dict(settings)))


# ------------------------------------------------------------------ the /retry rewrite

@dataclass(frozen=True)
class PreparedRewrite:
    """A rewrite with its replacement rows encoded and their large bodies spilled ahead of the write."""

    rewrite: Any
    uids: Sequence[Any] = ()
    parts: Sequence[Any] = ()
    messages: Sequence[NewMessage] = ()


def prepare_rewrite(holder: Any, rewrite: Any) -> Optional[PreparedRewrite]:
    if rewrite is None:
        return None
    if isinstance(rewrite, ActiveReplace):
        try:
            messages = [NewMessage.from_live(dict(m)) for m in rewrite.messages]
            uids, parts = encode(messages)
        except Exception as exc:
            raise RetryRewriteRefused(rewrite.session_id, str(exc)) from exc
        return PreparedRewrite(rewrite, uids, spill(holder, parts, patience_s=TRANSCRIPT_WRITE_PATIENCE_S), messages)
    return PreparedRewrite(rewrite)


_PROPAGATE = (AuthorityRefusal, sqlite3.Error, TransientStoreError, PermanentStoreError, StoreUnavailable,
              StoreReplaced)


def _active_replace(conn: Any, holder: Any, prepared: PreparedRewrite, now: float) -> None:
    """Replace the active rows of the rewrite's session as ``ReplaceMode.ARCHIVE_DROPPED`` does, when the active ids
    are still the planned ones: the leading rows the replacement repeats stay in place and the rest are marked removed,
    so no archived or parent copy of a replaced row is shown again."""
    rewrite = prepared.rewrite
    session_id = fence(conn, rewrite.session_id, holder=None, ttl_s=0.0, now=now)
    _guards(conn, session_id, turn=True, now=now)
    rows = _rows(conn, session_id)
    active = _active(rows)
    if [row.id for row in active] != list(rewrite.expected_active_ids):
        raise RuntimeError("active transcript changed before the rewrite could be persisted")
    fill(holder, active[:len(prepared.messages)])             # a spilled body is compared whole, not by its preview
    start = 0
    while start < min(len(active), len(prepared.messages)) and _repeats(active[start], prepared.messages[start]):
        start += 1
    _retire(conn, session_id, rows, {r.id for r in active[start:]}, now, cover=True)
    if start:
        conn.execute(_RECOUNT, (session_id, now))
        bump_session_projection_revision(conn)
    _insert(conn, session_id, prepared.messages[start:], prepared.uids[start:], prepared.parts[start:], now)


def _carrier_rewind(conn: Any, holder: Any, rewrite: CarrierRewind, now: float) -> None:
    """Rewind the carrier keeping its compaction handoff as the new head."""
    target = next((row for row in _rows(conn, rewrite.session_id) if row.id == rewrite.target_row_id), None)
    scaffold = None
    if target is not None and target.role == "user":
        fill(holder, [target])
        scaffold, _live = split_user_originated_turn({"role": "user", "content": target.cells["content"],
                                                      "display_metadata": target.display_metadata()})
    _rewind_in(conn, holder, rewrite.session_id, rewrite.target_row_id,
               expected_active=list(rewrite.expected_active_ids),
               expected_content=rewrite.expected_target_content, scaffold=scaffold, now=now)


def _retry_rewrite(conn: Any, holder: Any, prepared: PreparedRewrite, now: float) -> None:
    try:
        if isinstance(prepared.rewrite, CarrierRewind):
            _carrier_rewind(conn, holder, prepared.rewrite, now)
        else:
            _active_replace(conn, holder, prepared, now)
    except _PROPAGATE:
        raise
    except Exception as exc:
        raise RetryRewriteRefused(prepared.rewrite.session_id, str(exc)) from exc


# ------------------------------------------------------------------ the extras of one admission

def authorize_admission(conn: Any, holder: Any, *, principal_id: str, session_id: str, request_id: str,
                        replaces: Any = None, supersedes: Optional[str] = None, api_target: Any = None,
                        rewrite: Optional[PreparedRewrite] = None, hosted: Any = None, fold: Any = None,
                        now: float) -> None:
    """The typed extras of one admission, inside its write after the queue cap and gate and before the insert."""
    if replaces is not None:
        _retire_replaced(conn, replaces.admission_id, principal_id=principal_id, session_id=session_id,
                         request_id=request_id, now=now)
    if supersedes is not None:
        _cancel_queued_on(conn, supersedes, session_id, now)
    if api_target is not None:
        _claim_api_target(conn, session_id, request_id, api_target.settings, client_key=api_target.client_key)
    if rewrite is not None:
        _retry_rewrite(conn, holder, rewrite, now)
    if hosted is not None and not _member_authorized_locked(HostedConnection(conn, "profile"), hosted,
                                                            operation="submit"):
        raise AuthorityRefusal("permission_denied")
    if fold is not None:
        _fold_queued(conn, fold.admission_id, session_id, frozenset(fold.skip_ids), now)


# ------------------------------------------------------------------ the discarded-turn closer

@dataclass(frozen=True)
class PreparedBoundary:
    """A discarded turn's closing rows built ahead of the write, their bodies over the spill size already committed
    to payloads.db: the edit of a failed-turn boundary (``notice`` given) and the appended boundary row."""

    notice: Optional[str]
    now: float
    edit_parts: Sequence[Any]
    message: NewMessage
    uids: Sequence[Any]
    parts: Sequence[Any]


def prepare_boundary(holder: Any, notice: Optional[str], display_metadata: Any = None) -> PreparedBoundary:
    """Both closing forms of a discarded turn, encoded and spilled outside the state.db write."""
    now = time.time()
    meta = dict(display_metadata) if display_metadata else None
    message = NewMessage(role="assistant", content=notice or PARTIAL_FAILED_TURN_NOTICE, timestamp=now,
                         display_kind=FAILED_TURN_DISPLAY_KIND, display_metadata=meta)
    uids, (parts,) = encode([message])
    edit = [_content_part(notice), _meta_part(meta)] if notice is not None else []
    edit, parts = spill(holder, [edit, parts], patience_s=TRANSCRIPT_WRITE_PATIENCE_S)
    return PreparedBoundary(notice, now, edit, message, uids, parts)


def close_discarded_turn(conn: Any, session_id: str, boundary: PreparedBoundary, *, replace_after: Any = None,
                         mark: Optional[int] = None) -> bool:
    """Close a discarded turn like a failed turn, on the current physical transcript of ``session_id`` (its local
    target's compression tip): a failed-turn boundary written after ``replace_after`` takes the notice as an edit;
    any notice, or an open tail the claim wrote (``needs_discard_boundary`` against the claim's transcript ``mark``),
    appends the boundary row."""
    target = compression_tip_in(conn, physical_target(conn, session_id))
    tail = next((row for row in walk_back(conn, target, view="active", in_write=True)
                 if row.role not in ("session_meta", "system")), None)
    notice, now = boundary.notice, boundary.now
    if (notice is not None and type(replace_after) is int and tail is not None and tail.role == "assistant"
            and tail.cells.get("display_kind") == FAILED_TURN_DISPLAY_KIND and tail.id > replace_after):
        append_edit(conn, target, tail.seq, "content", boundary.edit_parts, now=now)
        return True
    if notice is None and (tail is None or not needs_discard_boundary(
            tail.role, tail.id, mark, has_tool_calls=tail.cells.get("tool_calls") not in (None, "", "[]"))):
        return False
    _insert(conn, target, [boundary.message], boundary.uids, [boundary.parts], now)
    return True
