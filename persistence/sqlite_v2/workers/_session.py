"""The worker session, transcript and compression operations on sqlite-v2, each a handler of the receipt transaction
(``_core``): ``session.*``, ``transcript.append`` and every ``compression.*`` operation but the lock ones
(:mod:`._leases`).

A handler checks its payload, then runs the owning repository's own verb (sessions, messages, lineage, usage) on the
receipt's connection, so a worker write has one implementation with the owner's and commits with its receipt. The
verbs reach that connection through :class:`_ReceiptHolder`: a state.db write runs on it inside a savepoint (a verb
that raises undoes only its own rows), a payloads.db write and a read go to the real holder (a spilled body commits
first, as every writer does; a read sees the last commit, which the receipt's own bookkeeping has not changed), and
a usage flush or drain writes the queued usage rows into the receipt transaction (acked once it commits, returned to
the queue when it or the savepoint rolls back), so they keep their ledger order ahead of the verb's own rows. A
receipted read that answers accounting (:data:`DRAINED_READS`) drains the queue before the receipt opens. Payload
refusals are ``invalid_params``; a target outside the worker's readable ids is ``permission_denied``. A refused
title's candidate is stamped on its receipt after commit (:func:`stamp_title_candidate`).

A publication moves the conversation and the worker in one receipt: the lineage repository's publish, the local
creation receipt and its route advanced onto the child, the parent's live automation state moved to the child, the
child's runtime generation set to the worker's and the execution reassigned to the child. Transcript rows on the wire
become rows through ``NewMessage.from_live``; held messages through :func:`_held`.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any, Callable, Iterator, Mapping, Optional, cast

from persistence import AuthorityRefusal, CooldownRestoreRefused
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import (
    DB_PERSISTED_MARKER_KEY, ConversationPeer, ConversationRequest, CooldownSnapshot, HeldCoverage, HeldMessage,
    NewMessage, TranscriptView, Watermark,
)
from persistence.conversation.sessions import NewSession, SessionLifecycleStatus, TitleSource
from persistence.core.canonical import canonical_json
from persistence.core.identity import MessageId, SessionId
from persistence.housekeeping.maintenance import SessionExportRow
from persistence.workers.vocabulary import (
    HANDOFF_MESSAGE_FIELDS, SIDECAR_KEYS, WORKER_CONSTRUCTOR_CONFIG_KEYS, WORKER_MESSAGE_FIELDS,
)

from .. import sql_registry
from .._lineage import lineage_session_ids, resolve_session_id
from ..authority._local import CREATE_PREFIX
from ..conversation import _messages_edits as edits
from ..conversation._messages_append import append_batch
from ..conversation._messages_log import fence
from ..conversation.lineage import _SET_COUNTER, SQLiteV2LineageRepository
from ..conversation.messages import SQLiteV2MessageRepository
from ..conversation.sessions import SQLiteV2SessionRepository
from ..conversation.usage import _CHAIN as _ANCESTORS
from ..conversation.usage import SQLiteV2UsageRepository
from ..housekeeping.state_meta import _GET as _META_GET
from ..housekeeping.state_meta import _SET as _META_SET
from ._core import Handler, _validated_tip, bump_revision, move_execution, text

__all__ = ["DRAINED_READS", "HANDLERS", "stamp_title_candidate", "usage_flushes"]

_TITLE_SOURCES = frozenset(source.value for source in TitleSource)
_TITLE_REFUSED = "Title unavailable or invalid"
_ROLES = frozenset({"user", "assistant", "system", "tool"})
#: The identity facets a ``session.create`` must match on the stored row, and every key it may send.
_IDENTITY = ("user_id", "session_key", "chat_id", "chat_type", "thread_id", "parent_session_id", "cwd", "profile_name",
             "git_repo_root", "origin_json", "display_name")
_CREATE_KEYS = frozenset(_IDENTITY) | {"source", "model", "model_config", "system_prompt"}
_HISTORY_FLAGS = ("include_ancestors", "include_inactive", "repair_alternation", "include_row_ids", "include_compacted")
_ARCHIVE_KEYS = ("messages", "model_config_patch", "watermark", "lock_holder", "tail_count")
_ARCHIVE_OPTIONAL = ("carried_messages", "covered_ids", "unresolved_held", "held_for_cas", "system_prompt")
_PUBLISH_KEYS = ("child_session_id", "source", "messages", "model", "model_config", "system_prompt", "cwd",
                 "profile_name", "compression_lock_holder", "require_compression_lease", "require_lease_refresh",
                 "lease_ttl_seconds", "watermark", "watermark_ceiling")
_PUBLISH_OPTIONAL = ("excluded_tail_ids", "excluded_tail_uids")
_MARKERS = ("_branched_from", "_delegate_from", "_reset_from")
_AUTOMATION = ("goal", "heartbeat", "loop")
_TOOL_PIN_MAX = 4 * 1024 * 1024
_LEGACY_BINDING = "gateway.local_legacy.v1:"
_SAVEPOINT = "worker_op"
#: The usage batches the current receipt's handler flushed into its transaction (see :func:`usage_flushes`).
_FLUSHES: ContextVar[Optional[list[Any]]] = ContextVar("sqlite_v2_worker_usage_flushes", default=None)
#: The receipted reads whose answer includes accounting: the queued usage is made durable before the receipt reads.
DRAINED_READS = frozenset({"compression.context"})

# The rows of ``json_each(?1)`` that are entries of session ?2 (a batch's ``_row_id`` check).
_OWN_ROWS = sql_registry.declare(
    "workers.session.own_rows", "hot read",
    "SELECT m.id FROM json_each(?1) j CROSS JOIN messages m ON m.id = j.value WHERE m.session_id = ?2",
    reason="the json_each argument is the distinct _row_ids of one worker batch (at most 1000); each is a messages "
           "primary-key seek",
    expect="VIRTUAL TABLE INDEX",
)
# A refused title of a running execution on the session authorizes ``session.next_title`` for its candidate, read
# from the receipt's typed ``title_candidate`` (whatever the size of the receipt's result).
_CANDIDATE = sql_registry.declare(
    "workers.session.title_candidate", "hot read",
    """SELECT 1 FROM runs r INDEXED BY runs_session_status
         CROSS JOIN run_receipts rr INDEXED BY run_receipts_title ON rr.run_id = r.id
       WHERE r.session_id = ?1 AND r.status = 'running' AND rr.title_candidate = ?2
       LIMIT 1""",
)
_STAMP_CANDIDATE = sql_registry.declare(
    "workers.session.title_candidate.put", "hot write",
    """UPDATE run_receipts AS rr SET title_candidate = ?3
       WHERE rr.run_id = ?1 AND rr.sequence = ?2 AND rr.title_candidate IS NOT ?3""",
)
# The live execution assigned to a session (a publication moves it).
_LIVE_RUN = sql_registry.declare(
    "workers.session.live_run", "hot read",
    """SELECT r.id, r.generation, r.owner_epoch FROM runs r INDEXED BY runs_session_status
       WHERE r.session_id = ?1 AND r.status IN ('registered', 'running')""",
)
# Before a publication moves a worker off its parent session, anchor it to the started turn at that generation so
# settling that admission still retires the moved worker on the child.
_LINK_ORIGIN_TURN = sql_registry.declare(
    "workers.session.link_origin_turn", "hot write",
    """UPDATE runs AS r
       SET origin_turn_id = (
           SELECT t.id FROM turns t INDEXED BY p1_turns_live_cover
           WHERE t.session_id = ?2 AND t.status != 'terminal' AND t.status IN ('started', 'unknown')
             AND t.generation = ?3 AND t.owner_epoch = ?4
           LIMIT 1)
       WHERE r.id = ?1 AND r.origin_turn_id IS NULL""",
)
_CHILD_GENERATION = sql_registry.declare(
    "workers.session.child_generation", "hot write",
    """INSERT INTO leases AS l (session_id, resource, generation) VALUES (?1, 'turn', ?2)
       ON CONFLICT(session_id, resource) DO UPDATE SET generation = ?2""",
)
# A matched, value-preserving write: an operation that always counts as a write moves the session's revision even
# when the owner's verb found nothing to change (the receipt bumps the revision when the handler changed a row).
_WROTE = sql_registry.declare(
    "workers.session.wrote", "hot write",
    """UPDATE sessions AS s SET created_at = s.created_at
       WHERE s.id = ?1""",
)
_PARENT_ORIGIN = sql_registry.declare(
    "workers.session.parent_origin", "hot read",
    "SELECT o.chat_id, o.user_id, o.session_key FROM session_origins o WHERE o.session_id = ?1",
)
_CREATION = sql_registry.declare(
    "workers.session.creation", "hot read",
    "SELECT k.result_json FROM receipts k WHERE k.key = ?1 AND k.kind = 'create'",
)
_PUT_CREATION = sql_registry.declare(
    "workers.session.creation.put", "hot write",
    "UPDATE receipts AS k SET result_json = ?2, r_session_id = ?3, r_lineage = ?4, r_target = ?5, r_route = ?6, r_oper"
    "ation = ?7, r_status = ?8, r_revision = ?9, r_branched = ?10 WHERE k.key = ?1 AND k.kind = 'create'",
)
from ..authority._runtime_local import _ROUTE
from ..ddl.state import receipt_typed
_PUT_ROUTE = sql_registry.declare(
    "workers.session.route.put", "hot write",
    """UPDATE routes AS r SET entry_text = ?2, session_ref = ?3, updated_at = ?4
       WHERE r.route_scope = '' AND r.session_key = ?1""",
)


# ── the receipt connection as a holder and a store ───────────────────────────


@contextmanager
def usage_flushes(buffer: Any) -> Iterator[None]:
    """The scope of one receipt transaction for the usage rows its handler flushes into it: each batch is acked after
    the receipt commits (``after_commit``) and returned to the queue here when the receipt rolls back."""
    tokens: list[Any] = []
    reset = _FLUSHES.set(tokens)
    try:
        yield
    except BaseException:
        for token in tokens:
            buffer.abort(token)
        raise
    finally:
        _FLUSHES.reset(reset)


class _ReceiptHolder:
    """The store holder as the repository verbs see it inside one receipt transaction (see the module docstring)."""

    def __init__(self, holder: Any, conn: Any) -> None:
        self._holder = holder
        self._conn = conn
        self._scopes: list[list[Any]] = []          # usage batches flushed inside each open savepoint

    def __getattr__(self, name: str) -> Any:
        return getattr(self._holder, name)

    def _keep(self, tokens: list[Any]) -> None:
        """Hand flushed batches to the enclosing savepoint, else to the receipt (acked once it commits)."""
        if self._scopes:
            self._scopes[-1].extend(tokens)
            return
        # Tokens come only from ``_flush``, which returns early outside a receipt scope: the sink is set for each one.
        sink, buffer = cast(list[Any], _FLUSHES.get()), self._holder.usage_buffer
        for token in tokens:
            sink.append(token)
            self._conn.after_commit(partial(buffer.ack_committed, token))

    def _flush(self, session_id: Optional[str]) -> int:
        """Write the queued usage rows (of ``session_id`` when given) into the receipt transaction; outside a receipt
        scope the rows stay queued."""
        if _FLUSHES.get() is None:
            return 0
        token = self._holder.usage_buffer.flush_in_txn(self._conn, session_id=session_id)
        if token:
            self._keep([token])
        return len(token)

    @contextmanager
    def write_txn(self, *, file: str = "state", patience_s: Optional[float] = None,
                  flush_usage: bool | str = False) -> Iterator[Any]:
        if file != "state":
            kwargs = {} if patience_s is None else {"patience_s": patience_s}
            with self._holder.write_txn(file=file, **kwargs) as conn:
                yield conn
            return
        self._scopes.append([])
        self._conn.execute(f"SAVEPOINT {_SAVEPOINT}")
        try:
            yield self._conn
            if flush_usage:
                self._flush(flush_usage if isinstance(flush_usage, str) else None)
        except BaseException:
            undone = self._scopes.pop()
            self._conn.execute(f"ROLLBACK TO {_SAVEPOINT}")
            self._conn.execute(f"RELEASE {_SAVEPOINT}")
            for token in undone:
                self._holder.usage_buffer.abort(token)
            raise
        self._conn.execute(f"RELEASE {_SAVEPOINT}")
        self._keep(self._scopes.pop())

    def write(self, fn: Callable[[Any], Any], *, file: str = "state", patience_s: Optional[float] = None,
              flush_usage: bool | str = False) -> Any:
        with self.write_txn(file=file, patience_s=patience_s, flush_usage=flush_usage) as conn:
            return fn(conn)

    def drain_usage(self, session_id: Optional[str] = None, **_: Any) -> int:
        return self._flush(session_id)


class _ReceiptStore:
    """The store handle the repository verbs take, bound to a :class:`_ReceiptHolder`."""

    def __init__(self, holder: Any, conn: Any) -> None:
        self._receipt = _ReceiptHolder(holder, conn)
        self.store_path = holder.db_path
        handle = cast(Any, self)          # stands in for the SQLiteV2Store the repositories are annotated with
        self.sessions = SQLiteV2SessionRepository(handle)
        self.messages = SQLiteV2MessageRepository(handle)
        self.lineage = SQLiteV2LineageRepository(handle)
        self.usage = SQLiteV2UsageRepository(handle)

    def holder(self) -> _ReceiptHolder:
        return self._receipt


# ── payload checks ───────────────────────────────────────────────────────────


def _invalid() -> AuthorityRefusal:
    return AuthorityRefusal("invalid_params")


def _denied(field: str, value: Any) -> AuthorityRefusal:
    return AuthorityRefusal("permission_denied", field=field, detail=str(value))


def _fields(payload: Any, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    """``payload`` is a dict holding every ``required`` key and no key outside ``required`` and ``optional``."""
    if not isinstance(payload, dict) or set(payload) - set(required) - set(optional) or set(required) - set(payload):
        raise _invalid()


def _one_of(value: Any, allowed: frozenset[str]) -> bool:
    """``value`` is one of the ``allowed`` texts (a JSON array or object never is)."""
    return isinstance(value, str) and value in allowed


def _number(value: Any) -> float:
    """A finite number that is not a bool."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise _invalid()
    return float(value)


def _optional_text(value: Any) -> None:
    if value is not None and not isinstance(value, str):
        raise _invalid()


def _row_id(payload: Mapping[str, Any]) -> int:
    row_id = payload.get("row_id")
    if type(row_id) is not int or row_id <= 0:
        raise _invalid()
    return row_id


def _watermarks(payload: Mapping[str, Any]) -> None:
    for name in ("watermark", "watermark_ceiling"):
        value = payload.get(name)
        if value is not None and (type(value) is not int or value < 0):
            raise _invalid()


def _dict_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)


def _check_rows(conn: Any, session_id: str, messages: Any, allowed: frozenset[str]) -> None:
    """A list of dicts within ``allowed`` with a known role (no row-count cap: rows are bounded by bytes only)
    (``invalid_params``), each ``_row_id`` naming an entry of this session (``permission_denied``)."""
    if not isinstance(messages, list):
        raise _invalid()
    named = []
    for message in messages:
        if not isinstance(message, dict) or set(message) - allowed or not _one_of(message.get("role"), _ROLES):
            raise _invalid()
        if "_row_id" in message:
            named.append(message["_row_id"])
    if not named:
        return
    wanted = list(dict.fromkeys(i for i in named if type(i) is int))
    sid = resolve_session_id(conn, session_id) or session_id
    found = {row[0] for row in conn.execute(_OWN_ROWS, (json.dumps(wanted), sid)).fetchall()} if wanted else set()
    for row_id in named:
        if row_id not in found:
            raise _denied("message", row_id)


def _held(message: Mapping[str, Any]) -> HeldMessage:
    """A held message dict as ``compact`` compares it with its row and reads its coverage markers."""
    get = message.get
    row_id, calls, absorbed, retired = get("_row_id"), get("tool_calls"), get("_absorbed_row_ids"), get(
        "_retired_durable_rows")
    merged, call_ids, stamp = get("_merged_durable_rows"), get("tool_call_ids"), get("timestamp")
    return HeldMessage(
        role=str(get("role") or "unknown"), content=get("content"),
        tool_call_id=get("tool_call_id") if isinstance(get("tool_call_id"), str) else None,
        tool_calls=tuple(calls) if isinstance(calls, list) else (),
        timestamp=stamp if type(stamp) in (int, float) else None,
        row_id=MessageId(row_id) if type(row_id) is int and row_id > 0 else None,
        persisted=get(DB_PERSISTED_MARKER_KEY) is True,
        db_row_snapshot=get("_db_row_snapshot") if isinstance(get("_db_row_snapshot"), str) else None,
        message_uid=get("message_uid") if isinstance(get("message_uid"), str) and get("message_uid") else None,
        absorbed_row_ids=tuple(MessageId(i) for i in absorbed if type(i) is int and i > 0)
        if isinstance(absorbed, list) else (),
        merged_durable_rows=merged if type(merged) is int and merged > 0 else 0,
        retired_durable_rows=tuple(_held(row) for row in retired if isinstance(row, dict))
        if isinstance(retired, list) else (),
        tool_call_ids=tuple(call_ids) if isinstance(call_ids, list) else (),
        own_row=get("_own_row") is True, retired_row=get("_retired_row") is True,
    )


def _annotation(stamp: Any) -> dict[str, Any]:
    """The wire annotation of one written row's stamp."""
    return {"_row_id": int(stamp.id), "timestamp": stamp.timestamp, "_db_row_snapshot": stamp.db_row_snapshot,
            "_canonical_row": None, "message_uid": stamp.message_uid,
            "_tool_call_uids": None if stamp.tool_call_uids is None else dict(stamp.tool_call_uids),
            "_tool_call_uid": stamp.tool_call_uid}


# ── the transcript append ────────────────────────────────────────────────────


def _guarded_append(holder: Any, conn: Any, session_id: str, messages: list[dict[str, Any]],
                    lease_holder: Optional[str], ttl: float) -> dict[str, Any]:
    """The batch append with its write guards, which run even for an empty batch."""
    if not messages:
        fence(conn, session_id, holder=lease_holder or None, ttl_s=ttl)
        return {"count": 0, "annotations": []}
    result = append_batch(_ReceiptHolder(holder, conn), session_id, [NewMessage.from_live(m) for m in messages],
                          lease_holder=lease_holder or None, chunk_rows=None, ttl_s=ttl)
    return {"count": result.inserted, "annotations": [o.as_row_annotation() for o in result.outcomes]}


def _transcript_append(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("messages",), ("turn_lease_holder",))
    _check_rows(conn, sid, payload["messages"], WORKER_MESSAGE_FIELDS)
    lease_holder = payload.get("turn_lease_holder")
    if lease_holder is not None:
        text(lease_holder)
    return _guarded_append(holder, conn, sid, payload["messages"], lease_holder, 300.0)


# ── session.* ────────────────────────────────────────────────────────────────


def _title(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("title", "source"))
    if not _one_of(payload["source"], _TITLE_SOURCES):
        raise _invalid()
    _optional_text(payload["title"])
    sessions = _ReceiptStore(holder, conn).sessions
    try:
        value = sessions._write_title(SessionId(sid), payload["title"], TitleSource(payload["source"]))
    except AuthorityRefusal:
        raise
    except ValueError:
        # The title store's refusal is a receipted result whose candidate authorizes ``session.next_title``.
        return {"value": False, "error": _TITLE_REFUSED, "title_candidate": payload["title"]}
    return {"value": bool(value)}


def _title_source(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("source",))
    if not _one_of(payload["source"], _TITLE_SOURCES):
        raise _invalid()
    sessions = _ReceiptStore(holder, conn).sessions
    return {"value": bool(sessions.set_title_source(SessionId(sid), TitleSource(payload["source"])))}


def stamp_title_candidate(holder: Any, execution_id: Any, sequence: Any, result: Any) -> None:
    """Name a refused title's candidate on its committed receipt (``run_receipts.title_candidate``), which
    ``session.next_title`` reads; a replay of the receipt stamps it again, so a crash between the two heals."""
    candidate = result.get("title_candidate") if isinstance(result, Mapping) else None
    if isinstance(candidate, str):
        holder.write(lambda conn: conn.execute(_STAMP_CANDIDATE, (execution_id, sequence, candidate)))


def _next_title(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("base_title",))
    candidate = payload["base_title"]
    if not isinstance(candidate, str):
        raise _invalid()
    sessions = _ReceiptStore(holder, conn).sessions
    if candidate != sessions.get_title(SessionId(sid)):
        owner = resolve_session_id(conn, sid) or sid
        if conn.execute(_CANDIDATE, (owner, candidate)).fetchone() is None:
            raise _denied("session_title", candidate)
    return {"value": sessions.next_title_in_lineage(candidate)}


def _activity(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    # ``turn_started_at`` is absent from a worker started by an earlier release and from a stamp outside a turn
    # (main 6e15c2a9328).
    _fields(payload, ("ts", "description", "provenance"), ("turn_started_at",))
    _optional_text(payload["description"])
    _optional_text(payload["provenance"])
    when, started = payload["ts"], payload.get("turn_started_at")
    stamp = time.time() if when is None else _number(when)
    clock = {} if started is None else {"turn_started_at": _number(started)}
    _ReceiptStore(holder, conn).sessions.touch_activity(SessionId(sid), stamp, description=payload["description"],
                                                        provenance=payload["provenance"], **clock)
    return {"value": None}


def _activity_clear(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ())
    _ReceiptStore(holder, conn).sessions.clear_activity_labels(SessionId(sid))
    conn.execute(_WROTE, (sid,))
    return {"value": None}


def _billing_route(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("provider", "base_url", "billing_mode"))
    for value in payload.values():
        _optional_text(value)
    _ReceiptStore(holder, conn).usage.set_billing_route(SessionId(sid), provider=payload["provider"],
                                                        base_url=payload["base_url"],
                                                        billing_mode=payload["billing_mode"])
    return {"value": None}


def _set_api_content(holder: Any, conn: Any, sid: str, payload: Mapping[str, Any],
                     row_id: Optional[int]) -> dict[str, Any]:
    """``api_content`` on the newest active user row (or the active user row ``row_id``) whose stored content has the
    payload's encoding: structured content compares as encoded, key order included, so a payload whose keys the
    receipt's canonical round trip sorted matches only a row stored in that order."""
    receipt = _ReceiptHolder(holder, conn)
    session_id = edits._resolved(conn, sid)
    if session_id is None:
        return {"value": 0}
    if row_id is None:
        row = edits._newest(conn, receipt, session_id, lambda r: r.role == "user")
    else:
        row = edits._row(conn, receipt, session_id, row_id)
    content = payload["content"]
    if row is None or not (isinstance(content, str) or _encoded(row.cells.get("content")) == _encoded(content)):
        return {"value": 0}
    changed = edits.set_api_content(receipt, sid, content, payload["api_content"], message_id=row.id)
    return {"value": int(bool(changed))}


def _encoded(content: Any) -> Optional[str]:
    """Structured content as its stored JSON text (key order kept); None when it does not encode."""
    try:
        return json.dumps(content)
    except (TypeError, ValueError):
        return None


def _api_content(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("content", "api_content"))
    if not isinstance(payload["api_content"], str):
        raise _invalid()
    return _set_api_content(holder, conn, sid, payload, None)


def _message_api_content(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("row_id", "content", "api_content"))
    if not isinstance(payload["api_content"], str):
        raise _invalid()
    return _set_api_content(holder, conn, sid, payload, _row_id(payload))


def _user_content(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("row_id", "content"), ("display_metadata",))
    row_id = _row_id(payload)
    meta = payload.get("display_metadata")
    if meta is not None and not isinstance(meta, dict):
        raise _invalid()
    # A sent key merges into the row's metadata (an empty or null one leaves it as it is) and clears the sent copy.
    display = (meta or {}) if "display_metadata" in payload else None
    changed = edits.set_user_content(_ReceiptHolder(holder, conn), sid, row_id, payload["content"], display)
    return {"value": int(bool(changed))}


def _stored_origin(origin: Any) -> Optional[str]:
    """The ``origin_json`` text a row created with this origin holds; compared as exact text."""
    return json.dumps(dict(origin)) if origin else None


def _create(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) - _CREATE_KEYS or "source" not in payload:
        raise _invalid()
    store = _ReceiptStore(holder, conn)
    record = store.sessions.get(SessionId(sid))
    # A worker never mints a row nor supplies routing, lineage or cwd of its own.
    if record is None or payload["source"] != record.source:
        raise _denied("session", sid)
    for key in _IDENTITY:
        stored = _stored_origin(record.origin) if key == "origin_json" else getattr(record, key)
        if payload.get(key) is not None and payload[key] != stored:
            raise _denied("session", sid)
    for key in _CREATE_KEYS - {"model_config"}:
        _optional_text(payload.get(key))
    config = payload.get("model_config")
    if config is not None and (not isinstance(config, dict) or set(config) - WORKER_CONSTRUCTOR_CONFIG_KEYS):
        raise _invalid()
    origin = payload.get("origin_json")
    facets = {key: payload.get(key) for key in _CREATE_KEYS - {"origin_json", "source", "model_config"}}
    store.sessions.create(NewSession(session_id=SessionId(sid), source=payload["source"],
                                     origin=json.loads(origin) if origin else None, model_config=config or None,
                                     **facets))
    if config and (record.model_config or {}).get("_delegate_from") is not None:
        # An owner-reserved child row keeps its lineage marker; the constructor keys merge beside it.
        store.sessions.patch_model_config(SessionId(sid), config)
    conn.execute(_WROTE, (sid,))
    return {"value": sid}


def _end(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("end_reason",))
    if not isinstance(payload["end_reason"], str) or not payload["end_reason"]:
        raise _invalid()
    _ReceiptStore(holder, conn).sessions.end(SessionId(sid), payload["end_reason"])
    return {"value": None}


def _lifecycle(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ())
    statuses = _ReceiptStore(holder, conn).sessions.lifecycle_statuses([SessionId(sid)])
    return {"value": statuses.get(SessionId(sid), SessionLifecycleStatus.EMPTY).value}


def _prompt(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("system_prompt",))
    _optional_text(payload["system_prompt"])
    _ReceiptStore(holder, conn).sessions.update_system_prompt(SessionId(sid), payload["system_prompt"])
    conn.execute(_WROTE, (sid,))
    return {"value": None}


def _sidecars(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("patch",))
    if not isinstance(payload["patch"], dict) or set(payload["patch"]) - SIDECAR_KEYS:
        raise _invalid()
    _ReceiptStore(holder, conn).sessions.patch_model_config(SessionId(sid), payload["patch"])
    conn.execute(_WROTE, (sid,))
    return {"value": None}


def _tool_pin(pin: Any) -> None:
    """A pin: ``None``, a list of 1..256-character names, or ``{"version", "tools"[, "delegation_backend"][, "memory_provider_tool_names"]}``."""
    if pin is None:
        return
    if isinstance(pin, list):
        valid = all(isinstance(name, str) and 0 < len(name) <= 256 for name in pin)
    elif isinstance(pin, dict):
        backend = pin.get("delegation_backend", "")
        mem_names = pin.get("memory_provider_tool_names", [])
        valid = ({"version", "tools"} <= set(pin) <= {"version", "tools", "delegation_backend", "memory_provider_tool_names"}
                 and isinstance(pin["version"], str) and isinstance(pin["tools"], list)
                 and isinstance(backend, str) and len(backend) <= 64
                 and isinstance(mem_names, list)
                 and all(isinstance(name, str) and 0 < len(name) <= 256 for name in mem_names))
    else:
        valid = False
    if not valid or len(json.dumps(pin)) > _TOOL_PIN_MAX:
        raise _invalid()


def _tools(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("tool_names",))
    _tool_pin(payload["tool_names"])
    _ReceiptStore(holder, conn).sessions.update_tool_pin(SessionId(sid), payload["tool_names"])
    conn.execute(_WROTE, (sid,))
    return {"value": None}


def _tail_role(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ())
    return {"value": _ReceiptStore(holder, conn).messages.latest_conversation_role(SessionId(sid))}


def _row_role(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("row_id",))
    if type(payload["row_id"]) is not int:
        raise _invalid()
    return {"value": _ReceiptStore(holder, conn).messages.message_role(SessionId(sid), MessageId(payload["row_id"]))}


# ── compression state ────────────────────────────────────────────────────────


def _cooldown_record(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("cooldown_until", "error"))
    until = _number(payload["cooldown_until"])
    _optional_text(payload["error"])
    edits.record_cooldown(_ReceiptHolder(holder, conn), sid, until, payload["error"])
    return {"value": None}


def _restore(holder: Any, conn: Any, sid: str, snapshot: Any) -> dict[str, Any]:
    _fields(snapshot, ("session_exists", "cooldown_until", "error"))
    if type(snapshot["session_exists"]) is not bool:
        raise _invalid()
    if not snapshot["session_exists"]:
        raise CooldownRestoreRefused(SessionId(sid), "cannot restore absent compression cooldown row: session now exists")
    until, error = snapshot["cooldown_until"], snapshot["error"]
    if until is not None:
        until = _number(until)
    _optional_text(error)
    edits.restore_cooldown(_ReceiptHolder(holder, conn), sid, CooldownSnapshot(present=True, until=until, error=error))
    return {"value": None}


def _cooldown_restore(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("snapshot",))
    return _restore(holder, conn, sid, payload["snapshot"])


def _cooldown_clear(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ())
    return _restore(holder, conn, sid, {"session_exists": True, "cooldown_until": None, "error": None})


def _counter(column: str) -> Handler:
    """The handler writing one lineage counter as sent through the lineage's own upsert: a non-negative int, or for
    the recovery deadline any finite number or ``None`` (the owner's read clamps it)."""
    def handle(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
        _fields(payload, ("value",))
        value = payload["value"]
        if value is not None:
            _number(value)
        if column != "compaction_recovery_deadline" and (type(value) is not int or value < 0):
            raise _invalid()
        conn.execute(_SET_COUNTER[column], (sid, value, time.time()))
        return {"value": None}
    return handle


def _watermark(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ())
    mark = _ReceiptStore(holder, conn).messages.active_watermark(SessionId(sid))
    return {"value": int(mark.last_active or 0)}


def _reopen(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ())
    return {"value": bool(_ReceiptStore(holder, conn).lineage.reopen_orphaned_compression(SessionId(sid)))}


def _boundary(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("session_key", "source"))
    store = _ReceiptStore(holder, conn)
    record = store.sessions.get(SessionId(sid))
    if record is None or (record.session_key, record.source) != (payload["session_key"], payload["source"]):
        raise _denied("session", sid)
    peer = ConversationPeer(session_key=payload["session_key"], source=payload["source"])
    return {"value": store.messages.latest_conversation_boundary(peer)}


# ── compression reads ────────────────────────────────────────────────────────


def _readable_ids(conn: Any, sid: str) -> list[str]:
    """The worker session's ancestors root first (cut at the nearest explicit branch), then its continuation chain:
    two depth-capped recursive walks, whatever the chain's length."""
    ancestors = [row[0] for row in conn.execute(_ANCESTORS, (sid,)).fetchall()]
    return list(dict.fromkeys([*reversed(ancestors), *lineage_session_ids(conn, resolve_session_id(conn, sid) or sid)]))


def _authorized(conn: Any, sid: str, target: Any) -> list[str]:
    """The worker session's readable ids, ``target`` within the text bound and among them."""
    text(target)
    readable = _readable_ids(conn, sid)
    if target not in readable:
        raise _denied("session", target)
    return readable


def _export_row(record: Any) -> SessionExportRow:
    """The stored row shape of a session record: parsed columns back to their stored text, flags to 0/1."""
    columns = {f: getattr(record, f) for f in SessionExportRow.__dataclass_fields__ if hasattr(record, f)}
    columns.update(
        id=record.session_id,
        origin_json=_stored_origin(record.origin),
        model_config=json.dumps(dict(record.model_config)) if record.model_config else None,
        title_source=getattr(record.title_source, "value", record.title_source),
        tool_names=None if record.tool_pin is None else json.dumps(record.tool_pin),
        last_active=None,
        **{flag: int(getattr(record, flag)) for flag in ("expiry_finalized", "archived", "auto_archived", "pinned",
                                                          "hidden")},
    )
    return SessionExportRow(**columns)


def _context(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("target",))
    _authorized(conn, sid, payload["target"])
    record = _ReceiptStore(holder, conn).sessions.get(SessionId(payload["target"]))
    return {"session": None if record is None else _export_row(record).as_dict()}


def _lineage_view(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("target",))
    readable = _authorized(conn, sid, payload["target"])
    store = _ReceiptStore(holder, conn)
    lineage, tsid = store.lineage, SessionId(payload["target"])
    record = store.sessions.get(tsid)
    identity = [False, ""] if record is None else [lineage.is_fork_child(tsid), str(record.source or "").strip()]
    return {"readable_ids": readable, "lineage": list(lineage.lineage(tsid)), "root": lineage.conversation_root(tsid),
            "tip": lineage.tip(tsid), "resume": lineage.resolve_resume_target(tsid), "identity": identity,
            "tool_root": lineage.tool_rotation_root(tsid)}


def _history(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("target", *_HISTORY_FLAGS))
    if any(type(payload[flag]) is not bool for flag in _HISTORY_FLAGS):
        raise _invalid()
    _authorized(conn, sid, payload["target"])
    view = (TranscriptView.ALL if payload["include_inactive"]
            else TranscriptView.DISPLAY if payload["include_compacted"] else TranscriptView.ACTIVE)
    request = ConversationRequest(view=view, include_lineage=payload["include_ancestors"],
                                  repair_alternation=payload["repair_alternation"],
                                  include_row_ids=payload["include_row_ids"])
    # The model's own history: it stops at an overflow reset, which only the reads that show messages cross.
    messages = _ReceiptStore(holder, conn).messages._conversation(SessionId(payload["target"]), request,
                                                                  across_overflow=False)
    return {"messages": [message.as_openai_message() for message in messages]}


# ── the row-carrying compression writes ──────────────────────────────────────


def _archive(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, _ARCHIVE_KEYS, _ARCHIVE_OPTIONAL)
    prompt = payload.get("system_prompt")
    if prompt is not None and not isinstance(prompt, str):
        raise _invalid()
    _check_rows(conn, sid, payload["messages"], HANDOFF_MESSAGE_FIELDS)
    if not _dict_list(payload.get("carried_messages") or []):
        raise _invalid()
    covered = payload.get("covered_ids")
    if covered is not None and (not isinstance(covered, list) or any(type(i) is not int or i <= 0 for i in covered)):
        raise _invalid()
    for name in ("unresolved_held", "held_for_cas"):
        if payload.get(name) is not None and not _dict_list(payload[name]):
            raise _invalid()
    _watermarks(payload)
    if payload["lock_holder"] is not None:
        text(payload["lock_holder"])
    patch = payload["model_config_patch"]
    if patch is not None and (not isinstance(patch, dict) or set(patch) - SIDECAR_KEYS):
        raise _invalid()
    if type(payload["tail_count"]) is not int or payload["tail_count"] < 0:
        raise _invalid()
    unresolved, cas, mark = payload.get("unresolved_held"), payload.get("held_for_cas"), payload["watermark"]
    coverage = None if covered is None and unresolved is None else HeldCoverage(
        covered_ids=tuple(MessageId(i) for i in covered or ()), unresolved=tuple(_held(m) for m in unresolved or ()))
    # The rebuilt prompt is stored in the compaction's own transaction (main a28d62ab85e); a transcript-only archive
    # sends none and keeps the prompt.
    compacted = _ReceiptStore(holder, conn).messages.compact(
        SessionId(sid), [NewMessage.from_live(m) for m in payload["messages"]],
        watermark=None if mark is None else Watermark(MessageId(mark) if mark else None),
        carried_tail_count=payload["tail_count"], lock_holder=payload["lock_holder"], model_config_patch=patch,
        carried=tuple(_held(m) for m in payload.get("carried_messages") or ()), coverage=coverage,
        held_for_cas=None if cas is None else tuple(_held(m) for m in cas),
        **({} if prompt is None else {"system_prompt": prompt}))
    return {"value": compacted.active_count, "annotations": [_annotation(stamp) for stamp in compacted.rows]}


def _publication_config(store: _ReceiptStore, sid: str, payload: dict[str, Any]) -> dict[str, Any]:
    """The publication's checks against the parent, in order; the child's model config with the parent's lineage
    markers."""
    parent = store.sessions.get(SessionId(sid))
    if parent is None:
        raise _denied("session", sid)
    for key in ("source", "cwd", "profile_name"):
        if payload[key] is not None and payload[key] != getattr(parent, key):
            raise _denied("session", sid)
    for key in ("model", "system_prompt"):
        _optional_text(payload[key])
    config = payload["model_config"]
    if config is not None and not isinstance(config, dict):
        raise _invalid()
    config, prior = dict(config or {}), dict(parent.model_config or {})
    for key in _MARKERS:
        if key in config and config[key] != prior.get(key):
            raise _denied("session", sid)
        if key in prior:
            config[key] = prior[key]
    if store.sessions.get(SessionId(payload["child_session_id"])) is not None:
        raise _denied("session", payload["child_session_id"])
    return config


def _advance_local_target(conn: Any, parent: str, child: str) -> None:
    """Advance the parent's local creation receipt and its route entry onto ``child``: ``storage_unavailable`` for a
    receipt that does not match the parent or fails validation, ``admission_conflict`` when the route no longer
    targets the parent."""
    origin = conn.execute(_PARENT_ORIGIN, (parent,)).fetchone()
    logical = origin[0] if origin else None
    if not logical:
        return
    stored = conn.execute(_CREATION, (CREATE_PREFIX + logical,)).fetchone()
    if stored is None:
        if logical.startswith("local-") or conn.execute(_META_GET, (_LEGACY_BINDING + logical,)).fetchone():
            raise AuthorityRefusal("storage_unavailable")
        return
    try:
        receipt = json.loads(stored[0])
        if (receipt["session_id"] != logical or receipt["entry"]["session_id"] != parent
                or receipt["principal_id"] != origin[1] or receipt["route"] != origin[2]):
            raise AuthorityRefusal("storage_unavailable")
        routed = conn.execute(_ROUTE, (receipt["route"],)).fetchone()
        entry = json.loads(routed[0]) if routed else None
        if not isinstance(entry, dict) or entry.get("session_id") != parent:
            raise AuthorityRefusal("admission_conflict")
        entry = dict(entry, session_id=child)
        receipt["entry"] = entry
        receipt["lineage"] = [*receipt.get("lineage", [logical]), child]
        _validated_tip(conn, receipt)
    except AuthorityRefusal:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise AuthorityRefusal("storage_unavailable") from exc
    now = time.time()
    conn.execute(_PUT_ROUTE, (receipt["route"], canonical_json(entry), child, now))
    text = canonical_json(receipt)
    conn.execute(_PUT_CREATION, (CREATE_PREFIX + logical, text, *receipt_typed(receipt, text)))
    bump_revision(conn, logical)


def _automation_status(raw: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """``(payload, status)`` of a stored automation row (``status`` absent reads ``active``, the state models' own
    default); ``(None, None)`` for a row that is not a readable JSON object."""
    try:
        data = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    return data, data.get("status") or "active"


def _move_automation(conn: Any, parent: str, child: str) -> None:
    """The parent's live goal, heartbeat and loop state moves to the child unless the child has its own (a cleared
    heartbeat there may be replaced); the parent's copy is marked cleared. The stored payload is kept whole: the
    child's is the parent's byte for byte, the parent's the same object with ``status`` cleared. An unreadable row
    is neither moved nor cleared, and an unreadable child row is never overwritten."""
    for family in _AUTOMATION:
        old_key, new_key = f"{family}:{parent}", f"{family}:{child}"
        row = conn.execute(_META_GET, (old_key,)).fetchone()
        if row is None:
            continue
        data, status = _automation_status(row[0])
        if data is None or status == "cleared":
            continue
        prior = conn.execute(_META_GET, (new_key,)).fetchone()
        if prior is not None and (family != "heartbeat" or _automation_status(prior[0])[1] != "cleared"):
            continue
        conn.execute(_META_SET, (new_key, row[0]))
        conn.execute(_META_SET, (old_key, json.dumps(dict(data, status="cleared"))))


def _publish(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, _PUBLISH_KEYS, _PUBLISH_OPTIONAL)
    child = text(payload["child_session_id"])
    text(payload["compression_lock_holder"])
    _watermarks(payload)
    # The rotation tail's exclusions: the worker's own flushed rows, by id and by pre-minted uid (main 68e9dc26e4f,
    # c8f78d1591a).
    excluded_ids, excluded_uids = payload.get("excluded_tail_ids"), payload.get("excluded_tail_uids")
    if excluded_ids is not None and (not isinstance(excluded_ids, list) or any(
            type(i) is not int or not 1 <= i <= 0x7FFFFFFFFFFFFFFF for i in excluded_ids)):
        raise _invalid()
    if excluded_uids is not None and (not isinstance(excluded_uids, list) or any(
            not isinstance(u, str) or not u for u in excluded_uids)):
        raise _invalid()
    if payload["require_compression_lease"] is not True or type(payload["require_lease_refresh"]) is not bool:
        raise _invalid()
    if not 0.1 <= _number(payload["lease_ttl_seconds"]) <= 3600:
        raise _invalid()
    _check_rows(conn, sid, payload["messages"], HANDOFF_MESSAGE_FIELDS)
    store = _ReceiptStore(holder, conn)
    config = _publication_config(store, sid, payload)
    run = next(iter(conn.execute(_LIVE_RUN, (resolve_session_id(conn, sid) or sid,)).fetchall()), None)
    if run is None:
        raise AuthorityRefusal("stale_generation", field="session", detail=sid)
    mark, ceiling = payload["watermark"], payload["watermark_ceiling"]
    stamps = store.lineage.publish_compression_child(
        SessionId(sid), CompressionChild(session_id=SessionId(child), source=payload["source"], model=payload["model"],
                                         model_config=config, system_prompt=payload["system_prompt"],
                                         cwd=payload["cwd"], profile_name=payload["profile_name"]),
        [NewMessage.from_live(m) for m in payload["messages"]],
        compression_lock_holder=payload["compression_lock_holder"],
        require_compression_lease=payload["require_compression_lease"],
        require_lease_refresh=payload["require_lease_refresh"], lease_ttl_seconds=payload["lease_ttl_seconds"],
        watermark=None if mark is None else MessageId(mark), watermark_ceiling=None if ceiling is None else MessageId(
            ceiling),
        excluded_tail_ids=None if excluded_ids is None else tuple(MessageId(i) for i in excluded_ids),
        excluded_tail_uids=None if excluded_uids is None else tuple(excluded_uids))
    _advance_local_target(conn, sid, child)
    _move_automation(conn, sid, child)
    conn.execute(_CHILD_GENERATION, (child, run[1]))
    conn.execute(_LINK_ORIGIN_TURN, (run[0], sid, run[1], run[2]))
    move_execution(conn, run[0], sid, child)
    return {"value": None, "worker_assignment": {"parent": sid, "session_id": child},
            "annotations": [_annotation(stamp) for stamp in stamps]}


def _compression_append(holder: Any, conn: Any, sid: str, payload: Any) -> dict[str, Any]:
    _fields(payload, ("messages", "compression_lock_holder", "turn_lease_holder", "turn_lease_ttl_seconds"))
    _check_rows(conn, sid, payload["messages"], HANDOFF_MESSAGE_FIELDS)
    for key in ("compression_lock_holder", "turn_lease_holder"):
        if payload[key] is not None:
            text(payload[key])
    ttl = _number(payload["turn_lease_ttl_seconds"])
    if not 0.1 <= ttl <= 3600:
        raise _invalid()
    return _guarded_append(holder, conn, sid, payload["messages"], payload["turn_lease_holder"], ttl)


#: The session, transcript and compression operations of the receipt stream, by name.
HANDLERS: dict[str, Handler] = {
    "transcript.append": _transcript_append,
    "session.title": _title, "session.title_source": _title_source, "session.next_title": _next_title,
    "session.activity": _activity, "session.activity_clear": _activity_clear,
    "session.billing_route": _billing_route, "session.api_content": _api_content,
    "session.message_api_content": _message_api_content, "session.user_content": _user_content,
    "session.create": _create, "session.end": _end, "session.lifecycle": _lifecycle, "session.prompt": _prompt,
    "session.sidecars": _sidecars, "session.tools": _tools, "session.tail_role": _tail_role,
    "session.row_role": _row_role,
    "compression.cooldown.record": _cooldown_record, "compression.cooldown.restore": _cooldown_restore,
    "compression.cooldown.clear": _cooldown_clear,
    "compression.fallback": _counter("compaction_fallback_streak"),
    "compression.ineffective": _counter("compaction_ineffective_count"),
    "compression.count": _counter("compaction_count"),
    "compression.recovery": _counter("compaction_recovery_deadline"),
    "compression.watermark": _watermark, "compression.reopen": _reopen, "compression.boundary": _boundary,
    "compression.context": _context, "compression.lineage": _lineage_view, "compression.history": _history,
    "compression.archive": _archive, "compression.publish": _publish, "compression.append": _compression_append,
}
