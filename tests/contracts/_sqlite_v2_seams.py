"""Test seams for the sqlite-v2 backend: the fixture hooks the contract suites call on the in-memory reference, given
their meaning over the canonical sqlite-v2 schema (``persistence/sqlite_v2/ddl/``).

``ContractSQLiteV2Backend`` serves any profile the suites name, each at its place under the suites' fake root mirrored
under the test's HERMES_HOME, and attaches to every store handle it opens the seeding seams of the reference
repositories: ``search.seed_session``, ``search.seed_message``, ``search.seed_deferred_rebuild``,
``usage.seed_session``, ``usage.set_session_archived``, ``sessions.seed_ledger_admission``,
``runtime.seed_local_receipt``, ``runtime.seed_retirement`` and ``runtime.seed_state_feature`` (the saved-state
marker a newer build declaring a feature leaves, a ``state_meta`` row as legacy's). Each seeds through the contract verbs where one exists
and otherwise writes the canonical rows directly: a start time is ``sessions.created_at``, a rewound row a ``deactivate`` edit entry, a compaction-archived row a ``prune`` cover
entry, a delegate child a ``links`` row of kind ``delegation``, a message count real message entries, an archive the
owner's ``session_views.archived``, a ledger admission a ``turns`` row, a local policy receipt a ``create`` receipt, a
retirement a ``retired_session`` receipt (each under the key its reader looks up, ``create:<id>`` and
``retired_session:<id>``), a deferred rebuild ``projection_state.deferred_total`` and ``deferred_indexed`` (the feeder
cursor untouched). A seeded message becomes searchable through the search repository's ``feed_now()`` when it exposes
one (the feeder pass the job runner runs; search itself never feeds).

Every handle carries ``owner_profile`` (the store's ``sessions.store_owner()``). ``scope_store(scope)["sessions"][id]``
writes raw cells of one session to the canonical home each legacy column lives in; a cell with no stored home raises
``KeyError``, a derived counter is left derived (a NULL ``tool_call_count`` reads NULL in the analytics statements, where each
statement derives it), a start or end no REAL column can hold lands as an untrusted epoch, a
``model_config`` text that does not decode lands with the column's CHECK off, as damage leaves one.
A failure a suite injects into the reference's row insert reaches a batch append through :func:`insert_parts`, which the
backend registration installs. ``begin_epoch(scope, instance_id)`` appends the next owner epoch to ``epochs``; ``replace_store(scope)`` puts a copy of ``state.db`` at its path; ``close_store_under(scope)`` force-closes
the store under its handles; ``session_db(scope)`` runs a test's raw read on a read-only ``state.db`` connection where
the legacy ``session_model_usage`` table is a TEMP view over the ``usage`` ledger. ``root`` is the folder every served
profile sits under. :data:`SEAM_STATEMENTS` lists every statement the seams run, so the plan gate prepares each against
the canonical schema. These are test plumbing; nothing here is product code.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, cast
from urllib.parse import quote

from persistence import MessageId, ProfileScope, RowVisibility, SessionId
from persistence.core.canonical import canonical_json
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, is_corrupt_model_config
from persistence.sqlite_v2 import SQLiteV2Backend, SQLiteV2Store, stub_modules
from persistence.sqlite_v2._lineage import resolve_session_id
from persistence.sqlite_v2.ddl.state import receipt_typed
from session_rules.state_compat import FEATURE_MARKER_PREFIX
from tests.contracts._reference.conversation import messages_writes, transcript_store
from tests.contracts._scopes import CONTRACT_ROOT

# ── the statements the seams run ────────────────────────────────────────────

SET_STARTED = "UPDATE sessions SET created_at = ? WHERE id = ?"
DELEGATE_LINK = "INSERT INTO links(session_id, kind, created_at) VALUES (?, 'delegation', ?)"
ENTRY_OF = "SELECT session_id, seq FROM messages WHERE id = ?"
NEXT_SEQ = "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE session_id = ?"
DEACTIVATE = ("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
              "VALUES (?, ?, 'edit', ?, ?, ?, 'deactivate')")
PRUNE = "INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) VALUES (?, ?, 'prune', ?, ?, ?)"
DEFER_REBUILD = "UPDATE projection_state SET deferred_total = ?, deferred_indexed = ? WHERE singleton = 1"
SET_ARCHIVED = ("INSERT INTO session_views(principal_id, session_id, archived, updated_at) "
                "SELECT owner_principal_id, id, ?, ? FROM sessions WHERE id = ? "
                "ON CONFLICT(session_id, principal_id) DO UPDATE SET archived = excluded.archived, "
                "updated_at = excluded.updated_at")
TURN_COUNT = "SELECT COUNT(*) FROM turns"
NEXT_ORDINAL = "SELECT COALESCE(MAX(ordinal), 0) + 1 FROM turns WHERE session_id = ?"
# The seeds fill the typed columns as the provider does: the payload '{}' has none but p_no_automation = 1.
SEED_TURN = ("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
             "payload_digest, owner_epoch, generation, admitted_at, p_no_automation) "
             "VALUES (?, ?, ?, 'contract-seed', ?, 'queue', ?, '{}', '', ?, ?, ?, 1)")
LOCAL_RECEIPT = ("INSERT OR REPLACE INTO receipts(key, kind, session_id, result_json, created_at, r_session_id, r_lineage, "
                 "r_target, r_route, r_operation, r_status, r_revision, r_branched) "
                 "VALUES (?, 'create', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
RETIREMENT = ("INSERT OR REPLACE INTO receipts(key, kind, session_id, expiring, created_at) "
              "VALUES (?, 'retired_session', ?, ?, ?)")
SET_ENDED = "UPDATE sessions SET ended_at = ? WHERE id = ?"
SET_END_REASON = "UPDATE sessions SET end_reason = ? WHERE id = ?"
SET_TITLE = "UPDATE sessions SET title = ? WHERE id = ?"
SET_ACTIVITY = ("INSERT INTO session_runtime(session_id, activity_at, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET activity_at = excluded.activity_at, "
                "updated_at = excluded.updated_at")
ORIGIN_COLUMNS = ("profile_name", "source", "created_source", "user_id", "session_key", "chat_id", "chat_type",
                  "thread_id", "display_name", "transport_profile")
SET_ORIGIN = {column: f"UPDATE session_origins SET {column} = ?, updated_at = ? WHERE session_id = ?"
              for column in ORIGIN_COLUMNS}
PREFIX_FACETS = ("system_prompt", "tools_json", "model", "model_config_json", "cwd", "git_repo_root", "git_branch")
#: The columns of ``prefixes`` holding the facets: the two texts as the sha256 of each, held in their body tables.
PREFIX_COLUMNS = ("system_prompt_sha256", "tools_sha256", *PREFIX_FACETS[2:])
CURRENT_PREFIX = ("SELECT (SELECT pp.system_prompt FROM prefix_prompts pp WHERE pp.sha256 = p.system_prompt_sha256), "
                  "(SELECT pt.tools_json FROM prefix_tools pt WHERE pt.sha256 = p.tools_sha256), "
                  + ", ".join(f"p.{f}" for f in PREFIX_FACETS[2:]) + " FROM messages m "
                  "INDEXED BY messages_edits CROSS JOIN prefixes p ON p.sha256 = m.prefix_sha256 "
                  "WHERE m.session_id = ? AND m.kind = 'prefix' AND m.kind != 'message' "
                  "ORDER BY m.seq DESC LIMIT 1")
PUT_PREFIX = (f"INSERT OR IGNORE INTO prefixes(sha256, {', '.join(PREFIX_COLUMNS)}, created_at) "
              f"VALUES (?, {', '.join('?' * len(PREFIX_COLUMNS))}, ?)")
PUT_PROMPT = "INSERT OR IGNORE INTO prefix_prompts(sha256, system_prompt) VALUES (?, ?)"
PUT_TOOLS = "INSERT OR IGNORE INTO prefix_tools(sha256, tools_json) VALUES (?, ?)"
PREFIX_ENTRY = ("INSERT INTO messages(session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                "VALUES (?, ?, 'prefix', ?, ?, 'config')")
STATE_FEATURE = "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, '{}')"
NEXT_EPOCH = ("INSERT INTO epochs(epoch, instance_id, started_at) SELECT COALESCE(MAX(epoch), 0) + 1, ?, ? FROM epochs "
              "RETURNING epoch")
SESSION_MODEL_USAGE = """
CREATE TEMP VIEW session_model_usage AS
SELECT session_id, COALESCE(model, '') AS model, COALESCE(billing_provider, '') AS billing_provider,
       COALESCE(billing_base_url, '') AS billing_base_url, COALESCE(billing_mode, '') AS billing_mode, task,
       SUM(api_calls) AS api_call_count, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
       SUM(cache_read_tokens) AS cache_read_tokens, SUM(cache_write_tokens) AS cache_write_tokens,
       SUM(reasoning_tokens) AS reasoning_tokens, TOTAL(estimated_cost_usd) AS estimated_cost_usd,
       TOTAL(actual_cost_usd) AS actual_cost_usd, MIN(at) AS first_seen, MAX(at) AS last_seen
FROM main.usage WHERE entry IN ('call', 'aux')
GROUP BY session_id, task, COALESCE(model, ''), COALESCE(billing_provider, ''), COALESCE(billing_base_url, ''),
         COALESCE(billing_mode, '')
""".strip()

#: Every statement a seam runs (the plan gate prepares each against the canonical schema).
SEAM_STATEMENTS: tuple[str, ...] = (
    SET_STARTED, DELEGATE_LINK, ENTRY_OF, NEXT_SEQ, DEACTIVATE, PRUNE, DEFER_REBUILD,
    SET_ARCHIVED, TURN_COUNT, NEXT_ORDINAL, SEED_TURN, LOCAL_RECEIPT, RETIREMENT, SET_ENDED,
    SET_END_REASON, SET_TITLE, SET_ACTIVITY, *SET_ORIGIN.values(), CURRENT_PREFIX, PUT_PREFIX, PREFIX_ENTRY,
    NEXT_EPOCH, PUT_PROMPT, PUT_TOOLS, STATE_FEATURE,
)

CREATE_RECEIPT_PREFIX = "create:"
RETIRED_SESSION_PREFIX = "retired_session:"


def _write(store: SQLiteV2Store, fn: Any, *, file: str = "state") -> Any:
    """``fn(conn)`` in one write transaction on ``file`` of the store's holder."""
    return store.holder().write(fn, file=file)


def _resolved(conn: Any, session_id: str) -> str:
    """The session ``session_id`` names (itself, when that session exists); ``KeyError`` when none."""
    resolved = resolve_session_id(conn, session_id)
    if resolved is None:
        raise KeyError(session_id)
    return resolved


def _set_started(conn: Any, session_id: str, started_at: float) -> None:
    conn.execute(SET_STARTED, (started_at, _resolved(conn, session_id)))


# ── search: sessions and rows the filters read ──────────────────────────────


def _feed(store: SQLiteV2Store) -> None:
    """Run the search feeder's pass when the search repository exposes one, so a seeded row is searchable."""
    feed = getattr(store.search, "feed_now", None)
    if callable(feed):
        feed()


def _search_seed_session(store: SQLiteV2Store, session_id: str, *, source: Optional[str] = None,
                         model: Optional[str] = None, started_at: Optional[float] = None,
                         delegate_child: bool = False) -> SessionId:
    """A session with the start time and source the filters read; a delegate child is a delegation link."""
    store.sessions.create(NewSession(SessionId(session_id), source or "cli", model=model))

    def write(conn: Any) -> None:
        if started_at is not None:
            _set_started(conn, session_id, started_at)
        if delegate_child:
            conn.execute(DELEGATE_LINK, (session_id, time.time()))
    _write(store, write)
    return SessionId(session_id)


def _cover(conn: Any, message_id: int, visibility: RowVisibility) -> None:
    """Give one entry ``visibility``: a deactivate edit (REWOUND) or a prune cover (COMPACTION_ARCHIVED)."""
    session_id, seq = conn.execute(ENTRY_OF, (message_id,)).fetchone()
    (next_seq,) = conn.execute(NEXT_SEQ, (session_id,)).fetchone()
    if visibility is RowVisibility.REWOUND:
        conn.execute(DEACTIVATE, (session_id, next_seq, time.time(), seq, seq))
    else:
        conn.execute(PRUNE, (session_id, next_seq, time.time(), seq, seq))


def _search_seed_message(store: SQLiteV2Store, session_id: str, role: str, content: Any, *, timestamp: float,
                         tool_name: Optional[str] = None, tool_calls: Sequence[Mapping[str, Any]] = (),
                         display_kind: Optional[str] = None, visibility: RowVisibility = RowVisibility.ACTIVE,
                         message_uid: Optional[str] = None) -> MessageId:
    """One row appended through the messages verb, then given ``visibility`` by a cover entry, then fed."""
    message = NewMessage(role, content, float(timestamp), tool_name=tool_name, tool_calls=tuple(tool_calls),
                         display_kind=display_kind, message_uid=message_uid)
    row_id = store.messages.append(SessionId(session_id), message)
    if visibility is not RowVisibility.ACTIVE:
        _write(store, lambda conn: _cover(conn, int(row_id), visibility))
    _feed(store)
    return row_id


def _search_seed_deferred_rebuild(store: SQLiteV2Store, total: int, indexed: int) -> None:
    """A deferred rebuild in progress: its total and progress, stored apart from the feeder cursor."""
    _write(store, lambda conn: conn.execute(DEFER_REBUILD, (int(total), int(indexed))), file="projections")


# ── messages: the failure a suite injects into a batch write ────────────────


def insert_parts(conn: Any, session_id: str, rows: Any) -> None:
    """The batch append's last row insert, then the failure a suite injected. The batch-progress contract names an
    insert per provider it knows and patches the reference's (``messages_writes.insert_rows``) for every other one: a
    patched insert is called here with no rows, once per chunk, after the chunk's rows went in and inside its write, so
    what it raises fails this store's chunk."""
    # Read where it is defined: the registration patches ``_messages_append``'s name for it with this function.
    from persistence.sqlite_v2.conversation import _messages_log

    _messages_log.insert_parts(conn, session_id, rows)
    injected = messages_writes.insert_rows
    if injected is not transcript_store.insert_rows:
        injected({}, transcript_store._Transcript(), [])


# ── usage: the session facts the totals filter reads ────────────────────────


def _set_archived(conn: Any, session_id: str, archived: bool) -> None:
    conn.execute(SET_ARCHIVED, ("user" if archived else None, time.time(), _resolved(conn, session_id)))


def _usage_seed_session(store: SQLiteV2Store, session_id: str, *, message_count: int = 0,
                        parent_session_id: Optional[str] = None, archived: bool = False) -> SessionId:
    """A ``cli`` session with ``message_count`` real message entries, its parent link and archive flag."""
    parent = SessionId(parent_session_id) if parent_session_id else None
    store.sessions.create(NewSession(SessionId(session_id), "cli", parent_session_id=parent))
    for index in range(message_count):
        store.messages.append(SessionId(session_id), NewMessage("user", f"seed {index}"))
    if archived:
        _write(store, lambda conn: _set_archived(conn, session_id, True))
    return SessionId(session_id)


def _usage_set_session_archived(store: SQLiteV2Store, session_id: str, archived: bool) -> None:
    _write(store, lambda conn: _set_archived(conn, session_id, archived))


# ── sessions: the admissions ledger the delete fence reads ──────────────────


def _seed_ledger_admission(store: SQLiteV2Store, session_id: SessionId, *, status: str = "queued") -> None:
    """One ``turns`` row on ``session_id`` in ``status``; a started row carries the owner epoch and generation."""
    def write(conn: Any) -> None:
        target = _resolved(conn, str(session_id))
        (count,) = conn.execute(TURN_COUNT).fetchone()
        (ordinal,) = conn.execute(NEXT_ORDINAL, (target,)).fetchone()
        turn_id = f"seed-adm-{count}"
        started = status == "started"
        conn.execute(SEED_TURN, (turn_id, target, ordinal, turn_id, status, 0 if started else None,
                                 0 if started else None, time.time()))
    _write(store, write)


# ── runtime: the local policy receipt and the retirement marker ────────────


def _seed_local_receipt(store: SQLiteV2Store, session_id: str, receipt: Mapping[str, Any]) -> None:
    """``receipt`` as the session's creation receipt (the local policy the bindings and policy reads take),
    canonical JSON."""
    _write(store, lambda conn: conn.execute(
        LOCAL_RECEIPT, (CREATE_RECEIPT_PREFIX + session_id, session_id, canonical_json(dict(receipt)), time.time(),
                        *receipt_typed(dict(receipt)))))


def _seed_retirement(store: SQLiteV2Store, session_id: str, *, expires: bool = False) -> None:
    """The retired-session fence for ``session_id``, alone; ``expires`` makes it a sweep's fence."""
    _write(store, lambda conn: conn.execute(
        RETIREMENT, (RETIRED_SESSION_PREFIX + session_id, session_id, int(expires), time.time())))


def _seed_state_feature(store: SQLiteV2Store, name: str) -> None:
    """The saved-state marker a newer build declaring feature ``name`` leaves."""
    _write(store, lambda conn: conn.execute(STATE_FEATURE, (FEATURE_MARKER_PREFIX + name,)))


# ── raw session cells (the reference's row-dict seam) ───────────────────────


def _cell(value: Any) -> Any:
    """A datetime is stored as the store stores instants, epoch seconds; anything else lands as given."""
    return value.timestamp() if isinstance(value, datetime) else value


#: An epoch no reader trusts, as a double salvaged from a damaged page reads.
UNTRUSTED_EPOCH = 8.4e252


def _instant_cell(value: Any) -> Any:
    """``value`` as a session's instant columns can hold it. They are STRICT REAL, so SQLite refuses a text or blob
    cell from every writer, where the legacy column keeps it: such a cell lands as ``UNTRUSTED_EPOCH``, the corrupt
    cell this schema can hold."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return UNTRUSTED_EPOCH


def _prefix_sha(facets: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(dict(facets)).encode("utf-8")).hexdigest()


def _write_facets(conn: Any, session_id: str, changes: Mapping[str, Any]) -> None:
    """A ``config`` prefix entry on the addressed session carrying its current prefix with ``changes`` applied."""
    resolved = _resolved(conn, session_id)
    row = conn.execute(CURRENT_PREFIX, (resolved,)).fetchone()
    facets = dict(zip(PREFIX_FACETS, row)) if row is not None else dict.fromkeys(PREFIX_FACETS)
    facets.update(changes)
    sha = _prefix_sha(facets)
    now = time.time()
    hashes = [None if facets[f] is None else hashlib.sha256(facets[f].encode("utf-8")).hexdigest()
              for f in PREFIX_FACETS[:2]]
    for statement, text, digest in zip((PUT_PROMPT, PUT_TOOLS), (facets[f] for f in PREFIX_FACETS[:2]), hashes):
        if text is not None:
            conn.execute(statement, (digest, text))
    conn.execute(PUT_PREFIX, (sha, *hashes, *(facets[f] for f in PREFIX_FACETS[2:]), now))
    (seq,) = conn.execute(NEXT_SEQ, (resolved,)).fetchone()
    conn.execute(PREFIX_ENTRY, (resolved, seq, now, sha))


def _model_config_cell(value: Any) -> Optional[str]:
    """``value`` as ``prefixes.model_config_json`` holds it: blank text lands as unset (reads the same), a mapping as
    its JSON, any other value as given."""
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, Mapping):
        return canonical_json(dict(value))
    return value


def _write_model_config(conn: Any, session_id: str, value: Any) -> None:
    """The config cell as given. The column's ``json_valid`` CHECK refuses text that does not decode from every writer,
    so only file damage leaves one: such a text is written with CHECK enforcement off for that write alone."""
    facets = {"model_config_json": _model_config_cell(value)}
    if not is_corrupt_model_config(value):
        _write_facets(conn, session_id, facets)
        return
    conn.execute("PRAGMA ignore_check_constraints = ON")
    try:
        _write_facets(conn, session_id, facets)
    finally:
        conn.execute("PRAGMA ignore_check_constraints = OFF")


def _write_cell(conn: Any, session_id: str, column: str, value: Any) -> None:
    """Write one legacy session cell to its canonical home, bypassing every typed write path."""
    resolved = _resolved(conn, session_id)
    value = _cell(value)
    now = time.time()
    if column == "started_at":
        _set_started(conn, session_id, _instant_cell(value))
    elif column == "ended_at":
        conn.execute(SET_ENDED, (_instant_cell(value), resolved))
    elif column == "end_reason":
        conn.execute(SET_END_REASON, (value, resolved))
    elif column == "title":
        conn.execute(SET_TITLE, (value, resolved))
    elif column == "last_activity_at":
        conn.execute(SET_ACTIVITY, (session_id, value, now))
    elif column in SET_ORIGIN:
        conn.execute(SET_ORIGIN[column], (value, now, resolved))
    elif column == "model_config":
        _write_model_config(conn, session_id, value)
    elif column in ("model", "cwd", "system_prompt", "git_branch", "git_repo_root"):
        _write_facets(conn, session_id, {column: value})
    elif column == "archived":
        _set_archived(conn, session_id, bool(value))
    elif column in ("tool_call_count", "message_count"):
        pass                                     # derived from the log, never stored (NULL: ``_null_call_counts``)
    else:
        raise KeyError(f"session cell {column!r} has no stored home on the sqlite-v2 schema")


class _SessionCells:
    """One stored session: assigning a cell writes its canonical home as given, bypassing every typed write path."""

    def __init__(self, store: _ContractStore, session_id: str) -> None:
        self._store = store
        self._session_id = session_id

    def __setitem__(self, column: str, value: Any) -> None:
        self.update({column: value})

    def update(self, cells: Optional[Mapping[str, Any]] = None, **more: Any) -> None:
        cells = {**(cells or {}), **more}

        def write(conn: Any) -> None:
            for column, value in cells.items():
                _write_cell(conn, self._session_id, column, value)
        _write(self._store, write)
        if "tool_call_count" in cells:
            null = self._store.null_call_counts
            (null.add if cells["tool_call_count"] is None else null.discard)(self._session_id)


class _SessionRows:
    """The stored sessions of one profile, by id (a folded segment's id included)."""

    def __init__(self, store: _ContractStore) -> None:
        self._store = store

    def __getitem__(self, session_id: str) -> _SessionCells:
        with self._store.holder().read() as conn:
            _resolved(conn, session_id)
        return _SessionCells(self._store, session_id)


# ── analytics: a tool-call count cell that is NULL ──────────────────────────


def _null_call_counts(store: _ContractStore) -> None:
    """Make the analytics statements read a NULL tool-call count for the sessions in ``store.null_call_counts``. This
    schema stores no such cell and no stored state derives NULL, so the NULL is planted where the statement derives the
    count; the grouping, sums and row shape over it stay the provider's own. A stub analytics runs no statement."""
    if "persistence.sqlite_v2.conversation.usage_analytics" in stub_modules():
        return
    from persistence.sqlite_v2.projections.rollup import CALL_COUNT_FACT

    cell = f"{CALL_COUNT_FACT} AS tool_call_count"
    nullable_cell = (f"CASE WHEN s.id NOT IN (SELECT value FROM json_each(:null_call_counts)) "
                     f"THEN {CALL_COUNT_FACT} END AS tool_call_count")
    analytics = cast(Any, store).usage_analytics
    read = analytics._rows

    def rows(sql: str, params: Mapping[str, Any]) -> Any:
        if store.null_call_counts and cell in sql:
            sql = sql.replace(cell, nullable_cell)
            params = {**params, "null_call_counts": json.dumps(sorted(store.null_call_counts))}
        return read(sql, params)
    analytics._rows = rows


# ── raw reads (``session_db``) ──────────────────────────────────────────────


class _SessionDb:
    """``session_db(scope)``: the legacy holder's two raw reads, run read-only on ``state.db`` after the usage buffer
    drained, with the legacy usage table a test-side TEMP view over the ledger (the store's schema is untouched)."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store

    def _read_all(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        holder = self._store.holder()
        if not holder.read_only:
            holder.drain_usage()
        conn = sqlite3.connect(f"file:{quote(str(holder.db_path))}?mode=ro", uri=True)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute(SESSION_MODEL_USAGE)
            return conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()

    def _read_one(self, sql: str, params: Sequence[Any] = ()) -> Optional[sqlite3.Row]:
        rows = self._read_all(sql, params)
        return rows[0] if rows else None


# ── the backend ─────────────────────────────────────────────────────────────


class _ContractStore(SQLiteV2Store):
    """A store handle carrying the reference handle's ``owner_profile`` and the sessions whose tool-call count a suite
    set to NULL (one set per profile, shared by its handles)."""

    null_call_counts: set[str]

    @property
    def owner_profile(self) -> Optional[str]:
        """The profile this store stamps as the owner of the sessions it creates."""
        return self.sessions.store_owner()


_SEAMS = (
    ("search", "seed_session", _search_seed_session),
    ("search", "seed_message", _search_seed_message),
    ("search", "seed_deferred_rebuild", _search_seed_deferred_rebuild),
    ("usage", "seed_session", _usage_seed_session),
    ("usage", "set_session_archived", _usage_set_session_archived),
    ("sessions", "seed_ledger_admission", _seed_ledger_admission),
    ("runtime", "seed_local_receipt", _seed_local_receipt),
    ("runtime", "seed_retirement", _seed_retirement),
    ("runtime", "seed_state_feature", _seed_state_feature),
)


def _attach_seams(opened: SQLiteV2Store, null_call_counts: set[str]) -> _ContractStore:
    # SQLiteV2Backend.open builds the handle itself, so the owner property arrives by class.
    opened.__class__ = _ContractStore
    store = cast(_ContractStore, opened)
    store.null_call_counts = null_call_counts
    _null_call_counts(store)
    for attribute, name, seam in _SEAMS:
        setattr(getattr(store, attribute), name, partial(seam, store))
    # Contract suites assert immediate visibility after public writes, so the index catches up before each
    # search here. In production a new message becomes searchable when the job runner next feeds the index.
    real_search = store.search.search_messages
    feed_now = getattr(store.search, "feed_now", None)
    if callable(feed_now):
        def _caught_up_search(*args: Any, **kwargs: Any) -> Any:
            if not store.holder().read_only:
                feed_now()
            return real_search(*args, **kwargs)
        store.search.search_messages = _caught_up_search
    return store


def _contract_place(scope: ProfileScope) -> Path:
    """Where ``scope``'s home sits under the backend's root: its place under the suites' fake root, else
    ``profiles/<name>``."""
    try:
        return scope.profile_dir.relative_to(CONTRACT_ROOT)
    except ValueError:
        return Path("profiles") / scope.name


def _begin_epoch(conn: Any, instance_id: str) -> int:
    """The next owner epoch after every one ``epochs`` records, stamped with ``instance_id``."""
    (epoch,) = conn.execute(NEXT_EPOCH, (instance_id, time.time())).fetchone()
    return int(epoch)


class ContractSQLiteV2Backend(SQLiteV2Backend):
    """The sqlite-v2 backend as the contract suites drive it: every profile they name is served, and every handle
    carries the seeding seams."""

    def __init__(self, stores: Mapping[str, Path], *, root: Path) -> None:
        super().__init__(stores)
        self.root = root
        self._null_call_counts: dict[str, set[str]] = {}

    def open(self, scope: ProfileScope) -> _ContractStore:
        # The backend has no public hook to serve one more profile, so this fixture class registers the store path in
        # its private map, as the sqlite fixture does.
        if scope.hermes_home_key not in self._stores:
            home = self.root / _contract_place(scope)
            home.mkdir(parents=True, exist_ok=True)
            with self._lock:
                self._stores.setdefault(scope.hermes_home_key, home / "state.db")
        return _attach_seams(super().open(scope), self._null_call_counts.setdefault(scope.hermes_home_key, set()))

    def scope_store(self, scope: ProfileScope) -> dict[str, Any]:
        """The reference's namespace shape over ``scope``'s store: ``["sessions"][id]`` writes raw cells."""
        return {"sessions": _SessionRows(self.open(scope))}

    def session_db(self, scope: ProfileScope) -> _SessionDb:
        """Raw reads over ``scope``'s ``state.db`` for the tests that inspect the legacy usage table."""
        return _SessionDb(self.open(scope))

    def begin_epoch(self, scope: ProfileScope, instance_id: str) -> int:
        """Begin an authority epoch on ``scope``'s store in one state.db write transaction."""
        return int(_write(self.open(scope), lambda conn: _begin_epoch(conn, instance_id)))

    def close_store_under(self, scope: ProfileScope) -> None:
        """Force-close ``scope``'s store under its open handles, as a profile delete's sweep does."""
        from persistence_assembly import close_stores_under

        close_stores_under(self._stores[scope.hermes_home_key].parent)

    def replace_store(self, scope: ProfileScope) -> None:
        """Put a copy of ``scope``'s ``state.db`` at its path, so the path no longer names the file its handles
        opened."""
        path = self._stores[scope.hermes_home_key]
        copy = path.with_name("replacement.db")
        shutil.copyfile(path, copy)
        os.replace(copy, path)
