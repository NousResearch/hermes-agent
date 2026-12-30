"""``SessionRepository`` on the sqlite-v2 schema.

A write is one ``BEGIN IMMEDIATE`` transaction on state.db (``_session_writes`` says where each fact lands); a read is
one read connection, in one snapshot where its statements must agree. ``get`` reads one statement (``p1.get.core``)
and never reads a total: the counts and usage of a record load on first access (``_session_rows.LazySessionRecord``
through ``projections.rollup``), or at once on a read-only store, whose records outlive it. Listings, counts and sweeps read the store's session graph once (``_session_graph``)
and apply the contract's rules over it, then read the full rows of the ids they return in one statement, never one per
session.

The delete verbs run the shared delete engine (``housekeeping.delete_engine``) inside their own write transaction and
queue its post-commit purge.
"""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence, TypeVar

from persistence import (
    AuthorityRefusal, JsonValue, RetiredSessionError, SessionId, SessionWriteGuarded, UnknownExecution,
)
from persistence.authority.vocabulary import OwnerRule
from persistence.conversation.sessions import (
    CANONICAL_BOT_CHAT_TITLE, END_REASON_SESSION_RESET, ONBOARDING_RUN_KEY, RECOVERABLE_END_REASONS, RETAG_GATE_PREFIX,
    RETAG_SOURCE_FROM, RETAG_SOURCE_TO, RUNTIME_LOCK_KEY, YOLO_KEY, ArchiveChange, CanonicalTitleLocked,
    CronRunEntry, CronRunIdentity, DeclaredScopeIdentity, DeleteManyOutcome, LiveListingFacts, NewSession,
    OnboardingAdvance, PickerFacts, RecentBrowseQuery, RecentSessionEntry, ReplaceSessionConfig, RosterSessions,
    RuntimeLock, SessionCountQuery, SessionCwdUsage, SessionEdge, SessionExists, SessionFacetEntry,
    SessionLifecycleStatus, SessionListEntry, SessionListRow, SessionQuery, SessionRecencyEntry, SessionRecord,
    SessionTitleRef, SessionWindow, SkillScaffoldedSession, TitleConflict, TitleSource, bound_activity_description,
    is_explicit_close_reason, normalize_activity_provenance, parse_model_config, sanitize_title,
)

from .. import sql_registry
from .._backend import register_repository, translated
from .._holder import ACTIVITY_WRITE_PATIENCE_S, TRANSCRIPT_WRITE_PATIENCE_S, WRITE_PATIENCE_S
from ..housekeeping import delete_engine
from ..housekeeping.projections_maint import bump_session_projection_revision
from . import _session_listing as listing
from ._session_graph import RESET_REASONS, Graph, children_of, is_voice_chat, last_active, nodes
from .lineage import restore_turn_clock
from ._session_handoff import DISPLAY_METADATA_SLOT, PART_TEXT, part_cell
from ._session_rows import (
    LATEST_PREFIX, SIDECAR_CONFIG_KEYS, Row, build_record, effective_config_text, load_now, read_rows, sidecars_of,
    title_source_of, totals_loader,
)
from ._session_writes import (
    advance_peer_generation, config_text, create_in_txn, is_retired, released_bot_chat, set_facets, set_origin,
    set_title_cells, set_views, source_cell, title_holder,
)

__all__ = ["SQLiteV2SessionRepository", "discard_in_engine", "own_profile_name"]

T = TypeVar("T")

_TITLE_RANK = {None: 2, TitleSource.DERIVED: 0, TitleSource.LLM: 1, TitleSource.USER: 2}
_NUMBERED_TITLE = re.compile(r"^(.*?) #(\d+)$")
_QUEUED_PROMPT_KEY = "_queued_prompt"


def own_profile_name(store_path: Path) -> Optional[str]:
    """The profile owning the store at ``store_path``: ``default`` at the default Hermes root, the profile's name
    directly under ``<root>/profiles`` with a valid profile name, else None."""
    try:
        from hermes_constants import PROFILE_ID_RE, get_default_hermes_root

        root = get_default_hermes_root().resolve()
        parent = Path(store_path).resolve().parent
        if parent == root:
            return "default"
        if parent.parent == root / "profiles" and PROFILE_ID_RE.fullmatch(parent.name):
            return parent.name
    except Exception:  # health: allow BLE001 -- an underivable owner is None, never a fabricated one
        return None
    return None


# ------------------------------------------------------------------ statements

_END = sql_registry.declare(
    "sessions.end", "hot write",
    "UPDATE sessions SET ended_at = ?2, end_reason = ?3 WHERE id = ?1 AND ended_at IS NULL",
)
_SET_END = sql_registry.declare(
    "sessions.end.set", "hot write", "UPDATE sessions SET ended_at = ?2, end_reason = ?3 WHERE id = ?1",
)
_CLEAR_END_CAS = sql_registry.declare(
    "sessions.end.clear_cas", "hot write",
    "UPDATE sessions SET ended_at = NULL, end_reason = NULL WHERE id = ?1 AND ended_at IS ?2 AND end_reason IS ?3",
)
_CLEAR_RECOVERABLE = sql_registry.declare(
    "sessions.end.clear_recoverable", "user read",
    f"""UPDATE sessions SET end_reason = NULL WHERE id IN (SELECT value FROM json_each(?1))
    AND end_reason IN ({', '.join(repr(r) for r in sorted(RECOVERABLE_END_REASONS))})""",
    reason="the ids of one lineage from the JSON array, each a primary-key seek",
    expect="USING PRIMARY KEY (id=?)",
)
_DROP_CANONICAL_TITLES = sql_registry.declare(
    "sessions.title.drop_canonical", "user read",
    """UPDATE sessions SET title = NULL, title_source = NULL WHERE id IN (SELECT value FROM json_each(?1))
    AND title = ?2 RETURNING id""",
    reason="the ids of one lineage from the JSON array, each a title-index seek",
    expect="USING INDEX sessions_title (title=?",
)
_SET_TITLE_SOURCE = sql_registry.declare(
    "sessions.title.source", "admin",
    "UPDATE sessions SET title_source = ?2 WHERE id = ?1 AND title IS NOT NULL",
)
_RELINK_RESET = sql_registry.declare(
    "sessions.link.reset", "user read", "UPDATE links SET kind = 'reset' WHERE session_id = ?1",
)
# A heartbeat: the stamp and its labels when newer, and the clock of the turn that sent it (?6; None, sent outside a
# turn, keeps the clock); an ended session gets no clock (main 6e15c2a9328).
_ACTIVITY = sql_registry.declare(
    "sessions.activity.touch", "hot write",
    """INSERT INTO session_runtime(session_id, activity_at, activity_description, activity_provenance, turn_started_at,
                                   updated_at)
    SELECT ?1, ?2, ?3, ?4, CASE WHEN s.ended_at IS NULL THEN ?6 END, ?5 FROM sessions s WHERE s.id = ?1
    ON CONFLICT(session_id) DO UPDATE SET activity_at = excluded.activity_at,
        activity_description = excluded.activity_description, activity_provenance = excluded.activity_provenance,
        turn_started_at = CASE WHEN (SELECT e.ended_at FROM sessions e WHERE e.id = ?1) IS NULL
                               THEN COALESCE(?6, session_runtime.turn_started_at) END,
        updated_at = excluded.updated_at
    WHERE session_runtime.activity_at IS NULL OR session_runtime.activity_at < excluded.activity_at""",
)
_ACTIVITY_LABELS = sql_registry.declare(
    "sessions.activity.labels", "hot read",
    "SELECT activity_description, activity_provenance, turn_started_at FROM session_runtime WHERE session_id = ?1",
)
# The turn is over: its labels and its clock dropped (?3, the claim still running, else none), the stamp kept.
_CLEAR_LABELS = sql_registry.declare(
    "sessions.activity.clear", "hot write",
    """UPDATE session_runtime SET activity_description = '', activity_provenance = 'unknown',
        turn_started_at = CASE WHEN (SELECT s.ended_at FROM sessions s WHERE s.id = ?1) IS NULL THEN ?3 END,
        updated_at = ?2
    WHERE session_id = ?1""",
)
_PROMPT_EPOCH = sql_registry.declare(
    "sessions.prompt_epoch", "hot read",
    """SELECT s.prompt_refresh_epoch, r.prompt_refresh_epoch FROM store s
    LEFT JOIN session_runtime r ON r.session_id = ?1 WHERE s.singleton = 1""",
    reason="store is the one-row singleton table",
    expect="SEARCH r USING PRIMARY KEY (session_id=?)",
)
# One counter orders both kinds of request: the next epoch is one past the newest recorded, profile-wide (the store
# row) or for any session (session_runtime), a rare operator request that reads every session's epoch.
_NEXT_EPOCH = sql_registry.declare(
    "sessions.prompt_epoch.next", "admin",
    """SELECT MAX(COALESCE((SELECT prompt_refresh_epoch FROM store WHERE singleton = 1), 0),
               COALESCE((SELECT MAX(prompt_refresh_epoch) FROM session_runtime), 0)) + 1""",
    reason="an operator's rare refresh request reads the newest epoch of every session (O(sessions))",
    expect="session_runtime",
)
_STORE_EPOCH = sql_registry.declare(
    "sessions.prompt_epoch.store", "admin", "UPDATE store SET prompt_refresh_epoch = ?1 WHERE singleton = 1",
)
_SESSION_EPOCH = sql_registry.declare(
    "sessions.prompt_epoch.session", "admin",
    """INSERT INTO session_runtime(session_id, prompt_refresh_epoch, updated_at) VALUES (?1, ?2, ?3)
    ON CONFLICT(session_id) DO UPDATE SET prompt_refresh_epoch = excluded.prompt_refresh_epoch,
        updated_at = excluded.updated_at""",
)
_HAS_LEDGER = sql_registry.declare(
    "sessions.has_ledger", "hot read",
    """SELECT EXISTS (SELECT 1 FROM turns WHERE session_id = ?1)
        OR EXISTS (SELECT 1 FROM runs INDEXED BY runs_session_status WHERE session_id = ?1)""",
)
# A discarded row (nobody was admitted against it) leaves no retirement behind: its id stays creatable.
_UNRETIRE = sql_registry.declare(
    "sessions.unretire", "user read",
    "DELETE FROM receipts WHERE key = 'retired_session:' || ?1 AND kind = 'retired_session'",
)
_ACTIVE_ENTRY = """NOT EXISTS (SELECT 1 FROM messages e INDEXED BY messages_edit_target
                      WHERE e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq AND e.edit_op = 'deactivate')
      AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
                      WHERE c.session_id = m.session_id AND c.kind != 'message' AND c.kind IN ('compaction','prune','rewind')
                        AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)"""
# The still-active user entries of one segment's seq range marked as never-drained queued prompts; the marker lives in
# the entry's display metadata as its latest edit left it, inline or (past the inline threshold) in payloads.db.
_QUEUED_ROWS = sql_registry.declare(
    "sessions.queued_rows", "user read",
    f"""SELECT m.seq FROM messages m
    WHERE m.session_id = ?1 AND m.seq < 4611686018427387904 AND m.kind = 'message' AND m.role = 'user'
      AND (SELECT CASE WHEN json_valid(v) THEN json_extract(v, '$.{_QUEUED_PROMPT_KEY}') END
           FROM (SELECT {part_cell(DISPLAY_METADATA_SLOT, PART_TEXT)} AS v)) = 1
      AND {_ACTIVE_ENTRY}""",
    reason="one session's user entries by its (session_id, seq) range with their display metadata parts: O(one "
           "session), the stated bound of the undrained-queue retirement",
    expect="(session_id=? AND seq<?)",
)
_RETIRE_QUEUED = sql_registry.declare(
    "sessions.queued_rows.retire", "hot write",
    f"""INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op)
    SELECT ?1, (SELECT COALESCE(MAX(seq), 0) FROM messages WHERE session_id = ?1) + ROW_NUMBER() OVER (ORDER BY m.seq),
           'edit', ?2, m.seq, m.seq, 'deactivate'
    FROM json_each(?3) j CROSS JOIN messages m ON m.session_id = ?1 AND m.seq = j.value
    WHERE {_ACTIVE_ENTRY}""",
    reason="one row per queued entry the read selected (the JSON array), each a (session_id, seq) seek re-checked "
           "inside the write",
    expect="SCAN j",
)
_RETAG_GATE = sql_registry.declare(
    "sessions.retag.gate", "admin", "SELECT 1 FROM state_meta WHERE key = ?1 AND value = '1'",
)
_RETAG_GATE_SET = sql_registry.declare(
    "sessions.retag.gate_set", "admin",
    """INSERT INTO state_meta(key, value, updated_at) VALUES (?1, ?2, ?3)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
)
_RETAG = sql_registry.declare(
    "sessions.retag", "admin",
    """UPDATE session_origins SET source = ?3, updated_at = ?4
    WHERE session_id IN (SELECT value FROM json_each(?1)) AND source = ?2""",
    reason="the session ids the caller matched, each a seek of session_origins_source",
    expect="session_origins_source (source=?",
)
_BACKFILL_OWNERS = sql_registry.declare(
    "sessions.backfill_owners", "admin",
    """UPDATE session_origins SET profile_name = ?1, updated_at = ?2
    WHERE profile_name IS NULL OR trim(profile_name) = ''""",
    reason="a one-shot backfill of the unowned origin rows only: a walk of the partial index sc4_origins_unowned, whose "
           "WHERE is this predicate verbatim (empty on a backfilled store)",
    expect="SCAN session_origins",
)
_UNOWNED = sql_registry.declare(
    "sessions.backfill_owners.probe", "admin",
    "SELECT EXISTS (SELECT 1 FROM session_origins WHERE profile_name IS NULL OR trim(profile_name) = '')",
    reason="whether any origin row is left to backfill: a walk of the partial index sc4_origins_unowned (this "
           "predicate verbatim, empty on a backfilled store) that stops at its first entry",
    expect="SCAN session_origins",
)
_SEGMENT_SESSIONS = sql_registry.declare(
    "sessions.segment_sessions", "hot read",
    "SELECT j.value, (SELECT s.id FROM sessions s WHERE s.id = j.value) FROM json_each(?1) j",
    reason="one row per id of the caller's lineage (the JSON array), each a primary-key seek",
    expect="SCAN j",
)
# The title cells of one session.
_TITLE = sql_registry.declare(
    "sessions.title", "hot read", "SELECT s.title, s.title_source FROM sessions s WHERE s.id = ?1",
)

# The session holding routing key ?1 with the newest activity stamp, its start when unstamped (legacy's
# ``COALESCE(last_activity_at, started_at)``), and its title.
_TITLE_BY_KEY = sql_registry.declare(
    "sessions.title.by_key", "hot read",
    """SELECT s.id, s.title FROM session_origins o INDEXED BY session_origins_key
    CROSS JOIN sessions s ON s.id = o.session_id LEFT JOIN session_runtime r ON r.session_id = o.session_id
    WHERE o.session_key = ?1 ORDER BY COALESCE(r.activity_at, s.created_at) DESC LIMIT 1""",
    reason="the sessions of one routing key by session_origins_key, each its session and runtime row by primary key; "
           "the order sorts that key's sessions",
    expect="session_origins_key (session_key=?)",
)

# The model config of one session: its latest prefix entry, the config off the narrow covering index (never the
# prompt-bearing prefix row).
_MODEL_CONFIG = sql_registry.declare(
    "sessions.model_config", "hot read",
    f"""SELECT (SELECT x.model_config_json FROM prefixes x INDEXED BY p1_prefixes_narrow
            WHERE x.sha256 = ({LATEST_PREFIX.format(sid="s.id")}))
    FROM sessions s WHERE s.id = ?1""",
    reason="the session alone (one primary-key seek); its latest prefix entry by a backward seek of messages_edits, "
           "the config by the covering p1_prefixes_narrow",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
# ``sessions.model_config`` for a sidecar key: the prefix config and the session's sidecar set (its runtime row).
_MODEL_CONFIG_SIDECARS = sql_registry.declare(
    "sessions.model_config.sidecars", "hot read",
    f"""SELECT (SELECT x.model_config_json FROM prefixes x INDEXED BY p1_prefixes_narrow
            WHERE x.sha256 = ({LATEST_PREFIX.format(sid="s.id")})),
           (SELECT r.sidecars_json FROM session_runtime r WHERE r.session_id = s.id)
    FROM sessions s WHERE s.id = ?1""",
    reason="the session alone (one primary-key seek); its latest prefix entry by a backward seek of messages_edits, "
           "the config by the covering p1_prefixes_narrow and the sidecar set by the runtime row's primary key",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
# Every stored sidecar set (a key scan over the whole catalog overlays them on the nodes it read).
_ALL_SIDECARS = sql_registry.declare(
    "sessions.sidecars.all", "user read",
    "SELECT session_id, sidecars_json FROM session_runtime WHERE sidecars_json IS NOT NULL",
    reason="a key scan over every session reads every node already (sessions.catalog); this is its one pass over the "
           "runtime rows, one per session at most",
    expect="SCAN session_runtime",
)
# What ending one session needs: the session, a constant 1 where the tip flag was (every session is its own tip; the
# column stays until p3-sc9-close so the row is unchanged) and the routing a reset boundary is keyed by.
_END_TARGET = sql_registry.declare(
    "sessions.end.target", "hot write",
    """SELECT s.id, 1, o.source, o.session_key
    FROM sessions s LEFT JOIN session_origins o ON o.session_id = s.id WHERE s.id = ?1""",
    reason="the session alone (one primary-key seek) and its origin by primary key",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
# A declared scope's facts of one session: its source, its parent edge and its config (off the narrow covering
# index). The first, fifth and sixth columns (the segment, the parent's segment, the previous segment) read NULL and
# stay until p3-sc9-close so the row is unchanged.
_SCOPE = sql_registry.declare(
    "sessions.scope_identity", "hot read",
    f"""SELECT NULL, s.id, o.source, k.from_session_id, NULL, NULL,
           (SELECT x.model_config_json FROM prefixes x INDEXED BY p1_prefixes_narrow
            WHERE x.sha256 = ({LATEST_PREFIX.format(sid="s.id")}))
    FROM sessions s LEFT JOIN session_origins o ON o.session_id = s.id LEFT JOIN links k ON k.session_id = s.id
    WHERE s.id = ?1""",
    reason="the session alone (one primary-key seek); its origin and link by primary key, its latest prefix entry by "
           "a backward seek of messages_edits, the config by the covering p1_prefixes_narrow",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)


def _merged(config: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """``patch`` merged into a copy of ``config``; ``None`` removes a key."""
    merged = dict(config)
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


def _sessions_of(conn: Any, ids: Sequence[str]) -> list[str]:
    """The ids of ``ids`` that are sessions, in order, once each."""
    if not ids:
        return []
    out = [sid for _raw, sid in conn.execute(_SEGMENT_SESSIONS, (json.dumps(list(ids)),)).fetchall() if sid]
    return list(dict.fromkeys(out))


def discard_in_engine(holder: Any, session_id: str, media_root: str) -> delete_engine.DeleteTxnResult:
    """Remove ``session_id`` through the shared delete engine without retiring its id, in one transaction;
    nothing is removed while the session holds ledger work."""
    def write(conn: Any) -> delete_engine.DeleteTxnResult:
        if conn.execute(_HAS_LEDGER, (session_id,)).fetchone()[0]:
            return delete_engine.DeleteTxnResult(mode="closure")
        result = delete_engine.execute_delete_in_txn(conn, [session_id], mode="discard", media_root=media_root,
                                                     now=time.time())
        if result.deleted:
            conn.execute(_UNRETIRE, (session_id,))
            conn.after_commit(lambda: delete_engine.post_commit_purge(holder, result))
        return result
    with translated():
        return holder.write(write)


def _raise_refusal(result: delete_engine.DeleteTxnResult, root_ids: Sequence[str]) -> None:
    """The delete engine's whole-call refusal as the contract's error."""
    code = result.refusal
    if not code:
        return
    target = SessionId(root_ids[0]) if root_ids else SessionId("")
    if code in ("guarded", "session_guarded", "lease_held"):
        raise SessionWriteGuarded(target)
    if code == "unknown_execution":
        raise UnknownExecution("session", str(target))
    raise AuthorityRefusal(code)


class SQLiteV2SessionRepository:
    """Session rows of the bound profile's sqlite-v2 store."""

    def __init__(self, store: Any) -> None:
        self._store = store

    # ── plumbing ──

    def _holder(self) -> Any:
        return self._store.holder()

    def _write(self, fn: Callable[[Any], T], *, patience_s: float = WRITE_PATIENCE_S) -> T:
        with translated():
            return self._holder().write(fn, patience_s=patience_s)

    @contextmanager
    def _read(self, *, snapshot: bool = True) -> Iterator[Any]:
        with translated(), self._holder().read(snapshot=snapshot) as conn:
            yield conn

    def _record(self, row: Row, *, resolve_pin: bool = True) -> SessionRecord:
        holder = self._holder()
        record = build_record(row, resolve_pin=resolve_pin, loader=totals_loader(holder, row))
        load_now(holder, [record])
        return record

    @staticmethod
    def _row(conn: Any, session_id: Any, *, texts: bool = True) -> Optional[Row]:
        """The addressed row; ``texts`` False reads it without its prompt and tools texts (``p1.get.facts``)."""
        found = read_rows(conn, [str(session_id)], texts=texts) if session_id else []
        return found[0] if found else None

    def _own_profile(self) -> Optional[str]:
        return own_profile_name(self._store.store_path)

    @staticmethod
    def _lineage(conn: Any, row: Row) -> list[str]:
        """The compression component of the row: the ids a lineage flag writes."""
        from .lineage import compression_component

        return compression_component(conn, row["id"])

    # ── lifecycle ──

    def create(self, spec: NewSession) -> SessionId:
        own = self._own_profile()

        def write(conn: Any) -> SessionId:
            from .lineage import stamp_ancestors

            sid = create_in_txn(conn, spec, own_profile=own, now=time.time())
            if spec.parent_session_id:
                stamp_ancestors(conn, str(sid))
            return sid
        return self._write(write, patience_s=TRANSCRIPT_WRITE_PATIENCE_S)

    def create_exclusive(self, session_id: SessionId, *, source: str, model: Optional[str] = None,
                         model_config: Optional[Mapping[str, JsonValue]] = None, system_prompt: Optional[str] = None,
                         title: Optional[str] = None) -> SessionRecord:
        sid = str(session_id)
        clean = sanitize_title(title)

        def write(conn: Any) -> tuple[Optional[Row], Optional[Row]]:
            # One existence read (an existing id's wide row, for the record its error carries; no row for a new id), then
            # a new id's wide row once, after the insert: create_in_txn does not read it again, and set_origin and
            # set_title_cells keep it current.
            existing = self._row(conn, sid)
            if existing is not None:
                return existing, None
            if is_retired(conn, sid):
                raise RetiredSessionError(session_id, "session_deleted")
            if clean:
                self._free_title(conn, sid, clean)
            spec = NewSession(session_id, source, model=model, model_config=model_config, system_prompt=system_prompt)
            create_in_txn(conn, spec, own_profile=None, now=time.time(), absent=True)
            row = self._row(conn, sid)
            assert row is not None
            set_origin(conn, row, created_source=None, profile_name=None)
            if clean:
                set_title_cells(conn, row, clean, None)
            return None, row

        existing, created = self._write(write)
        if existing is not None:
            raise SessionExists(self._record(existing))
        assert created is not None
        return self._record(created)

    def end(self, session_id: SessionId, reason: str) -> None:
        if not session_id:
            return

        def write(conn: Any) -> None:
            target = conn.execute(_END_TARGET, (str(session_id),)).fetchone()
            if target is None:
                return
            now = time.time()
            if conn.execute(_END, (target[0], now, reason)).rowcount:
                bump_session_projection_revision(conn)
                advance_peer_generation(conn, {"sid": target[0], "source": target[2], "session_key": target[3]},
                                        reason, now)
        self._write(write)

    def _queued_seqs(self, session_id: Any) -> list[int]:
        """The seqs of the session's still-active never-drained queued prompts (read with payloads.db)."""
        with self._read() as conn:
            row = self._row(conn, session_id)
            if row is None:
                return []
            return [int(r[0]) for r in conn.execute(_QUEUED_ROWS, (row["sid"],)).fetchall()]

    @staticmethod
    def _retire_queued(conn: Any, row: Row, seqs: Sequence[int]) -> int:
        if not seqs:
            return 0
        retired = int(conn.execute(_RETIRE_QUEUED, (row["sid"], time.time(), json.dumps(list(seqs)))).rowcount or 0)
        if retired:
            bump_session_projection_revision(conn)
        return retired

    def reopen(self, session_id: SessionId) -> None:
        queued = self._queued_seqs(session_id)

        def write(conn: Any) -> None:
            row = self._row(conn, session_id)
            if row is None:
                return
            self._retire_queued(conn, row, queued)
            node = nodes(conn, [row["id"]]).get(row["id"])
            if node is not None and row.effective_end[1] in RESET_REASONS and row["session_key"]:
                for child in children_of(conn, node):
                    if (child["session_key"] == row["session_key"] and child.started >= node.started
                            and child.source != "tool" and not child.has_any_fork_marker()):
                        child_row = self._row(conn, child.id)
                        if child_row is not None:
                            set_facets(conn, child_row, {"model_config_json": json.dumps(
                                {**child_row.config, "_reset_from": row["id"]})}, "config")
                            conn.execute(_RELINK_RESET, (child.id,))
                            bump_session_projection_revision(conn)
            conn.execute(_SET_END, (row["sid"], None, None))
            restore_turn_clock(conn, row["sid"])
            bump_session_projection_revision(conn)
            self._unarchive_auto_archived(conn, row)
        self._write(write)

    def retire_undrained_queue_rows(self, session_id: SessionId) -> int:
        if not session_id:
            return 0
        queued = self._queued_seqs(session_id)
        if not queued:
            return 0

        def write(conn: Any) -> int:
            row = self._row(conn, session_id)
            return 0 if row is None else self._retire_queued(conn, row, queued)
        return self._write(write)

    def promote_to_reset(self, session_id: SessionId, reason: str = END_REASON_SESSION_RESET) -> bool:
        if not session_id:
            return False

        def write(conn: Any) -> bool:
            row = self._row(conn, session_id)
            if row is None:
                return False
            if row["ended_at"] is not None and row["end_reason"] not in RECOVERABLE_END_REASONS:
                return False
            now = time.time()
            conn.execute(_SET_END, (row["sid"], now, reason))
            bump_session_projection_revision(conn)
            advance_peer_generation(conn, row, reason, now)
            return True
        try:
            return self._write(write)
        except Exception:  # health: allow BLE001 -- the contract reads any store failure as False
            return False

    def reopen_if_explicitly_closed(self, session_id: SessionId, *, provenance: str,
                                    patience_s: Optional[float] = None) -> Optional[str]:
        if not session_id:
            return None

        def write(conn: Any) -> Optional[str]:
            row = self._row(conn, session_id)
            if row is None or row["ended_at"] is None:
                return None
            reason = row["end_reason"]
            if not is_explicit_close_reason(reason):
                return None
            node = nodes(conn, [row["id"]])[row["id"]]
            if any(child.source != "tool" and not child.is_fork_of_parent(include_reset=True)
                   for child in children_of(conn, node)):
                return None
            if not conn.execute(_CLEAR_END_CAS, (row["sid"], row["ended_at"], reason)).rowcount:
                return None
            restore_turn_clock(conn, row["sid"])
            bump_session_projection_revision(conn)
            return str(reason) if reason is not None else None
        patience = WRITE_PATIENCE_S if patience_s is None else max(0.0, float(patience_s))
        return self._write(write, patience_s=patience)

    def discard_unadmitted(self, session_id: SessionId, *, media_root: str) -> tuple[SessionId, ...]:
        sid = str(session_id)
        with self._read() as conn:
            row = self._row(conn, sid)
            if row is None:
                return ()
            ledgered = bool(conn.execute(_HAS_LEDGER, (row["sid"],)).fetchone()[0])
        if ledgered:
            return self.delete(session_id, media_root=media_root)
        return tuple(SessionId(s) for s in discard_in_engine(self._holder(), sid, media_root).deleted)

    # ── titles ──

    def _free_title(self, conn: Any, session_id: str, title: str) -> None:
        """Free ``title`` for ``session_id`` or raise :class:`TitleConflict`: a compression ancestor hands it on, a
        retired canonical Bot Chat and an ended, empty, visible ghost (never a voice-only chat) yield it."""
        holder_id = title_holder(conn, title, excluding=session_id)
        if holder_id is None:
            return
        from .lineage import compression_ancestor, compression_tip_in

        holder = self._row(conn, holder_id, texts=False)
        assert holder is not None
        if compression_ancestor(conn, holder_id, session_id):
            set_title_cells(conn, holder, None, None)
            return
        if title == CANONICAL_BOT_CHAT_TITLE:
            tip_id = compression_tip_in(conn, holder_id)
            tip = self._row(conn, tip_id, texts=False) if tip_id != holder_id else holder
            if released_bot_chat(holder, tip):
                set_title_cells(conn, holder, None, None)
                return
        if (holder.effective_end[0] is not None and holder["archived"] is None and not holder["hidden"]
                and listing.is_message_less(conn, holder) and not is_voice_chat(holder)):
            set_title_cells(conn, holder, None, None)
            return
        raise TitleConflict(title, SessionId(holder_id))

    def _write_title(self, session_id: SessionId, title: Optional[str], source: TitleSource) -> bool:
        clean = sanitize_title(title)

        def write(conn: Any) -> bool:
            row = self._row(conn, session_id, texts=False)    # a title write reads no prompt or tools text
            if row is None:
                return False
            is_user = source is TitleSource.USER
            if row["title"] == CANONICAL_BOT_CHAT_TITLE and row["hidden"] and clean != CANONICAL_BOT_CHAT_TITLE:
                if is_user:
                    raise CanonicalTitleLocked(session_id)
                return False
            current = title_source_of(row["title_source"])
            if not is_user and row["title"] is not None and _TITLE_RANK[current] >= _TITLE_RANK[source]:
                if not (clean and source is TitleSource.DERIVED and current is TitleSource.DERIVED):
                    return False
            if clean:
                self._free_title(conn, row["id"], clean)
            set_title_cells(conn, row, clean, source_cell(source) if clean else None)
            return True
        return self._write(write)

    def set_title(self, session_id: SessionId, title: Optional[str]) -> bool:
        return self._write_title(session_id, title, TitleSource.USER)

    def set_auto_title(self, session_id: SessionId, title: str, *, source: TitleSource) -> bool:
        if source is TitleSource.USER:
            raise ValueError(f"invalid automatic title source: {source.value!r}")
        return self._write_title(session_id, title, source)

    def set_title_source(self, session_id: SessionId, source: TitleSource) -> bool:
        def write(conn: Any) -> bool:
            row = self._row(conn, session_id)
            if row is None or row["title"] is None:
                return False
            if not conn.execute(_SET_TITLE_SOURCE, (row["id"], source_cell(source))).rowcount:
                return False
            bump_session_projection_revision(conn)
            return True
        return self._write(write)

    def retitle_canonical_bot_chat(self, session_id: SessionId, title: str) -> bool:
        def write(conn: Any) -> bool:
            row = self._row(conn, session_id)
            if row is None or row["title"] != CANONICAL_BOT_CHAT_TITLE:
                return False
            set_title_cells(conn, row, title, source_cell(TitleSource.USER))
            set_views(conn, [row["sid"]], hidden=0)
            return True
        return self._write(write)

    # ── model config and prefix facets ──

    def _config_write(self, session_id: Any, change: Callable[[Row], Mapping[str, Any]], cause: str = "config") -> None:
        def write(conn: Any) -> None:
            # The narrow row: set_facets compares the texts by their stored hashes and reads a kept text only when it
            # appends an entry, so a write that changes nothing reads no body under the writer.
            row = self._row(conn, session_id, texts=False)
            if row is not None:
                set_facets(conn, row, change(row), cause)
        self._write(write)

    @staticmethod
    def _patched(row: Row, patch: Mapping[str, Any]) -> dict[str, Any]:
        facets: dict[str, Any] = {"model_config_json": json.dumps(_merged(row.config, patch))}
        if "_fork_after_row_id" in patch and patch["_fork_after_row_id"] is None:
            facets["_drop_fork_after"] = True
        return facets

    def replace_session_config(self, session_id: SessionId, command: ReplaceSessionConfig) -> None:
        def change(row: Row) -> Mapping[str, Any]:
            facets: dict[str, Any] = {"model_config_json": config_text(command.model_config)}
            if command.model is not None:
                facets["model"] = command.model
            return facets
        self._config_write(session_id, change)

    def patch_model_config(self, session_id: SessionId, patch: Mapping[str, Optional[JsonValue]]) -> None:
        if not session_id or not patch:
            return
        self._config_write(session_id, lambda row: self._patched(row, patch))

    def patch_model_config_at_tip(self, session_id: SessionId,
                                  patch: Mapping[str, Optional[JsonValue]]) -> SessionId:
        if not session_id or not patch:
            return session_id

        def write(conn: Any) -> SessionId:
            from .lineage import compression_tip_in

            tip = compression_tip_in(conn, str(session_id))
            row = self._row(conn, tip)
            if row is not None:
                set_facets(conn, row, self._patched(row, patch), "config")
            return SessionId(tip)
        return self._write(write)

    def advance_onboarding_run(self, session_id: SessionId, event: Any, *, now: float) -> OnboardingAdvance:
        from session_rules.onboarding_flow import Facts, apply, is_active

        def write(conn: Any) -> OnboardingAdvance:
            from .lineage import compression_tip_in

            tip = compression_tip_in(conn, str(session_id))
            row = self._row(conn, tip)
            if row is None:
                return OnboardingAdvance(session_id=None, was_active=False, step=None)
            current = row.config.get(ONBOARDING_RUN_KEY)
            if not isinstance(current, dict):
                return OnboardingAdvance(session_id=SessionId(tip), was_active=False, step=None)
            step = apply(current, event, Facts.from_stored(current["facts"]), now=now)
            record = json.loads(json.dumps(step.record))
            set_facets(conn, row, {"model_config_json": json.dumps({**row.config, ONBOARDING_RUN_KEY: record})},
                       "config")
            return OnboardingAdvance(session_id=SessionId(tip), was_active=is_active(current), step=step)
        return self._write(write)

    def update_model(self, session_id: SessionId, model: str, provider: Optional[str] = None, *,
                     base_url: Optional[str] = None, api_mode: Optional[str] = None) -> None:
        def change(row: Row) -> Mapping[str, Any]:
            patch: dict[str, Any] = {RUNTIME_LOCK_KEY: None}
            if model:
                patch["model"] = model
            if provider:
                route = {"provider": provider, "base_url": base_url or None, "api_mode": api_mode or None}
                patch.update(route, gateway_runtime={**route, "model": model or None})
            return {"model": model, "model_config_json": json.dumps(_merged(row.config, patch))}
        self._config_write(session_id, change, "model")

    def set_runtime_lock(self, session_id: SessionId, lock: RuntimeLock) -> None:
        def change(row: Row) -> Mapping[str, Any]:
            payload = {**lock.as_mapping(), "updated_at": time.time()}
            facets: dict[str, Any] = {"model_config_json": json.dumps({**row.config, RUNTIME_LOCK_KEY: payload})}
            if lock.model is not None:
                facets["model"] = lock.model
            return facets
        self._config_write(session_id, change)

    def set_yolo(self, session_id: SessionId, enabled: bool) -> None:
        if not session_id:
            return
        self._config_write(session_id, lambda row: {
            "model_config_json": json.dumps({**row.config, YOLO_KEY: bool(enabled)})})

    def update_system_prompt(self, session_id: SessionId, system_prompt: Optional[str]) -> None:
        self._config_write(session_id, lambda row: {"system_prompt": system_prompt}, "prompt")

    def request_prompt_refresh(self, session_id: Optional[SessionId] = None) -> int:
        def write(conn: Any) -> int:
            (epoch,) = conn.execute(_NEXT_EPOCH).fetchone()
            if session_id is None:
                conn.execute(_STORE_EPOCH, (int(epoch),))
            else:
                conn.execute(_SESSION_EPOCH, (str(session_id), int(epoch), time.time()))
            return int(epoch)
        return self._write(write)

    def prompt_refresh_epoch(self, session_id: SessionId) -> int:
        with self._read(snapshot=False) as conn:
            row = conn.execute(_PROMPT_EPOCH, (str(session_id),)).fetchone()
        return 0 if row is None else max(int(row[0] or 0), int(row[1] or 0))

    def count_with_stored_prompt(self) -> int:
        with self._read() as conn:
            return sum(1 for node in Graph(conn).values() if node["has_prompt"])

    def update_tool_pin(self, session_id: SessionId, tool_pin: Optional[JsonValue]) -> None:
        text = None if tool_pin is None else json.dumps(tool_pin)
        self._config_write(session_id, lambda row: {"tools_json": text}, "tools")

    def update_cwd(self, session_id: SessionId, cwd: str, git_branch: Optional[str] = None,
                   git_repo_root: Optional[str] = None, *, replace_git_meta: bool = False) -> Optional[int]:
        if not session_id or not cwd:
            return None

        def write(conn: Any) -> Optional[int]:
            row = self._row(conn, session_id)
            if row is None:
                return None
            captured = {"git_branch": (git_branch or "").strip(), "git_repo_root": (git_repo_root or "").strip()}
            if row["cwd"] != cwd or replace_git_meta:
                facets: dict[str, Any] = {key: value or None for key, value in captured.items()}
            else:
                facets = {key: value for key, value in captured.items() if value}
            facets["cwd"] = cwd
            return set_facets(conn, row, facets, "workspace", always=True)
        return self._write(write)

    def publish_git_metadata(self, session_id: SessionId, cwd: str, generation: int,
                             git_branch: Optional[str] = None, git_repo_root: Optional[str] = None) -> bool:
        valid = isinstance(generation, int) and not isinstance(generation, bool) and generation >= 1
        if not session_id or not cwd or not valid:
            return False
        fields = {key: value for key, value in (("git_branch", (git_branch or "").strip()),
                                                ("git_repo_root", (git_repo_root or "").strip())) if value}
        if not fields:
            return False

        def write(conn: Any) -> bool:
            row = self._row(conn, session_id)
            if row is None or row["cwd"] != cwd or int(row["git_generation"] or 0) != generation:
                return False
            # A publication equal to the stored values writes nothing (no prefix entry, no revision bump), as the
            # legacy UPDATE of the same values moves no column; it still reads as published.
            set_facets(conn, row, fields, "git")
            return True
        return self._write(write)

    # ── lineage flags ──

    def _flag(self, session_id: SessionId, **cells: Any) -> list[str]:
        def write(conn: Any) -> list[str]:
            row = self._row(conn, session_id)
            if row is None:
                return []
            ids = self._lineage(conn, row)
            set_views(conn, _sessions_of(conn, ids), **cells)
            return ids
        return self._write(write)

    def set_archived(self, session_id: SessionId, archived: bool, *, notify: bool = True) -> ArchiveChange:
        def write(conn: Any) -> tuple[list[str], bool]:
            row = self._row(conn, session_id)
            if row is None:
                return [], False
            was = row["archived"] is not None
            ids = self._lineage(conn, row)
            set_views(conn, _sessions_of(conn, ids), archived="user" if archived else None)
            if archived:
                self._retire_canonical(conn, ids)
            return ids, was
        ids, was_archived = self._write(write)
        newly = bool(archived and ids and not was_archived)
        return ArchiveChange(changed=bool(ids), archived_ids=tuple(SessionId(s) for s in ids) if newly and notify else ())

    @staticmethod
    def _retire_canonical(conn: Any, ids: list[str]) -> None:
        """Release the canonical Bot Chat title across the lineage; when any row held it, un-hide the lineage and clear
        its recoverable end reasons (``ended_at`` kept)."""
        payload = json.dumps(ids)
        held = conn.execute(_DROP_CANONICAL_TITLES, (payload, CANONICAL_BOT_CHAT_TITLE)).fetchall()
        if held:
            bump_session_projection_revision(conn)
            sessions = _sessions_of(conn, ids)
            set_views(conn, sessions, hidden=0)
            conn.execute(_CLEAR_RECOVERABLE, (json.dumps(sessions),))

    def set_pinned(self, session_id: SessionId, pinned: bool) -> bool:
        def write(conn: Any) -> bool:
            row = self._row(conn, session_id)
            if row is None:
                return False
            ids = _sessions_of(conn, self._lineage(conn, row))
            canonical = bool(row["hidden"]) and row["title"] == CANONICAL_BOT_CHAT_TITLE
            if pinned and not canonical:
                set_views(conn, ids, pinned=1, hidden=0)
            else:
                set_views(conn, ids, pinned=int(bool(pinned)))
            return True
        return self._write(write)

    def set_hidden(self, session_id: SessionId, hidden: bool) -> bool:
        return bool(self._flag(session_id, hidden=int(bool(hidden))))

    def set_read(self, session_id: SessionId, read: bool = True) -> bool:
        return bool(self._flag(session_id, last_read_at=time.time() if read else 0.0))

    def _unarchive_auto_archived(self, conn: Any, row: Row) -> bool:
        """Un-archive a lineage only the idle sweep archived; a deliberate archive keeps the whole lineage."""
        ids = self._lineage(conn, row)
        flags = [r["archived"] for r in read_rows(conn, ids)]
        if any(flag == "user" for flag in flags) or not any(flags):
            return False
        set_views(conn, _sessions_of(conn, ids), archived=None)
        return True

    def unarchive_recoverable(self, session_id: SessionId) -> bool:
        if not session_id:
            return False

        def write(conn: Any) -> bool:
            from .lineage import compression_tip_in

            row = self._row(conn, session_id)
            if row is None or row["archived"] is None:
                return False
            tip = self._row(conn, compression_tip_in(conn, row["id"])) or row
            if (tip.effective_end[1] or "") not in RECOVERABLE_END_REASONS:
                return False
            set_views(conn, _sessions_of(conn, self._lineage(conn, row)), archived=None)
            conn.execute(_SET_END, (tip["sid"], None, None))
            restore_turn_clock(conn, tip["sid"])
            bump_session_projection_revision(conn)
            return True
        try:
            return self._write(write)
        except Exception:  # health: allow BLE001 -- the contract reads any failure as False
            return False

    # ── deletion: the shared delete engine ──

    def _delete(self, root_ids: Sequence[str], **options: Any) -> delete_engine.DeleteTxnResult:
        holder = self._holder()

        def write(conn: Any) -> delete_engine.DeleteTxnResult:
            result = delete_engine.execute_delete_in_txn(conn, root_ids, now=time.time(), **options)
            if result.deleted:
                conn.after_commit(lambda: delete_engine.post_commit_purge(holder, result))
            return result
        result = self._write(write)
        _raise_refusal(result, root_ids)
        return result

    def delete(self, session_id: SessionId, *, expected_ids: Optional[Sequence[SessionId]] = None,
               expected_display: Optional[Mapping[SessionId, Sequence[Mapping[str, JsonValue]]]] = None,
               refuse_guarded: bool = False, include_compression_chain: bool = False,
               media_root: str) -> tuple[SessionId, ...]:
        result = self._delete([str(session_id)], mode="closure", expected_ids=expected_ids,
                              expected_display=expected_display, refuse_guarded=refuse_guarded,
                              include_compression_chain=include_compression_chain, media_root=media_root)
        return tuple(SessionId(s) for s in result.deleted)

    def delete_many(self, session_ids: Sequence[SessionId], *, skip_guarded: bool = False,
                    include_compression_chain: bool = False, media_root: str) -> DeleteManyOutcome:
        wanted = [str(s) for s in dict.fromkeys(session_ids) if s]
        if not wanted:
            return DeleteManyOutcome(deleted=0, skipped_guarded=(), removed_ids=())
        result = self._delete(wanted, mode="closure", skip_guarded=skip_guarded,
                              include_compression_chain=include_compression_chain, media_root=media_root)
        removed = set(result.deleted)
        return DeleteManyOutcome(deleted=sum(1 for s in wanted if s in removed),
                                 skipped_guarded=tuple(SessionId(s) for s in sorted(result.guarded)),
                                 removed_ids=tuple(SessionId(s) for s in result.deleted))

    def delete_if_empty(self, session_id: SessionId, *, media_root: str) -> tuple[SessionId, ...]:
        result = self._delete([str(session_id)], mode="if_empty", media_root=media_root)
        return tuple(SessionId(s) for s in result.deleted)

    def delete_empty(self, *, media_root: str) -> tuple[SessionId, ...]:
        result = self._delete([], mode="empty", media_root=media_root)
        return tuple(SessionId(s) for s in result.deleted)

    def delete_targets(self, session_id: SessionId) -> tuple[SessionId, ...]:
        with self._read() as conn:
            return listing.delete_targets(conn, str(session_id))

    def is_empty_candidate(self, session_id: SessionId) -> bool:
        with self._read() as conn:
            return listing.is_empty_candidate(conn, str(session_id))

    def count_empty(self) -> int:
        with self._read() as conn:
            return listing.count_empty(conn)

    # ── backfills ──

    def backfill_repo_roots(self, cwd_to_root: Mapping[str, str]) -> None:
        roots = {cwd: root for cwd, root in cwd_to_root.items() if cwd and root}
        if not roots:
            return

        def write(conn: Any) -> None:
            for row in listing.rows_matching(conn, lambda n: n["cwd"] in roots and n["git_repo_root"] is None):
                set_facets(conn, row, {"git_repo_root": roots[row["cwd"]]}, "import")
        self._write(write)

    def backfill_session_owners(self, *, stamp: Optional[str] = None) -> int:
        owner = self._own_profile() if stamp is None else stamp.strip()
        if not owner:
            return 0
        with self._read(snapshot=False) as conn:          # the steady state (nothing left) never takes the writer
            if not conn.execute(_UNOWNED).fetchone()[0]:
                return 0
        def write(conn: Any) -> int:
            filled = int(conn.execute(_BACKFILL_OWNERS, (owner, time.time())).rowcount or 0)
            if filled:
                bump_session_projection_revision(conn)
            return filled
        return self._write(write)

    def backfill_acp_session_cwds(self) -> int:
        def write(conn: Any) -> int:
            changed = 0
            for row in listing.rows_matching(conn, lambda n: n.source == "acp" and n["cwd"] is None):
                cwd = row.config.get("cwd")
                if isinstance(cwd, str) and cwd:
                    set_facets(conn, row, {"cwd": cwd}, "workspace", always=True)
                    changed += 1
            return changed
        return self._write(write)

    def retag_worker_sessions(self, workspaces_root: str) -> int:
        root = (workspaces_root or "").rstrip("/\\")
        if not root:
            return 0
        gate = RETAG_GATE_PREFIX + root

        def write(conn: Any) -> int:
            if conn.execute(_RETAG_GATE, (gate,)).fetchone() is not None:
                return 0
            ids = [n["sid"] for n in Graph(conn).values()
                   if n.source == RETAG_SOURCE_FROM and listing.under(n["cwd"], root)]
            changed = int(conn.execute(_RETAG, (json.dumps(ids), RETAG_SOURCE_FROM, RETAG_SOURCE_TO,
                                                time.time())).rowcount or 0) if ids else 0
            conn.execute(_RETAG_GATE_SET, (gate, "1", time.time()))
            if changed:
                bump_session_projection_revision(conn)
            return changed
        return self._write(write)

    # ── activity ──

    def touch_activity(self, session_id: SessionId, at: Optional[float] = None, *, description: Optional[str] = None,
                       provenance: Optional[str] = None, turn_started_at: Optional[float] = None) -> None:
        if not session_id:
            return
        sid = str(session_id)
        stamp = float(at if at is not None else time.time())

        def write(conn: Any) -> None:
            # A started claim times the turn: neither the agent's own start nor a heartbeat moves it (main 6e15c2a9328).
            clock = None if turn_started_at is None else float(turn_started_at)
            if clock is not None:
                from .lineage import running_claim_started_at

                claimed = running_claim_started_at(conn, sid)
                clock = clock if claimed is None else claimed
            conn.execute(_ACTIVITY, (sid, stamp, bound_activity_description(description),
                                     normalize_activity_provenance(provenance), time.time(), clock))
        self._write(write, patience_s=ACTIVITY_WRITE_PATIENCE_S)

    def clear_activity_labels(self, session_id: SessionId) -> None:
        if not session_id:
            return
        sid = str(session_id)
        with self._read(snapshot=False) as conn:
            labels = conn.execute(_ACTIVITY_LABELS, (sid,)).fetchone()
        if labels is None or (not labels[0] and (not labels[1] or labels[1] == "unknown") and labels[2] is None):
            return

        def write(conn: Any) -> None:
            from .lineage import running_claim_started_at

            conn.execute(_CLEAR_LABELS, (sid, time.time(), running_claim_started_at(conn, sid)))
        self._write(write, patience_s=ACTIVITY_WRITE_PATIENCE_S)

    # ── reads ──

    def get(self, session_id: SessionId) -> Optional[SessionRecord]:
        if not session_id:
            return None
        with self._read(snapshot=False) as conn:
            row = self._row(conn, session_id)
        return None if row is None else self._record(row)

    def owns_session(self, session_id: SessionId) -> bool:
        with self._read(snapshot=False) as conn:
            row = self._row(conn, session_id)
        return row is not None and row["profile_name"] in (None, self._own_profile())

    def store_owner(self) -> Optional[str]:
        return self._own_profile()

    def resolve_id(self, id_or_prefix: str) -> Optional[SessionId]:
        if not id_or_prefix:
            return None
        with self._read() as conn:
            return listing.resolve_id(conn, id_or_prefix)

    def is_kanban_owned(self, session_id: SessionId) -> bool:
        from .lineage import resume_lineage_in

        with self._read() as conn:
            rows = read_rows(conn, resume_lineage_in(conn, str(session_id)))
        return any("kanban" in (row["source"], row["created_source"]) for row in rows)

    def declared_scope_identity(self, session_id: SessionId) -> DeclaredScopeIdentity:
        found = None
        if session_id:
            with self._read(snapshot=False) as conn:
                found = conn.execute(_SCOPE, (str(session_id),)).fetchone()
        if found is None:
            return DeclaredScopeIdentity(is_fork_child=False, source="")
        _, _, source, parent, _, _, config_json = found
        source = source or ""
        # ``Node.is_fork_of_parent`` over these cells: a tool row, or a branch or delegate marker naming the parent.
        config = parse_model_config(config_json)
        markers = [config.get(key) for key in ("_branched_from", "_delegate_from")]
        fork = source == "tool" or (parent in markers if parent else any(m is not None for m in markers))
        return DeclaredScopeIdentity(is_fork_child=fork, source=source.strip())

    def get_title(self, session_id: SessionId) -> Optional[str]:
        found = self._title(session_id)
        return None if found is None else found[0]

    def get_title_source(self, session_id: SessionId) -> Optional[TitleSource]:
        found = self._title(session_id)
        return None if found is None or found[0] is None else title_source_of(found[1])

    def _title(self, session_id: SessionId) -> Optional[tuple[Optional[str], Optional[str]]]:
        """``(title, title_source)`` of the addressed row as ``p1.get.core`` reads them, in one narrow statement."""
        if not session_id:
            return None
        with self._read(snapshot=False) as conn:
            return conn.execute(_TITLE, (str(session_id),)).fetchone()

    def _titled(self, conn: Any, title: str, *, texts: bool = True) -> Optional[Row]:
        holder_id = title_holder(conn, title, excluding="")
        row = self._row(conn, holder_id, texts=texts) if holder_id is not None else None
        if row is not None and title == CANONICAL_BOT_CHAT_TITLE:
            from .lineage import compression_tip_in

            tip_id = compression_tip_in(conn, row["id"])
            if released_bot_chat(row, self._row(conn, tip_id, texts=False) if tip_id != row["id"] else row):
                return None
        return row

    def get_by_title(self, title: str) -> Optional[SessionRecord]:
        with self._read() as conn:
            row = self._titled(conn, title)
        return None if row is None else self._record(row, resolve_pin=False)

    def resolve_by_title(self, title: str) -> Optional[SessionId]:
        with self._read() as conn:
            exact = self._titled(conn, title, texts=False)        # an id: the narrow row
            if title == CANONICAL_BOT_CHAT_TITLE:
                return None if exact is None else SessionId(exact["id"])
            numbered = listing.numbered_titles(conn, title)
        if numbered:
            return SessionId(max(numbered, key=lambda item: (item[2], item[0]))[0])
        return None if exact is None else SessionId(exact["id"])

    def next_title_in_lineage(self, base_title: str) -> str:
        match = _NUMBERED_TITLE.match(base_title)
        base = match.group(1) if match else base_title
        with self._read() as conn:
            titles = [title for _sid, title, _started in listing.numbered_titles(conn, base)]
            if title_holder(conn, base, excluding="") is not None:
                titles.append(base)
        if not titles:
            return base
        numbers = [int(found.group(2)) for found in map(_NUMBERED_TITLE.match, titles) if found]
        return f"{base} #{max([1, *numbers]) + 1}"

    def title_holder(self, title: str, *, excluding: SessionId) -> Optional[SessionId]:
        with self._read(snapshot=False) as conn:
            holder = title_holder(conn, title, excluding=str(excluding))
        return None if holder is None else SessionId(holder)

    def title_by_id_or_key(self, *, session_id: Optional[SessionId] = None,
                           session_key: Optional[str] = None) -> Optional[SessionTitleRef]:
        holder = self._holder()                 # a repository past its backend's close raises, the empty lookup too
        if not session_id and not session_key:
            return None
        with translated(), holder.read(snapshot=False) as conn:
            if session_id:
                row = conn.execute(_TITLE, (str(session_id),)).fetchone()
                if row is not None:
                    return SessionTitleRef(session_id=SessionId(str(session_id)), title=row[0])
            found = conn.execute(_TITLE_BY_KEY, (session_key,)).fetchone() if session_key else None
        return SessionTitleRef(session_id=SessionId(found[0]), title=found[1]) if found else None

    def get_model_config_value(self, session_id: SessionId, key: str, default: JsonValue = None) -> JsonValue:
        if not session_id:
            return default
        sidecar = key in SIDECAR_CONFIG_KEYS
        with self._read(snapshot=False) as conn:
            found = conn.execute(_MODEL_CONFIG_SIDECARS if sidecar else _MODEL_CONFIG, (str(session_id),)).fetchone()
        if found is None:
            return default
        # The prefix config with the sidecar set over it, decoded once (never re-encoded to decode again).
        config = {**parse_model_config(found[0]), **sidecars_of(found[1])} if sidecar else parse_model_config(found[0])
        value: JsonValue = config.get(key, default)
        return value

    def session_ids_with_model_config_key(self, key: str) -> tuple[SessionId, ...]:
        with self._read() as conn:
            graph = Graph(conn).values()
            stored = {sid: sidecars_of(text) for sid, text in conn.execute(_ALL_SIDECARS).fetchall()} \
                if key in SIDECAR_CONFIG_KEYS else {}
            hits = [n for n in graph if stored.get(n.id, {}).get(key, n.config.get(key)) is not None]
        hits.sort(key=lambda n: (n.started, n.id), reverse=True)
        return tuple(SessionId(n.id) for n in hits)

    def recent_model_config_key_ids(self, key: str, limit: int) -> tuple[SessionId, ...]:
        if limit <= 0:
            return ()
        with self._read() as conn:
            return tuple(SessionId(s) for s in listing.recent_config_key_ids(conn, key, limit))

    # ── listings (``_session_listing``) ──

    def list_sessions(self, query: SessionQuery, window: SessionWindow = SessionWindow(limit=20), *,
                      compact_rows: bool = False, include_preview: bool = True) -> tuple[SessionListEntry, ...]:
        return listing.list_sessions(self, query, window, compact_rows=compact_rows, include_preview=include_preview)

    def previews_for(self, session_ids: Sequence[SessionId]) -> dict[SessionId, str]:
        return listing.previews_for(self, session_ids)

    def search_sessions(self, *, sources: Optional[Sequence[str]] = None, workspace_key: Optional[str] = None,
                        local_created_sources: Optional[Sequence[str]] = None, skip_launch_stubs: bool = False,
                        window: SessionWindow = SessionWindow(limit=20)) -> tuple[SessionRecencyEntry, ...]:
        return listing.search_sessions(self, sources=sources, workspace_key=workspace_key,
                                       local_created_sources=local_created_sources,
                                       skip_launch_stubs=skip_launch_stubs, window=window)

    def list_row(self, session_id: SessionId) -> Optional[SessionListRow]:
        with self._read(snapshot=False) as conn:
            row = self._row(conn, session_id, texts=False)    # a list row carries neither text
        if row is None:
            return None
        record = self._record(row, resolve_pin=False)
        return SessionListRow(session_id=record.session_id, source=record.source, title=record.title,
                              started_at=record.started_at, ended_at=record.ended_at, end_reason=record.end_reason,
                              parent_session_id=record.parent_session_id, message_count=record.message_count,
                              model=record.model, hidden=record.hidden, archived=record.archived)

    def summary(self, session_id: SessionId, *, compact_rows: bool = False) -> Optional[SessionListEntry]:
        return listing.summary(self, str(session_id), compact_rows=compact_rows)

    def summaries_by_ids(self, session_ids: Sequence[SessionId], *, compact_rows: bool = False,
                         include_preview: bool = True) -> dict[SessionId, SessionListEntry]:
        return listing.summaries_by_ids(self, session_ids, compact_rows=compact_rows, include_preview=include_preview)

    def records_created_surface(self) -> bool:
        return True

    def last_active(self, session_id: SessionId) -> Optional[float]:
        with self._read(snapshot=False) as conn:          # the four recency cells, not the whole node (O22)
            return last_active(conn, str(session_id)) if session_id else None

    def search_by_id(self, text: str, *, limit: int = 20, include_archived: bool = True,
                     sources: Optional[Sequence[str]] = None,
                     exclude_sources: Sequence[str] = ()) -> tuple[SessionListEntry, ...]:
        return listing.search_by_id(self, text, limit=limit, include_archived=include_archived, sources=sources,
                                    exclude_sources=exclude_sources)

    def count_sessions(self, query: SessionCountQuery = SessionCountQuery()) -> int:
        return listing.count_sessions(self, query)

    def count_at_least(self, minimum: int = 1) -> bool:
        with self._read() as conn:
            return listing.count_at_least(conn, minimum)

    def count_by_source(self, *, include_archived: bool = False, archived_only: bool = False,
                        exclude_children: bool = False) -> Mapping[str, int]:
        return listing.count_by_source(self, include_archived=include_archived, archived_only=archived_only,
                                       exclude_children=exclude_children)

    def lifecycle_statuses(self, session_ids: Sequence[SessionId]) -> Mapping[SessionId, SessionLifecycleStatus]:
        with self._read() as conn:
            return listing.lifecycle_statuses(conn, session_ids)

    def descendants(self, session_id: SessionId) -> tuple[SessionEdge, ...]:
        with self._read() as conn:
            return listing.descendants(conn, str(session_id))

    def roster_sessions(self, *, owner_user_id: Optional[str], owner: OwnerRule | None) -> RosterSessions:
        return listing.roster_sessions(self, owner_user_id=owner_user_id, owner=owner)

    def list_gateway_sessions(self, *, platform: Optional[str] = None,
                              active_only: bool = True) -> tuple[SessionRecencyEntry, ...]:
        return listing.list_gateway_sessions(self, platform=platform, active_only=active_only)

    def list_recent_sessions(self, query: RecentBrowseQuery) -> tuple[RecentSessionEntry, ...]:
        return listing.list_recent_sessions(self, query)

    def list_cron_job_runs(self, job_id: str,
                           window: SessionWindow = SessionWindow(limit=20)) -> tuple[CronRunEntry, ...]:
        return listing.list_cron_job_runs(self, job_id, window)

    def cron_run_identity(self, session_id: SessionId) -> Optional[CronRunIdentity]:
        return listing.cron_run_identity(self, str(session_id))

    def list_skill_scaffolded_sessions(self, *, limit: int = 200) -> tuple[SkillScaffoldedSession, ...]:
        return listing.list_skill_scaffolded_sessions(self, limit=limit)

    def list_unlinked_telegram_sessions(self, *, user_id: str, profile_name: Optional[str] = None,
                                        limit: int = 10) -> tuple[SessionFacetEntry, ...]:
        return listing.list_unlinked_telegram_sessions(self, user_id=user_id, profile_name=profile_name, limit=limit)

    def distinct_session_cwds(self, *, include_archived: bool = False) -> tuple[SessionCwdUsage, ...]:
        return listing.distinct_session_cwds(self, include_archived=include_archived)

    def live_listing_facts(self, session_ids: Sequence[SessionId]) -> LiveListingFacts:
        return listing.live_listing_facts(self, session_ids)

    def first_session_started_at(self) -> Optional[float]:
        with self._read() as conn:
            return listing.first_session_started_at(conn)

    def longest_session_id(self) -> Optional[SessionId]:
        with self._read() as conn:
            return listing.longest_session_id(conn)

    def sessions_in_workspace(self, session_ids: Sequence[SessionId], workspace: str) -> frozenset[SessionId]:
        with self._read() as conn:
            found = nodes(conn, [str(s) for s in session_ids])
        return frozenset(SessionId(s) for s in session_ids if s in found and listing.in_workspace(found[s], workspace))

    def picker_session_facts(self, root_ids: Sequence[SessionId], segment_ids: Sequence[SessionId],
                             reply_ids: Sequence[SessionId]) -> PickerFacts:
        return listing.picker_session_facts(self, root_ids, segment_ids, reply_ids)

    def subagent_session_ids(self, subagent_id: str, marker_key: str) -> tuple[SessionId, ...]:
        with self._read() as conn:
            hits = [n for n in Graph(conn).values()
                    if n.source == "subagent" and n.config.get(marker_key) == subagent_id]
        hits.sort(key=lambda n: (n.started, n.id), reverse=True)
        return tuple(SessionId(n.id) for n in hits)


register_repository("sessions", SQLiteV2SessionRepository)
