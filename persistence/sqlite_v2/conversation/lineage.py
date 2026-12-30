"""``LineageRepository`` on the sqlite-v2 schema, and the lineage walks the session verbs share.

Every walk evaluates the contract's edges when read (``_session_graph``): a child continues its parent when the parent
ended by compression and the child is no branch, delegate, reset or ``tool`` child of it. A forward walk reads one
statement per hop (``sessions.children``), an upward walk one per hop (``sessions.nodes``); the hot ``tip`` reads one
probe (``lineage.tip.probe``) and walks only when the session ended by compression. The compressor's counters live on
``session_runtime`` keyed by the addressed id.

``publish_compression_child`` is one state.db transaction: it ends the parent, records the continuation (its session,
origin, edge, prefix and view state), appends the handoff rows and copies the parent's concurrent tail after them
(``_session_handoff``), so a crash leaves either nothing or the whole continuation. The contract's continuation is its
own session with fresh row ids (the parent keeps its rows); folding a continuation into its parent's session is left
to migration.
"""

from __future__ import annotations

import dataclasses
import json
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence, TypeVar

from persistence import CompressionBusy, CompressionPublishRefused, Conflict, SessionId
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import (
    ConversationMessage, ConversationRequest, NewMessage, RowStamp, TranscriptView,
)
from persistence.conversation.sessions import (
    AUTOMATIC_END_REASONS, END_REASON_COMPRESSION, END_REASON_ORPHANED_COMPRESSION, SessionRecord, parse_model_config,
)
from persistence.core.identity import MessageId

from .. import sql_registry
from .._backend import register_repository, translated
from .._holder import TRANSCRIPT_WRITE_PATIENCE_S, WRITE_PATIENCE_S
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._parts import summary_stamps
from ._session_handoff import _epochs, copy_tail, encode, spill, tail_rows, write_handoff
from ._lineage_graph import across_overflow_resets, component_graph, descent_graph
from ._session_graph import (
    _EPOCH_MAX, _MSG, _SEQ_END, RESET_REASONS, Graph, Node, chain_step, chat_worker_edge, children_of,
    delegate_children, is_subagent_row, is_worker_segment, newest_prefix, nodes,
)
from ._session_rows import Row, read_rows
from ._session_writes import LOCAL_PRINCIPAL, append_prefix, branch_config, known_bodies, set_views

__all__ = [
    "SQLiteV2LineageRepository", "chain_in", "compression_ancestor", "compression_component", "compression_tip_in",
    "current_segments_in", "resume_lineage_in", "stamp_ancestors",
]

T = TypeVar("T")

_WALK_NODES = 100
_CHAIN_CAP = 1000
_RESUME_DESCENT_DEPTH = 32
_ORPHAN_AGE_S = 7 * 86400.0
_UNSET_CREATED = (None, "", "unknown", "local")
_UNSET_SQL = "('', 'unknown', 'local')"
_FORK_KEYS = ("_branched_from", "_delegate_from", "_reset_from")
# model_config keys that belong to the whole conversation, the legacy store's ``_CONVERSATION_MODEL_CONFIG_KEYS``: a
# rotation carries them onto the child. Without ``_chat_adopted`` the route guard rejects the new tip of a delegate row
# the user resumed a chat onto (main e1fb9405d2); without the Inbox's item marker and continued flag a continued item
# leaves the Inbox or reads unread again (main d6a81078aa); without ``_worktrees`` the chat's branch list empties (main
# ea71a68abb).
_CONVERSATION_KEYS = ("onboarding_run", "prompt_refresh_epoch", "_chat_adopted", "cron_inbox", "cron_inbox_continued",
                      "_worktrees")

# The addressed session's end reason, and whether the id is its session's tip (always, a session being its own
# conversation): one primary-key seek.
_TIP_PROBE = sql_registry.declare(
    "lineage.tip.probe", "hot read",
    "SELECT s.end_reason, 1 FROM sessions s WHERE s.id = ?1",
)
# The root of a lineage: the climb follows every kind of parent link (links PK) from the addressed id to the row
# without one, capped at ?2 hops.
_ROOT_CLIMB = sql_registry.declare(
    "lineage.root_climb", "hot read",
    """WITH RECURSIVE up(id, depth) AS (
        SELECT ?1, 0
        UNION ALL
        SELECT k.from_session_id, up.depth + 1 FROM up CROSS JOIN links k ON k.session_id = up.id
        WHERE k.from_session_id IS NOT NULL AND up.depth < ?2)
    SELECT id FROM up ORDER BY depth DESC LIMIT 1""",
    reason="one primary-key seek per hop of the climb (links), capped by depth; the scans and the "
           "final sort run over the hops walked",
    expect="SEARCH k USING PRIMARY KEY",
)
_RUNTIME_READ = sql_registry.declare(
    "lineage.counters.read", "hot read",
    """SELECT compaction_fallback_streak, compaction_ineffective_count, compaction_overload_streak,
              compaction_recovery_deadline, compaction_count
    FROM session_runtime WHERE session_id = ?1""",
)


def _counter_upsert(column: str) -> str:
    return sql_registry.declare(
        f"lineage.counters.{column}", "hot write",
        f"""INSERT INTO session_runtime(session_id, {column}, updated_at)
        SELECT ?1, ?2, ?3 WHERE EXISTS (SELECT 1 FROM sessions WHERE id = ?1)
        ON CONFLICT(session_id) DO UPDATE SET {column} = excluded.{column}, updated_at = excluded.updated_at""",
    )


_SET_COUNTER = {column: _counter_upsert(column) for column in (
    "compaction_fallback_streak", "compaction_ineffective_count", "compaction_overload_streak",
    "compaction_count", "compaction_recovery_deadline")}
_INCREMENT_OVERLOAD = sql_registry.declare(
    "lineage.counters.overload_increment", "hot write",
    """INSERT INTO session_runtime(session_id, compaction_overload_streak, updated_at)
    SELECT ?1, 1, ?2 WHERE EXISTS (SELECT 1 FROM sessions WHERE id = ?1)
    ON CONFLICT(session_id) DO UPDATE SET compaction_overload_streak = compaction_overload_streak + 1,
        updated_at = excluded.updated_at
    RETURNING compaction_overload_streak""",
)
_COMPACTION_LEASE = sql_registry.declare(
    "lineage.compaction_lease", "hot write",
    "SELECT holder, expires_at FROM leases WHERE session_id = ?1 AND resource = 'compaction'",
)
_REFRESH_LEASE = sql_registry.declare(
    "lineage.compaction_lease.refresh", "hot write",
    "UPDATE leases SET expires_at = ?3 WHERE session_id = ?1 AND resource = 'compaction' AND holder = ?2",
)
_RELEASE_EXPIRED_LEASE = sql_registry.declare(
    "lineage.compaction_lease.release", "hot write",
    """UPDATE leases SET holder = NULL, acquired_at = NULL, expires_at = NULL
    WHERE session_id = ?1 AND resource = 'compaction' AND expires_at < ?2""",
)
_END_PARENT = sql_registry.declare(
    "lineage.end_parent", "hot write",
    "UPDATE sessions SET ended_at = ?2, end_reason = 'compression' WHERE id = ?1",
)
_REOPEN = sql_registry.declare(
    "lineage.reopen", "hot write",
    "UPDATE sessions SET ended_at = NULL, end_reason = NULL WHERE id = ?1 AND end_reason = 'compression'",
)
_ORPHAN_END = sql_registry.declare(
    "lineage.orphans.end", "maintenance",
    f"""UPDATE sessions SET ended_at = ?2, end_reason = '{END_REASON_ORPHANED_COMPRESSION}'
    WHERE id IN (SELECT value FROM json_each(?1)) AND ended_at IS NULL AND end_reason IS NULL""",
    reason="the ids the sweep selected, each a primary-key seek",
    expect="USING PRIMARY KEY (id=?)",
)
_HAS_CALLS = sql_registry.declare(
    "lineage.orphans.calls", "maintenance",
    """SELECT j.value FROM json_each(?1) j
    WHERE EXISTS (SELECT 1 FROM usage u INDEXED BY usage_session WHERE u.session_id = j.value AND u.api_calls > 0)""",
    reason="one row per candidate id of the sweep (the JSON array), each probing its usage rows by usage_session",
    expect="SCAN j",
)
# The orphan sweep's candidates (``finalize_orphaned_compression_children``): open sessions linked to an existing parent
# that ended by compression, the child no ``tool`` row, started before the bound ?1 or outside the trust window (a
# start the caller reads as 0); with the child's stored start, its config (fork markers) and whether it holds a
# message entry, which the caller checks. Read on the open sessions' index and primary keys alone: no session catalog.
_ORPHAN_CANDIDATES = sql_registry.declare(
    "lineage.orphans.candidates", "maintenance",
    f"""SELECT c.id, c.created_at,
           (SELECT x.model_config_json FROM prefixes x INDEXED BY p1_prefixes_narrow WHERE x.sha256 = {newest_prefix('c.id')}),
           EXISTS (SELECT 1 FROM messages e WHERE e.session_id = c.id AND e.seq < {_SEQ_END} AND e.kind IN {_MSG})
    FROM sessions c INDEXED BY sessions_open
    CROSS JOIN links k ON k.session_id = c.id
    CROSS JOIN sessions p ON p.id = k.from_session_id
    LEFT JOIN session_origins o ON o.session_id = c.id
    WHERE c.ended_at IS NULL AND (c.created_at < ?1 OR c.created_at > {_EPOCH_MAX}.0) AND c.end_reason IS NULL
      AND k.from_session_id != '' AND p.end_reason = '{END_REASON_COMPRESSION}' AND p.ended_at IS NOT NULL
      AND (o.source IS NULL OR o.source != 'tool')
    ORDER BY c.id""",
    reason="a walk of the open sessions' partial index up to the age bound (plus starts past the trust window), with "
           "primary-key seeks of each one's link, parent and origin; the config is read only for the rows kept, its "
           "newest prefix entry by a backward seek of messages_edits, the message probe one seek of the session's "
           "range; the sort runs over the rows kept",
    expect="sessions_open",
)
_STAMP_CREATED = sql_registry.declare(
    "lineage.stamp_created", "hot write",
    "UPDATE session_origins SET created_source = ?2, updated_at = ?3 WHERE session_id = ?1",
)
# The legacy compression edges left to stamp (``stamp_legacy_compression_chains``): a session linked to a parent
# session that ended by compression, whose creating surface is unset while the child's is set and the child is no
# ``tool`` row; with the child's config, whose markers the caller checks. Read on the links table and primary keys
# alone: no session catalog, no message log.
_LEGACY_EDGES = sql_registry.declare(
    "lineage.legacy_edges", "maintenance",
    f"""WITH e(child, pid) AS (
        SELECT k.session_id, k.from_session_id FROM links k WHERE NULLIF(k.from_session_id, '') IS NOT NULL)
    SELECT e.child, e.pid, (SELECT x.model_config_json FROM prefixes x INDEXED BY p1_prefixes_narrow WHERE x.sha256 = (
               SELECT m.prefix_sha256 FROM messages m INDEXED BY messages_edits
               WHERE m.session_id = e.child AND m.kind != 'message' AND m.kind = 'prefix' ORDER BY m.seq DESC LIMIT 1))
    FROM e CROSS JOIN sessions ps ON ps.id = e.pid
    CROSS JOIN sessions cs ON cs.id = e.child
    CROSS JOIN session_origins co ON co.session_id = e.child
    LEFT JOIN session_origins po ON po.session_id = e.pid
    WHERE co.created_source NOT IN {_UNSET_SQL} AND co.source != 'tool'
      AND (po.created_source IS NULL OR po.created_source IN {_UNSET_SQL})
      AND ps.end_reason = '{END_REASON_COMPRESSION}'
    ORDER BY e.child""",
    reason="a pass over the links table (one narrow row per child session, the stated bound of the legacy sweep) with "
           "primary-key seeks of each edge's sessions and origins; the config is read only for the edges kept, its "
           "newest prefix entry by a backward seek of messages_edits",
    expect="SCAN k",
)
_LOCAL_ENTRIES = sql_registry.declare(
    "lineage.local_entries", "user read",
    """SELECT j.value, r.r_target FROM json_each(?1) j
    CROSS JOIN receipts r ON r.key = 'create:' || j.value AND r.kind = 'create'""",
    reason="one row per requested id (the JSON array), each a primary-key seek of its creation receipt",
    expect="SCAN j",
)
# The returned row ids that belong to the addressed session from a first seq on.
_OWN_ROWS = sql_registry.declare(
    "lineage.own_rows", "user read",
    "SELECT j.value FROM json_each(?1) j CROSS JOIN messages m ON m.id = j.value WHERE m.session_id = ?2 AND m.seq >= ?3",
    reason="one row per row id the read returned (the JSON array), each a rowid seek",
    expect="SCAN j",
)
_INSERT_CHILD_SESSION = sql_registry.declare(
    "lineage.child.session", "hot write",
    "INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?1, ?2, ?3, ?4)",
)
_INSERT_CHILD_ORIGIN = sql_registry.declare(
    "lineage.child.origin", "hot write",
    """INSERT INTO session_origins(session_id, source, created_source, user_id, session_key, chat_id, chat_type, thread_id,
        display_name, transport_profile, profile_name, origin_text, updated_at)
    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)""",
)
_INSERT_CHILD_LINK = sql_registry.declare(
    "lineage.child.link", "hot write",
    """INSERT INTO links(session_id, kind, from_session_id, created_at)
    VALUES (?1, 'continuation', ?2, ?3)""",
)
_CHILD_PRINCIPAL = sql_registry.declare(
    "lineage.child.principal", "hot write",
    "INSERT INTO principals(id, kind, created_at) VALUES (?1, 'system', ?2) ON CONFLICT DO NOTHING",
)
# The start of the claim running on a conversation: the earliest started admission naming any of its ids (main
# 6e15c2a9328). The ``!= 'terminal'`` term is the partial index's own, so the index serves the read.
_RUNNING_CLAIM = sql_registry.declare(
    "lineage.turn_clock.claim", "hot read",
    """SELECT MIN(t.started_at) FROM json_each(?1) j
    CROSS JOIN turns t INDEXED BY p1_turns_live_cover ON t.session_id = j.value
    WHERE t.status != 'terminal' AND t.status = 'started'""",
    reason="one conversation's ids (the JSON array), each a seek of its live admissions on p1_turns_live_cover",
    expect="p1_turns_live_cover (session_id=?)",
)
# An open session's turn clock set to ?2 (its runtime row made when it has none); an ended session gets none.
_SET_TURN_CLOCK = sql_registry.declare(
    "lineage.turn_clock.set", "hot write",
    """INSERT INTO session_runtime(session_id, turn_started_at, updated_at)
    SELECT s.id, ?2, ?3 FROM sessions s WHERE s.id = ?1 AND s.ended_at IS NULL
    ON CONFLICT(session_id) DO UPDATE SET turn_started_at = excluded.turn_started_at, updated_at = excluded.updated_at""",
)


# ------------------------------------------------------------------ walks the session verbs share


def _node(conn: Any, sid: Optional[str]) -> Optional[Node]:
    return nodes(conn, [sid]).get(sid) if sid else None


def _names_parent(node: Node, parent_id: str) -> bool:
    return any(node.config.get(key) == parent_id for key in _FORK_KEYS)


def _tool_rotation_root(graph: Graph, sid: str) -> Optional[Node]:
    """The first segment of ``sid``'s tool rotation run: the climb over ``tool`` parents compression ended, while the
    child names none as its fork parent; None for an unknown id."""
    node, seen = graph.get(sid), {sid}
    while node is not None and node.source == "tool" and (parent_id := node.parent_id) not in seen:
        parent = graph.get(parent_id)
        if (parent is None or parent.source != "tool" or parent.end_reason != END_REASON_COMPRESSION
                or _names_parent(node, parent.id)):
            break
        seen.add(parent.id)
        node = parent
    return node


def _descent(child: Node) -> bool:
    """A child a forward chain step may take: no fork marker at all, not a tool row."""
    return child.source != "tool" and not child.has_any_fork_marker()


def _kids(graph: Graph, node: Node) -> list[Node]:
    """``node``'s children a chain can step to (its component's continuation children, held in start order)."""
    return [graph.by_id[k] for k in graph.continuation_kids(node.id) if k in graph.by_id]


def _step(graph: Graph, current: Node) -> Optional[Node]:
    """``current``'s preferred continuation (compressed again first, then open, then most recently active)."""
    if current.end_reason != END_REASON_COMPRESSION:
        return None
    winner = chain_step(current, _kids(graph, current), lambda c: _descent(c) and not chat_worker_edge(current, c))
    return graph.by_id.get(winner) if winner else None


def chain_in(conn: Any, sid: str) -> list[str]:
    """The compression chain from ``sid`` forward to its live tip (``sid`` alone when nothing continues it). The
    component is read once, whatever the chain's length."""
    graph = component_graph(conn, [sid])
    current = graph.by_id.get(sid)
    walked = [sid]
    for _ in range(_CHAIN_CAP):
        nxt = _step(graph, current) if current is not None else None
        if nxt is None or nxt.id in walked:
            break
        walked.append(nxt.id)
        current = nxt
    return walked


def compression_tip_in(conn: Any, sid: str) -> str:
    """The live end of ``sid``'s compression chain; ``sid`` when nothing continued it (one probe when not compressed)."""
    if not sid or _settled_tip(conn.execute(_TIP_PROBE, (sid,)).fetchone()):
        return sid
    return chain_in(conn, sid)[-1]


def _settled_tip(probe: Optional[Sequence[Any]]) -> bool:
    """Whether a ``lineage.tip.probe`` row (None: no such id) answers the tip as the id itself, with no walk."""
    return probe is None or (bool(probe[1]) and probe[0] != END_REASON_COMPRESSION)


def compression_component(conn: Any, sid: str) -> list[str]:
    """The ids connected to ``sid`` over compression-continuation edges, ``sid`` first."""
    graph = component_graph(conn, [sid])
    seen = [sid]
    for current in seen:
        node = graph.get(current)
        if node is None:
            continue
        parent = graph.continued_parent(node)
        if parent is not None and parent not in seen:
            seen.append(parent)
        seen.extend(child.id for child in _kids(graph, node)
                    if child.id not in seen and graph.continued_parent(child) == node.id)
        if len(seen) > _CHAIN_CAP:
            break
    return seen


def compression_ancestor(conn: Any, ancestor_id: str, descendant_id: str) -> bool:
    """Whether ``ancestor_id`` is a compression predecessor of ``descendant_id``."""
    graph = component_graph(conn, [descendant_id])
    current = graph.get(descendant_id)
    seen = {descendant_id}
    while current is not None and len(seen) < _WALK_NODES:
        if current.is_fork_of_parent(include_reset=True):
            return False
        parent = graph.get(current.parent_id)
        if parent is None or parent.end_reason != END_REASON_COMPRESSION or parent.id in seen:
            return False
        if parent.id == ancestor_id:
            return True
        seen.add(parent.id)
        current = parent
    return False


def _verified_ancestors(graph: Graph, node: Node) -> list[str]:
    """``node`` and its verified compression ancestors, nearest first (each hop's parent ended by compression and
    the child is no fork of it)."""
    chain = [node.id]
    while len(chain) < _WALK_NODES and not node.is_fork_of_parent(include_reset=True):
        parent = graph.get(node.parent_id)
        if parent is None or parent.end_reason != END_REASON_COMPRESSION or parent.id in chain:
            break
        chain.append(parent.id)
        node = parent
    return chain


def running_claim_started_at(conn: Any, sid: str) -> Optional[float]:
    """The start of the claim now running on the conversation ``sid`` is a segment of (main 6e15c2a9328): the claim
    names the conversation's first row (its local owner, its compression root) while its agent stamps the current one."""
    from ..authority._local import local_lineage_ids

    graph = component_graph(conn, [sid])
    node = graph.get(sid)
    ids = [sid, *sorted(local_lineage_ids(conn, sid)), *(_verified_ancestors(graph, node) if node is not None else ())]
    return conn.execute(_RUNNING_CLAIM, (json.dumps(list(dict.fromkeys(ids))),)).fetchone()[0]


def restore_turn_clock(conn: Any, sid: str) -> None:
    """In the write that clears ``sid``'s end stamp: the row reads the running claim's start again; with no claim
    running it stays as it is (no clock on a row that had ended, the agent's own on one already open) (main
    bf36de2f71f)."""
    claimed = running_claim_started_at(conn, sid)
    if claimed is not None:
        conn.execute(_SET_TURN_CLOCK, (sid, claimed, time.time()))


def resume_lineage_in(conn: Any, sid: str, *, display: bool = False) -> list[str]:
    """The ids a resume reads, root first: the session and its verified compression ancestors, or the session alone for
    a fork child. ``display``: a read that only shows messages also crosses an overflow reset."""
    graph = component_graph(conn, [sid])
    node = graph.get(sid)
    if node is None or node.is_fork_of_parent():
        return [sid]
    chain = list(reversed([sid, *_verified_ancestors(graph, node)[1:]]))
    return across_overflow_resets(conn, chain, lambda parent: resume_lineage_in(conn, parent)) if display else chain


def current_segments_in(conn: Any, wanted: Sequence[str]) -> dict[str, str]:
    """``LineageRepository.current_segments`` on ``conn``: each stored id's local receipt entry, else its compression
    tip when compression ended it, else itself."""
    found = nodes(conn, wanted)
    entries = dict(conn.execute(_LOCAL_ENTRIES, (json.dumps(list(wanted)),)).fetchall())
    out: dict[str, str] = {}
    for sid in wanted:
        node = found.get(sid)
        if node is None:
            continue
        entry = entries.get(sid)
        if isinstance(entry, str) and entry:
            out[sid] = entry
        elif node.end_reason == END_REASON_COMPRESSION:
            out[sid] = compression_tip_in(conn, sid)
        else:
            out[sid] = sid
    return out


def stamp_ancestors(conn: Any, sid: str, *, dry: bool = False) -> int:
    """Copy ``sid``'s creating surface onto its compression ancestors without one, each hop the parent's preferred
    continuation; returns the rows stamped. ``dry`` writes nothing and returns at the first row it would stamp (1),
    else 0."""
    graph = component_graph(conn, [sid])
    node = graph.get(sid)
    surface = node["created_source"] if node is not None else None
    if node is None or surface in _UNSET_CREATED:
        return 0
    stamped = 0
    current = node
    for _ in range(_CHAIN_CAP):
        parent = graph.get(current.parent_id)
        if parent is None or parent["created_source"] not in (*_UNSET_CREATED, surface):
            break
        step = _step(graph, parent)
        if step is None or step.id != current.id:
            break
        if parent["created_source"] != surface:
            if dry:
                return 1
            conn.execute(_STAMP_CREATED, (parent["sid"], surface, time.time()))
            bump_session_projection_revision(conn)
            stamped += 1
        current = parent
    return stamped


# ------------------------------------------------------------------ the repository


class SQLiteV2LineageRepository:
    """Lineage walks and the compression write side of the bound profile's sqlite-v2 store."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def _holder(self) -> Any:
        return self._store.holder()

    def _write(self, fn: Callable[[Any], T], *, patience_s: float = WRITE_PATIENCE_S) -> T:
        with translated():
            return self._holder().write(fn, patience_s=patience_s)

    @contextmanager
    def _read(self, *, snapshot: bool = True) -> Iterator[Any]:
        with translated(), self._holder().read(snapshot=snapshot) as conn:
            yield conn

    # ── walks ──

    def tip(self, session_id: SessionId) -> SessionId:
        if not session_id:
            return session_id
        with self._read(snapshot=False) as conn:        # one statement answers an id compression never ended
            if _settled_tip(conn.execute(_TIP_PROBE, (str(session_id),)).fetchone()):
                return session_id
        with self._read() as conn:
            return SessionId(compression_tip_in(conn, str(session_id)))

    def chain(self, session_id: SessionId) -> tuple[SessionId, ...]:
        if not session_id:
            return ()
        with self._read() as conn:
            return tuple(SessionId(s) for s in chain_in(conn, str(session_id)))

    def lineage(self, session_id: SessionId) -> tuple[SessionId, ...]:
        sid = str(session_id)
        with self._read() as conn:
            graph = component_graph(conn, [sid])
            node = graph.get(sid)
            if node is None:
                return ()
            if node.is_fork_of_parent():
                return (session_id,)
            root, ancestors = node, {node.id}
            while not root.is_fork_of_parent(include_reset=True):
                parent = graph.get(root.parent_id)
                if parent is None or parent.id in ancestors or parent.end_reason != END_REASON_COMPRESSION:
                    break
                root = parent
                ancestors.add(root.id)
            walked, current = [root.id], root
            while current.end_reason == END_REASON_COMPRESSION and len(walked) < _CHAIN_CAP:
                kids = sorted(_kids(graph, current), key=lambda n: (n.started, n.id))
                following = next((k for k in kids if not k.is_fork_of_parent(include_reset=True)), None)
                if following is None or following.id in walked:
                    break
                walked.append(following.id)
                current = following
        return tuple(SessionId(s) for s in walked) if sid in walked else (session_id,)

    def conversation_root(self, session_id: SessionId) -> SessionId:
        if not session_id:
            return session_id
        with self._read(snapshot=False) as conn:
            row = conn.execute(_ROOT_CLIMB, (str(session_id), _WALK_NODES)).fetchone()
        return SessionId(row[0]) if row is not None and row[0] else session_id

    def tool_rotation_root(self, session_id: SessionId) -> SessionId:
        with self._read() as conn:
            node = _tool_rotation_root(component_graph(conn, [str(session_id)]), str(session_id))
        return SessionId(node.id) if node is not None else session_id

    def rotation_lineage(self, session_id: SessionId) -> tuple[SessionId, ...]:
        """``lineage``, with a ``tool`` run's rotations one chain: from its tool rotation root forward through each
        oldest ``tool`` child continuing it (main 50e2e9371ec)."""
        sid = str(session_id)
        with self._read() as conn:
            graph = component_graph(conn, [sid])
            node = graph.get(sid)
            if node is None:
                return ()
            walked: list[str] = []
            current = _tool_rotation_root(graph, sid) if node.source == "tool" else None
            while current is not None and current.id not in walked and len(walked) < _CHAIN_CAP:
                walked.append(current.id)
                if current.end_reason != END_REASON_COMPRESSION:
                    break
                current = next((graph.by_id[k] for k in graph.kids(current.id) if k in graph.by_id
                                and graph.by_id[k].source == "tool" and not _names_parent(graph.by_id[k], current.id)),
                               None)
        if node.source != "tool":
            return self.lineage(session_id)
        return tuple(SessionId(s) for s in walked) if sid in walked else (session_id,)

    def is_fork_child(self, session_id: SessionId) -> bool:
        with self._read(snapshot=False) as conn:
            node = _node(conn, str(session_id))
        return node is not None and node.is_fork_of_parent()

    def is_compression_child(self, child: SessionRecord) -> bool:
        parent_id = child.parent_session_id
        if not parent_id or child.source == "tool":
            return False
        if any((child.model_config or {}).get(key) == parent_id for key in _FORK_KEYS):
            return False
        with self._read(snapshot=False) as conn:
            parent = _node(conn, str(parent_id))
        return parent is not None and parent.end_reason == END_REASON_COMPRESSION

    def resolve_resume_target(self, session_id: SessionId) -> SessionId:
        if not session_id:
            return session_id
        best: Optional[str] = None
        current = str(session_id)
        try:
            with self._read() as conn:
                current = compression_tip_in(conn, current)
                start, seen = current, {current}
                # The descent reads the tip's component once, in its narrow form, its message-count probe included.
                graph = descent_graph(conn, current, min_messages=1)
                node = graph.get(current)
                for _ in range(_RESUME_DESCENT_DEPTH):
                    if node is None:
                        break
                    if node["has_min"]:
                        best = node.id
                    kids = [k for k in _kids(graph, node) if _resume_descent(node, k)]
                    kids.sort(key=lambda n: (n.started, n.id), reverse=True)
                    if not kids or kids[0].id in seen:
                        break
                    seen.add(kids[0].id)
                    node = graph.get(kids[0].id)
            return SessionId(best if best is not None else start)
        except Exception:  # health: allow BLE001 -- the contract never raises: the id resolved so far
            return SessionId(best or current)

    def resume_lineage_ids(self, session_id: SessionId) -> tuple[SessionId, ...]:
        with self._read() as conn:
            return tuple(SessionId(s) for s in resume_lineage_in(conn, str(session_id), display=True))

    def delegated_child_lineage_ids(self, session_id: SessionId) -> tuple[SessionId, ...]:
        with self._read() as conn:
            node = _node(conn, str(session_id))
            if node is None or not node.config.get("_delegate_from"):
                return (session_id,)
            return tuple(SessionId(s) for s in resume_lineage_in(conn, str(session_id)))

    def delegate_descendant_ids(self, session_id: SessionId) -> tuple[SessionId, ...]:
        with self._read() as conn:
            graph = Graph.lazy(conn)
            return self._delegate_descendants(graph, str(session_id))

    @staticmethod
    def _delegate_descendants(graph: Graph, session_id: str) -> tuple[SessionId, ...]:
        seeds: list[str] = []
        current: Optional[str] = session_id
        while current and current not in seeds and len(seeds) < _WALK_NODES:
            node = graph.get(current)
            config = node.config if node is not None else {}
            if config.get("_delegate_from"):
                break
            seeds.append(current)
            if node is None or config.get("_branched_from"):
                break
            current = node.parent_id
        found: list[str] = []
        frontier = seeds
        while frontier:
            children = [c for c in delegate_children(graph, frontier) if c not in found]
            segments = [seg for child in children for seg in graph.forward_chain(child)]
            frontier = [seg for seg in dict.fromkeys(segments) if seg not in found]
            found.extend(frontier)
        return tuple(SessionId(s) for s in found)

    def current_segments(self, session_ids: Sequence[SessionId]) -> Mapping[SessionId, SessionId]:
        wanted = [str(s) for s in dict.fromkeys(session_ids) if s]
        if not wanted:
            return {}
        with self._read() as conn:
            return {SessionId(sid): SessionId(seg) for sid, seg in current_segments_in(conn, wanted).items()}

    def ancestor_display_prefix(self, session_id: SessionId) -> tuple[ConversationMessage, ...]:
        with self._read() as conn:
            ids = resume_lineage_in(conn, str(session_id), display=True)
            found = read_rows(conn, [str(session_id)])
        if len(ids) <= 1 or not found:
            return ()
        sid, first_seq = found[0]["sid"], int(found[0]["first_seq"])
        # The whole lineage's display read: its dedupe shows a row the session carried forward where it lives now,
        # so the session's own rows are read, then dropped.
        messages = self._store.messages.read_conversation(session_id, ConversationRequest(
            view=TranscriptView.DISPLAY, include_lineage=True, include_row_ids=True))
        with self._read() as conn:
            own = {int(r[0]) for r in conn.execute(_OWN_ROWS, (
                json.dumps([int(m.row_id) for m in messages if m.row_id is not None]), sid, first_seq))}
        return tuple(dataclasses.replace(m, row_id=None) for m in messages
                     if m.row_id is not None and int(m.row_id) not in own)

    # ── the compression write side ──

    def publish_compression_child(self, parent_session_id: SessionId, child: CompressionChild,
                                  handoff: Sequence[NewMessage], *, compression_lock_holder: Optional[str] = None,
                                  require_compression_lease: bool = True, require_lease_refresh: bool = False,
                                  lease_ttl_seconds: float = 300.0, watermark: Optional[MessageId] = None,
                                  watermark_ceiling: Optional[MessageId] = None,
                                  excluded_tail_ids: Optional[Sequence[MessageId]] = None,
                                  excluded_tail_uids: Optional[Sequence[str]] = None) -> tuple[RowStamp, ...]:
        parent_id = str(parent_session_id)
        # The rotation's own rows above the watermark, which its handoff already carries (main 68e9dc26e4f, c8f78d1591a).
        excluded = (json.dumps(sorted({int(i) for i in excluded_tail_ids or ()})),
                    json.dumps(sorted({str(u) for u in excluded_tail_uids or () if u})))
        child_id = str(child.session_id)
        own = self._store.sessions.store_owner()
        uids, encoded, times = encode(list(handoff))
        with translated():
            encoded = spill(self._holder(), encoded, patience_s=TRANSCRIPT_WRITE_PATIENCE_S)

        def write(conn: Any) -> tuple[RowStamp, ...]:
            now = time.time()
            lease = conn.execute(_COMPACTION_LEASE, (parent_id,)).fetchone()
            holder, expires = (lease[0], lease[1]) if lease is not None else (None, None)
            held = bool(compression_lock_holder) and holder == compression_lock_holder
            if require_lease_refresh and held:
                expires = now + lease_ttl_seconds
                conn.execute(_REFRESH_LEASE, (parent_id, compression_lock_holder, expires))
            if require_compression_lease and (not held or expires is None or expires <= now):
                raise CompressionBusy(parent_session_id)
            found = read_rows(conn, [parent_id])
            if not found:
                raise CompressionPublishRefused(parent_session_id, f"Compression parent not found: {parent_id}")
            parent = found[0]
            ended_at, reason = parent.effective_end
            if ended_at is not None and reason not in AUTOMATIC_END_REASONS:
                raise CompressionPublishRefused(parent_session_id, f"Compression parent already ended: {parent_id}")
            if not handoff:
                raise CompressionPublishRefused(parent_session_id, "Compression child handoff must not be empty")
            if read_rows(conn, [child_id]):
                raise Conflict("session", child_id)
            if _insert_child(conn, parent, child, own, now):
                # A turn that compacts mid-run goes on in the child, on the same clock; an automatic end stamp the
                # parent took meanwhile cleared its own, so the claim still running answers then (main 6e15c2a9328,
                # bf36de2f71f).
                clock = parent["turn_started_at"] if ended_at is None else None
                if clock is None:
                    clock = running_claim_started_at(conn, parent["sid"])
                if clock is not None:
                    conn.execute(_SET_TURN_CLOCK, (child_id, clock, now))
            conn.execute(_END_PARENT, (parent["sid"], now))
            bump_session_projection_revision(conn)
            stamp_ancestors(conn, child_id)
            call_seqs: dict[str, int] = {}
            stamped = times
            if watermark is not None:
                # The child's summary sorts before the parent's tail cloned after it, too (main 4d2dc3e7cfd).
                tail = tail_rows(conn, parent["sid"], int(watermark),
                                 None if watermark_ceiling is None else int(watermark_ceiling), excluded)
                if tail:
                    stamped = _epochs(summary_stamps(handoff, [m.timestamp for m in handoff],
                                                     cloned_after=min(float(r[4]) for r in tail)), now)
            stamps = write_handoff(conn, child_id, list(handoff), uids, encoded, stamped, call_seqs,
                                   holder=self._holder())
            if watermark is not None:
                copy_tail(conn, parent["sid"], child_id, int(watermark),
                          None if watermark_ceiling is None else int(watermark_ceiling), call_seqs, excluded)
            return stamps

        return self._write(write, patience_s=TRANSCRIPT_WRITE_PATIENCE_S)

    def reopen_orphaned_compression(self, session_id: SessionId) -> bool:
        if not session_id:
            return False

        def write(conn: Any) -> bool:
            node = _node(conn, str(session_id))
            if node is None or node.ended_at is None or node.end_reason != END_REASON_COMPRESSION:
                return False
            if any(_published_continuation(node, child) for child in children_of(conn, node)):
                return False
            lease = conn.execute(_COMPACTION_LEASE, (node["sid"],)).fetchone()
            now = time.time()
            if lease is not None and lease[0] is not None:
                if lease[1] is not None and lease[1] >= now:
                    return False
                conn.execute(_RELEASE_EXPIRED_LEASE, (node["sid"], now))
            if not conn.execute(_REOPEN, (node["sid"],)).rowcount:
                return False
            restore_turn_clock(conn, node["sid"])
            bump_session_projection_revision(conn)
            return True
        return self._write(write)

    def finalize_orphaned_compression_children(self) -> int:
        holder = self._holder()
        started: dict[tuple[str, Any], float] = {}
        if not holder.read_only:
            with translated():
                holder.drain_usage()        # a call still buffered in this process drove its session
            # The orphans are found outside the writer lock; a store with none to end (the steady state) never writes.
            with self._read() as conn:
                if not _orphans_to_end(conn, time.time() - _ORPHAN_AGE_S, started):
                    return 0

        def write(conn: Any) -> int:
            now = time.time()
            doomed = _orphans_to_end(conn, now - _ORPHAN_AGE_S, started)
            if not doomed:
                return 0
            ended = int(conn.execute(_ORPHAN_END, (json.dumps(doomed), now)).rowcount or 0)
            if ended:
                bump_session_projection_revision(conn)
            return ended
        return self._write(write)

    def stamp_legacy_compression_chains(self) -> int:
        # The edges are found outside the writer lock; a store with none left to stamp (the steady state, or edges
        # whose parent continues into another child) never writes. An edge stamps only when its child is its parent's
        # preferred continuation (``stamp_ancestors``' own walk, run dry on the snapshot through the writer's statement
        # forms, which rank recency as the write will): when no edge would stamp a row there, the write would stamp none
        # either, so it is not taken.
        with self._read() as conn:
            edges = _legacy_edges(conn)
            if not edges or not any(stamp_ancestors(_WriterForms(conn), sid, dry=True) for sid in edges):
                return 0

        def write(conn: Any) -> int:
            return sum(stamp_ancestors(conn, sid) for sid in _legacy_edges(conn))
        return self._write(write)

    # ── the compressor's counters ──

    def _counters(self, session_id: SessionId) -> Optional[Sequence[Any]]:
        if not session_id:
            return None
        with self._read(snapshot=False) as conn:
            return conn.execute(_RUNTIME_READ, (str(session_id),)).fetchone()

    @staticmethod
    def _clamped(value: Any) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    def _set(self, session_id: SessionId, column: str, value: Any) -> None:
        if session_id:
            self._write(lambda conn: conn.execute(_SET_COUNTER[column], (str(session_id), value, time.time())))

    def compression_fallback_streak(self, session_id: SessionId) -> int:
        row = self._counters(session_id)
        return 0 if row is None else self._clamped(row[0])

    def set_compression_fallback_streak(self, session_id: SessionId, value: int) -> None:
        self._set(session_id, "compaction_fallback_streak", max(0, int(value)))

    def compression_ineffective_count(self, session_id: SessionId) -> int:
        row = self._counters(session_id)
        return 0 if row is None else self._clamped(row[1])

    def set_compression_ineffective_count(self, session_id: SessionId, value: int) -> None:
        self._set(session_id, "compaction_ineffective_count", max(0, int(value)))

    def compression_overload_streak(self, session_id: SessionId) -> int:
        row = self._counters(session_id)
        return 0 if row is None else self._clamped(row[2])

    def set_compression_overload_streak(self, session_id: SessionId, value: int) -> None:
        self._set(session_id, "compaction_overload_streak", max(0, int(value)))

    def compression_count(self, session_id: SessionId) -> int:
        row = self._counters(session_id)
        return 0 if row is None else self._clamped(row[4])

    def set_compression_count(self, session_id: SessionId, value: int) -> None:
        self._set(session_id, "compaction_count", max(0, int(value)))

    def increment_compression_overload_streak(self, session_id: SessionId) -> Optional[int]:
        if not session_id:
            return None
        row = self._write(lambda conn: conn.execute(_INCREMENT_OVERLOAD, (str(session_id), time.time())).fetchone())
        return None if row is None else int(row[0])

    def compression_recovery_deadline(self, session_id: SessionId) -> float:
        row = self._counters(session_id)
        try:
            return 0.0 if row is None else max(0.0, float(row[3] or 0.0))
        except (TypeError, ValueError):
            return 0.0

    def set_compression_recovery_deadline(self, session_id: SessionId, deadline: Optional[float]) -> None:
        try:
            normalized = max(0.0, float(deadline or 0.0))
        except (TypeError, ValueError):
            normalized = 0.0
        self._set(session_id, "compaction_recovery_deadline", normalized or None)


class _WriterForms:
    """A reader connection the session graph takes for a state.db writer's (``_on_writer``), so a walk on it reads the
    writer's statement forms: the node recency from the whole message log, not the rollup row. A dry run of a walk
    the write repeats then decides as the write will."""

    file = "state"

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def execute(self, *args: Any) -> Any:
        return self._conn.execute(*args)


def _legacy_edges(conn: Any) -> list[str]:
    """The children of the legacy compression edges left to stamp (:data:`_LEGACY_EDGES`) whose config names no fork
    of the parent (``_names_parent``)."""
    found = conn.execute(_LEGACY_EDGES).fetchall()
    return [child for child, parent, config in found
            if not any(parse_model_config(config).get(key) == parent for key in _FORK_KEYS)]


def _orphans_to_end(conn: Any, cutoff: float, started: dict[tuple[str, Any], float]) -> list[str]:
    """The orphaned compression children the sweep ends, in id order: each open continuation of a parent that ended
    by compression (:data:`_ORPHAN_CANDIDATES`) whose config names no fork, started before ``cutoff`` (an untrusted
    start reads as 0), holding a message entry and no call with API traffic. ``started`` keeps each start already
    parsed for this sweep (keyed by id and stored value), so an untrusted start is reported once per sweep."""
    candidates = []
    # The statement's bound keeps every start the parse could put before the cutoff; the comparison is made here.
    for sid, created, config, has_min in conn.execute(_ORPHAN_CANDIDATES, (max(cutoff, 0.0) + 1.0,)).fetchall():
        node = Node({"id": sid, "started": created, "model_config_json": config}, _started=started.get((sid, created)))
        if node.has_any_fork_marker():
            continue
        started[(sid, created)] = node.started
        if node.started < cutoff and has_min:
            candidates.append(sid)
    if not candidates:
        return []
    busy = {r[0] for r in conn.execute(_HAS_CALLS, (json.dumps(candidates),)).fetchall()}
    return [sid for sid in candidates if sid not in busy]


def _published_continuation(parent: Node, child: Node) -> bool:
    """A child that keeps a compression parent closed (legacy's ``_PUBLISHED_CONTINUATION_SQL``): no tool row and no
    fork naming the parent, and not a row a subagent created under the chat unless it carries an inherited branch or
    delegate marker (main 8699aff6c44)."""
    if child.source == "tool" or _names_parent(child, parent.id):
        return False
    inherited = any(child.config.get(key) not in (None, "") for key in ("_delegate_from", "_branched_from"))
    return not chat_worker_edge(parent, child) or inherited


def _resume_descent(parent: Node, child: Node) -> bool:
    """A child a resume descends into: no fork marker, not a tool row, no legacy reset child of a reset-ended parent
    on the same routing key."""
    if not _descent(child):
        return False
    # A row a subagent created continues only a worker segment compression ended (main 8d45b280fdd).
    if is_subagent_row(child) and not (parent.end_reason == END_REASON_COMPRESSION and is_worker_segment(parent)):
        return False
    return not (parent.end_reason in RESET_REASONS and child["session_key"]
                and child["session_key"] == parent["session_key"])


def _insert_child(conn: Any, parent: Row, child: CompressionChild, own: Optional[str], now: float) -> bool:
    """The continuation's session copied from the parent: routing, user, git, display name, origin and the tools pin;
    the conversation-wide config keys, pin and archive state too unless the child is a branch or reset copy; a branch
    copy starts with the parent's rejected-thinking set. Returns whether the child continues the parent (no branch or
    reset copy)."""
    config_in = dict(child.model_config or {})
    continuation = not any(key in config_in for key in ("_branched_from", "_reset_from"))
    carried = {k: v for k, v in parent.config.items() if continuation and k in _CONVERSATION_KEYS}
    config = {**carried, **config_in}
    if "_branched_from" in config:
        config = branch_config(parent, config)
    created = next((label for label in (parent["created_source"], child.source) if label not in _UNSET_CREATED), None)
    sid = str(child.session_id)
    conn.execute(_CHILD_PRINCIPAL, (LOCAL_PRINCIPAL, now))
    conn.execute(_INSERT_CHILD_SESSION, (sid, LOCAL_PRINCIPAL, child.source, now))
    conn.execute(_INSERT_CHILD_ORIGIN, (
        sid, child.source, created, parent["user_id"], parent["session_key"], parent["chat_id"], parent["chat_type"],
        parent["thread_id"], parent["display_name"], parent["transport_profile"],
        child.profile_name or parent["profile_name"] or own, parent["origin_text"], now))
    conn.execute(_INSERT_CHILD_LINK, (sid, parent["sid"], now))
    # The prefix entry's bump moves the session-list revision for the rows above too. A text the parent's prefix
    # already names has its body stored: no body statement for it.
    append_prefix(conn, sid, None, {
        "system_prompt": child.system_prompt, "tools_json": parent["tools_json"], "model": child.model,
        "model_config_json": json.dumps(config) if config else None, "cwd": child.cwd or parent["cwd"],
        "git_repo_root": parent["git_repo_root"], "git_branch": parent["git_branch"]}, "compaction", now,
        known=known_bodies(parent))
    if "_reset_from" not in config_in and parent["project_id"] is not None:
        set_views(conn, [sid], now, project_id=parent["project_id"])
    if continuation and parent["pinned"]:
        set_views(conn, [sid], now, pinned=1)
    if continuation and parent["archived"] is not None:
        set_views(conn, [sid], now, archived=parent["archived"])
    return continuation



register_repository("lineage", SQLiteV2LineageRepository)
