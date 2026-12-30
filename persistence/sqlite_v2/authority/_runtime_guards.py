"""The runtime authority's guards on the caller's connection: the idle and advanceable fences a mutation runs on its
targets, the local snapshot a prepared commit is derived from, and the delete target walk (``mutate`` with ``Delete``
and ``delete_footprint`` run the same walk).

Durable work is the ledger: a ``turns`` row not yet terminal (queued, started or unknown) and a live ``runs`` row
(registered, running or unknown). A live transcript lease is a ``turn`` lease on the session's conversation key or a
``compaction`` lease on the session, held by a process not provably dead; a row compression closed holds neither (its
live successor carries them).
"""

from __future__ import annotations

import json
import time
from typing import Any, Iterable, Optional

from persistence import AuthorityRefusal, CompressionInProgress, SessionId, TurnLeaseLost
from persistence.authority.runtime import LocalSnapshot, PreparedMutation
from persistence.authority.vocabulary import OwnerRule
from process_identity import holder_process_is_dead

from .. import sql_registry
from ..conversation._session_graph import Graph
from ._bindings_lineage import delete_lineage_owner, earlier_chat_segments, recovered_local_lineage
from ._bindings_store import create_receipt, decode
from ._runtime_core import counters
from ._runtime_local import history_cells, receipt_of, same_history_owner, validate_local_lineage
from ._shared import conversation_key

__all__ = [
    "active_turn_transcript_mark", "delete_targets", "footprint_children", "has_active_branch_turn", "local_snapshot",
    "require_branchable", "require_idle", "require_not_executing", "require_target_advanceable", "validate_prepared",
]

# The live ledger work on one session: turns not yet terminal (?2 = 1 counts a queued turn too) and live runs.
_LIVE_WORK = sql_registry.declare(
    "runtime.live_work", "hot read",
    """SELECT t.status FROM turns t WHERE t.session_id = ?1 AND t.status != 'terminal' AND (?2 OR t.status != 'queued')
    UNION ALL SELECT r.status FROM runs r WHERE r.session_id = ?1 AND r.status IN ('registered', 'running', 'unknown')""",
)
_LEASE = sql_registry.declare(
    "runtime.lease", "hot read",
    "SELECT l.holder, l.expires_at FROM leases l WHERE l.session_id = ?1 AND l.resource = ?2 AND l.holder IS NOT NULL",
)
# The claim marks of a session's started turns (main aadeec779fd): every row such a turn writes lies above its mark.
_STARTED_MARKS = sql_registry.declare(
    "runtime.branch.started_marks", "hot read",
    "SELECT t.transcript_mark FROM turns t WHERE t.session_id = ?1 AND t.status = 'started' "
    "AND t.transcript_mark IS NOT NULL",
)
_COMPRESSION_CLOSED = sql_registry.declare(
    "runtime.compression_closed", "hot read",
    "SELECT 1 FROM sessions s WHERE s.id = ?1 AND s.ended_at IS NOT NULL AND s.end_reason = 'compression'",
)
_CHILDREN = sql_registry.declare(
    "runtime.delete.children", "user read",
    "SELECT l.from_session_id, l.session_id FROM json_each(?1) j CROSS JOIN links l ON l.from_session_id = j.value",
    reason="the json_each argument is a walk frontier or the delete's target list; each id is one links_from range of "
           "its children",
    expect="links_from (from_session_id=?)",
)


def _refuse(states: set[str]) -> None:
    if "unknown" in states:
        raise AuthorityRefusal("unknown_execution")
    if states:
        raise AuthorityRefusal("session_busy")


def _live_states(conn: Any, session_id: str, *, queued: bool) -> set[str]:
    return {row[0] for row in conn.execute(_LIVE_WORK, (session_id, int(queued))).fetchall()}


def _require_unleased(conn: Any, session_id: str, at: float) -> None:
    """``TurnLeaseLost`` or ``CompressionInProgress`` while a live transcript lease covers the row."""
    if conn.execute(_COMPRESSION_CLOSED, (session_id,)).fetchone() is not None:
        return
    for key, resource in ((conversation_key(conn, session_id), "turn"), (session_id, "compaction")):
        row = conn.execute(_LEASE, (key, resource)).fetchone()
        if row is not None and row[1] is not None and row[1] > at and not holder_process_is_dead(row[0]):
            raise TurnLeaseLost(SessionId(session_id)) if resource == "turn" else CompressionInProgress(SessionId(session_id))


def require_branchable(conn: Any, session_ids: Iterable[str], *, now: Optional[float] = None) -> None:
    """The fence of a branch (main aadeec779fd): an in-flight or queued turn does not refuse it, because the child
    copies a prefix that ends before that turn; an unknown turn or run refuses, and so does a live compression lease
    (its summary would race the row selection). A live turn lease is the running turn's and is allowed."""
    at = time.time() if now is None else now
    ids = list(dict.fromkeys(session_ids))
    for sid in ids:
        if "unknown" in _live_states(conn, sid, queued=False):
            raise AuthorityRefusal("unknown_execution")
    for sid in ids:
        if conn.execute(_COMPRESSION_CLOSED, (sid,)).fetchone() is not None:
            continue
        row = conn.execute(_LEASE, (sid, "compaction")).fetchone()
        if row is not None and row[1] is not None and row[1] > at and not holder_process_is_dead(row[0]):
            raise CompressionInProgress(SessionId(sid))


def has_active_branch_turn(conn: Any, session_ids: Iterable[str], *, now: Optional[float] = None) -> bool:
    """Whether a turn has written its first row on any of ``session_ids``: a started turn, a live run, or a live turn
    lease. A queued turn has written nothing; a compression-closed row is not the live target."""
    at = time.time() if now is None else now
    ids = list(dict.fromkeys(session_ids))
    if any(_live_states(conn, sid, queued=False) for sid in ids):
        return True
    for sid in ids:
        if conn.execute(_COMPRESSION_CLOSED, (sid,)).fetchone() is not None:
            continue
        row = conn.execute(_LEASE, (conversation_key(conn, sid), "turn")).fetchone()
        if row is not None and row[1] is not None and row[1] > at and not holder_process_is_dead(row[0]):
            return True
    return False


def active_turn_transcript_mark(conn: Any, session_ids: Iterable[str]) -> Optional[int]:
    """The lowest claim mark of a started turn on ``session_ids`` (``turns.transcript_mark``, the log's high-water at
    the claim), or None when the active turn holds only a lease or predates the mark."""
    marks = [int(row[0]) for sid in dict.fromkeys(session_ids) for row in conn.execute(_STARTED_MARKS, (sid,))]
    return min(marks) if marks else None


def require_not_executing(conn: Any, session_ids: Iterable[str]) -> None:
    """A started or unknown turn, or a live run, refuses (a queued follower runs against whatever target the write
    publishes)."""
    for sid in session_ids:
        _refuse(_live_states(conn, sid, queued=False))


def require_target_advanceable(conn: Any, session_ids: Iterable[str], *, now: Optional[float] = None) -> None:
    """The fence of a write that publishes a new physical target: executing work refuses, then a live lease."""
    ids = list(dict.fromkeys(session_ids))
    at = time.time() if now is None else now
    require_not_executing(conn, ids)
    for sid in ids:
        _require_unleased(conn, sid, at)


def require_idle(conn: Any, session_ids: Iterable[str], *, now: Optional[float] = None) -> None:
    """Per id: any queued, started or unknown turn or live run refuses, then a live transcript lease."""
    at = time.time() if now is None else now
    for sid in dict.fromkeys(session_ids):
        _refuse(_live_states(conn, sid, queued=True))
        _require_unleased(conn, sid, at)


def local_snapshot(conn: Any, session_id: str, *, require_advanceable: bool = True) -> LocalSnapshot:
    """The local receipt (``runtime_coordination_required`` without one), its validated target after the advanceable
    fence on both (a branch, which copies a prefix and publishes no target, runs its own fence instead), and the
    target's revision."""
    receipt = receipt_of(conn, session_id)
    if receipt is None:
        raise AuthorityRefusal("runtime_coordination_required")
    target = validate_local_lineage(conn, receipt)
    if require_advanceable:
        require_target_advanceable(conn, [session_id, target])
    found = counters(conn, target)
    return LocalSnapshot(receipt=receipt, target=target, target_revision=0 if found is None else found[0])


def validate_prepared(conn: Any, session_id: str, prepared: Optional[PreparedMutation]) -> LocalSnapshot:
    """No prepared commit is ``runtime_coordination_required``; a snapshot that moved is ``revision_conflict``."""
    if not isinstance(prepared, PreparedMutation):
        raise AuthorityRefusal("runtime_coordination_required")
    current = local_snapshot(conn, session_id)
    if current != prepared.snapshot:
        raise AuthorityRefusal("revision_conflict")
    return current


def _children(conn: Any, parent_ids: list[str]) -> dict[str, list[str]]:
    """Each parent's children (any edge kind), in one read."""
    out: dict[str, list[str]] = {}
    for parent, child in conn.execute(_CHILDREN, (json.dumps(parent_ids),)).fetchall():
        out.setdefault(parent, []).append(child)
    return out


def _is_delegate(node: Any) -> bool:
    return node.config.get("_delegate_from") is not None or node["link_kind"] == "delegation"


def delete_targets(conn: Any, session_id: str, rule: Optional[OwnerRule]) -> list[str]:
    """What deleting ``session_id`` reaches: the id, its local owner and the owner's validated receipt lineage
    (``storage_unavailable`` when it does not validate), then to a fixed point the compression relatives sharing their
    anchor's history owner and every delegate subtree (the session graph's rules). Each step of the walk reads the
    frontier's children, the nodes it needs and the candidates' history cells in one statement each, however wide the
    frontier. The id first, the rest sorted."""
    targets = {session_id}
    owner = delete_lineage_owner(conn, session_id)
    targets.add(owner)
    saved = create_receipt(conn, owner)
    if saved is not None:
        try:
            receipt = decode(saved)
            if not isinstance(receipt, dict):
                raise TypeError("local receipt is not an object")
            validate_local_lineage(conn, receipt)
            lineage = receipt.get("lineage", [session_id])
        except AuthorityRefusal:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise AuthorityRefusal("storage_unavailable") from exc
        targets.update(sid for sid in lineage if isinstance(sid, str))
        local_chat = True
    else:
        lineage = recovered_local_lineage(conn, owner)
        targets.update(lineage or ())
        local_chat = lineage is not None
    graph = Graph.lazy(conn)
    anchor = dict.fromkeys(targets, session_id)
    frontier = sorted(targets)
    graph.prefetch(frontier)
    while True:                                      # each round adds rows it has not reached yet, or ends the walk
        kids = _children(conn, frontier)
        graph.prefetch([*(n.parent_id for sid in frontier if (n := graph.by_id.get(sid)) is not None),
                        *(kid for found in kids.values() for kid in found)])
        relatives: list[tuple[str, str]] = []
        delegates: list[str] = []
        for here in frontier:
            node = graph.by_id.get(here)
            parent = graph.continued_parent(node)
            if parent is not None:
                relatives.append((here, parent))
            for kid in kids.get(here, ()):
                child = graph.by_id.get(kid)
                if child is None:
                    continue
                if graph.continued_parent(child) == here:
                    relatives.append((here, kid))
                elif _is_delegate(child):
                    delegates.append(kid)
        candidates = [(here, there) for here, there in relatives if there not in targets]
        owners = history_cells(conn, [*(anchor[here] for here, _ in candidates), *(there for _, there in candidates)])
        found: dict[str, str] = {}
        for here, there in candidates:
            if there not in found and same_history_owner(owners, anchor[here], there, rule):
                found[there] = anchor[here]
        for kid in delegates:
            if kid not in targets:
                found.setdefault(kid, kid)
        if not found:
            break
        anchor.update(found)
        targets.update(found)
        frontier = sorted(found)
    if local_chat and any(sid not in targets for sid in earlier_chat_segments(conn, owner, None)):
        raise AuthorityRefusal("permission_denied", field="session_id",
                               detail="an earlier segment of this chat is not provably yours")
    return [session_id, *sorted(targets - {session_id})]


def footprint_children(conn: Any, targets: list[str]) -> list[str]:
    """Every session whose parent is one of ``targets``."""
    return [child for found in _children(conn, targets).values() for child in found]
