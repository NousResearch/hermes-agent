"""Local lineages of the sqlite-v2 bindings repository, each on the caller's connection: the validation of a receipt
against the rows, a segment's owner and its conversation, the untracked-compression adoption, the advance of a receipt
to a new target, the legacy adoption arm of a reservation and the hand-off of receipts a messaging lane took over.

The rows are read as the session graph's nodes (``_session_graph.nodes``: one statement for every id of a lineage) and
the compression chain step is the graph's own rule (``chain_step`` over the node's children, one statement per hop);
the receipts, routes and markers live where ``_bindings_store`` says.
"""

from __future__ import annotations

import json
import time
from itertools import pairwise
from typing import Any, Iterable, Mapping, Optional

from persistence import AuthorityRefusal, ProofRejected
from persistence.authority.bindings import local_session_id
from persistence.authority.vocabulary import OwnerRule
from persistence.conversation.sessions import END_REASON_COMPRESSION, END_REASON_SESSION_RESET
from persistence.core.canonical import canonical_json
from session_rules.legacy_local import binding_names, client_history_row, validate_legacy_row

from .. import sql_registry
from ..conversation._session_graph import Node, chain_step, children_of, nodes
from ..conversation._session_rows import Row, read_rows
from ..conversation._session_writes import set_origin, set_title_cells, set_views
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._bindings_store import (
    HISTORY_PREFIX, LEGACY_PREFIX, bump_lease, create_receipt, decode, meta_value, receipt_cells, require_idle,
    route_entry, unavailable,
)

__all__ = [
    "LineageNodes", "adoptable_compression", "advance_local_target", "bind_legacy_target", "chain_step_of",
    "commit_local_target", "conversation_ids", "delete_lineage_owner", "delete_owner_facts", "earlier_chat_segments",
    "hand_off_moved", "legacy_row", "lineage_owner", "recovered_local_lineage", "routed_entry",
    "validate_local_lineage", "with_adopted_compression",
]

_CHAIN_CAP = 1000
_LANE_COLUMNS = "session_key, source, user_id, chat_id, chat_type, thread_id, display_name, origin_text, transport_profile"
# Title provenance rank (a pre-provenance NULL title ranks as the user's).
_TITLE_RANK = {None: 2, "user": 2, "auto": 1, "derived": 0}

_ORIGIN_CHAT = sql_registry.declare(
    "bindings.origin_chat", "hot read",
    """SELECT o.chat_id FROM session_origins o
    WHERE o.session_id = ?1""",
)
_SET_RECEIPT = sql_registry.declare(
    "bindings.receipt.set", "hot write",
    "UPDATE receipts SET result_json = ?2, r_session_id = ?3, r_lineage = ?4, r_target = ?5, r_route = "
    "?6, r_operation = ?7, r_status = ?8, r_revision = ?9, r_branched = ?10 WHERE key = 'create:' || ?1 AND kind = 'create'",
)
_SET_ROUTE_ENTRY = sql_registry.declare(
    "bindings.route.set", "hot write",
    "UPDATE routes SET entry_text = ?2, session_ref = ?3 WHERE route_scope = '' AND session_key = ?1",
)
_PUT_LEGACY = sql_registry.declare(
    "bindings.legacy.put", "hot write", "INSERT INTO state_meta(key, value) VALUES (?1, ?2)",
)
# Every creation receipt whose current target now carries another route and a source among the lanes in ?1 (a JSON
# array): (owner, its typed lineage, the lineage's shape when that is NULL, target, the target's session, its source).
# Each receipt's target, route and lineage are read once from the covering index (the materialized ``c``, which holds
# no receipt text). The shape is ``json_type`` of the body's ``lineage`` (``'absent'`` without one, ``'none'`` for a
# NULL body), read in SQL only for a lane's receipt whose typed lineage is NULL; no receipt text reaches Python.
_MOVED = sql_registry.declare(
    "bindings.moved_receipts", "maintenance",
    """WITH c(key, target, route, lineage) AS MATERIALIZED (
    SELECT r.key, r.r_target,
           r.r_route, r.r_lineage
    FROM receipts r WHERE r.key >= 'create:' AND r.key < 'create;' AND r.kind = 'create')
SELECT substr(c.key, 8), c.lineage,
       CASE WHEN c.lineage IS NULL THEN (
           SELECT CASE WHEN x.result_json IS NULL THEN 'none' ELSE ifnull(json_type(x.result_json, '$.lineage'), 'absent') END
           FROM receipts x WHERE x.key = c.key) END,
       c.target, o.session_id, o.source
    FROM c CROSS JOIN session_origins o ON o.session_id = c.target
    WHERE o.session_key IS NOT NULL AND o.session_key IS NOT c.route
      AND o.source IN (SELECT value FROM json_each(?1))""",
    reason="the boot heal reads every creation receipt once by the receipts key range (O(local receipts), the stated "
           "bound of release_handed_off_receipts) into the materialized targets; each joins its target's origin by "
           "primary key",
    expect="SEARCH o USING PRIMARY KEY (session_id=?)",
)
# Whether ``owner``'s creation receipt lineage (an array) holds the text ``session_id``, tested in SQL: (more than one
# top-level ``lineage`` member, membership), membership NULL when the receipt carries no lineage array; no row without a
# receipt. ``receipts.result_json`` is valid JSON by its CHECK. SQLite reads the first of duplicated members where
# ``json.loads`` keeps the last, so a receipt with more than one is decoded in Python instead.
_IN_LINEAGE = sql_registry.declare(
    "bindings.lineage.holds", "hot read",
    """SELECT 0,
       CASE WHEN r.r_lineage IS NOT NULL
            THEN EXISTS (SELECT 1 FROM json_each(r.r_lineage) j WHERE j.type = 'text' AND j.value = ?2)
       END
FROM receipts r INDEXED BY receipts_create_cover WHERE r.key = 'create:' || ?1 AND r.kind = 'create'""",
    reason="one receipt by the creation receipts' covering index (its typed lineage, no body read); the scan is that "
           "lineage array (a conversation's segments). The first column is 0: a duplicated lineage member is refused "
           "at migration and never written",
    expect="VIRTUAL TABLE INDEX",
)
# The facts a compression chain step reads first: the node's end reason, the session's own (no row for an id naming no
# session).
_END_REASON = sql_registry.declare(
    "bindings.node_end_reason", "hot read",
    "SELECT s.end_reason FROM sessions s WHERE s.id = ?1",
)
# The lane identity of session ?1 onto the sessions of the conversation in ?2, ?1 aside. ``+j.value`` carries no
# affinity, so a member compares as the alias-resolving expression it replaces did (a number matches a text id).
_LANE = sql_registry.declare(
    "bindings.handoff.lane", "maintenance",
    f"""UPDATE session_origins SET ({_LANE_COLUMNS}, updated_at) =
        (SELECT {_LANE_COLUMNS}, ?3 FROM session_origins WHERE session_id = ?1)
    WHERE session_id IN (SELECT +j.value FROM json_each(?2) j)
      AND session_id != ?1""",
    reason="the segments of one handed-off conversation (the JSON array the receipt names), each a primary-key seek",
    expect="USING PRIMARY KEY (session_id=?)",
)
_DROP_RECEIPT = sql_registry.declare(
    "bindings.handoff.drop_receipt", "maintenance",
    "DELETE FROM receipts WHERE key = 'create:' || ?1 AND kind = 'create'",
)
_DROP_META = sql_registry.declare(
    "bindings.handoff.drop_legacy", "maintenance", "DELETE FROM state_meta WHERE key = ?1",
)


# ── the chain step and the rows ──────────────────────────────────────────


def _descent(child: Node) -> bool:
    """A child a forward chain step may take: no fork marker at all, not a tool row."""
    return child.source != "tool" and not child.has_any_fork_marker()


def chain_step_of(conn: Any, node: Optional[Node]) -> Optional[str]:
    """The compression chain step from ``node`` (its preferred continuation), else None."""
    if node is None or node.end_reason != END_REASON_COMPRESSION:
        return None
    return chain_step(node, children_of(conn, node), _descent)


class LineageNodes:
    """The node projection one verb reads, each node once (WA-F4): the nodes asked for by id in one statement, a
    node's children (one statement per compression-ended node, at most once) and the chain step they give. A child
    read with its parent is the same projection row a read by id gives, so a chain walk reads no node twice, and the
    validation after an adoption reuses what the walk read. Lives for one transaction only: never a cache."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self._by_id: dict[str, Optional[Node]] = {}
        self._steps: dict[str, Optional[str]] = {}

    def holds(self, node_id: str) -> bool:
        """Whether ``node_id`` was read (as a node, or as an id naming no session)."""
        return node_id in self._by_id

    def read(self, ids: Iterable[Any]) -> dict[str, Node]:
        """The nodes of the text ``ids`` (absent ids skipped, anything else ignored unhashed, so the validation still
        refuses a member that is no text), reading only those not read yet, in one statement."""
        wanted = list(dict.fromkeys(i for i in ids if isinstance(i, str) and i))
        missing = [i for i in wanted if i not in self._by_id]
        if missing:
            found = nodes(self._conn, missing)
            for node_id in missing:
                self._by_id[node_id] = found.get(node_id)
        return {i: node for i in wanted if (node := self._by_id[i]) is not None}

    def get(self, node_id: Optional[str]) -> Optional[Node]:
        return self.read([node_id]).get(node_id) if node_id else None

    def step(self, node: Optional[Node]) -> Optional[str]:
        """:func:`chain_step_of` ``node``, its children read once."""
        if node is None or node.end_reason != END_REASON_COMPRESSION:
            return None
        if node.id not in self._steps:
            children = children_of(self._conn, node)
            for child in children:
                self._by_id.setdefault(child.id, child)
            self._steps[node.id] = chain_step(node, children, _descent)
        return self._steps[node.id]


def legacy_row(row: Row) -> dict[str, Any]:
    """The columns the legacy-history rules read, as the legacy row named them."""
    return {"source": row["source"], "user_id": row["user_id"], "session_key": row["session_key"],
            "chat_id": row["chat_id"], "origin_json": row["origin_text"], "profile_name": row["profile_name"]}


# ── validation ───────────────────────────────────────────────────────────


def _lineage_root(conn: Any, receipt: Mapping[str, Any]) -> str:
    """The receipt's root: its legacy session id when it binds one (``storage_unavailable`` unless that is its own id
    and the stored legacy binding matches), else its session id."""
    root = receipt.get("legacy_session_id", receipt["session_id"])
    if "legacy_session_id" in receipt:
        if root != receipt["session_id"]:
            raise unavailable()
        expected = {k: receipt[k] for k in ("session_id", "profile_id", "principal_id", "legacy_session_id")}
        try:
            stored = decode(meta_value(conn, LEGACY_PREFIX + str(root)))
        except ValueError as exc:
            raise unavailable() from exc
        if stored != expected:
            raise unavailable()
    return str(root)


def validate_local_lineage(conn: Any, receipt: Mapping[str, Any], graph: Optional[LineageNodes] = None) -> str:
    """The validated receipt lineage's tip, else ``storage_unavailable``: the id is the local identity (or the legacy
    binding matches), the lineage is non-empty, duplicate-free and runs from the root to ``entry['session_id']``,
    each hop is a reset continuation or the compression chain step, and the tip has no chain step. ``graph`` holds the
    nodes and chain steps the verb already read (an adoption's walk), which are not read again."""
    try:
        if "legacy_session_id" not in receipt and receipt["session_id"] != local_session_id(
                receipt["profile_id"], receipt["principal_id"], receipt["request_id"]):
            raise unavailable()
        root = _lineage_root(conn, receipt)
        lineage = receipt.get("lineage", [root])
        if (not isinstance(lineage, list) or not lineage or not all(isinstance(sid, str) for sid in lineage)
                or len(set(lineage)) != len(lineage) or lineage[0] != root
                or lineage[-1] != receipt["entry"]["session_id"]):
            raise unavailable()
    except (KeyError, TypeError) as exc:
        raise unavailable() from exc
    graph = graph or LineageNodes(conn)
    found = graph.read(lineage)
    for parent_id, child_id in pairwise(lineage):
        parent, child = found.get(parent_id), found.get(child_id)
        if parent is None or child is None or child.parent_id != parent_id:
            raise unavailable()
        if parent.end_reason == "session_reset":
            valid = child.config.get("_reset_from") == parent_id
        else:
            valid = parent.end_reason == END_REASON_COMPRESSION and graph.step(parent) == child_id
        if not valid:
            raise unavailable()
    if graph.step(found.get(lineage[-1])) is not None:
        raise unavailable()
    return str(lineage[-1])


# ── owners and conversations ─────────────────────────────────────────────


def _stored_lineage(conn: Any, owner: str) -> Optional[list[Any]]:
    """The ``lineage`` list of ``owner``'s creation receipt, or None (no receipt, undecodable, or no list)."""
    try:
        receipt = decode(create_receipt(conn, owner))
    except ValueError:
        return None
    lineage = receipt.get("lineage") if isinstance(receipt, dict) else None
    return lineage if isinstance(lineage, list) else None


def _lineage_holds(conn: Any, owner: str, session_id: str) -> bool:
    """Whether ``owner``'s creation receipt lineage holds ``session_id`` (:func:`_stored_lineage` membership), tested
    in SQL without decoding the receipt into Python."""
    found = conn.execute(_IN_LINEAGE, (owner, session_id)).fetchone()
    if found is None:
        return False
    duplicated, member = found
    if duplicated:
        lineage = _stored_lineage(conn, owner)
        return lineage is not None and session_id in lineage
    return bool(member)


def lineage_owner(conn: Any, session_id: str) -> str:
    """The row's local owner (its origin ``chat_id``) when the owner's receipt lineage holds the row, else the id."""
    row = conn.execute(_ORIGIN_CHAT, (session_id,)).fetchone()
    owner = row[0] if row else None
    if not owner or owner == session_id:
        return session_id
    return str(owner) if _lineage_holds(conn, str(owner), session_id) else session_id


def conversation_ids(conn: Any, session_id: str) -> list[str]:
    """The local owner and its receipt lineage, in order without repeats; ``[session_id]`` without a lineage list."""
    owner = lineage_owner(conn, session_id)
    lineage = _stored_lineage(conn, owner)
    if lineage is None:
        return [session_id]
    return list(dict.fromkeys([owner, *(sid for sid in lineage if isinstance(sid, str))]))


def earlier_chat_segments(conn: Any, owner: str, tip: Optional[str]) -> list[str]:
    """Every other id the local chat ``owner`` was stored under, oldest first, ``tip`` being its current one: the rows
    an older version's compactions split off before the chat had a receipt, then the receipt's own segments."""
    segments = conversation_ids(conn, owner)
    cache = LineageNodes(conn)
    while True:
        first = cache.get(segments[0])
        parent = first.parent_id if first is not None else None
        parent_node = cache.get(parent) if parent and parent not in segments else None
        if parent is None or parent_node is None or cache.step(parent_node) != segments[0]:
            return [sid for sid in segments if sid not in (owner, tip)]
        segments.insert(0, parent)


def _is_local_route(route: Any) -> bool:
    return isinstance(route, str) and route.startswith("agent:") and ":local:" in route


def recovered_local_lineage(conn: Any, owner: str) -> Optional[list[str]]:
    """The segments of the local chat ``owner`` rebuilt from its rows, for a delete when its creation receipt is gone:
    from ``owner`` (a local root carrying itself as ``chat_id``), each ``/new`` child naming its parent in
    ``_reset_from`` and each compression chain step, carrying the owner's ``chat_id``, route and user. None for a row
    that is not a local chat's root; ``storage_unavailable`` when the walk cannot be established."""
    cache = LineageNodes(conn)
    root = cache.get(owner)
    if root is None or root["chat_id"] != owner or not _is_local_route(root["session_key"]):
        return None
    identity = (root["chat_id"], root["session_key"], root["user_id"])
    lineage = [owner]
    for _ in range(_CHAIN_CAP):
        tip = cache.get(lineage[-1])
        ended = tip.end_reason if tip is not None else None
        steps: list[str] = []
        if ended == END_REASON_SESSION_RESET and tip is not None:
            steps = [c.id for c in children_of(conn, tip)
                     if (c["chat_id"], c["session_key"], c["user_id"]) == identity
                     and c.marker("_reset_from") == tip.id]
        elif ended == END_REASON_COMPRESSION and tip is not None:
            step = cache.step(tip)
            if step is not None:
                child = cache.get(step)
                if child is not None and (child["chat_id"], child["session_key"], child["user_id"]) == identity:
                    steps = [step]
        if len(steps) > 1:
            raise unavailable()
        if not steps or steps[0] in lineage:
            return lineage
        lineage.append(steps[0])
    raise unavailable()


def delete_lineage_owner(conn: Any, session_id: str) -> str:
    """The creation id a delete of ``session_id`` answers for: ``lineage_owner``, except that a segment of a local chat
    (its ``chat_id`` names a root carrying itself) whose owner receipt cannot vouch for it still answers for that
    owner: when the receipt is gone and ``recovered_local_lineage`` holds the segment, and whenever the receipt does
    not read as a receipt."""
    owner = lineage_owner(conn, session_id)
    row = conn.execute(_ORIGIN_CHAT, (session_id,)).fetchone()
    root = row[0] if row else None
    if owner != session_id or not root or root == session_id:
        return owner
    root_row = conn.execute(_ORIGIN_CHAT, (str(root),)).fetchone()
    if root_row is None or root_row[0] != root:
        return session_id
    saved = create_receipt(conn, str(root))
    if saved is None:
        try:
            recovered = recovered_local_lineage(conn, str(root))
        except AuthorityRefusal:
            return str(root)
        return str(root) if recovered and session_id in recovered else session_id
    try:
        receipt = decode(saved)
        if not isinstance(receipt, dict):
            return str(root)
        validate_local_lineage(conn, receipt)
    except (AuthorityRefusal, KeyError, TypeError, ValueError):
        return str(root)
    return session_id


def delete_owner_facts(conn: Any, session_id: str) -> tuple[str, Optional[str], Optional[str]]:
    """``(owner, principal_id, route)`` in one read: ``delete_lineage_owner`` and what its stored receipt names."""
    owner = delete_lineage_owner(conn, session_id)
    saved = create_receipt(conn, owner)
    try:
        receipt = decode(saved) if saved is not None else None
    except (TypeError, ValueError):
        receipt = None
    if not isinstance(receipt, dict):
        return owner, None, None
    principal, route = receipt.get("principal_id"), receipt.get("route")
    return owner, principal if isinstance(principal, str) else None, route if isinstance(route, str) else None


# ── the target advance and the compression adoption ──────────────────────


def routed_entry(conn: Any, route: str, tip: str) -> Optional[dict[str, Any]]:
    """``route``'s routing entry while it still targets ``tip``, else None."""
    entry = route_entry(conn, route)
    return entry if entry is not None and entry.get("session_id") == tip else None


def commit_local_target(conn: Any, receipt: dict[str, Any], routed: dict[str, Any]) -> None:
    """Store the receipt and its route's entry (when the route is still indexed) and bump the logical revision."""
    target = routed.get("session_id")
    conn.execute(_SET_ROUTE_ENTRY, (receipt["route"], canonical_json(routed), target if isinstance(target, str) else None))
    conn.execute(_SET_RECEIPT, (receipt["session_id"], canonical_json(receipt), *receipt_cells(receipt)))
    bump_lease(conn, receipt["session_id"], "revision")


def advance_local_target(conn: Any, parent_id: str, child_id: str, *, entry: Optional[dict[str, Any]] = None) -> None:
    """Advance the parent's local receipt to ``child_id`` and commit it with the route's entry:
    ``storage_unavailable`` for a receipt that does not match the parent or fails validation, ``admission_conflict``
    when the route no longer targets the parent. A parent outside a local conversation advances nothing."""
    parent = nodes(conn, [parent_id]).get(parent_id)
    if parent is None or not parent["chat_id"]:
        return
    logical_id = str(parent["chat_id"])
    raw = create_receipt(conn, logical_id)
    if raw is None:
        if logical_id.startswith("local-") or meta_value(conn, LEGACY_PREFIX + logical_id) is not None:
            raise unavailable()
        return
    try:
        receipt = decode(raw)
        if (receipt["session_id"] != logical_id or receipt["entry"]["session_id"] != parent_id
                or receipt["principal_id"] != parent["user_id"] or receipt["route"] != parent["session_key"]):
            raise unavailable()
        routed = routed_entry(conn, receipt["route"], parent_id)
        if routed is None:
            raise AuthorityRefusal("admission_conflict")
        candidate = dict(entry or routed, session_id=child_id)
        receipt["entry"] = candidate
        receipt["lineage"] = [*receipt.get("lineage", [logical_id]), child_id]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise unavailable() from exc
    validate_local_lineage(conn, receipt)
    commit_local_target(conn, receipt, candidate)


def _ended_by_compression(conn: Any, node_id: Any) -> bool:
    """Whether ``node_id`` names a node whose end reason is compression, read without its node projection."""
    if not node_id:
        return False
    return any(reason == END_REASON_COMPRESSION for (reason,) in conn.execute(_END_REASON, (str(node_id),)))


def _untracked_steps(graph: LineageNodes, conn: Any, tip: str, lineage: list[Any]) -> Optional[list[str]]:
    """Every compression step past ``tip`` in order; None when the chain leads back into itself. A tip that did not end
    by compression has no step (:func:`chain_step_of`), which its end reason alone shows when its node is not read yet.
    Each step's node is the child its parent's children read returned (``graph``), never read again."""
    steps: list[str] = []
    seen = {*(sid for sid in lineage if isinstance(sid, str)), tip}
    if not graph.holds(tip) and not _ended_by_compression(conn, tip):
        return steps
    current = graph.get(tip)
    for _ in range(_CHAIN_CAP):
        step = graph.step(current)
        if step is None:
            return steps
        if step in seen:
            return None
        seen.add(step)
        steps.append(step)
        current = graph.get(step)
    return steps


def adoptable_compression(conn: Any, receipt: Mapping[str, Any], graph: Optional[LineageNodes] = None,
                          ) -> Optional[tuple[list[str], dict[str, Any]]]:
    """``(steps, routed)`` when every compression step past the tip carries the receipt's route, owner and principal
    and the route still targets the tip, else None. ``graph`` keeps the nodes the walk read for the caller's
    validation of the adopted receipt."""
    graph = graph or LineageNodes(conn)
    tip = receipt["entry"]["session_id"]
    children = _untracked_steps(graph, conn, tip, receipt.get("lineage", [receipt["session_id"]]))
    if not children:
        return None
    identity = (receipt["route"], receipt["session_id"], receipt["principal_id"])
    found = graph.read(children)
    for child_id in children:
        child = found.get(child_id)
        if child is None or (child["session_key"], child["chat_id"], child["user_id"]) != identity:
            return None
    routed = routed_entry(conn, receipt["route"], tip)
    return (children, routed) if routed is not None else None


def with_adopted_compression(receipt: Mapping[str, Any], children: list[str]) -> dict[str, Any]:
    """``receipt`` as ``adopt_untracked_compression`` commits it: ``children`` appended to its lineage and its entry
    moved to the last one; the caller validates the copy."""
    return dict(receipt, entry=dict(receipt["entry"], session_id=children[-1]),
                lineage=[*receipt.get("lineage", [receipt["session_id"]]), *children])


# ── the legacy adoption arm ──────────────────────────────────────────────


def bind_legacy_target(conn: Any, receipt: Mapping[str, Any], *, own_profile: Optional[str],
                       owner: Optional[OwnerRule]) -> None:
    """Adopt an unrouted legacy local row as the receipt's target, after the ownership, chain, idle and not-yet-bound
    checks: the row takes the receipt's route and origin (a client app's label becomes ``desktop``) and the legacy
    binding record is written."""
    target = receipt["legacy_session_id"]
    if target != receipt["session_id"]:
        raise unavailable()
    found = read_rows(conn, [target])
    if not found:
        raise AuthorityRefusal("not_found")
    row = found[0]
    validate_legacy_row(own_profile, legacy_row(row), subject=receipt["principal_id"], rule=owner)
    imported = meta_value(conn, HISTORY_PREFIX + target)
    if imported is not None and not binding_names(imported, receipt["principal_id"], owner):
        raise ProofRejected("session", target)
    if chain_step_of(conn, nodes(conn, [target]).get(target)) is not None:
        raise AuthorityRefusal("admission_conflict")
    require_idle(conn, [target])
    if meta_value(conn, LEGACY_PREFIX + target) is not None:
        raise unavailable()
    label = "desktop" if client_history_row(legacy_row(row), owner) else row["source"]
    set_origin(conn, row, source=label, session_key=receipt["route"], chat_id=receipt["session_id"],
               user_id=receipt["principal_id"], chat_type="dm", origin_text=canonical_json(dict(receipt["entry"]["origin"])))
    conn.execute(_PUT_LEGACY, (LEGACY_PREFIX + target, canonical_json({
        "session_id": receipt["session_id"], "profile_id": receipt["profile_id"],
        "principal_id": receipt["principal_id"], "legacy_session_id": target})))


# ── the hand-off of moved receipts ───────────────────────────────────────


def _segment_root(conn: Any, segments: list[str], target: str) -> str:
    """The first row of ``target``'s ``/new`` segment: back through the compressions behind it."""
    if target not in segments:
        return target
    index = segments.index(target)
    found = nodes(conn, segments[:index])
    while index > 0 and (node := found.get(segments[index - 1])) is not None and node.end_reason == END_REASON_COMPRESSION:
        index -= 1
    return segments[index]


def _title_follows_head(conn: Any, owner: str, head: str) -> None:
    """The conversation's name moves to its head over a title of lower provenance there."""
    if head == owner:
        return
    rows = {row["id"]: row for row in read_rows(conn, [owner, head])}
    row, kept = rows.get(owner), rows.get(head)
    if row is None or not row["title"] or kept is None:
        return
    if kept["title"] and _TITLE_RANK.get(kept["title_source"], 0) >= _TITLE_RANK.get(row["title_source"], 0):
        return
    title, source = row["title"], row["title_source"]
    set_title_cells(conn, row, None, None)
    set_title_cells(conn, kept, title, source)
    set_views(conn, [kept["sid"]], hidden=int(bool(row["hidden"])))


def _moved_lineage(conn: Any, owner: str, stored: Any, shape: Optional[str]) -> Any:
    """A moved receipt's lineage as its decoded body names it: the typed lineage (an array's text) when set, the owner
    alone when the body is an object without one or no object, None (the receipt stays) for a NULL body or a lineage
    that is no array; a body whose ``lineage`` is an array the typed column does not hold is decoded as before."""
    if stored is not None:
        try:
            return json.loads(stored)
        except (TypeError, ValueError):
            return None
    if shape == "absent":
        return [owner]
    if shape == "array":
        return _stored_lineage(conn, owner)
    return None


def hand_off_moved(conn: Any, lanes: frozenset[str]) -> dict[str, tuple[str, str]]:
    """Retire every receipt whose current target row now carries another route and a source in ``lanes``, giving
    the conversation's other segments the lane identity of that target and moving its title to the head; a receipt
    with a malformed lineage stays. Returns owner to (target, source) for the receipts handed off."""
    handed: dict[str, tuple[str, str]] = {}
    now = time.time()
    wanted = json.dumps(sorted(lane for lane in lanes if isinstance(lane, str)))
    for owner, stored, shape, target, target_sid, source in conn.execute(_MOVED, (wanted,)).fetchall():
        lineage = _moved_lineage(conn, owner, stored, shape)
        if not isinstance(lineage, list) or not all(isinstance(sid, str) for sid in lineage):
            continue
        segments = list(dict.fromkeys([owner, *lineage]))
        conn.execute(_LANE, (target_sid, json.dumps(segments), now))
        bump_session_projection_revision(conn)
        _title_follows_head(conn, owner, _segment_root(conn, segments, target))
        handed[owner] = (target, source)
    for owner in handed:
        conn.execute(_DROP_RECEIPT, (owner,))
        conn.execute(_DROP_META, (LEGACY_PREFIX + owner,))
    return handed
