"""Local conversations and history control for the sqlite-v2 runtime authority, each on the caller's connection: the
creation receipt's lineage check, a conversation's physical target, the advance of a receipt to a new target, and the
history-control record a claim or an import writes and the delete walk reads.

A local conversation's creation receipt is the ``receipts`` row of kind ``create`` at ``create:<creation id>``
(``entry.session_id`` its current target, ``lineage`` its segments from the root); its route is the ``routes`` row of
scope ``''`` keyed by the receipt's ``route``. An unbound legacy row's history-control record is the ``state_meta``
value at ``gateway.history_control.v1.<id>``: the compact JSON ``[profile_id, subject]`` of the actor that claimed it.
The lineage rules are the ones the bindings repository enforces for the same receipts (``chain_step`` over the session
graph's nodes, one statement per hop).
"""

from __future__ import annotations

import json
from itertools import pairwise
from typing import Any, Mapping, Optional, Sequence

from persistence import AuthorityRefusal
from persistence.authority.bindings import local_session_id
from persistence.authority.vocabulary import OwnerRule
from persistence.conversation.sessions import END_REASON_COMPRESSION
from persistence.core.canonical import canonical_json
from session_rules.legacy_local import (
    binding_names, bindings_agree, legacy_account_label, legacy_history_row, login_owned_by, owners_agree,
)

from .. import sql_registry
from ..conversation._session_graph import Node, chain_step, children_of, nodes
from ..ddl.state import receipt_typed
from ._local import local_lineage_owner
from ._runtime_core import bump

__all__ = [
    "HISTORY_PREFIX",
    "advance_local_target",
    "chain_step_of",
    "claim_history",
    "conversation_ids",
    "foreign_parent",
    "history_binding",
    "history_cells",
    "import_history",
    "physical_target",
    "receipt_of",
    "route_entry",
    "same_history_owner",
    "unavailable",
    "validate_local_lineage",
    "write_receipt",
    "write_route",
]

HISTORY_PREFIX = "gateway.history_control.v1."
LEGACY_PREFIX = "gateway.local_legacy.v1:"

_RECEIPT = sql_registry.declare(
    "runtime.local.receipt", "hot read",
    "SELECT r.result_json FROM receipts r INDEXED BY p1_receipts_key WHERE r.key = 'create:' || ?1 AND r.kind = 'create'",
)
_PUT_RECEIPT = sql_registry.declare(
    "runtime.local.receipt.put", "hot write",
    """INSERT INTO receipts(key, kind, session_id, result_json, created_at, r_session_id, r_lineage, r_target, r_route, r_operation, r_status, r_revision, r_branched)
    VALUES ('create:' || ?1, 'create', ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
    ON CONFLICT(key) DO UPDATE SET result_json = excluded.result_json, r_session_id = excluded.r_session_id, r_lineage = excluded.r_lineage, 
        r_target = excluded.r_target, r_route = excluded.r_route, r_operation = excluded.r_operation, r_status = excluded.r_status, r_revision = excluded.r_revision, r_branched = excluded.r_branched""",
)
_META = sql_registry.declare(
    "runtime.local.meta", "hot read", "SELECT m.value AS stored FROM state_meta m WHERE m.key = ?1",
)
_PUT_META = sql_registry.declare(
    "runtime.local.meta.put", "hot write", "INSERT INTO state_meta(key, value, updated_at) VALUES (?1, ?2, ?3)",
)
_ROUTE = sql_registry.declare(
    "runtime.local.route", "hot read", "SELECT r.entry_text FROM routes r WHERE r.route_scope = '' AND r.session_key = ?1",
)
_PUT_ROUTE = sql_registry.declare(
    "runtime.local.route.put", "hot write",
    """INSERT INTO routes(route_scope, session_key, entry_text, session_ref, updated_at) VALUES ('', ?1, ?2, ?3, ?4)
    ON CONFLICT(route_scope, session_key) DO UPDATE SET entry_text = excluded.entry_text,
        session_ref = excluded.session_ref, updated_at = excluded.updated_at""",
)
_SET_ROUTE = sql_registry.declare(
    "runtime.local.route.set", "hot write",
    "UPDATE routes SET entry_text = ?2, session_ref = ?3, updated_at = ?4 WHERE route_scope = '' AND session_key = ?1",
)
# The history-relevant cells of one stored session (its origin), as the legacy-history rules read them.
_ORIGIN = sql_registry.declare(
    "runtime.local.origin", "hot read",
    """SELECT o.source, o.user_id, o.session_key, o.chat_id, o.origin_text, o.profile_name
    FROM sessions s LEFT JOIN session_origins o ON o.session_id = s.id WHERE s.id = ?1""",
)
# The same cells and the history-control record of each session of a JSON array, in one read each.
_ORIGINS = sql_registry.declare(
    "runtime.local.origins", "user read",
    """SELECT s.id, o.source, o.user_id, o.session_key, o.chat_id, o.origin_text, o.profile_name
    FROM json_each(?1) j CROSS JOIN sessions s ON s.id = j.value LEFT JOIN session_origins o ON o.session_id = s.id""",
    reason="the json_each argument is one walk step's anchors and candidates; each id is a primary-key seek",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
_BINDINGS = sql_registry.declare(
    "runtime.local.bindings", "user read",
    """SELECT substr(m.key, 28), m.value FROM json_each(?1) j
    CROSS JOIN state_meta m INDEXED BY sqlite_autoindex_state_meta_1 ON m.key = 'gateway.history_control.v1.' || j.value""",
    reason="the json_each argument is one walk step's anchors and candidates; each id is a unique-key seek",
    expect="SEARCH m USING INDEX sqlite_autoindex_state_meta_1 (key=?)",
)


def unavailable() -> AuthorityRefusal:
    return AuthorityRefusal("storage_unavailable")


def _decode(raw: Any) -> Any:
    if not isinstance(raw, str):
        raise ValueError("stored receipt is not text")
    return json.loads(raw)


def receipt_of(conn: Any, creation_id: str) -> Optional[dict[str, Any]]:
    """The stored creation receipt of ``creation_id``, None when absent; one that does not decode to an object is
    ``storage_unavailable``."""
    row = conn.execute(_RECEIPT, (creation_id,)).fetchone()
    if row is None:
        return None
    try:
        value = _decode(row[0])
    except ValueError as exc:
        raise unavailable() from exc
    if not isinstance(value, dict):
        raise unavailable()
    return value


def write_receipt(conn: Any, creation_id: str, receipt: Mapping[str, Any], now: float) -> None:
    body = dict(receipt)
    text = canonical_json(body)
    conn.execute(_PUT_RECEIPT, (creation_id, text, now, *receipt_typed(body, text)))


def route_entry(conn: Any, route: str) -> Optional[dict[str, Any]]:
    """The routing entry ``route`` holds, decoded, or None (absent, or not an object)."""
    row = conn.execute(_ROUTE, (route,)).fetchone()
    if row is None:
        return None
    try:
        entry = json.loads(row[0])
    except (TypeError, ValueError):
        return None
    return entry if isinstance(entry, dict) else None


def write_route(conn: Any, route: str, entry: Mapping[str, Any], now: float) -> None:
    target = entry.get("session_id")
    conn.execute(_PUT_ROUTE, (route, canonical_json(dict(entry)), target if isinstance(target, str) else None, now))


# ── the lineage check ────────────────────────────────────────────────────


def _descent(child: Node) -> bool:
    """A child a forward chain step may take: no fork marker at all, not a tool row."""
    return child.source != "tool" and not child.has_any_fork_marker()


def chain_step_of(conn: Any, node: Optional[Node]) -> Optional[str]:
    """The compression chain step from ``node`` (its preferred continuation), else None."""
    if node is None or node.end_reason != END_REASON_COMPRESSION:
        return None
    return chain_step(node, children_of(conn, node), _descent)


def _lineage_root(conn: Any, receipt: Mapping[str, Any]) -> str:
    """The receipt's root: its legacy session id when it binds one (``storage_unavailable`` unless that is its own id
    and the stored legacy binding matches), else its session id."""
    root = receipt.get("legacy_session_id", receipt["session_id"])
    if "legacy_session_id" in receipt:
        if root != receipt["session_id"]:
            raise unavailable()
        expected = {k: receipt[k] for k in ("session_id", "profile_id", "principal_id", "legacy_session_id")}
        row = conn.execute(_META, (LEGACY_PREFIX + str(root),)).fetchone()
        try:
            stored = _decode(None if row is None else row[0])
        except ValueError as exc:
            raise unavailable() from exc
        if stored != expected:
            raise unavailable()
    return str(root)


def validate_local_lineage(conn: Any, receipt: Mapping[str, Any]) -> str:
    """The validated receipt lineage's tip, else ``storage_unavailable``: the id is the local identity (or the legacy
    binding matches), the lineage is non-empty, duplicate-free and runs from the root to ``entry['session_id']``, each
    hop is a reset continuation or the compression chain step, and the tip has no chain step."""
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
    found = nodes(conn, lineage)
    for parent_id, child_id in pairwise(lineage):
        parent, child = found.get(parent_id), found.get(child_id)
        if parent is None or child is None or child.parent_id != parent_id:
            raise unavailable()
        if parent.end_reason == "session_reset":
            valid = child.config.get("_reset_from") == parent_id
        else:
            valid = parent.end_reason == END_REASON_COMPRESSION and chain_step_of(conn, parent) == child_id
        if not valid:
            raise unavailable()
    if chain_step_of(conn, found.get(lineage[-1])) is not None:
        raise unavailable()
    return str(lineage[-1])


def physical_target(conn: Any, session_id: str) -> str:
    """A local owner's current transcript (its validated receipt's tip), else ``session_id`` itself."""
    receipt = receipt_of(conn, session_id)
    if receipt is None:
        return session_id
    if receipt.get("session_id") != session_id:
        raise unavailable()
    return validate_local_lineage(conn, receipt)


def conversation_ids(conn: Any, session_id: str) -> list[str]:
    """The local owner of ``session_id`` and its receipt lineage, in order without repeats; ``[session_id]`` outside a
    local conversation."""
    owner = local_lineage_owner(conn, session_id)
    try:
        receipt = receipt_of(conn, owner)
    except AuthorityRefusal:
        receipt = None
    lineage = receipt.get("lineage") if receipt is not None else None
    if not isinstance(lineage, list):
        return [session_id]
    return list(dict.fromkeys([owner, *(sid for sid in lineage if isinstance(sid, str))]))


def advance_local_target(conn: Any, parent_id: str, child_id: str, now: float, *,
                         entry: Optional[Mapping[str, Any]] = None) -> None:
    """Advance the local receipt whose current target is ``parent_id`` to ``child_id`` (lineage and entry), move its
    route's entry with it and advance the owner's revision: ``storage_unavailable`` for a receipt that does not name
    the parent or fails validation, ``admission_conflict`` when the route no longer targets the parent. A parent outside
    a local conversation advances nothing."""
    parent = nodes(conn, [parent_id]).get(parent_id)
    if parent is None or not parent["chat_id"]:
        return
    logical_id = str(parent["chat_id"])
    receipt = receipt_of(conn, logical_id)
    if receipt is None:
        if logical_id.startswith("local-") or conn.execute(_META, (LEGACY_PREFIX + logical_id,)).fetchone():
            raise unavailable()
        return
    try:
        if (receipt["session_id"] != logical_id or receipt["entry"]["session_id"] != parent_id
                or receipt["principal_id"] != parent["user_id"] or receipt["route"] != parent["session_key"]):
            raise unavailable()
        routed = route_entry(conn, receipt["route"])
        if routed is None or routed.get("session_id") != parent_id:
            raise AuthorityRefusal("admission_conflict")
        candidate = dict(entry or routed, session_id=child_id)
        receipt = dict(receipt, entry=candidate, lineage=[*receipt.get("lineage", [logical_id]), child_id])
    except (KeyError, TypeError, AttributeError) as exc:
        raise unavailable() from exc
    validate_local_lineage(conn, receipt)
    conn.execute(_SET_ROUTE, (receipt["route"], canonical_json(candidate), child_id, now))
    write_receipt(conn, logical_id, receipt, now)
    bump(conn, [logical_id])


# ── history control ──────────────────────────────────────────────────────


def history_binding(conn: Any, session_id: str) -> Optional[str]:
    row = conn.execute(_META, (HISTORY_PREFIX + session_id,)).fetchone()
    return None if row is None else row[0]


def _origin(conn: Any, session_id: str) -> Optional[dict[str, Any]]:
    """The stored session's history cells as the legacy rules name them, None for an id no session row holds."""
    row = conn.execute(_ORIGIN, (session_id,)).fetchone()
    if row is None:
        return None
    return dict(zip(("source", "user_id", "session_key", "chat_id", "origin_json", "profile_name"), row))


def _routed(row: Mapping[str, Any]) -> bool:
    return bool(row["session_key"] or row["chat_id"] or row["origin_json"])


def _history_row(row: Mapping[str, Any], owner: Optional[OwnerRule]) -> bool:
    """Owner history a sidebar edit may claim: an import, or legacy history of a local surface (or a client app's)."""
    return row["source"] == "import" or legacy_history_row(dict(row), owner)


def _owner_user(row: Mapping[str, Any], owner: Optional[OwnerRule]) -> Any:
    """The row's owner identity; a Desktop/client-app Nous-account label is none."""
    return None if legacy_account_label(dict(row), rule=owner) else row["user_id"]


def _binding_text(profile_id: str, subject: str) -> str:
    return json.dumps([profile_id, subject], separators=(",", ":"))


def claim_history(conn: Any, actor: Any, session_id: str, owner: Optional[OwnerRule], now: float) -> None:
    """Claim the row's unbound legacy history for ``actor`` (``permission_denied`` for a row holding no claimable
    history, another owner's, or an actor that may not create)."""
    row = _origin(conn, session_id)
    if row is None or _routed(row):
        raise AuthorityRefusal("permission_denied")
    saved = history_binding(conn, session_id)
    if saved is not None:
        if not binding_names(saved, actor.subject, owner):
            raise AuthorityRefusal("permission_denied")
        return
    if not _history_row(row, owner):
        raise AuthorityRefusal("permission_denied")
    if _owner_user(row, owner) and not login_owned_by(row, actor.subject, owner):
        raise AuthorityRefusal("permission_denied")
    if not actor.may_create:
        raise AuthorityRefusal("permission_denied")
    conn.execute(_PUT_META, (HISTORY_PREFIX + session_id, _binding_text(actor.profile_id, actor.subject), now))


def import_history(conn: Any, actor: Any, session_ids: Sequence[str], now: float) -> None:
    """Bind each of the import's ids no session row holds yet to ``actor``."""
    binding = _binding_text(actor.profile_id, actor.subject)
    for sid in session_ids:
        if _origin(conn, sid) is None and history_binding(conn, sid) is None:
            conn.execute(_PUT_META, (HISTORY_PREFIX + sid, binding, now))


def history_cells(conn: Any, session_ids: Sequence[str]) -> dict[str, tuple[dict[str, Any], Optional[str]]]:
    """Each stored session's history cells and history-control record (absent ids are left out), in two reads."""
    ids = json.dumps(sorted(set(session_ids)))
    keys = ("source", "user_id", "session_key", "chat_id", "origin_json", "profile_name")
    rows = {row[0]: dict(zip(keys, row[1:])) for row in conn.execute(_ORIGINS, (ids,)).fetchall()}
    bound = dict(conn.execute(_BINDINGS, (ids,)).fetchall())
    return {sid: (row, bound.get(sid)) for sid, row in rows.items()}


def same_history_owner(cells: Mapping[str, tuple[dict[str, Any], Optional[str]]], anchor_id: str, session_id: str,
                       rule: Optional[OwnerRule]) -> bool:
    """Whether chain member ``session_id`` is history the authorizer of ``anchor_id`` controls (``cells`` is
    :func:`history_cells` of both): a routed member carries the anchor's user, route and chat; a routeless one a binding
    agreeing with the anchor's, and unbound it is legacy history or shares an unrouted anchor's source, with no owner
    stamp disagreeing with the anchor's under ``rule``."""
    if anchor_id not in cells or session_id not in cells:
        return False
    (anchor, anchor_binding), (row, binding) = cells[anchor_id], cells[session_id]
    if _routed(row):
        return all(row[k] == anchor[k] for k in ("user_id", "session_key", "chat_id"))
    if not bindings_agree(binding, anchor_binding, rule):
        return False
    routeless_peer = row["source"] == anchor["source"] and not _routed(anchor)
    row_owner = _owner_user(row, rule)
    return binding is not None or ((_history_row(row, rule) or routeless_peer)
                                   and (row_owner in (None, "") or owners_agree(row_owner, anchor["user_id"], rule)
                                        or login_owned_by(row, anchor["user_id"], rule)))


def foreign_parent(conn: Any, child_id: str, parent_id: str, rule: Optional[OwnerRule]) -> bool:
    """Whether an imported child's parent outside the payload is history another owner controls (no binding, or one
    not agreeing with the child's under ``rule``)."""
    parent = history_binding(conn, parent_id)
    return parent is None or not bindings_agree(parent, history_binding(conn, child_id), rule)
