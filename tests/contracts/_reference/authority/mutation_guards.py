"""Mutation guards and the local snapshot of the runtime reference.

The local policy receipt is the binding reference's stored receipt; its validation is the binding reference's lineage walk. The transcript guard is the message reference's live-lease refusal, skipped on a row compression closed. :func:`delete_targets` is the delete target walk ``mutate(Delete)`` and ``delete_footprint`` run, over the binding reference's receipts and history bindings, the lineage reference's continuation rule and the session reference's delegate walk.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

from persistence.authority.runtime import LocalSnapshot, PreparedMutation
from session_rules.legacy_local import bindings_agree, login_owned_by, owners_agree
from persistence.core.errors import AuthorityRefusal
from persistence.core.identity import SessionId

from .._lease_fence import refuse_live_leases
from ..conversation.lineage import _CHAIN_CAP, _non_continuation
from . import admissions_rows as rows
from .bindings import _owner_user, _routed, binding_text, history_row
from .bindings_lineage import (
    HISTORY_PREFIX, RECEIPT_PREFIX, decode, delete_lineage_owner, recovered_local_lineage, validate_local_lineage,
)


def _states(authority: Mapping[str, Any], session_id: str, admission_statuses: tuple[str, ...]) -> set[str]:
    states = {r["status"] for r in authority["admissions"].values() if r["target_session_id"] == session_id and r["status"] in admission_statuses}
    states |= {w["status"] for w in authority["workers"].values() if w["session_id"] == session_id and w["status"] in ("registered", "running", "unknown")}
    return states


def _refuse(states: set[str]) -> None:
    if "unknown" in states:
        raise AuthorityRefusal("unknown_execution")
    if states:
        raise AuthorityRefusal("session_busy")


def _require_transcript_unleased(store: Any, tables: Mapping[str, Any], session_id: str, *, check_turn_lease: bool = True) -> None:
    row = tables.get("sessions", {}).get(session_id)
    if row is not None and row.get("end_reason") == "compression" and row.get("ended_at") is not None:
        return
    refuse_live_leases(store, store.scope, SessionId(session_id), check_turn_lease=check_turn_lease)


def require_not_executing(authority: Mapping[str, Any], session_ids: Iterable[str]) -> None:
    """A started or unknown admission, or a live worker, refuses."""
    for sid in session_ids:
        _refuse(_states(authority, sid, ("started", "unknown")))


def require_target_advanceable(store: Any, authority: Mapping[str, Any], tables: Mapping[str, Any], session_ids: Iterable[str]) -> None:
    """Executing work refuses, then a live transcript lease."""
    ids = list(session_ids)
    require_not_executing(authority, ids)
    for sid in ids:
        _require_transcript_unleased(store, tables, sid)


def require_idle(store: Any, authority: Mapping[str, Any], tables: Mapping[str, Any], session_ids: Iterable[str]) -> None:
    """Any queued, started or unknown admission or live worker refuses, then a live transcript lease, per id."""
    for sid in session_ids:
        _refuse(_states(authority, sid, ("queued", "started", "unknown")))
        _require_transcript_unleased(store, tables, sid)


def require_branchable(store: Any, authority: Mapping[str, Any], tables: Mapping[str, Any], session_ids: Iterable[str]) -> None:
    """Fence for a branch: unknown admissions/workers refuse ``unknown_execution``, and a live compression lock refuses; queued/started turns and turn leases are allowed."""
    ids = list(session_ids)
    for sid in ids:
        if "unknown" in _states(authority, sid, ("started", "unknown")):
            raise AuthorityRefusal("unknown_execution")
    for sid in ids:
        _require_transcript_unleased(store, tables, sid, check_turn_lease=False)


def _continuation_edges(sessions: Mapping[str, Any], session_id: str) -> list[str]:
    """The continuation children of ``session_id`` when compression ended it, and its parent when compression ended that."""
    row = sessions.get(session_id)
    edges = []
    if row is not None and row["end_reason"] == "compression":
        edges = [sid for sid, child in sessions.items() if child["parent_session_id"] == session_id and not _non_continuation(child, session_id)]
    parent_id = row["parent_session_id"] if row is not None else None
    parent = sessions.get(parent_id) if parent_id else None
    if parent is not None and parent["end_reason"] == "compression" and not _non_continuation(row, parent_id):
        edges.append(parent_id)
    return edges


def _same_history_owner(meta: Mapping[Any, Any], sessions: Mapping[str, Any], anchor_id: str, session_id: str, rule: Any) -> bool:
    """Whether a member shares the anchor's history owner: a routed member carries the anchor's user, route and chat; a routeless one a binding agreeing with the anchor's, and unbound it is legacy history or shares an unrouted anchor's source, with no owner stamp disagreeing with the anchor's under ``rule``."""
    anchor, row = sessions.get(anchor_id), sessions.get(session_id)
    if anchor is None or row is None:
        return False
    if _routed(row):
        return all(row[k] == anchor[k] for k in ("user_id", "session_key", "chat_id"))
    binding = binding_text(meta.get(HISTORY_PREFIX + session_id))
    if not bindings_agree(binding, binding_text(meta.get(HISTORY_PREFIX + anchor_id)), rule):
        return False
    routeless_peer = row["source"] == anchor["source"] and not _routed(anchor)
    row_owner = _owner_user(row, rule)
    return binding is not None or ((history_row(row, rule) or routeless_peer)
                                   and (row_owner in (None, "") or owners_agree(row_owner, anchor["user_id"], rule)
                                        or login_owned_by(row, anchor["user_id"], rule)))


def delete_targets(store: Any, authority: Mapping[str, Any], tables: Mapping[str, Any], session_id: str, rule: Any = None) -> list[str]:
    """The id, its local owner and the owner's validated receipt lineage (``storage_unavailable`` when it does not validate), then compression relatives of the same history owner and delegate subtrees to a fixed point; the id first, the rest sorted."""
    meta, sessions = authority["meta"], tables.get("sessions", {})
    targets = {session_id}
    owner = delete_lineage_owner(store, store.scope, meta, sessions, session_id)
    targets.add(owner)
    saved = meta.get(RECEIPT_PREFIX + owner)
    lineage: Any = None
    if saved is not None:
        receipt = decode(saved)
        validate_local_lineage(store, store.scope, meta, sessions, receipt)
        lineage = receipt.get("lineage", [session_id])
        targets.update(lineage)
    else:
        lineage = recovered_local_lineage(store, store.scope, sessions, owner)
        targets.update(lineage or ())
    local_chat = saved is not None or lineage is not None
    anchor = dict.fromkeys(targets, session_id)
    frontier = list(targets)
    for _ in range(_CHAIN_CAP):
        found: dict[str, str] = {}
        for sid in frontier:
            for nxt in _continuation_edges(sessions, sid):
                if nxt not in targets and nxt not in found and _same_history_owner(meta, sessions, anchor[sid], nxt, rule):
                    found[nxt] = anchor[sid]
        for sid in store.sessions._delegate_children(sessions, frontier):
            if sid not in targets:
                found.setdefault(sid, sid)
        if not found:
            break
        anchor.update(found)
        targets.update(found)
        frontier = list(found)
    if local_chat and any(sid not in targets for sid in _earlier_segments(store, sessions, owner)):
        raise AuthorityRefusal("permission_denied", field="session_id", detail="an earlier segment of this chat is not provably yours")
    return [session_id, *sorted(targets - {session_id})]


def _earlier_segments(store: Any, sessions: Mapping[str, Any], owner: str) -> list[str]:
    """The compression ancestors of a local chat's root, nearest first: rows an older version split off before the receipt."""
    found, current = [], owner
    while True:
        parent = (sessions.get(current) or {}).get("parent_session_id")
        if not parent or parent in found or parent == owner or store.lineage._chain_step(store.scope, sessions, parent) != current:
            return found
        found.append(parent)
        current = parent


def local_snapshot(store: Any, authority: Mapping[str, Any], tables: Mapping[str, Any], session_id: str, *, require_advanceable: bool = True) -> LocalSnapshot:
    """The receipt (``runtime_coordination_required`` without one), its validated target, the advanceable fence (when ``require_advanceable``), the target's revision."""
    receipt = rows.local_receipt(authority, session_id)
    if receipt is None:
        raise AuthorityRefusal("runtime_coordination_required")
    target = rows.physical_target(store, authority, tables, session_id)
    if require_advanceable:
        require_target_advanceable(store, authority, tables, list(dict.fromkeys([session_id, target])))
    revision = authority["sessions"].get(target, {}).get("revision", 0)
    return LocalSnapshot(receipt=copy.deepcopy(receipt), target=target, target_revision=revision)


def validate_prepared(store: Any, authority: Mapping[str, Any], tables: Mapping[str, Any], session_id: str, prepared: PreparedMutation | None) -> LocalSnapshot:
    """No prepared commit is ``runtime_coordination_required``; a snapshot that moved is ``revision_conflict``."""
    if not isinstance(prepared, PreparedMutation):
        raise AuthorityRefusal("runtime_coordination_required")
    current = local_snapshot(store, authority, tables, session_id)
    if current != prepared.snapshot:
        raise rows.revision_conflict(session_id)
    return current
