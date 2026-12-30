"""Picks and policy for the sqlite-v2 runtime authority, each on the caller's connection: the deferred model or
reasoning slot, a messaging chat's pick receipts, the policy commands a mutation commits on the local receipt, the
policy operations a session picked and the owner's refresh of an idle session's policy.

A session's deferred slot is the ``receipts`` row of kind ``deferred_pick`` at ``deferred_pick:<session id>``; its
``result_json`` is the slot text, byte-exact (every compare-and-set compares that text). A committed policy pick is the
mutation receipt of its request: ``policy_picks`` reads the session's receipts through ``receipts_session``.
"""

from __future__ import annotations

import json
import time
from typing import Any, Mapping, Optional

from persistence import AuthorityRefusal
from persistence.authority.runtime import DeferredPick, PreparedMutation, parse_mutation

from .. import sql_registry
from ..conversation._session_rows import read_rows
from ..conversation._session_writes import set_facets
from ..ddl.state import receipt_typed, receipt_typed_text
from ._runtime_core import bump, check_epoch, counters, replay, sqlite_payload_json, store_receipt
from ._runtime_guards import local_snapshot, require_idle, validate_prepared
from ._runtime_local import conversation_ids, receipt_of, write_receipt

__all__ = [
    "POLICY_HANDLERS", "checked_pick", "commit_chat_pick", "commit_refreshed_policy", "defer_pick", "deferred_slot", "fenced_counters",
    "forget_slot", "mark_slot_asked", "picks_on", "replace_slot",
]

_SLOT = sql_registry.declare(
    "runtime.slot", "hot read",
    "SELECT result_json FROM receipts WHERE key = 'deferred_pick:' || ?1 AND kind = 'deferred_pick'",
)
_PUT_SLOT = sql_registry.declare(
    "runtime.slot.put", "hot write",
    """INSERT INTO receipts(key, kind, session_id, result_json, created_at, r_session_id, r_lineage, r_target, r_route, r_operation, r_status, r_revision, r_branched)
    VALUES ('deferred_pick:' || ?1, 'deferred_pick', ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
    ON CONFLICT(key) DO UPDATE SET result_json = excluded.result_json, r_session_id = excluded.r_session_id, r_lineage = excluded.r_lineage, 
        r_target = excluded.r_target, r_route = excluded.r_route, r_operation = excluded.r_operation, r_status = excluded.r_status, r_revision = excluded.r_revision, r_branched = excluded.r_branched""",
)
_SWAP_SLOT = sql_registry.declare(
    "runtime.slot.swap", "hot write",
    """UPDATE receipts SET result_json = ?3, r_session_id = ?4, r_lineage = ?5, r_target = ?6, r_route = ?7, r_operation = ?8, r_status = ?9, r_revision = ?10, r_branched = ?11
    WHERE key = 'deferred_pick:' || ?1 AND kind = 'deferred_pick' AND result_json = ?2""",
)
_DROP_SLOT = sql_registry.declare(
    "runtime.slot.drop", "hot write",
    "DELETE FROM receipts WHERE key = 'deferred_pick:' || ?1 AND kind = 'deferred_pick'",
)
_FORGET_SLOT = sql_registry.declare(
    "runtime.slot.forget", "hot write",
    "DELETE FROM receipts WHERE key = 'deferred_pick:' || ?1 AND kind = 'deferred_pick' AND result_json = ?2",
)
# The policy operations the session's committed (not deferred) mutation receipts name, below revision ?2 when given.
_PICKED = sql_registry.declare(
    "runtime.picks", "user read",
    """SELECT r_operation FROM receipts INDEXED BY receipts_mutation_ops
    WHERE session_id = ?1 AND kind = 'mutation'
      AND r_operation IN ('model', 'reasoning', 'workspace')
      AND COALESCE(r_status, '') != 'deferred'
      AND r_session_id = ?1
      AND (?2 IS NULL OR r_revision < ?2)""",
)
_BRANCH_PARENT = sql_registry.declare(
    "runtime.picks.branch_parent", "user read",
    "SELECT from_session_id FROM links WHERE session_id = ?1 AND kind = 'branch'",
)
# The parent's revision at the branch that created ?2: the parent's branch receipt naming the child.
_BRANCHED_AT = sql_registry.declare(
    "runtime.picks.branched_at", "user read",
    """SELECT r_revision FROM receipts INDEXED BY receipts_mutation_ops
    WHERE session_id = ?1 AND kind = 'mutation' AND r_operation = 'branch'
      AND r_branched = ?2
    ORDER BY key LIMIT 1""",
    reason="sorts only the parent's branch receipts naming this child (one, bar a replayed branch): the first in key "
           "order, as the key-ordered receipts table answered before the typed index",
    expect="receipts_mutation_ops",
)


# ── the deferred slot ────────────────────────────────────────────────────


def deferred_slot(conn: Any, session_id: str) -> Optional[str]:
    row = conn.execute(_SLOT, (session_id,)).fetchone()
    return None if row is None else row[0]


def _put_slot(conn: Any, session_id: str, value: Any) -> None:
    text = sqlite_payload_json(value)
    conn.execute(_PUT_SLOT, (session_id, text, time.time(), *receipt_typed(value, text)))


def defer_pick(conn: Any, *, epoch: int, key: str, digest: str, session_id: str, pick: DeferredPick) -> dict[str, Any]:
    """Keep ``pick`` (already validated) in the session's slot under its receipt; an exact retry returns the receipt."""
    check_epoch(conn, epoch)
    replayed = replay(conn, key, digest)
    if replayed is not None:
        return replayed
    found = counters(conn, session_id)
    if found is None:
        raise AuthorityRefusal("not_found")
    payload = json.loads(sqlite_payload_json(dict(pick.payload)))
    entry = {"principal_id": pick.principal_id, "request_id": pick.request_id, "payload": payload,
             "application_id": "deferred-pick:" + pick.request_id}
    stored = deferred_slot(conn, session_id)
    current = json.loads(stored) if stored else {}
    if pick.operation == "reasoning":
        current.get("payload", {}).pop("reasoning", None)  # this level is newer than the one picked with the model
        value, picked = {**current, "reasoning": entry}, {"effort": payload["effort"]}
    else:
        # A level picked with this model is newer than one deferred before it, which it drops.
        older = "reasoning" in current and "reasoning" not in payload
        value = {**entry, **({"reasoning": current["reasoning"]} if older else {})}
        picked = {"model": pick.shown or payload["model"]}
    result = {"session_id": session_id, "operation": pick.operation, "status": "deferred", **picked,
              "revision": found[0], "execution_generation": found[1]}
    _put_slot(conn, session_id, value)
    return store_receipt(conn, key, digest, result, principal_id=pick.principal_id, session_id=session_id,
                         request_id=pick.request_id)


def forget_slot(conn: Any, session_id: str, stored: str) -> None:
    conn.execute(_FORGET_SLOT, (session_id, stored))


def replace_slot(conn: Any, session_id: str, stored: str, value: str) -> None:
    conn.execute(_SWAP_SLOT, (session_id, stored, value, *receipt_typed_text(value)))


def mark_slot_asked(stored: str, confirm: str) -> str:
    """The slot text ``stored`` with ``awaiting_confirm`` set; ``invalid_params`` when ``stored`` is no JSON object."""
    try:
        pick = json.loads(stored)
    except (TypeError, ValueError) as exc:
        raise AuthorityRefusal("invalid_params") from exc
    if not isinstance(pick, dict):
        raise AuthorityRefusal("invalid_params")
    return sqlite_payload_json({**pick, "awaiting_confirm": confirm})


# ── chat picks ───────────────────────────────────────────────────────────


def fenced_counters(conn: Any, session_id: str, expected_revision: int, expected_generation: int) -> tuple[int, int]:
    """The session's ``(revision, generation)`` when they are the expected ones: ``not_found``, ``revision_conflict``
    or ``stale_generation`` otherwise."""
    found = counters(conn, session_id)
    if found is None:
        raise AuthorityRefusal("not_found")
    if found[0] != expected_revision:
        raise AuthorityRefusal("revision_conflict")
    if found[1] != expected_generation:
        raise AuthorityRefusal("stale_generation")
    return found


def commit_chat_pick(conn: Any, *, epoch: int, key: str, digest: str, session_id: str, request_id: str,
                     expected_revision: int, expected_generation: int, result: Mapping[str, Any]) -> dict[str, Any]:
    check_epoch(conn, epoch)
    replayed = replay(conn, key, digest)
    if replayed is not None:
        return replayed
    fenced_counters(conn, session_id, expected_revision, expected_generation)
    bump(conn, [session_id])
    found = counters(conn, session_id)
    committed = {**dict(result), "revision": 0 if found is None else found[0]}
    return store_receipt(conn, key, digest, committed, session_id=session_id, request_id=request_id)


# ── policy picks and the committed policy ────────────────────────────────


def picks_on(conn: Any, session_id: str, before: Optional[int] = None) -> set[str]:
    """The policy operations committed for ``session_id`` (below revision ``before``), plus its local receipt's
    ``picks``, or, for a branch whose receipt predates that field, its parent's picks as they stood at the branch."""
    picked = {row[0] for row in conn.execute(_PICKED, (session_id, before)).fetchall()}
    try:
        receipt = receipt_of(conn, session_id)
    except AuthorityRefusal:
        receipt = None
    if receipt is None:
        return picked
    if isinstance(receipt.get("picks"), list):
        return picked | {p for p in receipt["picks"] if isinstance(p, str)}
    parent = conn.execute(_BRANCH_PARENT, (session_id,)).fetchone()
    if parent is None or parent[0] is None:
        return picked
    at = conn.execute(_BRANCHED_AT, (parent[0], session_id)).fetchone()
    return picked | picks_on(conn, parent[0], at[0]) if at is not None and at[0] is not None else picked


def _commit_policy(conn: Any, session_id: str, prepared: Optional[PreparedMutation], now: float) -> tuple[Any, int]:
    """Write the prepared policy over the snapshot it was derived from and bump the session's generation."""
    snapshot = validate_prepared(conn, session_id, prepared)
    assert prepared is not None
    write_receipt(conn, session_id, {**dict(snapshot.receipt), "policy": prepared.values["policy"]}, now)
    bump(conn, [session_id], "generation")
    found = counters(conn, session_id)
    return snapshot, 0 if found is None else found[1]


def commit_refreshed_policy(conn: Any, *, epoch: int, session_id: str, old: Mapping[str, Any], new: Mapping[str, Any],
                            generation: int) -> int:
    """The owner's refresh of an idle session: ``new`` replaces exactly ``old`` at ``generation``; returns the next
    generation."""
    check_epoch(conn, epoch)
    snapshot = local_snapshot(conn, session_id)
    require_idle(conn, [session_id, snapshot.target])
    found = counters(conn, session_id)
    if snapshot.receipt.get("policy") != dict(old) or found is None or found[1] != generation:
        raise AuthorityRefusal("revision_conflict")
    policy = json.loads(sqlite_payload_json(dict(new)))
    return _commit_policy(conn, session_id, PreparedMutation(snapshot, {"policy": policy}), time.time())[1]


def _target_row(conn: Any, target: str) -> Any:
    found = read_rows(conn, [target])
    if not found:
        raise AuthorityRefusal("storage_unavailable")
    return found[0]


def _model(conn: Any, session_id: str, payload: Mapping[str, Any], prepared: Any, now: float) -> tuple[set[str], dict]:
    snapshot, generation = _commit_policy(conn, session_id, prepared, now)
    policy = prepared.values["policy"]
    model, provider = policy["model"], json.loads(policy["config_json"])["model"]["provider"]
    # The transcript and cached prompt stay byte-stable: the target takes the model and provider only.
    row = _target_row(conn, snapshot.target)
    set_facets(conn, row, {"model": model, "model_config_json": json.dumps({**row.config, "provider": provider})},
               "model", now=now)
    # This selection supersedes a deferred model pick; a level deferred beside it stays unless this one carries its own.
    stored = deferred_slot(conn, session_id)
    level = json.loads(stored).get("reasoning") if stored is not None and "reasoning" not in payload else None
    if level is None:
        conn.execute(_DROP_SLOT, (session_id,))
    else:
        _put_slot(conn, session_id, {"reasoning": level})
    return {session_id, snapshot.target}, {"model": model, "provider": provider, "execution_generation": generation,
                                           **({"effort": payload["reasoning"]} if "reasoning" in payload else {})}


def _reasoning(conn: Any, session_id: str, payload: Mapping[str, Any], prepared: Any,
               now: float) -> tuple[set[str], dict]:
    snapshot, generation = _commit_policy(conn, session_id, prepared, now)
    # This level is newer than any waiting for a turn boundary, beside or inside a deferred model pick.
    stored = deferred_slot(conn, session_id)
    if stored is not None:
        pick = json.loads(stored)
        pick.pop("reasoning", None)
        pick.get("payload", {}).pop("reasoning", None)
        if "application_id" in pick:
            _put_slot(conn, session_id, pick)
        else:
            conn.execute(_DROP_SLOT, (session_id,))
    return {session_id, snapshot.target}, {"effort": payload["effort"], "execution_generation": generation}


def _workspace(conn: Any, session_id: str, payload: Mapping[str, Any], prepared: Any,
               now: float) -> tuple[set[str], dict]:
    """The policy and every row of the conversation move together: the workspace replaces cwd and git, never merges."""
    snapshot, generation = _commit_policy(conn, session_id, prepared, now)
    cwd, git = prepared.values["policy"]["cwd"], prepared.values["git"]
    branch, root = git["branch"] or None, git["root"] or None
    ids = list(dict.fromkeys([*conversation_ids(conn, session_id), snapshot.target]))
    for row in read_rows(conn, ids):
        set_facets(conn, row, {"cwd": cwd, "git_branch": branch, "git_repo_root": root}, "workspace", now=now,
                   always=True)
    return {session_id, snapshot.target}, {"cwd": cwd, "branch": branch, "git_repo_root": root,
                                           "execution_generation": generation}


def _editor_mcp(conn: Any, session_id: str, payload: Mapping[str, Any], prepared: Any,
                now: float) -> tuple[set[str], dict]:
    snapshot, generation = _commit_policy(conn, session_id, prepared, now)
    return {session_id, snapshot.target}, {"tools_changed": prepared.values["tools_changed"],
                                           "mcp_servers": prepared.values["mcp_servers"],
                                           "execution_generation": generation}


def _edit_policy(conn: Any, session_id: str, payload: Mapping[str, Any], prepared: Any,
                 now: float) -> tuple[set[str], dict]:
    snapshot, generation = _commit_policy(conn, session_id, prepared, now)
    return {session_id, snapshot.target}, {"edit_approval_policy": payload["policy"],
                                           "execution_generation": generation}


#: The policy commands' handlers: ``(conn, session_id, payload, prepared, now) -> (affected ids, projection)``.
POLICY_HANDLERS = {"model": _model, "reasoning": _reasoning, "workspace": _workspace, "editor_mcp": _editor_mcp,
                   "edit_policy": _edit_policy}


def checked_pick(pick: DeferredPick) -> None:
    """A deferred pick's operation and payload as ``parse_mutation`` takes them (``invalid_params`` otherwise)."""
    parse_mutation(pick.operation, dict(pick.payload))
