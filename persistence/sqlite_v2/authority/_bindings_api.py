"""API route bindings and the history-control reads of the sqlite-v2 bindings repository, each on the caller's
connection: the binding write, the stored binding receipt, the declared conversation key registry, the import-binding
text of one or many ids (one ``state_meta`` read by full key) and the history authorization.

Stored owners and bindings compare through ``session_rules.legacy_local`` under the caller's ``OwnerRule``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Mapping, Optional, Sequence

from persistence import AuthorityRefusal, ProofRejected, SessionId
from persistence.authority.admissions import AdmissionGate, raise_gate
from persistence.authority.bindings import NewApiBinding, api_generation_id
from persistence.authority.vocabulary import OwnerRule
from persistence.conversation.sessions import NewSession
from persistence.core.canonical import canonical_json
from session_rules.legacy_local import (
    binding_names, legacy_account_label, legacy_history_row, login_owned_by, same_owner,
)

from .. import sql_registry
from ..conversation._session_rows import read_rows
from ..conversation._session_writes import create_in_txn, is_retired, set_origin, set_views, title_holder
from ..ddl.state import RECEIPT_TYPED, receipt_typed
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._bindings_lineage import legacy_row
from ._bindings_store import BIND_PREFIX, HISTORY_PREFIX, route_entry, write_route

__all__ = [
    "authorize_history", "bind_api", "declared_session", "history_binding", "history_bindings", "stored_api_binding",
]

# Main's logger name for API route warnings.
logger = logging.getLogger("gateway.session_api")

_HISTORY_PREFIX_LEN = len(HISTORY_PREFIX)

_RECEIPT_RESULT = sql_registry.declare(
    "bindings.api.receipt", "hot read", "SELECT result_json FROM receipts WHERE key = ?1 AND kind = ?2",
)
_DECLARED = sql_registry.declare(
    "bindings.api.declared", "hot read",
    "SELECT session_id FROM receipts WHERE key = 'declared_key:' || ?1 AND kind = 'declared_key'",
)
_RESERVE_KEY = sql_registry.declare(
    "bindings.api.declare", "hot write",
    """INSERT INTO receipts(key, kind, session_id, created_at) VALUES ('declared_key:' || ?1, 'declared_key', ?2, ?3)
    ON CONFLICT(key) DO NOTHING""",
)
_PUT_BINDING = sql_registry.declare(
    "bindings.api.put", "hot write",
    f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {', '.join(RECEIPT_TYPED)})"
    " VALUES ('bind:' || ?1, 'bind', ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
)
_KEEP_RETIRED = sql_registry.declare(
    "bindings.api.keep_retired", "hot write",
    "UPDATE receipts SET expiring = 0 WHERE key = 'retired_session:' || ?1 AND kind = 'retired_session'",
)
_SET_TITLE = sql_registry.declare(
    "bindings.api.title", "hot write", "UPDATE sessions SET title = ?2 WHERE id = ?1",
)
_HISTORY_ONE = sql_registry.declare(
    "bindings.history.one", "user read", "SELECT value FROM state_meta WHERE key = 'gateway.history_control.v1.' || ?1",
)
# One batch read by the full key (a seek of the state_meta UNIQUE key index per id), the prefix stripped in Python.
# The seek is pinned: an analyzed small state_meta is otherwise scanned.
_HISTORY_MANY = sql_registry.declare(
    "bindings.history.many", "user read",
    """SELECT m.key, m.value FROM json_each(?1) j
    CROSS JOIN state_meta m INDEXED BY sqlite_autoindex_state_meta_1
      ON m.key = 'gateway.history_control.v1.' || j.value""",
    reason="one unique-key seek per requested id (the caller's JSON array of ids)",
    expect="SEARCH m USING INDEX sqlite_autoindex_state_meta_1 (key=?)",
)


# ── API bindings ─────────────────────────────────────────────────────────


def stored_api_binding(conn: Any, session_id: str) -> Optional[dict[str, Any]]:
    """The stored API binding receipt of ``session_id`` decoded, or None."""
    row = conn.execute(_RECEIPT_RESULT, (BIND_PREFIX + session_id, "bind")).fetchone()
    return None if row is None or row[0] is None else json.loads(row[0])


def declared_session(conn: Any, key: str) -> Optional[str]:
    """The session the declared conversation key ``key`` is registered to, else None."""
    row = conn.execute(_DECLARED, (key,)).fetchone()
    return None if row is None else row[0]


def _reserve_key(conn: Any, key: str, session_id: str, now: float) -> None:
    holder = declared_session(conn, key)
    if holder is not None and holder != session_id:
        raise AuthorityRefusal("admission_conflict")
    conn.execute(_RESERVE_KEY, (key, session_id, now))


def _keep_passed_fences(conn: Any, walked_from: str, session_id: str) -> bool:
    """Whether every ``api_generation_id(walked_from, n)`` before ``session_id`` is still retired; each passed marker
    loses its sweep expiry."""
    generation = 0
    while (sid := api_generation_id(walked_from, generation)) != session_id:
        if not is_retired(conn, sid):
            return False
        conn.execute(_KEEP_RETIRED, (sid,))
        generation += 1
    return True


def _heal_replacement(conn: Any, caller: str, holder: str) -> bool:
    """A route naming another session is the stale-route heal's replacement unless that session has its own binding:
    the caller takes it back."""
    if stored_api_binding(conn, holder) is not None:
        return False
    logger.warning("API route of %s taken back from heal replacement %s", caller, holder)
    return True


def bind_api(conn: Any, *, binding: NewApiBinding, gate: AdmissionGate, walked_from: Optional[str],
             now: float) -> None:
    """``SessionBindingRepository.bind_api`` after the epoch check, inside the caller's write."""
    sid, route, storage_source = str(binding.session_id), binding.route, binding.storage_source
    raise_gate(gate)
    if is_retired(conn, sid):
        raise AuthorityRefusal("not_found")
    if walked_from and not _keep_passed_fences(conn, str(walked_from), sid):
        raise AuthorityRefusal("chain_moved")
    saved = stored_api_binding(conn, sid)
    if saved is not None:
        if saved.get("storage_source", "api_server") != storage_source:
            raise ProofRejected("session", sid)
        if binding.declared_key and saved.get("declared_key") != binding.declared_key:
            raise AuthorityRefusal("admission_conflict")
        return
    receipt = dict(binding.receipt)
    if binding.declared_key:
        _reserve_key(conn, binding.declared_key, sid, now)
    found = read_rows(conn, [sid])
    row = found[0] if found else None
    if row is not None and row["source"] != storage_source:
        raise ProofRejected("session", sid)
    if storage_source == "bot_room":
        if row is not None and row["title"] != binding.title:
            raise AuthorityRefusal("admission_conflict")
        if binding.title is not None and title_holder(conn, binding.title, excluding=sid) is not None:
            raise AuthorityRefusal("admission_conflict")
    legacy_key = binding.declared_key or binding.caller_key
    if row is not None and row["session_key"] not in (None, "", route):
        if not legacy_key or row["session_key"] != legacy_key:
            raise AuthorityRefusal("admission_conflict")
        _reserve_key(conn, legacy_key, sid, now)
        receipt["declared_key"] = legacy_key
    routed = route_entry(conn, route)
    existing = routed.get("session_id") if routed is not None else None
    if existing is not None and existing != sid and not _heal_replacement(conn, sid, existing):
        raise AuthorityRefusal("admission_conflict")
    origin = dict(binding.origin)
    cells: dict[str, Any] = {"session_key": route, "chat_id": sid, "user_id": origin["user_id"], "chat_type": "dm",
                             "origin_text": canonical_json(origin)}
    if row is None:
        # A fresh API row carries no creating surface (the binding is no create).
        create_in_txn(conn, NewSession(SessionId(sid), storage_source), own_profile=None, now=float(binding.started_at))
        row = read_rows(conn, [sid])[0]
        cells["created_source"] = None
        if binding.title is not None:
            conn.execute(_SET_TITLE, (sid, binding.title))
            bump_session_projection_revision(conn)
        if storage_source == "bot_room":
            set_views(conn, [sid], now, hidden=1)
    set_origin(conn, row, **cells)
    write_route(conn, route, dict(binding.entry), now)
    text = canonical_json(receipt)
    conn.execute(_PUT_BINDING, (sid, text, now, *receipt_typed(receipt, text)))



# ── history control ──────────────────────────────────────────────────────


def history_binding(conn: Any, session_id: str) -> Optional[str]:
    row = conn.execute(_HISTORY_ONE, (session_id,)).fetchone()
    return None if row is None else row[0]


def history_bindings(conn: Any, session_ids: Sequence[str]) -> dict[SessionId, Optional[str]]:
    saved = {key[_HISTORY_PREFIX_LEN:]: value for key, value in conn.execute(
        _HISTORY_MANY, (json.dumps([str(sid) for sid in session_ids]),)).fetchall()}
    return {SessionId(sid): saved.get(str(sid)) for sid in session_ids}


def _routed(row: Mapping[str, Any]) -> bool:
    return bool(row["session_key"] or row["chat_id"] or row["origin_text"])


def _owner_user(row: Mapping[str, Any], owner: Optional[OwnerRule]) -> Any:
    """The row's owner identity; a Desktop/client-app Nous-account label is none."""
    return None if legacy_account_label(legacy_row(row), owner) else row["user_id"]


def authorize_history(conn: Any, *, session_id: str, subject: str, may_create: bool, native_transport: Optional[bool],
                      owner: Optional[OwnerRule], own_profile: Optional[str]) -> bool:
    """``SessionBindingRepository.authorize_history`` in the caller's read."""
    found = read_rows(conn, [session_id])
    row = found[0] if found else None
    saved = history_binding(conn, session_id) if row is not None and not _routed(row) else None
    if native_transport is not None and row is not None and not _routed(row) and saved is None:
        own = row["profile_name"] in (None, "", own_profile or "default")
        if not (own and _owner_user(row, owner) and login_owned_by(row, subject, owner)) and not native_transport:
            raise ProofRejected("session", session_id)
    if row is None or _routed(row):
        return False
    if saved is not None:
        if not binding_names(saved, subject, owner):
            raise ProofRejected("session", session_id)
        return True
    if not (row["source"] == "import" or legacy_history_row(legacy_row(row), owner)):
        return False
    if _owner_user(row, owner) and not same_owner(row["user_id"], subject, owner):
        raise ProofRejected("session", session_id)
    if not may_create:
        raise ProofRejected("session", session_id)
    return True
