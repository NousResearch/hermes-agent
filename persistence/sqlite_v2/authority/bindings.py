"""``SessionBindingRepository`` on sqlite-v2: local creation receipts, API bindings and the local lineage reads.

Each write is one state.db transaction behind the epoch fence; each read one read connection. Where every binding fact
lives is ``_bindings_store``'s docstring; the lineage bodies are ``_bindings_lineage``, the API bindings and the
history-control reads ``_bindings_api``. A reserved row is created through the sessions family's create helper
(``_session_writes.create_in_txn``), so its homes match every other session's; a ``/new`` reset child is a ``reset``
child of its parent created the same way.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from typing import Any, Callable, Mapping, Optional, Sequence, TypeVar

from persistence import AuthorityRefusal, PermanentStoreError, SessionId
from persistence.authority.admissions import AdmissionGate
from persistence.authority.bindings import (
    ApiBinding, BindingMarks, DeleteOwner, LegacyAdoptionScan, LocalLineage, NewApiBinding, NewSessionBinding,
    ReservedBinding, SessionBinding,
)
from persistence.authority.vocabulary import LEGACY_LOCAL_SOURCES, OwnerRule
from persistence.conversation.sessions import END_REASON_COMPRESSION, NewSession, SessionLineageKind
from persistence.core.canonical import canonical_json
from persistence.core.identity import JsonValue
from session_rules.legacy_local import not_client_labels
from session_rules.local_create import refused_retry_detail, same_create_retry
from session_rules.surfaces import created_surface

from .. import sql_registry
from .._backend import register_repository
from .._lineage import resolve_session_id
from ..conversation._session_graph import nodes
from ..conversation._session_rows import read_rows
from ..conversation._session_writes import (
    advance_peer_generation, create_in_txn, is_retired, set_facets, set_origin, set_views,
)
from ..conversation.lineage import compression_tip_in
from ..conversation.sessions import own_profile_name
from ..housekeeping.projections_maint import bump_session_projection_revision
from . import _bindings_api as api
from ._bindings_lineage import (
    LineageNodes, adoptable_compression, advance_local_target, bind_legacy_target, commit_local_target,
    conversation_ids, hand_off_moved, lineage_owner, validate_local_lineage, with_adopted_compression,
)
from ._bindings_store import (
    LEGACY_PREFIX, binding_record, bump_lease, check_epoch, create_receipt, decode, meta_value, receipt_cells,
    receipt_dict, receipt_of, refused, require_not_executing, route_held, unavailable, write_route,
)

__all__ = ["SQLiteV2SessionBindingRepository"]

T = TypeVar("T")

_IDENTITY = ("profile_id", "principal_id", "request_id", "session_id", "route")
_MSG_KINDS = "('message', 'observation', 'compaction')"

_PUT_RECEIPT = sql_registry.declare(
    "bindings.receipt.put", "hot write",
    """INSERT INTO receipts(key, kind, principal_id, session_id, request_id, result_json, created_at,
        r_session_id, r_lineage, r_target, r_route, r_operation, r_status, r_revision, r_branched)
    VALUES ('create:' || ?1, 'create', ?2, ?1, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)""",
)
_END_RESET = sql_registry.declare(
    "bindings.reset.end_parent", "hot write",
    "UPDATE sessions SET ended_at = ?2, end_reason = 'session_reset' WHERE id = ?1",
)
_IDLE_TURNS = sql_registry.declare(
    "bindings.end_idle.turns", "hot read",
    "SELECT 1 FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status IN ('queued', 'started', 'unknown')",
)
_IDLE_RUNS = sql_registry.declare(
    "bindings.end_idle.runs", "hot read",
    "SELECT 1 FROM runs WHERE session_id IN (?1, ?2) AND status IN ('registered', 'running', 'unknown')",
)
_END_IDLE = sql_registry.declare(
    "bindings.end_idle.end", "hot write",
    "UPDATE sessions SET end_reason = ?3, ended_at = ?2 WHERE id = ?1 AND ended_at IS NULL",
)
# The addressed session's history: a message entry in its seq range [?2, ?3), its ledger rows, or a child linked from
# it.
_HAS_HISTORY = sql_registry.declare(
    "bindings.target_has_history", "user read",
    f"""SELECT EXISTS (SELECT 1 FROM messages WHERE session_id = ?1 AND seq < 4611686018427387904 AND kind IN {_MSG_KINDS})
        OR EXISTS (SELECT 1 FROM turns WHERE session_id = ?1)
        OR EXISTS (SELECT 1 FROM runs WHERE session_id = ?1)
        OR EXISTS (SELECT 1 FROM links WHERE from_session_id = ?1)""",
)
_LOCAL_IDS = sql_registry.declare(
    "bindings.local_ids", "maintenance",
    "SELECT substr(key, 8) FROM receipts WHERE key >= 'create:' AND key < 'create;' AND kind = 'create' ORDER BY key",
)
_LOCAL_RECEIPTS = sql_registry.declare(
    "bindings.local_receipts", "maintenance",
    "SELECT r_session_id, r_lineage FROM receipts INDEXED BY receipts_create_cover "
    "WHERE key >= 'create:' AND key < 'create;' AND kind = 'create' ORDER BY key",
)
_LEGACY_IDS = sql_registry.declare(
    "bindings.legacy_ids", "admin",
    f"SELECT substr(key, {len(LEGACY_PREFIX) + 1}) FROM state_meta "
    "WHERE key >= 'gateway.local_legacy.v1:' AND key < 'gateway.local_legacy.v1;'",
)
# The legacy adoption candidates: a legacy local source's rows, and every routeless row whose label the owner rule does
# not refuse, by start then id.
_ADOPTION_SCAN = sql_registry.declare(
    "bindings.legacy_adoption_scan", "admin",
    """SELECT s.id FROM sessions s CROSS JOIN session_origins o ON o.session_id = s.id
    WHERE o.source IN (SELECT value FROM json_each(?1))
       OR (o.source NOT IN (SELECT value FROM json_each(?2)) AND ifnull(o.session_key, '') = ''
           AND ifnull(o.chat_id, '') = '' AND ifnull(o.origin_text, '') = '')
    ORDER BY s.created_at, s.id""",
    reason="hermes sessions adopt reads every session once (O(sessions), the stated admin scan of "
           "legacy_adoption_scan); each joins its origin by primary key",
    expect="SEARCH o USING PRIMARY KEY (session_id=?)",
)
# The receipts boot restores: the receipt's target row open, missing or ended by compression, or live turns on the
# owner, or a stored viewer close. Each receipt's target is extracted once (the materialized ``c``), not once per join
# that names it.
# Ids that can hold an ACP policy receipt (main 164c4d035af): rows created as acp, rows a peer refresh relabelled local
# that keep created_source acp, and open legacy local rows with no created_source that hold a creation receipt.
_ACP_IDS = sql_registry.declare(
    "bindings.acp_ids", "maintenance",
    """SELECT o.session_id FROM session_origins o WHERE o.source IN ('acp', 'local')
    AND (o.source = 'acp' OR o.created_source = 'acp'
         OR (o.created_source IS NULL
             AND EXISTS (SELECT 1 FROM sessions s WHERE s.id = o.session_id AND s.ended_at IS NULL)
             AND EXISTS (SELECT 1 FROM receipts r WHERE r.key = 'create:' || o.session_id AND r.kind = 'create')))""",
)
_BOOT = sql_registry.declare(
    "bindings.boot_ids", "maintenance",
    """WITH c(owner, target) AS MATERIALIZED (
    SELECT substr(r.key, 8), r.r_target
    FROM receipts r WHERE r.key >= 'create:' AND r.key < 'create;' AND r.kind = 'create')
SELECT c.owner FROM c
    LEFT JOIN sessions s ON s.id = c.target
    WHERE (s.ended_at IS NULL OR s.end_reason = 'compression'
           OR EXISTS (SELECT 1 FROM turns t WHERE t.session_id = c.owner AND t.status != 'terminal'
                      AND t.status IN ('queued', 'started', 'unknown'))
           OR EXISTS (SELECT 1 FROM session_runtime x WHERE x.session_id = c.owner
                      AND x.viewer_close_record IS NOT NULL))""",
    reason="boot reads every creation receipt's typed target once by the key range of the creation receipts' covering "
           "partial index (O(local receipts), as before; no body read) into the materialized targets, each then "
           "joined by primary key",
    expect="SEARCH r USING COVERING INDEX receipts_create_cover (key>? AND key<?)",
)
# Whether a creation receipt exists: the covering (key, kind) index alone, never the receipt text.
_HAS_CREATE = sql_registry.declare(
    "bindings.receipt.exists", "hot read",
    "SELECT 1 FROM receipts INDEXED BY p1_receipts_key WHERE key = 'create:' || ?1 AND kind = 'create'",
)


def _new_receipt(binding: NewSessionBinding) -> dict[str, Any]:
    """The receipt the reservation stores (``lineage`` and ``legacy_session_id`` only when set)."""
    receipt: dict[str, Any] = {
        "profile_id": binding.profile_id, "principal_id": binding.principal_id, "request_id": binding.request_id,
        "session_id": binding.session_id, "route": binding.route, "entry": dict(binding.entry),
        "policy": dict(binding.policy)}
    if binding.legacy_session_id is not None:
        receipt["legacy_session_id"] = binding.legacy_session_id
    if binding.lineage is not None:
        receipt["lineage"] = list(binding.lineage)
    return receipt


def _request(policy: Mapping[str, Any]) -> dict[str, Any]:
    try:
        request = json.loads(policy.get("request_json") or "{}")
    except (TypeError, ValueError):
        return {}
    return request if isinstance(request, dict) else {}


def _row_cwd(policy: Mapping[str, Any]) -> Optional[str]:
    """The create request's ``row_cwd`` (``""`` = none) when it sent one, else the policy cwd."""
    value = _request(policy).get("row_cwd")
    return policy["cwd"] if not isinstance(value, str) else (value or None)


def _row_project_id(policy: Mapping[str, Any]) -> Optional[str]:
    """The create request's ``project_id`` (row metadata only; absent -> None)."""
    value = _request(policy).get("project_id")
    return value if isinstance(value, str) and value.strip() else None


_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _chat_id(value: Any) -> Optional[str]:
    """The origin chat id as the TEXT column binds it: text as is, an int64 as decimal text, a float as SQLite's REAL spelling."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        if not (_INT64_MIN <= value <= _INT64_MAX):
            raise OverflowError("Python int too large to convert to SQLite INTEGER")
        return str(int(value))
    if isinstance(value, float):
        with closing(sqlite3.connect(":memory:")) as conn:
            return conn.execute("SELECT CAST(? AS TEXT)", (value,)).fetchone()[0]
    raise PermanentStoreError(f"Error binding parameter: type '{type(value).__name__}' is not supported")


def _judged(binding: SessionBinding) -> dict[str, Any]:
    """The receipt fields the lineage checks read: identity, route, entry and lineage as ``receipt_of`` lays them out,
    without the policy (most of a receipt's bytes) and without a JSON round trip. The checks only read the fields, and
    an adoption builds a new entry and lineage (``with_adopted_compression``)."""
    receipt: dict[str, Any] = {
        "profile_id": binding.profile_id, "principal_id": binding.principal_id, "request_id": binding.request_id,
        "session_id": binding.session_id, "route": binding.route, "entry": binding.entry}
    if binding.legacy_session_id is not None:
        receipt["legacy_session_id"] = binding.legacy_session_id
    if binding.lineage != (binding.session_id,):
        receipt["lineage"] = list(binding.lineage)
    return receipt


def _policy_target(raw: Optional[str]) -> Optional[str]:
    """The stored receipt's ``entry['session_id']``; None when it does not decode to an object holding one."""
    try:
        value = decode(raw)
    except ValueError:
        return None
    entry = value.get("entry") if isinstance(value, dict) else None
    target = entry.get("session_id") if isinstance(entry, dict) else None
    return target if isinstance(target, str) and target else None


class SQLiteV2SessionBindingRepository:
    """Local creation receipts, API bindings and the lineage reads of the bound profile's sqlite-v2 store."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def _read(self, fn: Callable[[Any], T], *, snapshot: bool = True) -> T:
        """``fn`` on a read connection; ``snapshot`` (a verb of more than one statement, whose reads agree) unless the
        caller runs one statement, which is consistent on its own and opens no transaction."""
        with refused(), self._store.holder().read(snapshot=snapshot) as conn:
            return fn(conn)

    def _write(self, fn: Callable[[Any], T]) -> T:
        with refused():
            return self._store.holder().write(fn)

    def _own_profile(self) -> Optional[str]:
        return own_profile_name(self._store.store_path)

    # ── writes ──

    def reserve(self, *, epoch: int, binding: NewSessionBinding, client_request: Mapping[str, JsonValue] | None = None,
                owner: OwnerRule | None) -> ReservedBinding:
        with refused():
            if client_request is None and binding.policy.get("client_env_json") is not None:
                raise AuthorityRefusal("invalid_params")
            request = dict(client_request) if client_request is not None else {}
            encoded = canonical_json(_new_receipt(binding))
        receipt = json.loads(encoded)
        own = self._own_profile()

        def write(conn: Any) -> tuple[dict[str, Any], bool]:
            check_epoch(conn, epoch)
            sid, route = receipt["session_id"], receipt["route"]
            old = create_receipt(conn, sid)
            if old is not None:
                try:
                    saved = decode(old)
                    same = all(saved[k] == receipt[k] for k in _IDENTITY)
                    detail = None
                    if same and not same_create_retry(saved["policy"], receipt["policy"]["request_json"], request):
                        detail = refused_retry_detail(saved["policy"], receipt["policy"]["request_json"], request)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    raise unavailable() from exc
                if not same:
                    raise AuthorityRefusal("invalid_params")
                if detail:
                    raise AuthorityRefusal("invalid_params", field="request_id", detail=detail)
                return saved, False
            if is_retired(conn, sid):
                raise AuthorityRefusal("not_found")
            legacy = "legacy_session_id" in receipt
            if not legacy and resolve_session_id(conn, sid) is not None:
                raise unavailable()
            if route_held(conn, route):
                raise AuthorityRefusal("admission_conflict")
            started = datetime.fromisoformat(receipt["entry"]["created_at"]).timestamp()
            if legacy:
                bind_legacy_target(conn, receipt, own_profile=own, owner=owner)
            else:
                self._reserve_row(conn, binding, receipt, own, started)
            write_route(conn, route, receipt["entry"], started)
            conn.execute(_PUT_RECEIPT, (sid, receipt["principal_id"], receipt["request_id"], encoded, started,
                                        *receipt_cells(receipt)))
            return receipt, True

        stored, created = self._write(write)
        with refused():
            return ReservedBinding(binding=binding_record(stored), created=created)

    @staticmethod
    def _reserve_row(conn: Any, binding: NewSessionBinding, receipt: dict[str, Any], own: Optional[str],
                     started: float) -> None:
        """The reserved row: the policy's source, model and row cwd, the route's identity and the request's project."""
        policy, origin = receipt["policy"], receipt["entry"]["origin"]
        spec = NewSession(
            SessionId(receipt["session_id"]), policy["source"], model=policy["model"], cwd=_row_cwd(policy),
            session_key=receipt["route"], chat_id=_chat_id(origin["chat_id"]), chat_type="dm",
            user_id=receipt["principal_id"], origin=origin)
        create_in_txn(conn, spec, own_profile=own, now=started)
        created = binding.created_source or None
        if created != policy["source"]:
            set_origin(conn, read_rows(conn, [receipt["session_id"]])[0], created_source=created)
        project = _row_project_id(policy)
        if project is not None:
            set_views(conn, [receipt["session_id"]], started, project_id=project)

    def adopt_untracked_compression(self, *, epoch: int, session_id: SessionId, expected: SessionBinding) -> None:
        def write(conn: Any) -> None:
            check_epoch(conn, epoch)
            raw = create_receipt(conn, str(session_id))
            if raw is None:
                raise unavailable()
            try:
                if binding_record(decode(raw)) != expected:
                    return
            except (AuthorityRefusal, ValueError):  # a receipt that does not read is not the expected one
                return
            receipt = receipt_of(expected)
            graph = LineageNodes(conn)
            adoptable = adoptable_compression(conn, receipt, graph)
            if adoptable is None:
                return
            children, routed = adoptable
            receipt = with_adopted_compression(receipt, children)
            validate_local_lineage(conn, receipt, graph)
            commit_local_target(conn, receipt, dict(routed, session_id=children[-1]))
        self._write(write)

    def reset_target(self, *, epoch: int, parent_session_id: SessionId, entry: Mapping[str, JsonValue]) -> None:
        own = self._own_profile()
        child_entry = json.loads(json.dumps(dict(entry)))
        pid = str(parent_session_id)

        def write(conn: Any) -> None:
            check_epoch(conn, epoch)
            parent = nodes(conn, [pid]).get(pid)
            if parent is None or parent.end_reason == END_REASON_COMPRESSION:
                raise AuthorityRefusal("admission_conflict")
            receipt = receipt_dict(conn, str(parent["chat_id"] or ""))
            if receipt is None:
                raise unavailable()
            logical_id = receipt.get("session_id")
            if not isinstance(logical_id, str):
                raise unavailable()
            if validate_local_lineage(conn, receipt) != pid:
                raise AuthorityRefusal("admission_conflict")
            require_not_executing(conn, list(dict.fromkeys([logical_id, pid])))
            child_id = str(child_entry["session_id"])
            if nodes(conn, [child_id]):
                raise PermanentStoreError("UNIQUE constraint failed: sessions.id")
            self._reset_child(conn, pid, child_id, receipt["policy"], own)
            now = time.time()
            parent_row = read_rows(conn, [pid])[0]
            conn.execute(_END_RESET, (parent_row["sid"], now))
            bump_session_projection_revision(conn)
            advance_peer_generation(conn, parent_row, "session_reset", now)
            advance_local_target(conn, pid, child_id, entry=child_entry)
            bump_lease(conn, logical_id, "generation")
        self._write(write)

    @staticmethod
    def _reset_child(conn: Any, parent_id: str, child_id: str, policy: Mapping[str, Any], own: Optional[str]) -> None:
        """The reset child: the policy's source and model, the parent's routing, owner and workspace, no view state."""
        parent = read_rows(conn, [parent_id])[0]
        origin = json.loads(parent["origin_text"]) if parent["origin_text"] else None
        spec = NewSession(
            SessionId(child_id), policy["source"], model=policy["model"], cwd=policy["cwd"] or parent["cwd"],
            parent_session_id=SessionId(parent_id), lineage_kind=SessionLineageKind.RESET,
            session_key=parent["session_key"], chat_id=parent["chat_id"], chat_type=parent["chat_type"],
            thread_id=parent["thread_id"], user_id=parent["user_id"], display_name=parent["display_name"],
            git_repo_root=parent["git_repo_root"], origin=origin if isinstance(origin, dict) else None,
            profile_name=parent["profile_name"] or own)
        create_in_txn(conn, spec, own_profile=own, now=time.time())
        child = read_rows(conn, [child_id])[0]
        surface = created_surface(parent["created_source"]) or created_surface(policy["source"])
        if surface != child["created_source"]:
            set_origin(conn, child, created_source=surface)
        if parent["git_branch"] is not None and child["git_branch"] is None:
            set_facets(conn, child, {"git_branch": parent["git_branch"]}, "config")

    def end_idle(self, *, epoch: int, session_id: SessionId, target_id: SessionId, reason: str) -> int:
        def write(conn: Any) -> int:
            check_epoch(conn, epoch)
            if conn.execute(_IDLE_TURNS, (str(session_id),)).fetchone() is not None:
                return 0
            if conn.execute(_IDLE_RUNS, (str(session_id), str(target_id))).fetchone() is not None:
                return 0
            found = read_rows(conn, [str(target_id)])
            if not found:
                return 0
            row, now = found[0], time.time()
            if not conn.execute(_END_IDLE, (row["sid"], now, reason)).rowcount:
                return 0
            bump_session_projection_revision(conn)
            advance_peer_generation(conn, row, reason, now)
            return 1
        return self._write(write)

    def bind_api(self, *, epoch: int, binding: NewApiBinding, gate: AdmissionGate = None,
                 walked_from: SessionId | None = None) -> None:
        def write(conn: Any) -> None:
            check_epoch(conn, epoch)
            api.bind_api(conn, binding=binding, gate=gate, walked_from=walked_from, now=time.time())
        self._write(write)

    def release_handed_off_receipts(self, *, epoch: int, lanes: frozenset[str]) -> dict[str, tuple[str, str]]:
        def write(conn: Any) -> dict[str, tuple[str, str]]:
            check_epoch(conn, epoch)
            return hand_off_moved(conn, lanes)
        return self._write(write)

    # ── reads ──

    def target_has_history(self, session_id: str) -> bool:
        def read(conn: Any) -> bool:
            found = read_rows(conn, [str(session_id)])
            if not found:
                return False
            return bool(conn.execute(_HAS_HISTORY, (found[0]["sid"],)).fetchone()[0])
        return self._read(read)

    def receipt(self, session_id: SessionId) -> SessionBinding:
        raw = self._read(lambda conn: create_receipt(conn, str(session_id)), snapshot=False)
        with refused():
            if raw is None:
                raise unavailable()
            try:
                return binding_record(decode(raw))
            except ValueError as exc:
                raise unavailable() from exc

    def local_session_ids(self) -> list[SessionId]:
        return self._read(lambda conn: [SessionId(row[0]) for row in conn.execute(_LOCAL_IDS).fetchall()],
                          snapshot=False)

    def list_lineages(self) -> list[LocalLineage]:
        rows = self._read(lambda conn: conn.execute(_LOCAL_RECEIPTS).fetchall(), snapshot=False)
        found: list[LocalLineage] = []
        for owner, stored in rows:      # the typed columns: a string owner, an array lineage (else NULL)
            lineage = json.loads(stored) if isinstance(owner, str) and stored is not None else None
            if isinstance(owner, str) and isinstance(lineage, list):
                found.append(LocalLineage(owner=SessionId(owner),
                                          lineage=tuple(SessionId(sid) for sid in lineage if isinstance(sid, str))))
        return found

    def binding_marks(self, session_id: SessionId, *, lineage_of: SessionId | None = None) -> BindingMarks:
        def read(conn: Any) -> BindingMarks:
            policy = conn.execute(_HAS_CREATE, (str(session_id),)).fetchone() is not None
            legacy = meta_value(conn, LEGACY_PREFIX + str(session_id)) is not None
            owner = lineage_owner(conn, str(lineage_of)) if lineage_of and (policy or legacy) else None
            return BindingMarks(policy=policy, legacy=legacy, lineage_owner=None if owner is None else SessionId(owner))
        return self._read(read)

    def lineage_owner(self, session_id: SessionId) -> SessionId:
        return SessionId(self._read(lambda conn: lineage_owner(conn, str(session_id))))

    def delete_owner(self, session_id: SessionId) -> DeleteOwner:
        from ._bindings_lineage import delete_owner_facts

        owner, principal, route = self._read(lambda conn: delete_owner_facts(conn, str(session_id)))
        return DeleteOwner(owner=SessionId(owner), principal_id=principal, route=route)

    def conversation_ids(self, session_id: SessionId) -> list[SessionId]:
        return [SessionId(sid) for sid in self._read(lambda conn: conversation_ids(conn, str(session_id)))]

    def validate_lineage(self, receipt: SessionBinding) -> SessionId:
        judged = _judged(receipt)
        return SessionId(self._read(lambda conn: validate_local_lineage(conn, judged)))

    def compression_adoptable(self, receipt: SessionBinding) -> bool:
        judged = _judged(receipt)
        return self._read(lambda conn: adoptable_compression(conn, judged) is not None)

    def restorable(self, receipt: SessionBinding) -> SessionBinding:
        def read(conn: Any) -> dict[str, Any]:
            judged = _judged(receipt)
            # The lineage's nodes, tip included, are read once (WA-F4): the tip's end reason comes from its node, the
            # adoption walk and the validation reuse every node and chain step read.
            graph = LineageNodes(conn)
            graph.read(judged.get("lineage", [judged["session_id"]]))
            adoptable = adoptable_compression(conn, judged, graph)
            if adoptable is not None:
                judged = with_adopted_compression(judged, adoptable[0])
            validate_local_lineage(conn, judged, graph)
            return judged
        restored = self._read(read)
        with refused():
            # The result is detached from the passed binding (as ``receipt_of`` detached it): the policy, which no
            # lineage check reads, is copied once here rather than before the checks.
            return binding_record(json.loads(json.dumps(dict(restored, entry=dict(restored["entry"]),
                                                             policy=dict(receipt.policy)))))

    def authorize_history(self, *, session_id: SessionId, profile_id: str, subject: str, may_create: bool,
                          native_transport: bool | None = None, owner: OwnerRule | None) -> bool:
        own = self._own_profile()
        return self._read(lambda conn: api.authorize_history(
            conn, session_id=str(session_id), subject=subject, may_create=may_create,
            native_transport=native_transport, owner=owner, own_profile=own))

    def api_binding(self, session_id: SessionId) -> Optional[ApiBinding]:
        receipt = self._read(lambda conn: api.stored_api_binding(conn, str(session_id)), snapshot=False)
        if receipt is None:
            return None
        identity = receipt.get("room_identity")
        return ApiBinding(
            profile_id=receipt["profile_id"], session_id=SessionId(receipt["session_id"]), route=receipt["route"],
            entry=receipt["entry"], declared_key=receipt.get("declared_key"),
            storage_source=receipt.get("storage_source", "api_server"),
            room_identity=tuple(identity) if identity is not None else None,
            room_generation=int(receipt.get("room_generation", 0)))

    def declared_session(self, declared_key: str) -> Optional[SessionId]:
        holder = self._read(lambda conn: api.declared_session(conn, declared_key), snapshot=False)
        return None if holder is None else SessionId(holder)

    def legacy_adoption_scan(self, owner: OwnerRule) -> LegacyAdoptionScan:
        local = json.dumps(sorted(LEGACY_LOCAL_SOURCES))
        refused_labels = json.dumps(sorted(not_client_labels(owner)))

        def read(conn: Any) -> tuple[list[str], set[str]]:
            ids = [row[0] for row in conn.execute(_ADOPTION_SCAN, (local, refused_labels)).fetchall()]
            marked = {row[0] for row in conn.execute(_LOCAL_IDS).fetchall()}
            marked |= {row[0] for row in conn.execute(_LEGACY_IDS).fetchall()}
            return ids, marked
        ids, marked = self._read(read)
        return LegacyAdoptionScan(session_ids=tuple(SessionId(sid) for sid in ids), marked=frozenset(marked))

    def history_binding(self, session_id: SessionId) -> Optional[str]:
        return self._read(lambda conn: api.history_binding(conn, str(session_id)), snapshot=False)

    def history_bindings(self, session_ids: Sequence[SessionId]) -> dict[SessionId, Optional[str]]:
        wanted = list(session_ids)
        if not wanted:
            return {}
        return self._read(lambda conn: api.history_bindings(conn, wanted), snapshot=False)

    def handoff_head(self, session_id: SessionId) -> tuple[Optional[SessionId], SessionId]:
        def read(conn: Any) -> tuple[Optional[str], str]:
            owner = lineage_owner(conn, str(session_id))
            target = _policy_target(create_receipt(conn, owner))
            start = target or str(session_id)
            return (owner if target else None), compression_tip_in(conn, start)
        owner, head = self._read(read)
        return (None if owner is None else SessionId(owner)), SessionId(head)

    def acp_session_ids(self) -> list[SessionId]:
        return self._read(lambda conn: [SessionId(row[0]) for row in conn.execute(_ACP_IDS).fetchall()], snapshot=False)

    def boot_session_ids(self) -> list[SessionId]:
        return self._read(lambda conn: [SessionId(row[0]) for row in conn.execute(_BOOT).fetchall()], snapshot=False)


register_repository("bindings", SQLiteV2SessionBindingRepository, {"receipted_writes": True})
