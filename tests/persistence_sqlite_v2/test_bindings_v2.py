"""The sqlite-v2 bindings repository: local creation receipts (``create`` receipts), the legacy adoption arm, the
``/new`` reset, the untracked-compression adoption, the boot hand-off of moved receipts, API bindings (``bind`` and
``declared_key`` receipts) and the history-control reads (``state_meta`` by full key), with their statement
budgets (G1) and plan-gate coverage (G2). Sessions are created through the sessions repository; ledger rows, retirements
and history records are seeded as raw rows."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

from persistence import AuthorityRefusal, FenceStale, ProofRejected, SessionId, TurnLeaseLost
from persistence.authority.bindings import NewApiBinding, NewSessionBinding, api_generation_id, local_session_id
from persistence.authority.vocabulary import OwnerRule
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2 import _registry, sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.authority import _bindings_api, _bindings_lineage, _bindings_store, bindings
from persistence import ProfileScope
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed, receipt_typed_text
from tests.persistence_sqlite_v2 import statement_counting

# The typed receipt columns a raw-SQL seed fills from its body (P2 A2).
TYPED = ", ".join(RECEIPT_TYPED)
TYPED_SLOTS = ", ".join("?" * len(RECEIPT_TYPED))
TYPED_SET = ", ".join(f"{c} = ?" for c in RECEIPT_TYPED)

CREATED_AT = "2026-09-16T10:00:00+00:00"
STAMP = "2026-09-16T10:00:00+00:00"


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
    home = tmp_path / "profile"
    home.mkdir()
    backend = SQLiteV2Backend({ProfileScope(profile_dir=home, name="default").hermes_home_key: home / "state.db"})
    try:
        yield backend.open(ProfileScope(profile_dir=home, name="default"))
    finally:
        backend.close()


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    """One test-side statement in its own write transaction (seeding and probes; not repository SQL)."""
    return store.holder().write(lambda conn: conn.execute(sql, params).fetchall())


def begin(store: Any) -> int:
    return raw(store, "INSERT INTO epochs(epoch, instance_id, started_at) SELECT COALESCE(MAX(epoch), 0) + 1, 'i', 0 "
                      "FROM epochs RETURNING epoch")[0][0]


@contextmanager
def counted() -> Iterator[list[str]]:
    """The counted statements (G1-00) every holder runs inside the block."""
    seen: list[str] = []

    def observe(_holder_obj: Any, sql: str, _many: bool) -> None:
        seen.append(sql)
    statement_counting.add_statement_observer(observe)
    try:
        yield seen
    finally:
        statement_counting.remove_statement_observer(observe)


def refusal(call: Any, reason: str) -> AuthorityRefusal:
    with pytest.raises(AuthorityRefusal) as caught:
        call()
    assert caught.value.reason == reason
    return caught.value


def local_binding(principal: str = "user-1", request: str = "req-1", *, route: Optional[str] = None,
                  request_json: str = '{"kind":"launch"}', policy: Optional[dict] = None,
                  created_source: Optional[str] = "cli", sid: Optional[str] = None, **extra: Any) -> NewSessionBinding:
    sid = sid or local_session_id("default", principal, request)
    route = route or f"agent:main:local:dm:{sid}"
    return NewSessionBinding(
        profile_id="default", principal_id=principal, request_id=request, session_id=SessionId(sid), route=route,
        entry={"session_key": route, "session_id": sid, "created_at": CREATED_AT, "updated_at": CREATED_AT,
               "origin": {"chat_id": sid, "chat_type": "dm", "user_id": principal, "platform": "local"}},
        policy={"source": "cli", "model": "model-a", "cwd": "/workspace", "request_json": request_json,
                **(policy or {})},
        created_source=created_source, **extra)


def route_text(store: Any, route: str) -> Optional[str]:
    rows = raw(store, "SELECT entry_text FROM routes WHERE route_scope = '' AND session_key = ?", (route,))
    return rows[0][0] if rows else None


def reserve(store: Any, epoch: int, **kwargs: Any) -> Any:
    binding = local_binding(**kwargs)
    return binding, store.bindings.reserve(epoch=epoch, binding=binding, owner=None)


# ── reserve ──────────────────────────────────────────────────────────────


def test_reserve_publishes_row_route_and_receipt_in_one_write_and_replays(store):
    epoch = begin(store)
    binding, reserved = reserve(store, epoch, request_json='{"row_cwd":"/rows","project_id":"p1"}')
    sid = binding.session_id
    assert reserved.created is True and reserved.binding.lineage == (sid,)
    record = store.sessions.get(sid)
    assert (record.source, record.created_source, record.session_key, record.user_id, record.chat_type) == (
        "cli", "cli", binding.route, "user-1", "dm")
    assert (record.chat_id, record.model, record.cwd, record.project_id) == (sid, "model-a", "/rows", "p1")
    assert record.started_at == datetime.fromisoformat(CREATED_AT).timestamp()
    assert json.loads(route_text(store, binding.route)) == dict(binding.entry)
    assert raw(store, "SELECT kind, session_id, principal_id, request_id FROM receipts WHERE key = ?",
               (f"create:{sid}",)) == [("create", sid, "user-1", "req-1")]
    assert store.bindings.receipt(sid) == reserved.binding
    again = store.bindings.reserve(epoch=epoch, binding=binding, owner=None)
    assert (again.binding, again.created) == (reserved.binding, False)


def test_a_source_that_is_no_surface_stores_no_created_source(store):
    epoch = begin(store)
    binding, _ = reserve(store, epoch, policy={"source": "local"}, created_source=None)
    record = store.sessions.get(binding.session_id)
    assert (record.source, record.created_source) == ("local", None)


def test_reserve_refusals_in_order(store):
    with pytest.raises(FenceStale):
        store.bindings.reserve(epoch=0, binding=local_binding(), owner=None)
    poisoned = local_binding(policy={"budget": float("nan")})
    refusal(lambda: store.bindings.reserve(epoch=0, binding=poisoned, owner=None), "invalid_params")
    frozen = local_binding(policy={"client_env_json": "{}"})
    refusal(lambda: store.bindings.reserve(epoch=0, binding=frozen, owner=None), "invalid_params")
    epoch = begin(store)
    first, _ = reserve(store, epoch)
    refusal(lambda: store.bindings.reserve(epoch=epoch, binding=local_binding(route="other"), owner=None),
            "invalid_params")
    refusal(lambda: reserve(store, epoch, request="req-2", route=first.route), "admission_conflict")
    store.sessions.create(NewSession(SessionId("taken"), "cli"))
    refusal(lambda: reserve(store, epoch, sid="taken", route="r-taken"), "storage_unavailable")
    raw(store, "INSERT INTO receipts(key, kind, session_id, created_at) VALUES ('retired_session:gone', "
               "'retired_session', 'gone', 0)")
    refusal(lambda: reserve(store, epoch, sid="gone", route="r-gone"), "not_found")
    # The loser of the route race published nothing.
    assert store.sessions.get(local_session_id("default", "user-1", "req-2")) is None


def test_corrupt_stored_receipt_is_storage_unavailable_on_read_and_replay(store):
    epoch = begin(store)
    for sid, value in (("s-c1", "[1, 2]"), ("s-c2", '{"session_id": "s-c2"}')):
        raw(store, f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {TYPED}) "
                   f"VALUES (?, 'create', ?, ?, 0, {TYPED_SLOTS})", (f"create:{sid}", sid, value, *receipt_typed_text(value)))
        refusal(lambda sid=sid: store.bindings.receipt(SessionId(sid)), "storage_unavailable")
    refusal(lambda: reserve(store, epoch, sid="s-c2", route="r-c2"), "storage_unavailable")
    refusal(lambda: store.bindings.receipt(SessionId("absent")), "storage_unavailable")


# ── the legacy arm ───────────────────────────────────────────────────────


def _legacy(sid: str, **overrides: Any) -> NewSessionBinding:
    base = local_binding(sid=sid, route=f"route-{sid}")
    fields = {name: getattr(base, name) for name in ("profile_id", "principal_id", "request_id", "session_id", "route",
                                                    "entry", "policy", "created_source")}
    return NewSessionBinding(**fields, legacy_session_id=overrides.pop("legacy_session_id", sid),
                             lineage=(SessionId(sid),))


def test_legacy_arm_binds_an_unrouted_local_row_and_its_refusals(store):
    epoch = begin(store)
    store.sessions.create(NewSession(SessionId("old-1"), "tui"))
    refusal(lambda: store.bindings.reserve(epoch=epoch, binding=_legacy("old-1", legacy_session_id="x"), owner=None),
            "storage_unavailable")
    refusal(lambda: store.bindings.reserve(epoch=epoch, binding=_legacy("old-missing"), owner=None), "not_found")
    store.sessions.create(NewSession(SessionId("old-api"), "api_server"))
    refusal(lambda: store.bindings.reserve(epoch=epoch, binding=_legacy("old-api"), owner=None), "not_found")
    assert store.coordination.try_acquire_turn_lease(session_id=SessionId("old-1"), holder="live",
                                                     ttl_seconds=300.0) is True
    with pytest.raises(TurnLeaseLost):
        store.bindings.reserve(epoch=epoch, binding=_legacy("old-1"), owner=None)
    store.coordination.release_turn_lease(session_id=SessionId("old-1"), holder="live")
    reserved = store.bindings.reserve(epoch=epoch, binding=_legacy("old-1"), owner=None)
    assert (reserved.created, reserved.binding.legacy_session_id) == (True, "old-1")
    record = store.sessions.get(SessionId("old-1"))
    assert (record.source, record.session_key, record.chat_id, record.user_id) == ("tui", "route-old-1", "old-1",
                                                                                   "user-1")
    assert store.bindings.binding_marks(SessionId("old-1")).legacy is True
    assert store.bindings.validate_lineage(reserved.binding) == "old-1"
    scan = store.bindings.legacy_adoption_scan(OwnerRule("uid:1", frozenset(), frozenset({"telegram"})))
    assert "old-1" in scan.marked and "old-1" in scan.session_ids
    assert "old-api" not in scan.session_ids


# ── lineage: reset, owners, validation, adoption ─────────────────────────


def _reset(store: Any, epoch: int, parent: str, child: str) -> None:
    store.bindings.reset_target(epoch=epoch, parent_session_id=SessionId(parent),
                                entry={"session_id": child, "session_key": "k", "created_at": STAMP,
                                       "updated_at": STAMP, "origin": {"chat_id": "x"}})


def test_reset_target_moves_receipt_and_route_to_a_reset_child(store):
    epoch = begin(store)
    binding, _ = reserve(store, epoch)
    owner = str(binding.session_id)
    _reset(store, epoch, owner, "child-1")
    receipt = store.bindings.receipt(binding.session_id)
    assert (receipt.current_target, receipt.lineage) == ("child-1", (owner, "child-1"))
    assert json.loads(route_text(store, binding.route))["session_id"] == "child-1"
    parent, child = store.sessions.get(binding.session_id), store.sessions.get(SessionId("child-1"))
    assert parent.end_reason == "session_reset"
    assert (child.reset_from, child.parent_session_id, child.chat_id, child.user_id, child.session_key) == (
        owner, owner, owner, "user-1", binding.route)
    assert raw(store, "SELECT kind, from_session_id FROM links WHERE session_id = 'child-1'") == [("reset", owner)]
    assert raw(store, "SELECT generation, revision FROM leases WHERE session_id = ? AND resource = 'turn'",
               (owner,)) == [(1, 1)]
    assert store.bindings.validate_lineage(receipt) == "child-1"
    assert store.bindings.lineage_owner(SessionId("child-1")) == owner
    assert store.bindings.conversation_ids(SessionId("child-1")) == [owner, "child-1"]
    assert store.bindings.handoff_head(SessionId("child-1")) == (owner, "child-1")
    # The reset parent is no longer the receipt's tip; a missing parent is a conflict, an unowned one unavailable.
    refusal(lambda: _reset(store, epoch, owner, "child-2"), "admission_conflict")
    refusal(lambda: _reset(store, epoch, "missing", "child-3"), "admission_conflict")
    store.sessions.create(NewSession(SessionId("plain"), "cli"))
    refusal(lambda: _reset(store, epoch, "plain", "child-4"), "storage_unavailable")


def test_reset_refuses_a_started_turn_and_writes_nothing(store):
    epoch = begin(store)
    binding, _ = reserve(store, epoch)
    owner = str(binding.session_id)
    raw(store, "INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
               "payload_digest, owner_epoch, generation, admitted_at) VALUES ('t1', ?, 1, 'p', 'r', 'queue', "
               "'started', '{}', '', ?, 0, 0)", (owner, epoch))
    refusal(lambda: _reset(store, epoch, owner, "child-x"), "session_busy")
    assert store.sessions.get(SessionId("child-x")) is None
    assert store.bindings.receipt(binding.session_id).current_target == owner


def test_marks_ids_lineages_and_validation_refusals(store):
    epoch = begin(store)
    binding, reserved = reserve(store, epoch)
    sid = binding.session_id
    assert store.bindings.local_session_ids() == [sid]
    assert store.bindings.list_lineages() == []                      # no lineage list stored yet
    marks = store.bindings.binding_marks(sid, lineage_of=sid)
    assert (marks.policy, marks.legacy, marks.lineage_owner) == (True, False, sid)
    assert store.bindings.binding_marks(SessionId("nobody"), lineage_of=sid).lineage_owner is None
    forged = reserved.binding.__class__(**{**{f: getattr(reserved.binding, f) for f in (
        "profile_id", "principal_id", "request_id", "session_id", "route", "entry", "policy", "lineage")},
        "request_id": "other"})
    refusal(lambda: store.bindings.validate_lineage(forged), "storage_unavailable")
    bad_tip = reserved.binding.__class__(**{**{f: getattr(reserved.binding, f) for f in (
        "profile_id", "principal_id", "request_id", "session_id", "route", "entry", "policy")},
        "lineage": (sid, SessionId("ghost"))})
    refusal(lambda: store.bindings.validate_lineage(bad_tip), "storage_unavailable")


def _compress(store: Any, parent: str, child: str, *, route: str, owner: str, user: str) -> None:
    store.sessions.create(NewSession(SessionId(child), "cli", parent_session_id=SessionId(parent), session_key=route,
                                     chat_id=owner, user_id=user))
    store.sessions.end(SessionId(parent), "compression")


def test_adopt_untracked_compression_appends_the_steps_once(store):
    epoch = begin(store)
    binding, reserved = reserve(store, epoch)
    owner = str(binding.session_id)
    _compress(store, owner, "c1", route=binding.route, owner=owner, user="user-1")
    assert store.bindings.compression_adoptable(reserved.binding) is True
    refusal(lambda: store.bindings.validate_lineage(reserved.binding), "storage_unavailable")
    restored = store.bindings.restorable(reserved.binding)
    assert (restored.current_target, restored.lineage) == ("c1", (owner, "c1"))
    assert store.bindings.receipt(binding.session_id) == reserved.binding         # restorable writes nothing
    stale = reserved.binding.__class__(**{**{f: getattr(reserved.binding, f) for f in (
        "profile_id", "principal_id", "request_id", "session_id", "route", "entry", "lineage")},
        "policy": {**reserved.binding.policy, "model": "other"}})
    store.bindings.adopt_untracked_compression(epoch=epoch, session_id=binding.session_id, expected=stale)
    assert store.bindings.receipt(binding.session_id) == reserved.binding
    store.bindings.adopt_untracked_compression(epoch=epoch, session_id=binding.session_id, expected=reserved.binding)
    adopted = store.bindings.receipt(binding.session_id)
    assert (adopted.current_target, adopted.lineage) == ("c1", (owner, "c1"))
    assert json.loads(route_text(store, binding.route))["session_id"] == "c1"
    assert store.bindings.validate_lineage(adopted) == "c1"
    assert store.bindings.compression_adoptable(adopted) is False


def test_compression_steps_of_another_identity_are_not_adoptable(store):
    epoch = begin(store)
    binding, reserved = reserve(store, epoch)
    owner = str(binding.session_id)
    _compress(store, owner, "c-foreign", route=binding.route, owner=owner, user="someone-else")
    assert store.bindings.compression_adoptable(reserved.binding) is False


# ── end_idle, history probes, boot ───────────────────────────────────────


def test_end_idle_stamps_only_an_idle_open_target(store):
    epoch = begin(store)
    store.sessions.create(NewSession(SessionId("t-open"), "cli", session_key="k-open"))
    assert store.bindings.end_idle(epoch=epoch, session_id=SessionId("t-open"), target_id=SessionId("t-open"),
                                   reason="idle") == 1
    assert store.sessions.get(SessionId("t-open")).end_reason == "idle"
    assert raw(store, "SELECT generation FROM peer_boundaries WHERE session_key = 'k-open'") == [(1,)]
    assert store.bindings.end_idle(epoch=epoch, session_id=SessionId("t-open"), target_id=SessionId("t-open"),
                                   reason="idle") == 0
    store.sessions.create(NewSession(SessionId("t-busy"), "cli"))
    raw(store, "INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
               "payload_digest, owner_epoch, generation, admitted_at) VALUES ('q2', 't-busy', 1, 'p', 'r', 'queue', "
               "'queued', '{}', '', ?, 0, 0)", (epoch,))
    assert store.bindings.end_idle(epoch=epoch, session_id=SessionId("t-busy"), target_id=SessionId("t-busy"),
                                   reason="idle") == 0
    with pytest.raises(FenceStale):
        store.bindings.end_idle(epoch=epoch + 1, session_id=SessionId("t-busy"), target_id=SessionId("t-busy"),
                                reason="idle")


def test_target_has_history_ignores_prefix_entries(store):
    store.sessions.create(NewSession(SessionId("h1"), "cli", model="m", cwd="/w"))     # a prefix entry only
    assert store.bindings.target_has_history("h1") is False
    store.sessions.create(NewSession(SessionId("h2"), "cli", parent_session_id=SessionId("h1")))
    assert store.bindings.target_has_history("h1") is True


def test_boot_ids_keep_open_and_queued_and_drop_ended(store):
    epoch = begin(store)
    open_b, _ = reserve(store, epoch, request="r-open")
    ended_b, _ = reserve(store, epoch, request="r-ended")
    store.sessions.end(ended_b.session_id, "user_close")
    raw(store, f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {TYPED}) VALUES "
               f"('create:broken', 'create', 'broken', '[1]', 0, {TYPED_SLOTS})", receipt_typed_text("[1]"))
    assert set(store.bindings.boot_session_ids()) == {open_b.session_id, "broken"}


# ── the hand-off of moved receipts ───────────────────────────────────────


def test_release_handed_off_receipts_hands_the_conversation_to_the_lane(store):
    epoch = begin(store)
    binding, _ = reserve(store, epoch)
    owner = str(binding.session_id)
    _reset(store, epoch, owner, "seg-2")
    raw(store, "UPDATE sessions SET title = 'Named', title_source = 'user' WHERE id = ?", (owner,))
    raw(store, "UPDATE session_origins SET session_key = 'agent:main:telegram:dm:9', source = 'telegram', "
               "chat_id = '9' WHERE session_id = 'seg-2'")
    kept, _ = reserve(store, epoch, request="r-kept")
    assert store.bindings.release_handed_off_receipts(epoch=epoch, lanes=frozenset({"slack"})) == {}
    handed = store.bindings.release_handed_off_receipts(epoch=epoch, lanes=frozenset({"telegram"}))
    assert handed == {owner: ("seg-2", "telegram")}
    refusal(lambda: store.bindings.receipt(binding.session_id), "storage_unavailable")
    first = store.sessions.get(binding.session_id)
    assert (first.session_key, first.source, first.chat_id) == ("agent:main:telegram:dm:9", "telegram", "9")
    assert store.sessions.get(SessionId("seg-2")).title == "Named"
    assert first.title is None
    assert store.bindings.receipt(kept.session_id).session_id == kept.session_id


# ── API bindings ─────────────────────────────────────────────────────────


def api_binding(sid: str = "api-1", *, route: str = "agent:main:api_server:dm:api-1", source: str = "api_server",
                title: Optional[str] = None, declared: Optional[str] = None, caller: Optional[str] = None,
                extra: Optional[dict] = None) -> NewApiBinding:
    entry = {"session_id": sid, "session_key": route, "created_at": STAMP, "updated_at": STAMP}
    receipt = {"profile_id": "default", "session_id": sid, "route": route, "entry": entry, "storage_source": source,
               **({"declared_key": declared} if declared else {}), **(extra or {})}
    return NewApiBinding(session_id=SessionId(sid), route=route, storage_source=source, title=title,
                         declared_key=declared, caller_key=caller, origin={"user_id": "u1", "platform": "api"},
                         entry=entry, receipt=receipt, started_at=1700000000.0)


def test_bind_api_publishes_row_route_declared_key_and_receipt(store):
    epoch = begin(store)
    store.bindings.bind_api(epoch=epoch, binding=api_binding(declared="conv-1"))
    record = store.sessions.get(SessionId("api-1"))
    assert (record.source, record.session_key, record.chat_id, record.user_id, record.chat_type) == (
        "api_server", "agent:main:api_server:dm:api-1", "api-1", "u1", "dm")
    assert record.started_at == 1700000000.0
    assert store.bindings.declared_session("conv-1") == "api-1"
    stored = store.bindings.api_binding(SessionId("api-1"))
    assert (stored.declared_key, stored.storage_source, stored.room_generation) == ("conv-1", "api_server", 0)
    assert json.loads(route_text(store, "agent:main:api_server:dm:api-1"))["session_id"] == "api-1"
    store.bindings.bind_api(epoch=epoch, binding=api_binding(declared="conv-1"))           # a replay writes nothing
    with pytest.raises(ProofRejected):
        store.bindings.bind_api(epoch=epoch, binding=api_binding(source="bot_room", title="t"))
    refusal(lambda: store.bindings.bind_api(epoch=epoch, binding=api_binding(declared="conv-2")), "admission_conflict")
    refusal(lambda: store.bindings.bind_api(epoch=epoch, binding=api_binding(
        "api-2", route="agent:main:api_server:dm:api-2", declared="conv-1")), "admission_conflict")
    assert store.sessions.get(SessionId("api-2")) is None
    assert store.bindings.api_binding(SessionId("api-3")) is None


def test_bot_room_binding_owns_its_title_and_hides_the_row(store):
    epoch = begin(store)
    store.bindings.bind_api(epoch=epoch, binding=api_binding("room-1", route="r-room-1", source="bot_room",
                                                             title="Room"))
    record = store.sessions.get(SessionId("room-1"))
    assert (record.title, record.hidden) == ("Room", True)
    refusal(lambda: store.bindings.bind_api(epoch=epoch, binding=api_binding(
        "room-2", route="r-room-2", source="bot_room", title="Room")), "admission_conflict")


def test_bind_api_adopts_a_legacy_key_and_takes_back_a_heal_replacement(store):
    epoch = begin(store)
    store.sessions.create(NewSession(SessionId("api-old"), "api_server", session_key="caller-key"))
    store.bindings.bind_api(epoch=epoch, binding=api_binding("api-old", route="r-old", caller="caller-key"))
    assert store.bindings.api_binding(SessionId("api-old")).declared_key == "caller-key"
    assert store.bindings.declared_session("caller-key") == "api-old"
    raw(store, "INSERT INTO routes(route_scope, session_key, entry_text, session_ref, updated_at) VALUES "
               "('', 'r-heal', '{\"session_id\":\"heal-x\"}', 'heal-x', 0)")
    store.bindings.bind_api(epoch=epoch, binding=api_binding("api-heal", route="r-heal"))
    assert json.loads(route_text(store, "r-heal"))["session_id"] == "api-heal"
    refusal(lambda: store.bindings.bind_api(epoch=epoch, binding=api_binding("api-steal", route="r-heal")),
            "admission_conflict")


def test_bind_api_retired_ids_and_the_walk_fence(store):
    epoch = begin(store)
    raw(store, "INSERT INTO receipts(key, kind, session_id, expiring, created_at) VALUES "
               "('retired_session:api-r', 'retired_session', 'api-r', 1, 0)")
    refusal(lambda: store.bindings.bind_api(epoch=epoch, binding=api_binding("api-r", route="r-r")), "not_found")
    successor = str(api_generation_id("api-r", 1))
    store.bindings.bind_api(epoch=epoch, binding=api_binding(successor, route="r-s"), walked_from=SessionId("api-r"))
    assert raw(store, "SELECT expiring FROM receipts WHERE key = 'retired_session:api-r'") == [(0,)]
    third = str(api_generation_id("other", 1))
    refusal(lambda: store.bindings.bind_api(epoch=epoch, binding=api_binding(third, route="r-t"),
                                            walked_from=SessionId("other")), "chain_moved")
    gate_refusal = AuthorityRefusal("queue_full")

    class Gate:
        def refusal(self) -> AuthorityRefusal:
            return gate_refusal
    refusal(lambda: store.bindings.bind_api(epoch=epoch, binding=api_binding("api-g", route="r-g"),
                                            gate=lambda: Gate()), "queue_full")


# ── history control (MD-11) ──────────────────────────────────────────────


def test_history_bindings_read_bound_and_unbound_ids_in_one_statement(store):
    raw(store, "INSERT INTO state_meta(key, value) VALUES ('gateway.history_control.v1.h-a', '[\"default\",\"u1\"]'), "
               "('gateway.history_control.v1.h-b', '[\"default\",\"u2\"]')")
    with counted() as one:
        found = store.bindings.history_bindings([SessionId("h-a"), SessionId("h-x"), SessionId("h-b")])
    assert found == {"h-a": '["default","u1"]', "h-x": None, "h-b": '["default","u2"]'}
    assert len(one) == 1
    with counted() as many:
        store.bindings.history_bindings([SessionId(f"h-{n}") for n in range(50)])
    assert len(many) == 1
    assert store.bindings.history_binding(SessionId("h-a")) == '["default","u1"]'
    assert store.bindings.history_binding(SessionId("h-x")) is None
    assert store.bindings.history_bindings([]) == {}


def test_authorize_history_rules(store):
    store.sessions.create(NewSession(SessionId("tui-1"), "tui"))
    store.sessions.create(NewSession(SessionId("routed"), "tui", session_key="k"))
    store.sessions.create(NewSession(SessionId("foreign"), "tui", user_id="someone"))
    store.sessions.create(NewSession(SessionId("imported"), "import"))
    raw(store, "INSERT INTO state_meta(key, value) VALUES ('gateway.history_control.v1.imported', '[\"x\",\"u1\"]')")
    check = store.bindings.authorize_history
    assert check(session_id=SessionId("missing"), profile_id="default", subject="u1", may_create=True, owner=None) is False
    assert check(session_id=SessionId("routed"), profile_id="default", subject="u1", may_create=True, owner=None) is False
    assert check(session_id=SessionId("tui-1"), profile_id="default", subject="u1", may_create=True, owner=None) is True
    with pytest.raises(ProofRejected):
        check(session_id=SessionId("tui-1"), profile_id="default", subject="u1", may_create=False, owner=None)
    with pytest.raises(ProofRejected):
        check(session_id=SessionId("foreign"), profile_id="default", subject="u1", may_create=True, owner=None)
    assert check(session_id=SessionId("imported"), profile_id="default", subject="u1", may_create=False,
                 owner=None) is True
    with pytest.raises(ProofRejected):
        check(session_id=SessionId("imported"), profile_id="default", subject="u2", may_create=True, owner=None)
    with pytest.raises(ProofRejected):
        check(session_id=SessionId("foreign"), profile_id="default", subject="u1", may_create=True,
              native_transport=False, owner=None)


def add_message(store: Any, session_id: str) -> None:
    def write(conn: Any) -> None:
        (mid,) = conn.execute(
            "INSERT INTO messages(session_id, seq, kind, role, created_at) SELECT ?1, COALESCE(MAX(seq), 0) + 1, "
            "'message', 'user', 1 FROM messages WHERE session_id = ?1 RETURNING id", (session_id,)).fetchone()
        conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 4, 'text', 'plain', 'hi')",
                     (mid,))
    store.holder().write(write)


def set_receipt(store: Any, owner: str, **changes: Any) -> None:
    receipt = json.loads(raw(store, "SELECT result_json FROM receipts WHERE key = ?", (f"create:{owner}",))[0][0])
    entry = changes.pop("target", None)
    if entry is not None:
        receipt["entry"]["session_id"] = entry
    receipt.update(changes)
    raw(store, f"UPDATE receipts SET result_json = ?, {TYPED_SET} WHERE key = ?",
        (json.dumps(receipt), *receipt_typed(receipt), f"create:{owner}"))


def test_binding_marks_reads_both_marks_in_one_snapshot(store, monkeypatch):
    epoch = begin(store)
    binding, _ = reserve(store, epoch)
    sid = str(binding.session_id)
    real = bindings.meta_value

    def racing(conn: Any, key: str) -> Any:
        # Another writer commits a legacy binding between the receipt probe and this one.
        raw(store, "INSERT INTO state_meta(key, value) VALUES (?, '{}')", (key,))
        return real(conn, key)
    monkeypatch.setattr(bindings, "meta_value", racing)
    marks = store.bindings.binding_marks(SessionId(sid))
    assert (marks.policy, marks.legacy) == (True, False)


# ── G1: statement budgets ────────────────────────────────────────────────


def test_hot_reads_are_constant(store):
    epoch = begin(store)
    binding, _ = reserve(store, epoch)
    with counted() as receipt:
        store.bindings.receipt(binding.session_id)
    assert len(receipt) == 1
    with counted() as declared:
        store.bindings.declared_session("nope")
    assert len(declared) == 1
    with counted() as api:
        store.bindings.api_binding(binding.session_id)
    assert len(api) == 1
    with counted() as owner:
        store.bindings.lineage_owner(binding.session_id)
    assert len(owner) <= 2


def test_reserve_is_constant_and_list_reads_do_not_scale(store):
    epoch = begin(store)
    with counted() as first:
        reserve(store, epoch, request="r-0")
    for n in range(1, 20):
        reserve(store, epoch, request=f"r-{n}")
    with counted() as later:
        reserve(store, epoch, request="r-last")
    # One new conversation's write: the fence, replay, retirement, row and route probes, the sessions create helper's
    # rows (principal, session, origin, prefix, the session-list revision bump) and the route and receipt.
    assert len(first) == len(later) <= 15
    with counted() as ids:
        assert len(store.bindings.local_session_ids()) == 21
    with counted() as lineages:
        store.bindings.list_lineages()
    with counted() as boot:
        assert len(store.bindings.boot_session_ids()) == 21
    assert (len(ids), len(lineages), len(boot)) == (1, 1, 1)


# ── G2: every statement these modules run is registered and planned ──────


def test_every_bindings_statement_is_declared_by_its_own_modules():
    modules = {m.__name__ for m in (bindings, _bindings_api, _bindings_lineage, _bindings_store)}
    declared = [s for s in sql_registry.all_statements() if s.module in modules]
    assert declared and all(s.name.startswith("bindings.") for s in declared)
    assert {s.module for s in declared} == modules
    assert not getattr(bindings, "__stub__", False)
