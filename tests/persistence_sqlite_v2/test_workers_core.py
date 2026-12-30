"""The sqlite-v2 worker execution core and profile identity: the receipt transaction, registration and adoption, the
admission reservation and its loss, child reservation, finish and retirement, usage, the turn lease and compression
lock operations, the delegation ledger, the receipt reads, and the profile rekey and purge, with their statement
budgets (G1). Sessions come from the sessions repository; epochs, turns and the rows other repositories own are seeded
as raw rows. The plan gate (G2, ``test_query_plans.py``) covers every statement these modules declare."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

from persistence import AuthorityRefusal, FenceStale, ProfileScope, ProofRejected, SessionId, UnknownExecution
from persistence.authority.bindings import local_session_id
from persistence.authority.vocabulary import admission_fingerprint
from persistence.conversation.sessions import END_REASON_COMPRESSION, NewSession
from persistence.housekeeping.profile_identity import ProfileIdentityCollision
from persistence.workers.delegations import (
    WorkerDelegationChild, WorkerDelegationClaim, WorkerDelegationCompletion, WorkerDelegationDispatch,
    WorkerDelegationPayload,
)
from persistence.workers.executions import WorkerKind, WorkerStatus, WorkerTurnLease
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.workers import _core
from tests.persistence_sqlite_v2 import statement_counting

SESSION = SessionId("sess-worker")
EXECUTION = "exec-1"
SECRET = "adoption-secret-0123456789abcdef"
CHILD_SECRET = "c" * 32
IDENTITY = {"profile_id": "profile-a", "pid": 4242, "birth": 1700000000.5}


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "profile"
    path.mkdir()
    return path


@pytest.fixture
def store(home: Path) -> Iterator[Any]:
    backend = SQLiteV2Backend({ProfileScope(profile_dir=home, name="default").hermes_home_key: home / "state.db"})
    try:
        yield backend.open(ProfileScope(profile_dir=home, name="default"))
    finally:
        backend.close()


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    """One test-side statement in its own write transaction (seeding and probes; not repository SQL)."""
    return store.holder().write(lambda conn: conn.execute(sql, params).fetchall())


def begin_epoch(store: Any) -> int:
    return raw(store, "INSERT INTO epochs(epoch, instance_id, started_at) SELECT COALESCE(MAX(epoch), 0) + 1, 'i', 0 "
                      "FROM epochs RETURNING epoch")[0][0]


def create(store: Any, sid: str, *, source: str = "cli", **fields: Any) -> SessionId:
    return store.sessions.create(NewSession(session_id=SessionId(sid), source=source, **fields))


def turn(store: Any, tid: str, sid: str, status: str, *, epoch: Optional[int] = None, generation: Optional[int] = None,
         principal: str = "uid:1", ordinal: Optional[int] = None) -> None:
    if ordinal is None:
        ordinal = raw(store, "SELECT COALESCE(MAX(ordinal), 0) + 1 FROM turns WHERE session_id = ?", (sid,))[0][0]
    raw(store, "INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
               "payload_digest, owner_epoch, generation, admitted_at, settled_at) "
               "VALUES (?, ?, ?, ?, ?, 'queue', ?, '{}', 'd', ?, ?, 0, ?)",
        (tid, sid, ordinal, principal, tid, status, epoch, generation, 1.0 if status == "terminal" else None))


def set_generation(store: Any, sid: str, generation: int) -> None:
    raw(store, "INSERT INTO leases(session_id, resource, generation) VALUES (?, 'turn', ?) "
               "ON CONFLICT(session_id, resource) DO UPDATE SET generation = excluded.generation", (sid, generation))


def revision(store: Any, sid: str = SESSION) -> int:
    row = raw(store, "SELECT revision FROM leases WHERE session_id = ? AND resource = 'turn'", (sid,))
    return row[0][0] if row else 0


def ident(epoch: Any, *, sequence: Any = 1, execution_id: Any = EXECUTION, session_id: Any = SESSION,
          generation: Any = 0) -> dict[str, Any]:
    return {"epoch": epoch, "execution_id": execution_id, "session_id": session_id, "generation": generation,
            "sequence": sequence}


def worker(store: Any, *, source: str = "cli", **fields: Any) -> int:
    create(store, SESSION, source=source, **fields)
    epoch = begin_epoch(store)
    store.worker_executions.register(epoch=epoch, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                     kind=WorkerKind.COMPUTE, adoption_secret=SECRET)
    return epoch


def last_sequence(store: Any, execution_id: str = EXECUTION) -> int:
    return raw(store, "SELECT last_sequence FROM runs WHERE id = ?", (execution_id,))[0][0]


@contextmanager
def refused(reason: str, kind: type = AuthorityRefusal) -> Iterator[None]:
    with pytest.raises(AuthorityRefusal) as caught:
        yield
    assert caught.value.reason == reason, caught.value.reason
    assert isinstance(caught.value, kind)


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


def dead_pid() -> str:
    """The pid of an exited process, stamped as real holders stamp it: Linux probes only its own PID namespace."""
    from process_identity import holder_namespace_token

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    assert proc.wait(timeout=60.0) == 0
    return f"{proc.pid}{holder_namespace_token()}"


def apply(store: Any, epoch: int, operation: str, handler: Any, payload: Optional[dict] = None, **identity: Any) -> Any:
    """One receipt transaction with a test handler (an operation whose real handler is another module's)."""
    with _core.refused():
        return _core.apply_receipt(store.holder(), **ident(epoch, **identity), operation=operation,
                                   payload={} if payload is None else payload, handler=handler)


def child_claim(child: Any) -> str:
    scope = dict(IDENTITY, session_id=child.session_id, execution_id=child.execution_id, generation=0,
                 secret=CHILD_SECRET)
    return admission_fingerprint(canonical_target=child.session_id, payload=scope | {"principal": "subject-a"})


def reserve_child(store: Any, epoch: int, *, sequence: int = 1, secret: Any = CHILD_SECRET, limits=(10, 1),
                  refused_code: Optional[str] = None, **identity: Any) -> Any:
    return store.worker_executions.reserve_child(
        **ident(epoch, sequence=sequence, **identity), secret=secret, principal="subject-a",
        max_concurrent_children=limits[0], max_spawn_depth=limits[1], refused=refused_code, **IDENTITY)


# ── registration and adoption ────────────────────────────────────────────────


def test_register_creates_a_registered_run_and_replays_exact_duplicates(store):
    epoch = worker(store)
    record = store.worker_executions.verify_claim(execution_id=EXECUTION, session_id=SESSION, generation=0,
                                                  adoption_secret=SECRET)
    assert (record.kind, record.status, record.owner_epoch, record.last_sequence) == (
        WorkerKind.COMPUTE, WorkerStatus.REGISTERED, epoch, 0)
    again = store.worker_executions.register(epoch=epoch, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                             kind=WorkerKind.COMPUTE, adoption_secret=SECRET)
    assert again == record
    with refused("admission_conflict"):
        store.worker_executions.register(epoch=epoch, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                         kind=WorkerKind.CRON, adoption_secret=SECRET)


def test_register_checks_inputs_before_the_store_then_fences(store):
    create(store, SESSION)
    epoch = begin_epoch(store)
    reg = store.worker_executions.register
    for bad in ({"execution_id": ""}, {"session_id": "x" * 1025}, {"kind": "nope"}, {"adoption_secret": ""}):
        with refused("invalid_params"):
            reg(**({"epoch": 99, "execution_id": EXECUTION, "session_id": SESSION, "generation": 0,
                    "kind": WorkerKind.CRON, "adoption_secret": SECRET} | bad))
    with refused("stale_epoch", FenceStale):
        reg(epoch=epoch + 1, execution_id=EXECUTION, session_id=SESSION, generation=0, kind="cron",
            adoption_secret=SECRET)
    with refused("not_found"):
        reg(epoch=epoch, execution_id=EXECUTION, session_id="ghost", generation=0, kind="cron", adoption_secret=SECRET)
    for generation in (1, True, 0.0):
        with refused("stale_generation", FenceStale):
            reg(epoch=epoch, execution_id=EXECUTION, session_id=SESSION, generation=generation, kind="cron",
                adoption_secret=SECRET)


def test_register_admits_one_live_worker_per_runtime_lineage(store):
    epoch = worker(store)
    store.sessions.end(SESSION, END_REASON_COMPRESSION)
    create(store, "sess-cont", parent_session_id=SESSION)
    with refused("stale_generation", FenceStale):
        store.worker_executions.register(epoch=epoch, execution_id="exec-2", session_id="sess-cont", generation=0,
                                         kind="cron", adoption_secret=SECRET)
    create(store, "sess-other")
    store.worker_executions.register(epoch=epoch, execution_id="exec-3", session_id="sess-other", generation=0,
                                     kind="cron", adoption_secret=SECRET)


def test_register_require_idle_and_the_unknown_admission_barrier(store):
    create(store, SESSION)
    epoch = begin_epoch(store)
    turn(store, "t-queued", SESSION, "queued")
    with refused("stale_generation", FenceStale):
        store.worker_executions.register(epoch=epoch, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                         kind="cron", adoption_secret=SECRET, require_idle=True)
    raw(store, "UPDATE turns SET status = 'unknown' WHERE id = 't-queued'")
    with refused("unknown_execution", UnknownExecution):
        store.worker_executions.register(epoch=epoch, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                         kind="cron", adoption_secret=SECRET)
    assert raw(store, "SELECT COUNT(*) FROM runs") == [(0,)]


def test_adopt_reowns_on_proof_and_moves_the_linked_started_admission(store):
    epoch = worker(store)
    turn(store, "t-1", SESSION, "started", epoch=epoch, generation=0)
    rotated = begin_epoch(store)
    with refused("permission_denied", ProofRejected):
        store.worker_executions.adopt(epoch=rotated, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                      adoption_secret="wrong-secret-0123456789abcd")
    record = store.worker_executions.adopt(epoch=rotated, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                           adoption_secret=SECRET)
    assert (record.owner_epoch, record.status) == (rotated, WorkerStatus.RUNNING)
    assert raw(store, "SELECT status, owner_epoch FROM turns WHERE id = 't-1'") == [("started", rotated)]
    with refused("not_found"):
        store.worker_executions.adopt(epoch=rotated, execution_id="ghost", session_id=SESSION, generation=0,
                                      adoption_secret=SECRET)
    store.worker_executions.finish(**ident(rotated))
    with refused("stale_generation", FenceStale):
        store.worker_executions.adopt(epoch=rotated, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                      adoption_secret=SECRET)


# ── the receipt transaction ──────────────────────────────────────────────────


def test_replay_conflict_sequence_and_the_epoch_fences(store):
    epoch = worker(store)
    lease = WorkerTurnLease("holder-a", 300.0)
    assert store.worker_executions.acquire_turn_lease(**ident(epoch), lease=lease) is True
    assert store.worker_executions.acquire_turn_lease(**ident(epoch), lease=lease) is True
    assert last_sequence(store) == 1
    with refused("admission_conflict"):
        store.worker_executions.acquire_turn_lease(**ident(epoch), lease=WorkerTurnLease("holder-a", 60.0))
    for sequence in (0, -1, True, 1.0, "1"):
        with refused("invalid_params"):
            store.worker_executions.acquire_turn_lease(**ident(99, sequence=sequence), lease=lease)
    with refused("invalid_params"):
        store.worker_executions.acquire_turn_lease(**ident(epoch, sequence=3), lease=lease)
    rotated = begin_epoch(store)
    with refused("stale_epoch", FenceStale):
        store.worker_executions.acquire_turn_lease(**ident(epoch, sequence=2), lease=lease)
    with refused("stale_epoch", FenceStale):
        store.worker_executions.acquire_turn_lease(**ident(rotated, sequence=2), lease=lease)


def test_the_assignment_answers_before_the_owner_epoch(store):
    epoch = worker(store)
    create(store, "elsewhere")
    lease = WorkerTurnLease("h", 300.0)
    with refused("not_found"):
        store.worker_executions.acquire_turn_lease(**ident(epoch, execution_id="ghost"), lease=lease)
    with refused("permission_denied", ProofRejected):
        store.worker_executions.acquire_turn_lease(**ident(epoch, session_id="elsewhere"), lease=lease)
    with refused("stale_generation", FenceStale):
        store.worker_executions.acquire_turn_lease(**ident(epoch, generation=1), lease=lease)
    set_generation(store, SESSION, 1)
    with refused("stale_generation", FenceStale):
        store.worker_executions.acquire_turn_lease(**ident(epoch), lease=lease)


def test_the_revision_moves_only_when_the_operation_wrote_and_a_refusal_commits_nothing(store):
    epoch = worker(store)
    start = revision(store)
    assert store.worker_executions.compression_lock_holder(**ident(epoch)) is None
    assert revision(store) == start
    with refused("invalid_params"):
        store.worker_executions.acquire_turn_lease(**ident(epoch, sequence=2), lease=WorkerTurnLease("", 300.0))
    assert (last_sequence(store), revision(store)) == (1, start)
    assert store.worker_executions.acquire_turn_lease(**ident(epoch, sequence=2), lease=WorkerTurnLease("h")) is True
    assert revision(store) == start + 1
    store.worker_executions.finish(**ident(epoch, sequence=3))
    assert revision(store) == start + 2


def test_finish_compacts_read_receipts_and_keeps_mutation_receipts_replayable(store):
    epoch = worker(store)
    read = apply(store, epoch, "compression.context", lambda h, c, s, p: {"session": {"id": s}})
    assert read == {"session": {"id": SESSION}}
    assert store.worker_executions.acquire_turn_lease(**ident(epoch, sequence=2), lease=WorkerTurnLease("h")) is True
    store.worker_executions.finish(**ident(epoch, sequence=3))
    store.worker_executions.finish(**ident(epoch, sequence=3))
    with refused("stale_generation", FenceStale):
        apply(store, epoch, "compression.context", lambda h, c, s, p: {"session": {"id": s}})
    assert store.worker_executions.acquire_turn_lease(**ident(epoch, sequence=2), lease=WorkerTurnLease("h")) is True
    with refused("stale_generation", FenceStale):
        store.worker_executions.acquire_turn_lease(**ident(epoch, sequence=4), lease=WorkerTurnLease("h"))
    assert store.sessions.get(SESSION).ended_at is None
    assert store.worker_executions.has_live_worker() is False


def test_a_handler_failure_rolls_back_its_writes_and_the_receipt(store):
    epoch = worker(store)

    def failing(holder: Any, conn: Any, sid: str, payload: Any) -> Any:
        conn.execute("UPDATE leases SET revision = revision + 100 WHERE session_id = ?", (sid,))
        raise RuntimeError("boom")
    before = revision(store)
    with pytest.raises(RuntimeError):
        apply(store, epoch, "session.lifecycle", failing)
    assert (last_sequence(store), revision(store)) == (0, before)


# ── persist_operation ────────────────────────────────────────────────────────


def test_persist_operation_refuses_operations_outside_its_table_before_the_store(store):
    epoch = worker(store)
    for operation in ("child.reserve", "delegation.read", "session.context", "turn.release", "no.such", 7):
        with refused("invalid_params"):
            store.worker_executions.persist_operation(**ident(epoch + 7), operation=operation, payload={})
    with refused("invalid_params"):
        store.worker_executions.persist_operation(**ident(epoch + 7), operation="execution.finish", payload=[])
    with refused("stale_epoch", FenceStale):
        store.worker_executions.persist_operation(**ident(epoch + 7), operation="usage.main", payload={"x": 1})
    with refused("invalid_params"):
        store.worker_executions.persist_operation(**ident(epoch), operation="usage.main", payload={"x": 1})
    result = store.worker_executions.persist_operation(**ident(epoch), operation="turn.acquire",
                                                       payload={"holder": "h", "ttl_seconds": 300.0})
    assert result == {"value": True}
    assert store.worker_executions.acquire_turn_lease(**ident(epoch), lease=WorkerTurnLease("h", 300.0)) is True
    assert last_sequence(store) == 1


# ── usage ────────────────────────────────────────────────────────────────────


def usage_rows(store: Any, sid: str = SESSION) -> list[tuple]:
    return raw(store, "SELECT entry, task, model, billing_provider, api_calls, input_tokens, output_tokens, "
                      "estimated_cost_usd FROM usage WHERE session_id = ? ORDER BY id", (sid,))


def test_record_usage_lands_one_ledger_row_and_replays_once(store):
    epoch = worker(store)
    usage = {"input_tokens": 100, "output_tokens": 40, "api_call_count": 2, "estimated_cost_usd": 0.25,
             "model": "model-x", "billing_provider": "prov"}
    store.worker_executions.record_usage(**ident(epoch), **usage)
    store.worker_executions.record_usage(**ident(epoch), **usage)
    assert usage_rows(store) == [("call", "", "model-x", "prov", 2, 100, 40, 0.25)]
    route = store.usage.recent_route(SESSION)
    assert (route.route.model, route.api_call_count) == ("model-x", 2)
    with refused("admission_conflict"):
        store.worker_executions.record_usage(**ident(epoch), input_tokens=999)


def test_record_usage_bounds_and_the_source_set_aside(store):
    epoch = worker(store)
    for bad in ({"input_tokens": -1}, {"api_call_count": True}, {"output_tokens": 2**53 + 1},
                {"estimated_cost_usd": -0.1}, {"actual_cost_usd": 2e12}, {"absolute": 1}, {"model": "m" * 4097}):
        with refused("invalid_params"):
            store.worker_executions.record_usage(**ident(epoch), **bad)
    with refused("invalid_params"):
        store.worker_executions.record_usage(**ident(epoch), unknown_key=1)
    assert last_sequence(store) == 0
    store.worker_executions.record_usage(**ident(epoch), input_tokens=1, source={"not": "a label"})


def test_record_usage_inherits_the_session_route_and_stamps_the_surface(store):
    epoch = worker(store, source="local")
    store.sessions.update_model(SESSION, "seed-model")
    store.usage.set_billing_route(SESSION, provider="seed-provider", base_url="seed-url")
    store.worker_executions.record_usage(**ident(epoch), input_tokens=3, api_call_count=1, source="gui")
    assert usage_rows(store)[-1][:5] == ("call", "", "seed-model", "seed-provider", 1)
    assert store.sessions.get(SESSION).created_source == "desktop"
    store.worker_executions.record_usage(**ident(epoch, sequence=2), model="m", billing_provider="p",
                                         estimated_cost_usd=0.0, source="tui")
    assert usage_rows(store)[-1][2:4] == (None, None)
    assert store.sessions.get(SESSION).created_source == "desktop"


def test_absolute_and_auxiliary_usage(store):
    epoch = worker(store)
    store.worker_executions.record_usage(**ident(epoch), input_tokens=10, api_call_count=2, model="m",
                                         billing_provider="p")
    store.worker_executions.record_usage(**ident(epoch, sequence=2), input_tokens=4, api_call_count=1, absolute=True)
    assert usage_rows(store)[-1][:2] == ("absolute", "")
    assert store.usage.recent_route(SESSION).api_call_count == 2
    store.worker_executions.record_auxiliary_usage(**ident(epoch, sequence=3), task="vision", input_tokens=5)
    assert usage_rows(store)[-1] == ("aux", "vision", "unknown", "", 1, 5, 0, None)
    for bad in ({"task": ""}, {"task": "vision", "absolute": None}, {"task": "vision", "billing_mode": None}):
        with refused("invalid_params"):
            store.worker_executions.record_auxiliary_usage(**ident(epoch, sequence=4), **bad)


def test_usage_main_stamps_the_owner_generation_into_the_clock(store):
    epoch = worker(store)
    store.worker_executions.record_usage(**ident(epoch), input_tokens=1, prompt_cache_clock='{"at": 1}')
    clock = store.usage.prompt_cache_clock(SESSION).clock
    assert json.loads(clock) == {"at": 1, "generation": 0}
    store.worker_executions.record_usage(**ident(epoch, sequence=2), input_tokens=1, prompt_cache_clock="plain")
    assert store.usage.prompt_cache_clock(SESSION).clock == "plain"


# ── children and finish ──────────────────────────────────────────────────────


def test_reserve_child_mints_a_running_child_and_its_subagent_row(store):
    epoch = worker(store, profile_name="prof")
    reservation = reserve_child(store, epoch)
    child = reservation.child
    assert child.execution_id.startswith(EXECUTION + "/child:") and child.generation == 0
    row = store.sessions.get(child.session_id)
    assert (row.source, row.parent_session_id, row.model_config.get("_delegate_from"), row.profile_name) == (
        "subagent", SESSION, SESSION, "prof")
    record = store.worker_executions.verify_claim(execution_id=child.execution_id, session_id=child.session_id,
                                                  generation=0, adoption_secret=child_claim(child))
    assert (record.kind, record.status, record.owner_epoch) == (WorkerKind.CHILD, WorkerStatus.RUNNING, epoch)
    assert reserve_child(store, epoch, limits=(0, 0), refused_code="runtime_draining") == reservation
    with refused("admission_conflict"):
        reserve_child(store, epoch, secret="d" * 32)
    for secret in ("short", "x" * 257, 7, WorkerDelegationPayload({"secret": CHILD_SECRET, "extra": 1})):
        with refused("invalid_params"):
            reserve_child(store, epoch, sequence=2, secret=secret)
    with refused("stale_epoch", FenceStale):
        reserve_child(store, epoch + 5, sequence=2, secret=WorkerDelegationPayload({"other": 1}))


def test_reserve_child_refusals_are_committed_receipts(store):
    epoch = worker(store)
    assert reserve_child(store, epoch, refused_code="runtime_draining").refused == "runtime_draining"
    assert reserve_child(store, epoch, sequence=2, limits=(1, 1)).child is not None
    assert reserve_child(store, epoch, sequence=3, limits=(1, 1)).refused == "delegation_capacity"
    child = reserve_child(store, epoch, sequence=4, limits=(2, 1)).child
    nested = reserve_child(store, epoch, execution_id=child.execution_id, session_id=child.session_id)
    assert nested.refused == "delegation_depth_exceeded"
    assert last_sequence(store) == 4


def test_finish_retires_live_children_and_ends_their_rows(store):
    epoch = worker(store)
    own = reserve_child(store, epoch).child
    retired = reserve_child(store, epoch, sequence=2).child
    store.worker_executions.finish(epoch=epoch, execution_id=own.execution_id, session_id=own.session_id,
                                   generation=0, sequence=1)
    assert store.sessions.get(own.session_id).end_reason == "agent_close"
    assert store.sessions.get(retired.session_id).ended_at is None
    store.worker_executions.finish(**ident(epoch, sequence=3))
    record = store.worker_executions.verify_claim(execution_id=retired.execution_id, session_id=retired.session_id,
                                                  generation=0, adoption_secret=child_claim(retired))
    assert record.status is WorkerStatus.TERMINAL
    assert store.sessions.get(retired.session_id).end_reason == "agent_close"
    assert store.sessions.get(SESSION).ended_at is None
    with refused("stale_generation", FenceStale):
        store.worker_executions.acquire_turn_lease(epoch=epoch, execution_id=retired.execution_id,
                                                   session_id=retired.session_id, generation=0, sequence=1,
                                                   lease=WorkerTurnLease("h"))


# ── leases ───────────────────────────────────────────────────────────────────


def test_turn_lease_operations_share_the_coordination_lease(store):
    epoch = worker(store)
    wx, coord = store.worker_executions, store.coordination
    assert wx.acquire_turn_lease(**ident(epoch), lease=WorkerTurnLease("a", 300.0)) is True
    assert coord.try_acquire_turn_lease(session_id=SESSION, holder="other", ttl_seconds=300.0) is False
    assert wx.renew_turn_lease(**ident(epoch, sequence=2), lease=WorkerTurnLease("a", 60)) is True
    assert wx.renew_turn_lease(**ident(epoch, sequence=3), lease=WorkerTurnLease("other", 60)) is False
    wx.cleanup_turn_lease(**ident(epoch, sequence=4), target_session_id=SESSION, holder="a")
    assert coord.try_acquire_turn_lease(session_id=SESSION, holder="other", ttl_seconds=300.0) is True
    assert wx.acquire_turn_lease(**ident(epoch, sequence=5), lease=WorkerTurnLease("a", 300.0)) is False
    holder = f"pid={dead_pid()}:turn=x"
    raw(store, "UPDATE leases SET holder = ? WHERE session_id = ? AND resource = 'turn'", (holder, SESSION))
    assert wx.acquire_turn_lease(**ident(epoch, sequence=6), lease=WorkerTurnLease("a", 300.0)) is True
    for bad in (WorkerTurnLease(""), WorkerTurnLease("h" * 1025), WorkerTurnLease("h", 0.05),
                WorkerTurnLease("h", 3601), WorkerTurnLease("h", True), WorkerTurnLease("h", "300")):
        with refused("invalid_params"):
            wx.acquire_turn_lease(**ident(epoch, sequence=7), lease=bad)


def test_cleanup_releases_only_along_the_compression_lineage(store):
    epoch = worker(store)
    store.sessions.end(SESSION, END_REASON_COMPRESSION)
    create(store, "sess-cont", parent_session_id=SESSION)
    create(store, "sess-foreign")
    assert store.coordination.try_acquire_turn_lease(session_id=SessionId("sess-cont"), holder="h") is True
    for target in ("sess-foreign", "sess-missing"):
        with refused("permission_denied", ProofRejected):
            store.worker_executions.cleanup_turn_lease(**ident(epoch), target_session_id=target, holder="h")
    store.worker_executions.cleanup_turn_lease(**ident(epoch), target_session_id="sess-cont", holder="h")
    assert store.coordination.try_acquire_turn_lease(session_id=SessionId("sess-cont"), holder="o") is True
    assert raw(store, "SELECT COUNT(*) FROM leases WHERE session_id = ? AND resource = 'turn'", (SESSION,)) == [(1,)]


def test_compression_lock_operations(store):
    epoch = worker(store)
    wx = store.worker_executions
    assert wx.acquire_compression_lock(**ident(epoch), lease=WorkerTurnLease("lock-a")) is True
    assert store.coordination.try_acquire_compression_lock(session_id=SESSION, holder="lock-b") is False
    assert wx.compression_lock_holder(**ident(epoch, sequence=2)) == "lock-a"
    assert wx.renew_compression_lock(**ident(epoch, sequence=3), lease=WorkerTurnLease("lock-b")) is False
    wx.cleanup_compression_lock(**ident(epoch, sequence=4), target_session_id=SESSION, holder="lock-a")
    assert wx.compression_lock_holder(**ident(epoch, sequence=5)) is None
    assert store.worker_executions.persist_operation(
        **ident(epoch, sequence=6), operation="compression.lock.acquire", payload={"holder": "lock-c"}) == {"value": True}


# ── reads ────────────────────────────────────────────────────────────────────


def test_verify_claim_order_and_the_execution_reads(store):
    epoch = worker(store)
    verify = store.worker_executions.verify_claim
    with refused("not_found"):
        verify(execution_id="ghost", session_id=SESSION, generation=0, adoption_secret="")
    with refused("permission_denied", ProofRejected):
        verify(execution_id=EXECUTION, session_id="other", generation=0, adoption_secret="")
    with refused("stale_generation", FenceStale):
        verify(execution_id=EXECUTION, session_id=SESSION, generation=True, adoption_secret="")
    with refused("invalid_params"):
        verify(execution_id=EXECUTION, session_id=SESSION, generation=0, adoption_secret="")
    with refused("permission_denied", ProofRejected):
        verify(execution_id=EXECUTION, session_id=SESSION, generation=0, adoption_secret="x" * 20)
    assert store.worker_executions.execution_session(execution_id=EXECUTION) == SESSION
    assert store.worker_executions.execution_session(execution_id="ghost") is None
    assert store.worker_executions.has_live_worker() is True
    store.worker_executions.finish(**ident(epoch))
    assert store.worker_executions.has_live_worker() is False


def test_publication_target_and_claim_origin_follow_the_recorded_move(store):
    epoch = worker(store)
    create(store, "sess-child")

    def publish(holder: Any, conn: Any, sid: str, payload: Any) -> Any:
        _core.move_execution(conn, EXECUTION, sid, "sess-child")
        return {"value": None, "worker_assignment": {"parent": sid, "session_id": "sess-child"}, "annotations": []}
    payload = {"child": "sess-child"}
    wx = store.worker_executions
    assert wx.publication_target(execution_id=EXECUTION, session_id=SESSION, generation=0, sequence=1,
                                 operation="compression.publish", payload=payload) == SESSION
    apply(store, epoch, "compression.publish", publish, payload)
    assert wx.claim_origin(execution_id=EXECUTION, session_id="sess-child") == SESSION
    assert wx.publication_target(execution_id=EXECUTION, session_id=SESSION, generation=0, sequence=1,
                                 operation="compression.publish", payload=payload) == "sess-child"
    assert wx.publication_target(execution_id=EXECUTION, session_id=SESSION, generation=0, sequence=1,
                                 operation="turn.acquire", payload={}) == SESSION
    with refused("permission_denied", ProofRejected):
        wx.publication_target(execution_id=EXECUTION, session_id=SESSION, generation=0, sequence=1,
                              operation="compression.publish", payload={"child": "other"})
    # The exact replay is addressed to the parent it left and answers with the stored move.
    assert apply(store, epoch, "compression.publish", publish, payload)["worker_assignment"]["session_id"] == "sess-child"
    assert wx.execution_session(execution_id=EXECUTION) == "sess-child"


# ── the admission reservation ────────────────────────────────────────────────


def _reserve(store: Any, epoch: int, admission_id: str = "t-1", principal_id: str = "uid:1", **kwargs: Any) -> Any:
    return store.worker_executions.reserve_for_admission(
        epoch=epoch, admission_id=admission_id, principal_id=principal_id, profile_id="profile-a", pid=4242,
        birth=1700000000.5, secret="worker-secret-0123456789", owner=None, **kwargs)


def test_reserve_for_admission_inserts_a_registered_compute_worker_and_loses_it(store):
    create(store, SESSION)
    epoch = begin_epoch(store)
    set_generation(store, SESSION, 3)
    turn(store, "t-1", SESSION, "started", epoch=epoch, generation=3)
    turn(store, "t-q", SESSION, "queued")
    with refused("stale_epoch", FenceStale):
        _reserve(store, epoch + 7, "absent")
    with refused("not_found"):
        _reserve(store, epoch, "absent")
    with refused("producer_not_started"):
        _reserve(store, epoch, "t-q")
    with refused("permission_denied", ProofRejected):
        _reserve(store, epoch, principal_id="someone-else")
    scope = _reserve(store, epoch, worker_subject="subject-x")
    assert (scope.session_id, scope.execution_id, scope.generation, scope.epoch) == (
        SESSION, "admission-worker:t-1", 3, epoch)
    claim = admission_fingerprint(canonical_target=SESSION, payload={
        "profile_id": "profile-a", "session_id": SESSION, "execution_id": scope.execution_id, "generation": 3,
        "pid": 4242, "birth": 1700000000.5, "secret": scope.secret, "principal": "subject-x"})
    record = store.worker_executions.verify_claim(execution_id=scope.execution_id, session_id=SESSION, generation=3,
                                                  adoption_secret=claim)
    assert (record.kind, record.status) == (WorkerKind.COMPUTE, WorkerStatus.REGISTERED)
    with refused("admission_conflict"):
        _reserve(store, epoch)
    before = revision(store)
    lose = store.worker_executions.lose_reservation
    with refused("stale_generation", FenceStale):
        lose(epoch=epoch, admission_id="t-1", execution_id=scope.execution_id, generation=4)
    lose(epoch=epoch, admission_id="t-1", execution_id=scope.execution_id, generation=3)
    assert raw(store, "SELECT status FROM turns WHERE id = 't-1'") == [("unknown",)]
    assert revision(store) == before + 1
    assert store.worker_executions.has_live_worker() is False
    with refused("stale_generation", FenceStale):
        lose(epoch=epoch, admission_id="t-1", execution_id=scope.execution_id, generation=3)


def test_reserve_resolves_the_physical_target_of_a_bound_local_session(store):
    epoch = begin_epoch(store)
    sid = local_session_id("profile-a", "uid:1", "req-local")
    create(store, sid)
    receipt = {"session_id": sid, "profile_id": "profile-a", "principal_id": "uid:1", "request_id": "req-local",
               "entry": {"session_id": sid}}
    raw(store, "INSERT INTO receipts(key, kind, session_id, result_json, created_at) VALUES (?, 'create', ?, ?, 0)",
        ("create:" + sid, sid, json.dumps(receipt)))
    turn(store, "t-1", sid, "started", epoch=epoch, generation=0)
    assert _reserve(store, epoch).session_id == sid
    raw(store, "DELETE FROM runs")
    store.sessions.end(sid, END_REASON_COMPRESSION)
    create(store, "sess-cont", parent_session_id=sid)
    with refused("storage_unavailable"):
        _reserve(store, epoch)


# ── the delegation ledger ────────────────────────────────────────────────────


PROCESS = {"worker_pid": 4242, "worker_birth": 1700000000.5}


def _dispatch(store: Any, epoch: int, delegation_id: str = "d-1", sequence: int = 1, **kwargs: Any) -> None:
    store.worker_executions.dispatch_delegation(
        **ident(epoch, sequence=sequence), dispatch=WorkerDelegationDispatch(
            delegation_id=delegation_id, task={"goal": "g"}, dispatched_at=1.0, session_key="",
            parent_session_id=SESSION, origin_ui_session_id="", origin_session_id=""),
        owner_started_at=77, **PROCESS, **kwargs)


def _completion(delegation_id: str = "d-1", **event: Any) -> WorkerDelegationCompletion:
    return WorkerDelegationCompletion(event={"type": "async_delegation", "delegation_id": delegation_id,
                                             "status": "completed", "completed_at": 2.0, "parent_session_id": SESSION,
                                             **event}, result={"ok": True})


def test_dispatch_complete_claim_ack_lifecycle_and_the_pending_event(store):
    epoch = worker(store)
    wx = store.worker_executions
    _dispatch(store, epoch)
    assert raw(store, "SELECT owner_run_id, owner_pid, owner_started_at, state FROM delegations") == [
        (EXECUTION, 4242, 77, "running")]
    claim = WorkerDelegationClaim(delegation_id="d-1", claim_id="c-1")
    assert wx.claim_delegation_delivery(**ident(epoch, sequence=2), claim=claim, **PROCESS) is False
    wx.record_delegation_child(**ident(epoch, sequence=3), child=WorkerDelegationChild(
        delegation_id="d-1", entry={"task_index": 0, "out": "a"}), **PROCESS)
    wx.record_delegation_child(**ident(epoch, sequence=4), child=WorkerDelegationChild(
        delegation_id="d-1", entry={"task_index": 0, "out": "b"}), **PROCESS)
    view = wx.read_delegation(**ident(epoch, sequence=5), delegation_id="d-1", **PROCESS)
    assert view.result == {"results": [{"task_index": 0, "out": "b"}], "partial": True}
    wx.complete_delegation(**ident(epoch, sequence=6), completion=_completion(), **PROCESS)
    with refused("admission_conflict"):
        wx.complete_delegation(**ident(epoch, sequence=7), completion=_completion(), **PROCESS)
    assert wx.pending_delegation_event(execution_id=EXECUTION, session_id=SESSION, delegation_id="d-1")["status"] == (
        "completed")
    assert wx.claim_delegation_delivery(**ident(epoch, sequence=7), claim=claim, **PROCESS) is True
    assert wx.claim_delegation_delivery(**ident(epoch, sequence=8), claim=WorkerDelegationClaim(
        delegation_id="d-1", claim_id="c-2"), **PROCESS) is False
    assert wx.ack_delegation_delivery(**ident(epoch, sequence=9), claim=claim, **PROCESS) is True
    assert raw(store, "SELECT delivery_state, delivery_claim FROM delegations") == [("delivered", None)]
    assert wx.pending_delegation_event(execution_id=EXECUTION, session_id=SESSION, delegation_id="d-1") is None


def test_delegations_belong_to_their_execution_and_identity_is_checked_first(store):
    epoch = worker(store)
    _dispatch(store, epoch)
    wx = store.worker_executions
    create(store, "sess-2")
    wx.register(epoch=epoch, execution_id="exec-2", session_id="sess-2", generation=0, kind="compute",
                adoption_secret=SECRET)
    with refused("permission_denied", ProofRejected):
        wx.read_delegation(**ident(epoch, execution_id="exec-2", session_id="sess-2"), delegation_id="d-1", **PROCESS)
    with refused("not_found"):
        wx.read_delegation(**ident(epoch, sequence=2), delegation_id="d-missing", **PROCESS)
    for process in ({"worker_pid": 0, "worker_birth": 1.0}, {"worker_pid": 1, "worker_birth": float("nan")}):
        with refused("invalid_params"):
            wx.read_delegation(**ident(epoch + 9, sequence=2), delegation_id="d-1", **process)
    with refused("admission_conflict"):
        _dispatch(store, epoch, sequence=2)
    with refused("worker_not_live"):
        _dispatch(store, epoch, "d-2", sequence=2, probe_refused="worker_not_live")
    _dispatch(store, epoch, sequence=1, probe_refused="worker_not_live")  # the exact replay ignores the probe


def test_dispatch_requires_a_local_origin_and_its_own_route(store):
    create(store, SESSION, source="telegram")
    epoch = begin_epoch(store)
    store.worker_executions.register(epoch=epoch, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                     kind="compute", adoption_secret=SECRET)
    with refused("unsupported_producer"):
        _dispatch(store, epoch)


def test_withdraw_defer_release_and_drop(store):
    epoch = worker(store)
    wx = store.worker_executions
    _dispatch(store, epoch)
    wx.withdraw_delegation(**ident(epoch, sequence=2), delegation_id="d-1", **PROCESS)
    assert raw(store, "SELECT COUNT(*) FROM delegations") == [(0,)]
    _dispatch(store, epoch, "d-2", sequence=3)
    wx.complete_delegation(**ident(epoch, sequence=4), completion=_completion("d-2"), **PROCESS)
    with refused("admission_conflict"):
        wx.withdraw_delegation(**ident(epoch, sequence=5), delegation_id="d-2", **PROCESS)
    claim = WorkerDelegationClaim(delegation_id="d-2", claim_id="c")
    sequence = 5
    for _ in range(3):
        assert wx.claim_delegation_delivery(**ident(epoch, sequence=sequence), claim=claim, **PROCESS) is True
        assert wx.defer_delegation_delivery(**ident(epoch, sequence=sequence + 1), claim=claim, **PROCESS) is True
        sequence += 2
    assert raw(store, "SELECT delivery_attempts FROM delegations") == [(0,)]
    raw(store, "UPDATE delegations SET delivery_attempts = 7")
    assert wx.claim_delegation_delivery(**ident(epoch, sequence=sequence), claim=claim, **PROCESS) is True
    assert wx.release_delegation_delivery(**ident(epoch, sequence=sequence + 1), claim=claim, **PROCESS) is True
    assert raw(store, "SELECT delivery_state FROM delegations") == [("dropped",)]
    assert wx.drop_delegation_delivery(**ident(epoch, sequence=sequence + 2), claim=claim, **PROCESS) is False


# ── profile identity ─────────────────────────────────────────────────────────


def _seed_profile(store: Any, profile: str, tag: str) -> str:
    key = f"agent:{profile}:telegram:{tag}"
    sid = f"s-{profile}-{tag}"
    create(store, sid, session_key=key, profile_name=profile, origin={"profile": profile, "x": 1})
    raw(store, "INSERT INTO routes(route_scope, session_key, entry_text, updated_at) VALUES ('telegram', ?, ?, 0)",
        (key, json.dumps({"session_key": key, "session_id": sid, "origin": {"profile": profile}})))
    raw(store, "INSERT INTO backends(id, profile, pid, started_at, last_heartbeat) VALUES (?, ?, 1, 0, 0)",
        (f"b-{profile}-{tag}", profile))
    raw(store, "INSERT INTO deliveries(id, session_key, platform, chat_id, adapter_profile, state, content, "
               "created_at, updated_at) VALUES (?, ?, 'telegram', 'c', ?, 'pending', 'x', 0, 0)",
        (f"o-{profile}-{tag}", key, profile))
    raw(store, "INSERT INTO topic_modes(profile_name, chat_id, user_id, activated_at, updated_at) "
               "VALUES (?, ?, 'u', 0, 0) ON CONFLICT DO NOTHING", (profile, f"chat-{profile}"))
    raw(store, "INSERT INTO topic_bindings(profile_name, chat_id, thread_id, user_id, session_key, session_id, "
               "linked_at, updated_at) VALUES (?, ?, ?, 'u', ?, ?, 0, 0)",
        (profile, f"chat-{profile}", f"thread-{tag}", key, sid))
    for kind in ("bind", "create"):
        raw(store, "INSERT INTO receipts(key, kind, result_json, created_at) VALUES (?, ?, ?, 0)",
            (f"{kind}:{sid}", kind, json.dumps({"route": key, "profile_id": f"/homes/{profile}",
                                                "entry": {"session_key": key, "origin": {"profile": profile}}})))
    return sid


def test_rekey_moves_every_facet_counts_them_and_is_idempotent(store):
    sid = _seed_profile(store, "alpha", "t1")
    _seed_profile(store, "gamma", "t1")
    counts = store.profile_identity.rekey_profile(" alpha ", "beta")
    assert counts.as_dict() == {
        "sessions_profile_name": 1, "gateway_heartbeats_profile": 1, "sessions_session_key": 1,
        "sessions_origin_json": 1, "delivery_obligations_adapter_profile": 1, "delivery_obligations_session_key": 1,
        "telegram_dm_topic_mode_profile_name": 1, "telegram_dm_topic_bindings_profile_name": 1,
        "telegram_dm_topic_bindings_session_key": 1, "gateway_routing": 1, "api_binding_receipts": 1,
        "local_policy_receipts": 1}
    row = store.sessions.get(sid)
    assert (row.profile_name, row.session_key) == ("beta", "agent:beta:telegram:t1")
    entry = json.loads(raw(store, "SELECT entry_text FROM routes WHERE session_key = 'agent:beta:telegram:t1'")[0][0])
    assert entry["session_key"] == "agent:beta:telegram:t1" and entry["origin"]["profile"] == "beta"
    receipt = json.loads(raw(store, "SELECT result_json FROM receipts WHERE key = ?", ("bind:" + sid,))[0][0])
    assert (receipt["route"], receipt["profile_id"]) == ("agent:beta:telegram:t1", "/homes/alpha")
    assert set(store.profile_identity.rekey_profile("alpha", "beta").as_dict().values()) == {0}
    assert store.profile_identity.rekey_profile("beta", " beta ").as_dict() == {}
    assert store.profile_identity.rekey_profile("", "x").as_dict() == {}
    assert raw(store, "SELECT COUNT(*) FROM routes WHERE session_key LIKE 'agent:gamma:%'") == [(1,)]


def test_rekey_collisions_write_nothing(store):
    _seed_profile(store, "alpha", "t1")
    raw(store, "INSERT INTO routes(route_scope, session_key, entry_text, updated_at) "
               "VALUES ('telegram', 'agent:beta:telegram:t1', '{}', 0)")
    with pytest.raises(ProfileIdentityCollision) as caught:
        store.profile_identity.rekey_profile("alpha", "beta")
    assert str(caught.value) == "profile routing collision in scope 'telegram': 'agent:beta:telegram:t1'"
    raw(store, "DELETE FROM routes WHERE session_key = 'agent:beta:telegram:t1'")
    raw(store, "INSERT INTO topic_modes(profile_name, chat_id, user_id, activated_at, updated_at) "
               "VALUES ('beta', 'chat-alpha', 'u', 0, 0)")
    with pytest.raises(ProfileIdentityCollision, match="telegram_dm_topic_mode"):
        store.profile_identity.rekey_profile("alpha", "beta")
    assert raw(store, "SELECT COUNT(*) FROM session_origins WHERE profile_name = 'alpha'") == [(1,)]


def test_purge_settles_bookkeeping_keeps_sessions_and_is_idempotent(store):
    _seed_profile(store, "alpha", "t1")
    _seed_profile(store, "gamma", "t1")
    raw(store, "UPDATE deliveries SET state = 'delivered' WHERE id = 'o-alpha-t1'")
    raw(store, "INSERT INTO deliveries(id, session_key, platform, chat_id, adapter_profile, state, content, "
               "created_at, updated_at) VALUES ('o2', 'agent:alpha:x', 'telegram', 'c', NULL, 'failed', 'x', 0, 0)")
    counts = store.profile_identity.purge_profile("alpha")
    assert counts.as_dict() == {"gateway_routing": 1, "gateway_heartbeats": 1, "delivery_obligations": 1,
                                "telegram_dm_topic_mode": 1, "telegram_dm_topic_bindings": 1}
    assert raw(store, "SELECT id, state FROM deliveries ORDER BY id") == [
        ("o-alpha-t1", "delivered"), ("o-gamma-t1", "pending"), ("o2", "abandoned")]
    assert raw(store, "SELECT COUNT(*) FROM sessions") == [(2,)]
    assert set(store.profile_identity.purge_profile("alpha").as_dict().values()) == {0}


# ── spilled results, usage parity ─────────────────────────────────────────


def test_a_result_over_the_spill_threshold_lands_in_payloads_and_replays(store):
    epoch = worker(store)
    _dispatch(store, epoch)
    big = {"task_index": 0, "out": "x" * 70000}
    store.worker_executions.record_delegation_child(**ident(epoch, sequence=2), child=WorkerDelegationChild(
        delegation_id="d-1", entry=big), **PROCESS)
    view = store.worker_executions.read_delegation(**ident(epoch, sequence=3), delegation_id="d-1", **PROCESS)
    text, sha = raw(store, "SELECT result_text, result_sha256 FROM run_receipts WHERE sequence = 3")[0]
    assert text is None and len(sha) == 64
    assert store.worker_executions.read_delegation(**ident(epoch, sequence=3), delegation_id="d-1", **PROCESS) == view
    history = apply(store, epoch, "compression.history", lambda h, c, s, p: {"messages": ["y" * 70000]}, sequence=4)
    assert apply(store, epoch, "compression.history", lambda h, c, s, p: {}, sequence=4) == history
    store.worker_executions.finish(**ident(epoch, sequence=5))
    with refused("stale_generation", FenceStale):
        apply(store, epoch, "compression.history", lambda h, c, s, p: {}, sequence=4)
    assert store.worker_executions.read_delegation(**ident(epoch, sequence=3), delegation_id="d-1", **PROCESS) == view
    assert raw(store, "SELECT result_text, result_sha256 FROM run_receipts WHERE sequence = 4") == [
        (json.dumps(_core.RETIRED_RECEIPT), None)]


def test_usage_route_fields_follow_the_session_route_and_cost_only_reports_name_none(store):
    epoch = worker(store)
    store.usage.set_billing_route(SESSION, provider="p", base_url="https://u", billing_mode="m-mode")
    store.worker_executions.record_usage(**ident(epoch), model="m", billing_provider="p", api_call_count=1)
    route = store.usage.recent_route(SESSION)
    assert (route.route.billing_base_url, route.route.billing_mode) == ("https://u", "m-mode")
    store.worker_executions.record_usage(**ident(epoch, sequence=2), model="m2", billing_provider="p2",
                                         actual_cost_usd=1.5)
    assert store.usage.recent_route(SESSION).route.model == "m"
    store.worker_executions.record_usage(**ident(epoch, sequence=3), absolute=True, input_tokens=5)
    assert raw(store, "SELECT actual_cost_usd FROM usage WHERE entry = 'absolute'") == [(1.5,)]


def test_interleaved_direct_and_worker_usage_keep_the_empty_route(store):
    epoch = worker(store)
    store.sessions.update_model(SESSION, "m")
    store.usage.set_billing_route(SESSION, provider="p", base_url="", billing_mode="")
    usage = {"model": "m", "billing_provider": "p", "api_call_count": 1}
    store.worker_executions.record_usage(**ident(epoch), **usage)
    from persistence.conversation.usage import BillingRoute, UsageDelta
    store.usage.queue_usage(SESSION, UsageDelta(api_call_count=1, route=BillingRoute(model="m", billing_provider="p")))
    store.usage.flush_usage()
    store.worker_executions.record_usage(**ident(epoch, sequence=2), **usage)
    assert raw(store, "SELECT billing_base_url, billing_mode FROM usage WHERE entry = 'call' ORDER BY id") == [
        ("", ""), (None, None), ("", "")]
    assert store.usage.recent_route(SESSION).api_call_count == 3


# ── statement budgets (G1) ───────────────────────────────────────────────────


def test_a_receipted_operation_runs_a_constant_statement_count(store):
    epoch = worker(store)
    with counted() as first:
        store.worker_executions.acquire_turn_lease(**ident(epoch), lease=WorkerTurnLease("h"))
    budgets = []
    for sequence in (2, 3, 4):
        with counted() as seen:
            store.worker_executions.renew_turn_lease(**ident(epoch, sequence=sequence), lease=WorkerTurnLease("h"))
        budgets.append(len(seen))
    assert len(first) <= 14 and budgets[0] == budgets[1] == budgets[2] <= 12
    with counted() as replay:
        store.worker_executions.renew_turn_lease(**ident(epoch, sequence=2), lease=WorkerTurnLease("h"))
    assert len(replay) <= 5


def test_finish_is_constant_in_the_number_of_children(store):
    def budget(children: int, execution_id: str, sid: str) -> int:
        create(store, sid)
        store.worker_executions.register(epoch=epoch, execution_id=execution_id, session_id=sid, generation=0,
                                         kind="compute", adoption_secret=SECRET)
        for sequence in range(1, children + 1):
            reserve_child(store, epoch, sequence=sequence, limits=(100, 1), execution_id=execution_id, session_id=sid)
        with counted() as seen:
            store.worker_executions.finish(**ident(epoch, sequence=children + 1, execution_id=execution_id,
                                                   session_id=sid))
        return len(seen)
    epoch = begin_epoch(store)
    assert budget(1, "few", "s-few") == budget(12, "many", "s-many")


def test_register_is_constant_in_the_lineage_length(store):
    epoch = begin_epoch(store)

    def budget(prefix: str, depth: int) -> int:
        for index in range(depth):
            create(store, f"{prefix}{index}", parent_session_id=f"{prefix}{index - 1}" if index else None)
            if index < depth - 1:
                store.sessions.end(SessionId(f"{prefix}{index}"), END_REASON_COMPRESSION)
        with counted() as seen:
            store.worker_executions.register(epoch=epoch, execution_id=f"{prefix}-exec", session_id=f"{prefix}0",
                                             generation=0, kind="cron", adoption_secret=SECRET)
        return len(seen)
    short, deep = budget("a", 1), budget("b", 6)
    assert short <= 16 and deep <= short + 8


def test_reserve_child_and_usage_budgets(store):
    epoch = worker(store)
    with counted() as child:
        reserve_child(store, epoch)
    with counted() as usage:
        store.worker_executions.record_usage(**ident(epoch, sequence=2), input_tokens=1, model="m",
                                             billing_provider="p")
    # usage: + the first-usage-model revision check, + the page cache drop every non-page receipt runs (main 4c0afd288f6),
    # + the session's model read on its first call
    assert len(child) <= 24 and len(usage) <= 15


def test_reserve_for_admission_is_constant_in_the_receipt_lineage(store):
    epoch = begin_epoch(store)

    def budget(request: str, hops: int) -> int:
        sid = local_session_id("profile-a", "uid:1", request)
        create(store, sid)
        lineage = [sid]
        for index in range(hops):
            store.sessions.end(SessionId(lineage[-1]), END_REASON_COMPRESSION)
            lineage.append(create(store, f"{request}-c{index}", parent_session_id=lineage[-1]))
        receipt = {"session_id": sid, "profile_id": "profile-a", "principal_id": "uid:1", "request_id": request,
                   "lineage": lineage, "entry": {"session_id": lineage[-1]}}
        raw(store, "INSERT INTO receipts(key, kind, session_id, result_json, created_at) VALUES (?, 'create', ?, ?, 0)",
            ("create:" + sid, sid, json.dumps(receipt)))
        turn(store, f"t-{request}", sid, "started", epoch=epoch, generation=0)
        with counted() as seen:
            assert _reserve(store, epoch, f"t-{request}").session_id == lineage[-1]
        return len(seen)
    assert budget("req-short", 1) == budget("req-long", 5)


# ── a long receipt's reply (main 6805b74eb8a, be437ed59a8, 4c0afd288f6, f93e1f380ee, a0324d6c0c4) ──────────────────


def _page_keys(store: Any) -> list[str]:
    return [key for (key,) in raw(store, "SELECT key FROM state_meta WHERE key LIKE 'worker-annotations:%'")]


def test_a_long_append_replies_in_pages_and_replays_whole(store, tmp_path, monkeypatch):
    """Port of legacy ``tests/persistence_sqlite/workers/test_runtime_worker_long_prune.py::
    test_a_prune_the_owner_would_refuse_is_released_before_it_is_journaled[reply]``: through the repository boundary the
    gateway's ``worker.persist`` uses (``persist_operation``), the per-row annotations of a long append never travel
    inline. The batch still commits in one receipt (tool-call uids paired across it), the reply stays small, its
    annotations come back in pages, each page is read once, and the committed append replays exactly by sequence after
    another receipt and after the finish; a page read replays from the receipt without refilling a terminal
    execution's page cache."""
    from agent.runtime_session_store import RuntimeSessionStore
    monkeypatch.setattr(_core, "RECEIPT_ANNOTATION_PAGE_BYTES", 2_000)
    epoch = worker(store)
    executions = store.worker_executions
    calls: list[dict[str, Any]] = []
    replies: list[int] = []

    def gateway(method: str, **params: Any) -> Any:  # gateway/session_worker.py's worker.persist
        calls.append(json.loads(json.dumps(params)))
        reply = executions.persist_operation(**params)
        replies.append(len(json.dumps(reply)))
        return reply
    scope = {"epoch": epoch, "execution_id": EXECUTION, "session_id": SESSION, "generation": 0}
    live = RuntimeSessionStore(gateway, scope, tmp_path / "outbox")
    try:
        later = [{"role": "user", "content": f"later {n}"} for n in range(45)]
        later[19] = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_19", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]}
        later[20] = {"role": "tool", "tool_call_id": "call_19", "content": "out"}
        assert live.append_messages_batch(SESSION, later) == 45
        sent = [call["operation"] for call in calls]
        assert sent.count("transcript.append") == 1 and "receipt.annotations" in sent, sent
        assert max(replies) < 3_000, replies  # never the 45 annotations inline
        assert all("_row_id" in m for m in later) and later[20]["_tool_call_uid"] is not None
        assert later[20]["_tool_call_uid"] in json.dumps(later[19]["_tool_call_uids"])
        assert [r.id for r in store.messages.read_transcript(SESSION)][-45:] == [m["_row_id"] for m in later]
        append = next(call for call in calls if call["operation"] == "transcript.append")
        first = executions.persist_operation(**append)
        assert "annotations" not in first and first["annotation_count"] == 45
        assert sent.count("receipt.annotations") == first["annotation_pages"] > 1, sent  # each page read once
        nxt = live.journal["next_sequence"]
        executions.persist_operation(**dict(append, sequence=nxt, payload={
            "messages": [{"role": "user", "content": "another receipt"}], "turn_lease_holder": None}))
        assert _page_keys(store) == []  # the next receipt dropped the page cache
        assert executions.persist_operation(**append) == first  # exact replay by sequence after another receipt
        page_read = dict(append, sequence=nxt + 1, operation="receipt.annotations",
                         payload={"sequence": append["sequence"], "page": 0})
        page = executions.persist_operation(**page_read)
        assert page["annotations"][0]["_row_id"] == later[0]["_row_id"]  # rebuilt from the stored receipt
        executions.persist_operation(**dict(append, sequence=nxt + 2, operation="execution.finish", payload={}))
        assert _page_keys(store) == []
        assert executions.persist_operation(**append) == first  # and after the finish
        assert executions.persist_operation(**page_read) == page  # a page read replays from the receipt...
        assert _page_keys(store) == []  # ...without refilling a terminal execution's page cache
    finally:
        live.failure = None
        live.journal["pending"] = []
        live.close()
