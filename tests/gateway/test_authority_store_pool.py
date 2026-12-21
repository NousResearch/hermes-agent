"""Latency-critical authority storage runs on the store's own pool, never on asyncio.to_thread's shared one.

Slow background work (MCP rescans, media staging, config and model discovery, shell and git calls) shares the
loop's default executor. A session attach, admission read or worker persist queued behind it stalled the session
it served. Event-based, no sleeps: the default executor is saturated by workers parked on a ``threading.Event``,
and every storage step below must still finish while they stay parked.
"""
import asyncio
import contextlib
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import pytest

from gateway import session_worker
from gateway.platforms.api_server_drain import DrainGate, wrap_store_aio
from gateway.session_authority import SessionAuthority
from persistence.core.aio import AwaitableStore

_STORE_POOL = "authority-store"
_REAL_STORE_POOL = "hermes-sqlite-store"  # the SQLite store's own executor


@contextlib.asynccontextmanager
async def _saturated_default_pool():
    """The running loop's default executor with every worker parked until the block exits. Yields a probe
    ``to_thread`` call queued behind them: still pending at the end of the block proves the pool stayed full."""
    loop = asyncio.get_running_loop()
    default = ThreadPoolExecutor(max_workers=2, thread_name_prefix="default-pool")
    loop.set_default_executor(default)
    release = threading.Event()
    started = [threading.Event() for _ in range(2)]

    def park(event):
        event.set()
        release.wait(30)

    parked = [asyncio.ensure_future(asyncio.to_thread(park, event)) for event in started]
    with ThreadPoolExecutor(max_workers=1) as watcher:
        assert await loop.run_in_executor(watcher, lambda: all(event.wait(10) for event in started))
    probe = asyncio.ensure_future(asyncio.to_thread(lambda: None))
    try:
        yield probe
        assert not probe.done(), "the default pool was not saturated"
    finally:
        release.set()
        await asyncio.gather(*parked, probe)
        default.shutdown(wait=True)


def _store(**repositories):
    store = types.SimpleNamespace(executor=ThreadPoolExecutor(max_workers=2, thread_name_prefix=_STORE_POOL),
                                  **repositories)
    store.aio = AwaitableStore(store)
    return store


def _on_store_pool(threads):
    return bool(threads) and all(name.startswith(_STORE_POOL) for name in threads)


@pytest.fixture
def sqlite_store():
    from hermes_constants import get_hermes_home
    from persistence import ProfileScope
    from persistence.sqlite import SQLiteBackend, _registry
    home = get_hermes_home() / "profiles" / "pool"
    home.mkdir(parents=True, exist_ok=True)
    scope = ProfileScope(profile_dir=home, name="pool")
    backend = SQLiteBackend({scope.hermes_home_key: home / "state.db"})
    try:
        yield backend.open(scope)
    finally:
        backend.close()
        _registry.close_all()


def test_real_store_reads_finish_while_the_default_pool_is_saturated(sqlite_store):
    async def scenario():
        async with _saturated_default_pool():
            got = await asyncio.wait_for(sqlite_store.aio.admissions.get(admission_id="missing"), 10)
            listed = await asyncio.wait_for(sqlite_store.aio.call(sqlite_store.admissions.list, session_id="s"), 10)
            thread = await asyncio.wait_for(sqlite_store.aio.call(lambda: threading.current_thread().name), 10)
        return got, listed, thread

    got, listed, thread = asyncio.run(scenario())
    assert got is None and listed == []
    assert not thread.startswith(("default-pool", "asyncio")), thread


def test_drained_store_proxy_forwards_and_counts_aio_call():
    from gateway.platforms import api_server_drain

    store = _store()
    gate = DrainGate()
    entered, release = threading.Event(), threading.Event()
    observed = {}

    def work():
        observed["live"] = gate.live_count()
        observed["global"] = api_server_drain.live_count()
        entered.set()
        release.wait(10)
        return "ok"

    async def scenario():
        drained = wrap_store_aio(store, gate)
        task = asyncio.create_task(drained.aio.call(work))
        with ThreadPoolExecutor(max_workers=1) as watcher:
            assert await asyncio.get_running_loop().run_in_executor(watcher, entered.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Even after caller cancellation, the worker thread is still parked: both gates must stay held.
        observed["after_cancel_live"] = gate.live_count()
        observed["after_cancel_global"] = api_server_drain.live_count()
        release.set()
        assert gate.wait_idle(5.0)
        return await drained.aio.call(lambda: "ok")

    try:
        assert asyncio.run(scenario()) == "ok"
        assert observed["live"] == 1 and observed["global"] >= 1
        assert observed["after_cancel_live"] == 1 and observed["after_cancel_global"] >= 1
        assert gate.live_count() == 0
    finally:
        release.set()
        store.executor.shutdown(wait=True)


def test_background_transcripts_do_not_consume_setup_capacity():
    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.session_store = types.SimpleNamespace(load_transcript=threading.current_thread)
    try:
        worker = asyncio.run(runner.async_session_store.load_transcript())
        assert not worker.name.startswith("hermes-gateway-setup")
        assert getattr(runner, "_turn_setup_executor", None) is None
    finally:
        runner._shutdown_executor(drain_timeout=5)


def test_session_setup_does_not_queue_behind_background_work():
    from gateway.run import GatewayRunner

    def record(*, key):
        return key, threading.current_thread()

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.session_store = types.SimpleNamespace(get_or_create_session=record, mark_turn_active=record,
                                                load_transcript=record)

    async def scenario():
        from gateway.turn_setup_io import run_store_setup
        store = runner.async_session_store
        async with _saturated_default_pool():
            for call in (store.get_or_create_session, store.mark_turn_active, store.load_transcript):
                key, worker = await asyncio.wait_for(run_store_setup(runner, call, key="session"), 5)
                assert key == "session" and worker is not threading.current_thread()
                assert worker.name.startswith("hermes-gateway-setup")

    try:
        asyncio.run(scenario())
    finally:
        runner._shutdown_executor(drain_timeout=5)


def test_receipt_reads_its_admission_on_the_store_pool():
    threads = []

    class _Admissions:
        def get(self, *, admission_id):
            threads.append(threading.current_thread().name)
            return {"target_session_id": "s1", "principal_id": "p1", "status": "terminal"}

    store = _store(admissions=_Admissions())
    authority = types.SimpleNamespace(
        persistence=store, _receipt=lambda row: row, authorize=lambda *args: None,
        sessions={"s1": types.SimpleNamespace(settling={}, shown={},
                                              event_stream=types.SimpleNamespace(lock=threading.Lock()))})
    actor = types.SimpleNamespace(subject="p1", capabilities={"session:control"})

    async def scenario():
        async with _saturated_default_pool():
            return await asyncio.wait_for(
                SessionAuthority.receipt(cast(Any, authority), actor, types.SimpleNamespace(session_id="s1"), "adm-1"), 10)

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("gateway.session_authority.admission_row", lambda record: record)
            patch.setattr("gateway.session_retirement.restore_retired", lambda *args: None)
            assert asyncio.run(scenario())["status"] == "terminal"
    finally:
        store.executor.shutdown(wait=True)
    assert _on_store_pool(threads), threads


def test_worker_persist_claims_verifies_and_writes_on_the_store_pool(monkeypatch):
    threads = {}

    def record(name, value=None):
        def step(*args, **kwargs):
            threads.setdefault(name, []).append(threading.current_thread().name)
            return value
        return step

    store = _store(worker_executions=types.SimpleNamespace(persist_operation=record("persist", {"value": 1})))
    authority = types.SimpleNamespace(profile_id="p", epoch=7, retired=False, sessions={},
                                      wake_after_worker=lambda session_id: None)
    connection = types.SimpleNamespace(authority=authority, actor=types.SimpleNamespace(
        profile_id="p", subject="w", capabilities=frozenset({"worker:adopt"})))
    params = {"profile_id": "p", "session_id": "s", "execution_id": "e", "generation": 1, "pid": 4242,
              "birth": 1.0, "secret": "s" * 32, "epoch": 7, "sequence": 1, "operation": "execution.step",
              "payload": {}}
    monkeypatch.setattr(session_worker, "authority_persistence", lambda authority: store)
    monkeypatch.setattr(session_worker, "_claim", record("claim", "claim"))
    monkeypatch.setattr(session_worker, "_verify", record("verify"))

    async def scenario():
        async with _saturated_default_pool():
            return await asyncio.wait_for(
                session_worker.worker_request(connection, "ref", params, operation="persist"), 10)

    try:
        assert asyncio.run(scenario()) == {"value": 1}
    finally:
        store.executor.shutdown(wait=True)
    assert set(threads) == {"claim", "verify", "persist"}
    assert all(_on_store_pool(names) for names in threads.values()), threads


def test_claim_next_lists_and_claims_on_the_store_pool_while_default_is_saturated():
    from gateway.config import Platform

    threads = []

    class _Admissions:
        def list(self, *, session_id):
            threads.append(("list", threading.current_thread().name))
            return []

        def claim(self, **kwargs):
            threads.append(("claim", threading.current_thread().name))
            return types.SimpleNamespace(admission_id="adm-1", request_id="req-1", status="claimed")

    store = _store(admissions=_Admissions())
    stamped = []

    async def no_classic_hold(_route):
        return False

    authority = types.SimpleNamespace(
        persistence=store, epoch=1, _mutation_tasks=set(), _retired=False,
        _classic_turn_holds=no_classic_hold, _require_admission_open=lambda: None,
        gate_refusal=lambda: None,
        _stamp_claim=lambda ref, live, row: stamped.append(row) or row,
    )
    ref = types.SimpleNamespace(session_id="s1")

    async def scenario():
        live = types.SimpleNamespace(
            claim_gate=asyncio.Lock(), mutation_lock=asyncio.Lock(),
            source=types.SimpleNamespace(platform=Platform.TELEGRAM),
            detached=False, held_requests=set(), hold_successors={}, hold_version=0, rescan=False, route="r1",
        )
        async with _saturated_default_pool():
            return await asyncio.wait_for(SessionAuthority._claim_next(cast(Any, authority), ref, live), 10)

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("gateway.session_authority.admission_row", lambda record: record)
            row, first = asyncio.run(scenario())
    finally:
        store.executor.shutdown(wait=True)
    assert first is None and row.admission_id == "adm-1" and len(stamped) == 1
    assert [step for step, _ in threads] == ["list", "claim"]
    assert _on_store_pool([name for _, name in threads]), threads


def _record_threads(patch, cls, name, threads):
    """Wrap *cls*.*name* so each call records ``(name, thread)``; the real verb still runs."""
    real = getattr(cls, name)

    def recorded(self, *args, **kwargs):
        threads.append((name, threading.current_thread().name))
        return real(self, *args, **kwargs)
    patch.setattr(cls, name, recorded)


async def _real_local_session(tmp_path, monkeypatch):
    """A real SessionStore, SessionAuthority and local (desktop/TUI) session on a SQLite state.db."""
    from gateway import run, session_local
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    monkeypatch.setattr(run, "_load_gateway_config", dict)
    monkeypatch.setattr(session_local, "local_session_info", lambda *a: {})
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = types.SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                                   _cached_agent_for=lambda *a, **k: None, _evict_cached_agent=lambda *a, **k: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="first")
    actor = SessionActor("owner", "fixture", frozenset({"session:create", "session:read", "session:control"}), "sock")
    ref = session_local.create_local_session(authority, actor, dict(
        request_id="pool", source="gui", cwd=str(tmp_path), model="frozen", toolsets=[]))
    return authority, actor, ref


@pytest.mark.usefixtures("authority_cwd_in_tmp")
def test_attach_with_history_reads_on_the_store_pool_while_default_is_saturated(tmp_path, monkeypatch):
    """F1 (#169185 review): ``SessionAuthority.attach`` end to end, history requested: the lineage prepare,
    the locked read and the deferred-pick re-ask read all finish on the store pool while the default
    executor stays full."""
    from persistence.sqlite.authority.runtime import SQLiteSessionRuntimeRepository
    from persistence.sqlite.conversation.messages import SQLiteMessageRepository
    from tests.fixtures.storage_seed import seed_messages
    threads = []

    async def scenario():
        authority, actor, ref = await _real_local_session(tmp_path, monkeypatch)
        physical = authority.persistence.bindings.receipt(ref.session_id).entry["session_id"]
        seed_messages(authority.persistence, physical, {"role": "user", "content": "hello"},
                      {"role": "assistant", "content": "hi"})
        authority.events[actor.transport_id] = object()
        with pytest.MonkeyPatch.context() as patch:
            _record_threads(patch, SQLiteMessageRepository, "read_conversation", threads)
            _record_threads(patch, SQLiteSessionRuntimeRepository, "deferred_pick", threads)
            async with _saturated_default_pool():
                return await asyncio.wait_for(authority.attach(actor, ref, history=True), 10)

    snapshot = asyncio.run(scenario())
    assert [row["content"] for row in snapshot.history] == ["hello", "hi"]
    steps = [step for step, _ in threads]
    assert "read_conversation" in steps and "deferred_pick" in steps, steps
    assert all(name.startswith(_REAL_STORE_POOL) for _, name in threads), threads


@pytest.mark.usefixtures("authority_cwd_in_tmp")
def test_person_submit_admits_on_the_store_pool_while_default_is_saturated(tmp_path, monkeypatch):
    """A person's ``prompt.submit`` on a real local (CLI/TUI/desktop) session commits its admission on the
    store pool: background ``asyncio.to_thread`` work filling the default executor must not hold the
    message before its turn is even queued (pickup delay before ``worker_start``)."""
    from gateway.session_contract import Submission
    from persistence.sqlite.authority.admissions import SQLiteAdmissionRepository
    threads, scheduled = [], []

    async def scenario():
        authority, actor, ref = await _real_local_session(tmp_path, monkeypatch)
        actor = actor.__class__(actor.subject, actor.profile_id, actor.capabilities | {"session:submit"}, actor.transport_id)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(type(authority), "_schedule_admitted", lambda self, ref, *_: scheduled.append(ref.session_id))
            _record_threads(patch, SQLiteAdmissionRepository, "admit", threads)
            async with _saturated_default_pool():
                receipt = await asyncio.wait_for(
                    authority.submit(actor, Submission("turn-1", ref, {"text": "hello"}, "queue")), 10)
        return receipt, ref

    receipt, ref = asyncio.run(scenario())
    assert receipt.status == "queued" and scheduled == [ref.session_id]
    assert [step for step, _ in threads] == ["admit"], threads
    assert all(name.startswith(_REAL_STORE_POOL) for _, name in threads), threads


@pytest.mark.usefixtures("authority_cwd_in_tmp")
def test_local_queued_turn_claims_on_the_store_pool_while_default_is_saturated(tmp_path, monkeypatch):
    """F2 (#169185 review): a real local (desktop/TUI) queued turn through ``SessionAuthority._claim_next``:
    the deferred-pick read, the finalized row's reopen (a tracked write) and the claim all run on the
    store pool while the default executor stays full, and the turn is claimed with its row live again."""
    from gateway import session_operator
    from persistence.sqlite.authority.admissions import SQLiteAdmissionRepository
    from persistence.sqlite.authority.runtime import SQLiteSessionRuntimeRepository
    from persistence.sqlite.conversation.sessions import SQLiteSessionRepository
    threads = []

    async def scenario():
        authority, actor, ref = await _real_local_session(tmp_path, monkeypatch)
        db = authority.persistence
        physical = db.bindings.receipt(ref.session_id).current_target
        db.sessions.end(physical, "tui_shutdown")  # a finalized local row: the first turn reopens it
        queued, _ = db.admissions.admit(epoch=authority.epoch, principal_id=actor.subject, session_id=ref.session_id,
                                        request_id="turn-1", payload={"text": "again"})
        live = authority.sessions[ref.session_id]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(session_operator, "check_local_input", lambda *a, **k: None)
            for cls, name in ((SQLiteSessionRuntimeRepository, "deferred_pick"), (SQLiteSessionRepository, "reopen"),
                              (SQLiteAdmissionRepository, "claim")):
                _record_threads(patch, cls, name, threads)
            async with _saturated_default_pool():
                claimed, first = await asyncio.wait_for(authority._claim_next(ref, live), 10)
        return queued, claimed, first, db.sessions.get(physical)

    queued, claimed, first, row = asyncio.run(scenario())
    assert first["admission_id"] == queued.admission_id
    assert claimed and claimed["admission_id"] == queued.admission_id and claimed["status"] == "started"
    assert row.end_reason is None  # reopened by the claim's tracked write
    assert [step for step, _ in threads] == ["deferred_pick", "reopen", "claim"], threads
    assert all(name.startswith(_REAL_STORE_POOL) for _, name in threads), threads


def test_api_turn_reopens_on_the_store_pool_while_default_is_saturated():
    """F2 (#169185 review): an API-server head's reopen is a tracked write on the store pool, not to_thread."""
    from gateway.config import Platform

    threads = []

    class _Admissions:
        def list(self, *, session_id):
            threads.append(("list", threading.current_thread().name))
            return [{"admission_id": "adm-1", "request_id": "req-1", "status": "queued", "payload": {"text": "x"}}]

        def queue_hold(self, *, session_id):
            threads.append(("queue_hold", threading.current_thread().name))
            return frozenset()

        def claim(self, **kwargs):
            threads.append(("claim", threading.current_thread().name))  # claims nothing: the head moved

    class _Sessions:
        def get(self, session_id):
            threads.append(("get", threading.current_thread().name))
            return types.SimpleNamespace(end_reason="api_closed")

        def reopen(self, session_id):
            threads.append(("reopen", threading.current_thread().name))

    store = _store(admissions=_Admissions(), sessions=_Sessions())

    async def no_classic_hold(_route):
        return False

    authority = types.SimpleNamespace(
        persistence=store, epoch=1, _mutation_tasks=set(), _retired=False,
        _classic_turn_holds=no_classic_hold, _require_admission_open=lambda: None,
        gate_refusal=lambda: None, physical_target=lambda ref: "phys", _stamp_claim=lambda ref, live, row: row)
    ref = types.SimpleNamespace(session_id="s1")

    async def scenario():
        live = types.SimpleNamespace(
            claim_gate=asyncio.Lock(), mutation_lock=asyncio.Lock(),
            source=types.SimpleNamespace(platform=Platform.API_SERVER),
            detached=False, held_requests=set(), hold_successors={}, hold_version=0, rescan=False, route="r1")
        async with _saturated_default_pool():
            return await asyncio.wait_for(SessionAuthority._claim_next(cast(Any, authority), ref, live), 10)

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("gateway.session_authority.admission_row", lambda record: record)
            patch.setattr("gateway.session_api_turn.check_api_turn", lambda *a: None)
            patch.setattr("gateway.session_api.authority_persistence", lambda authority: store)
            asyncio.run(scenario())
    finally:
        store.executor.shutdown(wait=True)
    assert [step for step, _ in threads] == ["list", "queue_hold", "get", "reopen", "claim"], threads
    assert _on_store_pool([name for _, name in threads]), threads


def test_startup_handoff_repair_scans_lanes_off_the_store_pool(monkeypatch):
    """F3 (#169185 review): the boot handoff repair resolves its messaging lanes (a plugin manifest scan) on
    asyncio.to_thread and sends only the bindings write through the store pool."""
    from gateway import session_local_recovery
    threads = {}

    def lanes():
        threads["lanes"] = threading.current_thread().name
        return frozenset({"telegram"})

    class _Bindings:
        def release_handed_off_receipts(self, *, epoch, lanes):
            threads["write"] = threading.current_thread().name
            assert epoch == 3 and lanes == frozenset({"telegram"})
            return {"owner": ("row", "telegram")}

    store = _store(bindings=_Bindings())
    monkeypatch.setattr(session_local_recovery, "_messaging_lanes", lanes)
    try:
        asyncio.run(session_local_recovery.release_handed_off_receipts(store, epoch=3))
    finally:
        store.executor.shutdown(wait=True)
    assert not threads["lanes"].startswith(_STORE_POOL), threads
    assert threads["write"].startswith(_STORE_POOL), threads


def test_worker_child_reserve_writes_on_the_store_pool(monkeypatch):
    """``child.reserve``: the reservation write runs on the store pool, the config-backed limits off it."""
    from gateway import session_worker_child
    threads = {}

    def limits(*args):
        threads["limits"] = threading.current_thread().name
        return 2, 1

    def reserve_child(**kwargs):
        threads["reserve"] = threading.current_thread().name
        assert kwargs["max_concurrent_children"] == 2 and kwargs["refused"] is None
        return types.SimpleNamespace(child=types.SimpleNamespace(session_id="c", execution_id="e/c", generation=1))

    store = _store(worker_executions=types.SimpleNamespace(reserve_child=reserve_child))
    authority = types.SimpleNamespace(_require_admission_open=lambda: None)
    connection = types.SimpleNamespace(authority=authority, actor=types.SimpleNamespace(
        subject="w", capabilities=frozenset({"worker:adopt"})))
    params = {key: 1 for key in session_worker._SCOPE} | {
        "epoch": 7, "sequence": 1, "operation": "child.reserve", "payload": {"secret": "x"}}
    params.update(execution_id="e", session_id="s")
    monkeypatch.setattr(session_worker_child, "authority_persistence", lambda authority: store)
    monkeypatch.setattr(session_worker_child, "delegation_limits", limits)
    monkeypatch.setattr(session_worker_child, "WorkerDelegationPayload", lambda payload: payload)
    monkeypatch.setattr(session_worker, "_claim", lambda *a: "claim")
    monkeypatch.setattr(session_worker, "_verify", lambda *a: None)
    monkeypatch.setattr("gateway.session_authorities.require_serving", lambda authority: None)
    try:
        got = asyncio.run(session_worker_child.worker_child_request(connection, "ref", params))
    finally:
        store.executor.shutdown(wait=True)
    assert got == {"child": {"session_id": "c", "execution_id": "e/c", "generation": 1}}
    assert threads["reserve"].startswith(_STORE_POOL), threads
    assert not threads["limits"].startswith(_STORE_POOL), threads


@pytest.mark.usefixtures("authority_cwd_in_tmp")
def test_refused_media_submit_admits_and_collects_off_the_store_pool(tmp_path, monkeypatch):
    """An attachment submission's admit runs off the store pool: when the write refuses, its capture
    cleanup (retired-media record and filesystem collection) runs inside that same worker, so the
    store's own executor is never held by media collection. The original refusal still reaches the caller."""
    import session_retention
    from gateway import session_ingress_media
    from gateway.session_contract import Submission
    from persistence.core.errors import AuthorityRefusal
    from persistence.sqlite.authority.admissions import SQLiteAdmissionRepository
    threads = []
    media = [{"path": "/staged/a.png", "sha256": "0" * 64}]

    def refuse(self, **kwargs):
        threads.append(("admit", threading.current_thread().name))
        assert kwargs["payload"]["attachments_v1"]["media"] == media
        raise AuthorityRefusal("queue_full")

    def record_retired(self, references):
        threads.append(("record_retired_media", threading.current_thread().name))
        assert references == media

    async def scenario():
        authority, actor, ref = await _real_local_session(tmp_path, monkeypatch)
        actor = actor.__class__(actor.subject, actor.profile_id, actor.capabilities | {"session:submit"}, actor.transport_id)
        loop = asyncio.get_running_loop()
        default = ThreadPoolExecutor(max_workers=2, thread_name_prefix="default-pool")
        loop.set_default_executor(default)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(session_ingress_media, "admit_attachments",
                          lambda attachments, **_: {"attachments_v1": {"media": media, "media_types": ["image/png"]}})
            patch.setattr(SQLiteAdmissionRepository, "admit", refuse)
            patch.setattr(SQLiteAdmissionRepository, "record_retired_media", record_retired, raising=False)
            patch.setattr(session_retention, "collect_retired_media", lambda store, home: threads.append(
                ("collect_retired_media", threading.current_thread().name)))
            try:
                with pytest.raises(AuthorityRefusal) as refused:
                    await asyncio.wait_for(authority.submit(actor, Submission(
                        "turn-1", ref, {"text": "look", "attachments": [{"path": "/x", "mime": "image/png"}]},
                        "queue")), 10)
            finally:
                default.shutdown(wait=True)
        return refused.value

    assert asyncio.run(scenario()).reason == "queue_full"
    assert [step for step, _ in threads] == ["admit", "record_retired_media", "collect_retired_media"], threads
    assert len({name for _, name in threads}) == 1, threads  # the refusal's cleanup stays in the admit's worker
    assert all(name.startswith("default-pool") for _, name in threads), threads


def _refusing_authority(store, settled):
    return types.SimpleNamespace(persistence=store, epoch=4, _mutation_tasks=set(), cancel_obligations=set(),
                                 waiters={}, _settle_cancelled=lambda ref, admission_id: settled.append(admission_id))


def test_refuse_head_cancels_on_the_store_pool_and_releases_media_off_it(monkeypatch):
    """``_refuse_head``: the cancellation is a tracked write on the store pool, so it commits and fails the
    head's waiter with the refusal while the default executor is saturated; only the media release that
    follows waits for (and runs on) the default executor, never a store worker."""
    from gateway import session_ingress_media
    from persistence.core.errors import AuthorityRefusal
    threads = []

    class _Admissions:
        def get(self, *, admission_id):
            return types.SimpleNamespace(status="queued")

        def cancel(self, *, epoch, admission_id):
            threads.append(("cancel", threading.current_thread().name))
            assert (epoch, admission_id) == (4, "adm-1")
            return types.SimpleNamespace(status="terminal", outcome="cancelled")

    store, settled = _store(admissions=_Admissions()), []
    authority = _refusing_authority(store, settled)
    monkeypatch.setattr(session_ingress_media, "release_admission_media", lambda got, admission_id: threads.append(
        ("release", threading.current_thread().name, got is store, admission_id)))
    ref = types.SimpleNamespace(session_id="s1")

    async def scenario():
        waiter = authority.waiters["adm-1"] = asyncio.get_running_loop().create_future()
        async with _saturated_default_pool():
            task = asyncio.ensure_future(
                SessionAuthority._refuse_head(cast(Any, authority), ref, "adm-1", "admission_conflict"))
            with pytest.raises(AuthorityRefusal) as refused:
                await asyncio.wait_for(asyncio.shield(waiter), 10)
            assert refused.value.reason == "admission_conflict" and settled == ["adm-1"]
            assert not task.done()  # parked on the media release, behind the saturated default pool
        return await asyncio.wait_for(task, 10)

    try:
        assert asyncio.run(scenario()) is True
    finally:
        store.executor.shutdown(wait=True)
    assert [entry[0] for entry in threads] == ["cancel", "release"], threads
    assert threads[0][1].startswith(_STORE_POOL), threads
    assert threads[1][1].startswith("default-pool") and threads[1][2:] == (True, "adm-1"), threads
    assert authority.waiters == {} and authority.cancel_obligations == {"adm-1"}


@pytest.mark.parametrize("outcome", ["refused", "not_cancelled"])
def test_refuse_head_that_does_not_cancel_drops_its_obligation_and_keeps_media(monkeypatch, outcome):
    """A refused or non-cancelling store write leaves the head's waiter and media alone and drops the
    cancel obligation taken before the write."""
    from gateway import session_ingress_media
    from persistence.core.errors import AuthorityRefusal
    threads = []

    class _Admissions:
        def get(self, *, admission_id):
            return types.SimpleNamespace(status="queued")

        def cancel(self, **kwargs):
            threads.append(threading.current_thread().name)
            if outcome == "refused":
                raise AuthorityRefusal("not_found")
            return types.SimpleNamespace(status="started", outcome=None)

    store, settled = _store(admissions=_Admissions()), []
    authority = _refusing_authority(store, settled)
    monkeypatch.setattr(session_ingress_media, "release_admission_media",
                        lambda *a: pytest.fail("a head that was not cancelled released its media"))

    async def scenario():
        waiter = authority.waiters["adm-1"] = asyncio.get_running_loop().create_future()
        got = await SessionAuthority._refuse_head(
            cast(Any, authority), types.SimpleNamespace(session_id="s1"), "adm-1", "admission_conflict")
        return got, waiter.done()

    try:
        assert asyncio.run(scenario()) == (False, False)
    finally:
        store.executor.shutdown(wait=True)
    assert _on_store_pool(threads), threads
    assert authority.cancel_obligations == set() and settled == [] and "adm-1" in authority.waiters
