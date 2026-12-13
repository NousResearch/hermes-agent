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
            detached=False, held_requests=set(), rescan=False, route="r1",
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
