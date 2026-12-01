"""The housekeeping watcher's routing-GC leg: cadence and boot behaviour (w3-12, D8).

The leg is the only thing that ever runs the orphan pass on a long-lived gateway, and its
``0.0`` default lease means every process start schedules a full pass — behaviour that
matters at fleet scale and that nothing shipped pinned: the cadence could drop the pass's
6h lease, stamp it before the pass returned, or run it on no tick at all and no shipped
test would notice. This suite drives one ``_session_housekeeping`` call at a time against
a REAL ``SessionStore`` (the counters pin how often the verb ran; the D7 fresh-process
read-back pins what it did to the durable stores — a cadence test whose only evidence is
a call count tests the stub, not the leg).
"""
from __future__ import annotations

import asyncio
import logging
import time

import pytest

from gateway.config import Platform
from gateway.run_watchers import _ROUTING_ORPHAN_GC_INTERVAL
from gateway.session import SessionSource
from tests.helpers.durable import (
    CountingStore,
    add_to_mirror,
    fresh_process_read_back,
    housekeeping_runner,
    make_store as _make_store,
    seed_route as _seed_route,
)


def _source() -> SessionSource:
    return SessionSource(platform=Platform.LOCAL, chat_id="cli", chat_name="CLI",
                         chat_type="dm", user_id="user-1")


def _scenario(tmp_path, monkeypatch, ghost_key: str = "agent:main:local:dm:ghost"):
    """A live route plus one stale ghost (DB row + mirror entry — the shape a pass must
    clear), seen through a FRESH store object so the ghost really comes off the durable
    stores; returns (counting proxy, live entry, read-back kwargs)."""
    store = _make_store(tmp_path, monkeypatch)
    entry = store.get_or_create_session(_source())
    proto = entry.to_dict()
    store.close_all_db_handles()
    _seed_route(store, ghost_key, "gone", updated_at=1.0, proto=proto)
    add_to_mirror(tmp_path / "sessions", ghost_key, "gone", proto)
    store.close_all_db_handles()
    restarted = _make_store(tmp_path, monkeypatch)
    restarted._ensure_loaded()
    assert ghost_key in restarted._entries  # the pre-pass shape
    return (CountingStore(restarted), entry,
            {"home": tmp_path, "sessions_dir": tmp_path / "sessions",
             "routing_scope": restarted._routing_scope()})


def _tick(runner) -> None:
    asyncio.run(runner._session_housekeeping())


def test_fresh_process_boot_tick_runs_one_routing_gc_pass(tmp_path, monkeypatch, caplog):
    """(w3-12 boot arm, D8) ``getattr(..., 0.0)`` leases nothing on a cold process: the
    first housekeeping tick must run a full pass, and the pass must actually clear the
    stale route from all three stores. The shipped 0.0 default — what this pins — IS the
    boot pass; a default reading ``time.time()`` would leave a gateway's orphans sitting
    for a full interval with nothing on disk to show it."""
    proxy, entry, readback = _scenario(tmp_path, monkeypatch)
    runner = housekeeping_runner(proxy)
    caplog.set_level(logging.INFO, logger="gateway.run")
    _tick(runner)

    assert proxy.calls == 1  # the boot tick is not a skip
    assert any("Routing orphan GC: dropped 1 dead routing rows" in r.getMessage()
               for r in caplog.records)  # the leg's own receipt (w1-11 visibility)
    out = fresh_process_read_back(**readback)
    expected = {entry.session_key: entry.session_id}
    assert out["memory_after_load"] == expected
    assert out["db"] == expected
    assert out["mirror"] == expected


def test_second_tick_inside_the_interval_does_not_run_the_pass(tmp_path, monkeypatch):
    """(w3-12 cadence arm) After a successful pass the tick leases ``now``; the next tick,
    a heartbeat away, must run nothing: the pass sweeps thousands of rows fleet-wide and
    re-running it every housekeeping tick is the cadence bug. The durable proof: a ghost
    seeded between the ticks is still in DB, memory and mirror after the skipped tick —
    a leg that fired would have cleared it."""
    proxy, entry, readback = _scenario(tmp_path, monkeypatch)
    runner = housekeeping_runner(proxy)
    _tick(runner)
    assert proxy.calls == 1

    proto = entry.to_dict()
    _seed_route(proxy._store, "agent:main:local:dm:ghost2", "gone2", updated_at=1.0,
                proto=proto)
    add_to_mirror(tmp_path / "sessions", "agent:main:local:dm:ghost2", "gone2", proto)
    _tick(runner)
    assert proxy.calls == 1  # in-interval: the verb was not even invoked

    out = fresh_process_read_back(**readback)
    assert "agent:main:local:dm:ghost2" in out["db"]
    assert "agent:main:local:dm:ghost2" in out["memory_after_load"]
    assert "agent:main:local:dm:ghost2" in out["mirror"]
    assert "agent:main:local:dm:ghost" not in out["mirror"]  # the boot pass still cleared


def test_tick_after_the_interval_derived_from_the_shipped_constant_runs_the_pass(
        tmp_path, monkeypatch):
    """(w3-12 re-run arm) The gate reads the module's own ``_ROUTING_ORPHAN_GC_INTERVAL``:
    a stamp one second older than THAT constant must re-arm the leg, and one a minute
    inside it must not. The test imports the constant instead of hardcoding 21600 so the
    claim that survives a cadence change is the behavioural one — a stale stamp re-runs
    the pass and the three stores prove it; a fresh stamp does not."""
    proxy, entry, readback = _scenario(tmp_path, monkeypatch,
                                       ghost_key="agent:main:local:dm:ghost3")
    runner = housekeeping_runner(proxy)
    runner._last_routing_orphan_gc_ts = time.time() - _ROUTING_ORPHAN_GC_INTERVAL - 1
    _tick(runner)
    assert proxy.calls == 1
    assert runner._last_routing_orphan_gc_ts == pytest.approx(time.time(), abs=5)

    out = fresh_process_read_back(**readback)
    expected = {entry.session_key: entry.session_id}
    assert out["db"] == expected  # the stale stamp re-armed the leg and the pass cleared it
    assert out["memory_after_load"] == expected
    assert out["mirror"] == expected

    runner._last_routing_orphan_gc_ts = time.time() - _ROUTING_ORPHAN_GC_INTERVAL + 60
    _seed_route(proxy._store, "agent:main:local:dm:ghost4", "gone4", updated_at=1.0,
                proto=entry.to_dict())
    _tick(runner)
    assert proxy.calls == 1  # a minute inside the interval: no pass
    out = fresh_process_read_back(**readback)
    assert "agent:main:local:dm:ghost4" in out["db"]  # still sitting there, lease held
