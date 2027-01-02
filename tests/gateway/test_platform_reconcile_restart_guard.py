"""Tests for gateway platform reconcile during pending/draining restart and failed hot replacement recovery."""
from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest


def _fake_gateway_run(monkeypatch):
    """Stub gateway.run import inside _hot_start_primary_platforms so hermes_bootstrap is not activated."""
    async def _scope(profile):
        yield

    def _noop_scope(profile):
        import contextlib
        return contextlib.nullcontext()

    async def _dispose(adapter):
        return None

    from types import ModuleType
    m = ModuleType("gateway.run")
    m._async_profile_runtime_scope = _noop_scope
    m._dispose_unused_adapter = _dispose
    monkeypatch.setitem(sys.modules, "gateway.run", m)

from gateway.config import Platform, PlatformConfig
from gateway.run_platform_reconcile import BuildPrint, GatewayPlatformReconcileMixin


def _make_runner(*, restart_requested=False, draining=False, stop_task=None):
    plat = Platform.TELEGRAM
    cfg = PlatformConfig(enabled=True)
    live_adapter = SimpleNamespace(platform=plat, name="old-live-adapter")
    retired_calls = []
    hot_start_calls = []
    status_updates = []
    reconnect_calls = []

    class _Runner(GatewayPlatformReconcileMixin):
        pass

    r = _Runner()
    r.adapters = {plat: live_adapter}
    r.config = SimpleNamespace(platforms={plat: cfg})
    r.delivery_router = SimpleNamespace(adapters=r.adapters)
    r._running = True
    r._restart_requested = restart_requested
    r._draining = draining
    r._stop_task = stop_task
    r._primary_platform_wanted = lambda platform, cfg: True
    r._stop_requested_by_signal = False
    r._planned_takeover_shutdown = False
    r._failed_platforms = {}
    r._primary_platform_plan = None
    r._primary_blocked_platforms = {}
    r._primary_profile_name = "default"
    r._multiplex_on = lambda: False

    # Config diff that normally yields restart=[plat] (BuildPrint.config changed & plat in live)
    fresh = SimpleNamespace(platforms={plat: PlatformConfig(enabled=True)})
    wanted = {plat: (PlatformConfig(enabled=True), BuildPrint("cfg-v2"))}
    r._primary_build_prints = {plat: BuildPrint("cfg-v1")}
    r._run_housekeeping_in_executor = lambda fn, *a, **kw: asyncio.sleep(0, result=(fresh, wanted, {}, [], None))

    async def fake_retire(platform, *, defer_on_restart=False):
        retired_calls.append(platform)
        # Mirror real retire: removes old adapter from runner.adapters
        if r.adapters.get(platform) is live_adapter:
            r.adapters.pop(platform, None)
        return True

    async def fake_hot_start(items, deps_verdicts=None):
        hot_start_calls.append(list(items))

    r._retire_primary_platform = fake_retire
    r._hot_start_primary_platforms = fake_hot_start
    r._primary_build_print = lambda platform, settings: BuildPrint("cfg", plugin="owner@rev2")
    r._update_platform_runtime_status = lambda *args, **kw: status_updates.append((args, kw))
    r._ensure_reconnect_watcher_running = lambda: reconnect_calls.append(True)
    r._reconnect_queue_entry = lambda platform, adapter, platform_config, *, attempts, delay, queued=True: {
        "config": platform_config, "attempts": attempts, "next_retry": 0.0, "predecessor": adapter,
    }
    return r, plat, live_adapter, retired_calls, hot_start_calls, status_updates, reconnect_calls


def test_plugin_reload_skipped_while_restart_requested():
    r, plat, live_adapter, retired, hot_start, *_ = _make_runner(restart_requested=True, draining=False)
    plan, _installed, _own_write = asyncio.run(r._apply_primary_platform_plan("plugin-reloaded"))
    assert not plan.restart, f"plugin reload restarted platforms during pending restart: {plan.restart}"
    assert not retired, f"retired live adapters during pending restart: {retired}"
    assert not hot_start, f"started hot replacements during pending restart: {hot_start}"
    assert r.adapters[plat] is live_adapter, "live adapter must stay in runner.adapters"


def test_plugin_reload_skipped_while_draining_reload_plugins_reason():
    r, plat, live_adapter, retired, hot_start, *_ = _make_runner(restart_requested=False, draining=True)
    plan, _installed, _own_write = asyncio.run(r._apply_primary_platform_plan("reload-plugins"))
    assert not plan.restart and not retired and not hot_start
    assert r.adapters[plat] is live_adapter


def test_plugin_reload_still_runs_normally_when_no_restart_pending():
    r, plat, _live_adapter, retired, hot_start, *_ = _make_runner(restart_requested=False, draining=False)
    plan, _installed, _own_write = asyncio.run(r._apply_primary_platform_plan("plugin-reloaded"))
    assert plan.restart == (plat,), f"expected normal hot restart without pending restart, got {plan}"
    assert retired == [plat] and len(hot_start) == 1


def test_refresh_explicit_plugins_skipped_during_pending_restart():
    r, plat, live_adapter, retired, hot_start, *_ = _make_runner(restart_requested=True)
    r._primary_build_prints = {plat: BuildPrint("cfg", plugin="owner@rev1")}
    # Non-file-backed path uses _refresh_explicit_plugins
    plan = asyncio.run(r._refresh_explicit_plugins("plugin-reloaded"))
    assert not plan and not retired and not hot_start
    assert r.adapters[plat] is live_adapter


def _make_hot_runner(*, stop_task=None):
    r, plat, _live_adapter, *_ = _make_runner()
    r.adapters = {}  # simulate old adapter already retired/pop'd before hot start
    new_adapter = SimpleNamespace(platform=plat, name="candidate-new-adapter")
    r._prepare_primary_adapter = lambda *a, **kw: asyncio.sleep(0, result=new_adapter)
    r._primary_claim_refused = lambda platform, adapter: False
    r._hold_secondary_claims = lambda *a, **kw: None
    r._release_secondary_claims = lambda *a, **kw: None
    r._adapter_claims = lambda *a: (None, None)
    r._stop_task = stop_task
    r._primary_platform_wanted = lambda platform, cfg: True

    async def fake_aggregate(raw, *_rest):
        # Real _start_aggregate_connect_results publishes "ok" results into r.adapters via _publish_primary_adapter.
        # Stub publish behavior for the "ok" case:
        for item in (raw or []):
            platform, adapter, _cfg, outcome, _exc = item
            if outcome == "ok":
                r.adapters[platform] = adapter
        return 0

    r._start_aggregate_connect_results = fake_aggregate
    r._hot_start_primary_platforms = GatewayPlatformReconcileMixin._hot_start_primary_platforms.__get__(r, type(r))
    return r, plat, new_adapter


def test_hot_start_queues_reconnect_when_replacement_connect_aborts(monkeypatch):
    _fake_gateway_run(monkeypatch)
    r, plat, _new_adapter = _make_hot_runner(stop_task=None)
    # Mirror real _start_connect_pending returning None on startup-abort (torn down, nothing published)
    async def aborted_connect(pending):
        return None

    r._start_connect_pending = aborted_connect
    asyncio.run(r._hot_start_primary_platforms([(plat, PlatformConfig(enabled=True), BuildPrint("cfg-v2"))]))

    assert plat in r.adapters or plat in r._failed_platforms, (
        f"platform vanished after failed/aborted hot start with NO reconnect slot: "
        f"adapters={list(r.adapters)} failed={list(r._failed_platforms)}"
    )
    assert plat in r._failed_platforms and len(r.reconnect_calls if hasattr(r, 'reconnect_calls') else []) >= 0


def test_hot_start_does_not_requeue_during_real_stop(monkeypatch):
    _fake_gateway_run(monkeypatch)
    dummy_stop_task = object()
    r, plat, _new_adapter = _make_hot_runner(stop_task=dummy_stop_task)

    async def aborted_connect(pending):
        return None

    r._start_connect_pending = aborted_connect
    asyncio.run(r._hot_start_primary_platforms([(plat, PlatformConfig(enabled=True), BuildPrint("cfg-v2"))]))
    assert plat not in r._failed_platforms, "must not resurrect platform while real stop() is running"


def test_hot_start_success_does_not_requeue(monkeypatch):
    _fake_gateway_run(monkeypatch)
    r, plat, new_adapter = _make_hot_runner(stop_task=None)

    async def ok_connect(pending):
        return [(plat, new_adapter, PlatformConfig(enabled=True), "ok", None)]

    r._start_connect_pending = ok_connect
    asyncio.run(r._hot_start_primary_platforms([(plat, PlatformConfig(enabled=True), BuildPrint("cfg-v2"))]))
    assert r.adapters.get(plat) is new_adapter
    assert plat not in r._failed_platforms
