"""Regression tests for plugins/hub TTL, single-flight coalescing, and SWR (#174580)."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli.config as _cfg_mod
import hermes_cli.web_routers.dashboard_ui as _rt_dashboard_ui
import hermes_cli.web_server_dashboard as _wsd
import hermes_cli.web_server_memory as _wsm
from hermes_cli import plugins_cmd, web_server
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.waiting import wait_until
from tools import registry as tools_registry


def _make_tracking_inflight(parked_counter: dict[str, int], parked_lock: threading.Lock):
    """Subclass ``_PluginsHubInflight`` whose event counts sibling callers waiting on it."""
    base_cls = _wsd._PluginsHubInflight

    class _CountingEvent:
        def __init__(self) -> None:
            self._inner = threading.Event()

        def set(self) -> None:
            self._inner.set()

        def wait(self, timeout=None) -> bool:
            with parked_lock:
                parked_counter["n"] += 1
            return self._inner.wait(timeout=timeout)

    class _TrackingInflight(base_cls):
        def __init__(self, generation: int, probe_revision: int) -> None:
            super().__init__(generation, probe_revision)
            self.event = _CountingEvent()  # type: ignore[assignment]

    return _TrackingInflight


def _patch_minimal_hub(monkeypatch, *, discover_all_plugins, check_fn=None, hermes_home=None):
    monkeypatch.setattr(web_server, "_get_dashboard_plugins", lambda force_rescan=False: [])
    monkeypatch.setattr(_wsm, "_discover_memory_provider_statuses", list)
    if hermes_home is not None:
        monkeypatch.setattr(_cfg_mod, "get_hermes_home", lambda: hermes_home)
    monkeypatch.setattr(_cfg_mod, "load_config", lambda: {"dashboard": {"hidden_plugins": []}})
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", discover_all_plugins)
    monkeypatch.setattr(plugins_cmd, "_get_current_context_engine", lambda: "compressor")
    monkeypatch.setattr(plugins_cmd, "_get_current_memory_provider", lambda: "")
    monkeypatch.setattr(plugins_cmd, "_discover_context_engines", list)
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", set)
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: {"demo"})
    monkeypatch.setattr(
        plugins_cmd,
        "_read_manifest",
        lambda _path: {"provides_tools": ["demo_tool"] if check_fn is not None else []},
    )
    monkeypatch.setattr(
        tools_registry.registry,
        "get_entry",
        lambda _name: SimpleNamespace(check_fn=check_fn),
    )


def test_plugins_hub_cache_ttl_is_not_five_seconds():
    """TTL must outlive multi-second multi-profile rebuilds so client retries hit cache."""
    assert _wsd._PLUGINS_HUB_CACHE_TTL_SECONDS >= 60.0


def test_plugins_hub_cold_concurrent_calls_coalesce_single_flight(monkeypatch, tmp_path):
    """Concurrent cold fetches for the same profile must run only one rebuild."""
    tools_registry.invalidate_check_fn_cache()
    _wsd._invalidate_plugins_hub_cache()

    calls = 0
    calls_lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    def slow_discover():
        nonlocal calls
        with calls_lock:
            calls += 1
        entered.set()
        assert release.wait(timeout=5.0)
        return [("demo", "1.0.0", "demo", "user", str(tmp_path / "demo"), "demo")]

    _patch_minimal_hub(monkeypatch, discover_all_plugins=slow_discover, hermes_home=tmp_path)
    parked = {"n": 0}
    parked_lock = threading.Lock()
    monkeypatch.setattr(_wsd, "_PluginsHubInflight", _make_tracking_inflight(parked, parked_lock))

    results: list[dict] = []
    errors: list[BaseException] = []

    def worker():
        try:
            results.append(_wsd._merged_plugins_hub())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=5.0)
    wait_until(lambda: parked["n"] == 3, timeout=5.0)
    release.set()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    assert calls == 1
    assert len(results) == 4
    assert all(r is results[0] for r in results)


def test_plugins_hub_single_flight_error_propagates_and_clears_inflight(monkeypatch, tmp_path):
    """If a single-flight cold build fails, waiters get the error and subsequent calls retry."""
    tools_registry.invalidate_check_fn_cache()
    _wsd._invalidate_plugins_hub_cache()

    attempts = 0
    entered = threading.Event()
    release = threading.Event()

    def flaky_discover():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            entered.set()
            assert release.wait(timeout=5.0)
            raise RuntimeError("transient discovery failure")
        return [("demo", "2.0.0", "demo", "user", str(tmp_path / "demo"), "demo")]

    _patch_minimal_hub(monkeypatch, discover_all_plugins=flaky_discover, hermes_home=tmp_path)
    parked = {"n": 0}
    parked_lock = threading.Lock()
    monkeypatch.setattr(_wsd, "_PluginsHubInflight", _make_tracking_inflight(parked, parked_lock))

    errors: list[BaseException] = []

    def worker():
        try:
            _wsd._merged_plugins_hub()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=5.0)
    wait_until(lambda: parked["n"] == 1, timeout=5.0)
    release.set()
    for t in threads:
        t.join(timeout=5.0)

    assert attempts == 1
    assert len(errors) == 2
    assert all(isinstance(err, RuntimeError) for err in errors)

    # Next call must not wedge on stale inflight state and should succeed cleanly.
    payload = _wsd._merged_plugins_hub()
    assert attempts == 2
    assert payload["plugins"][0]["version"] == "2.0.0"


def test_plugins_hub_expired_cache_serves_stale_immediately_and_refreshes_in_background(
    monkeypatch, tmp_path
):
    """An expired cache entry must return immediately (SWR) and run one background refresh
    that preserves the caller's profile ContextVar scope."""
    tools_registry.invalidate_check_fn_cache()
    _wsd._invalidate_plugins_hub_cache()

    version = {"n": 1}
    bg_started = threading.Event()
    bg_release = threading.Event()
    seen_homes: list[Path] = []
    bg_threads: list[threading.Thread] = []

    real_start_bg = _wsd._start_plugins_hub_background_refresh

    def tracking_start_bg(cache_key, inflight):
        thread = real_start_bg(cache_key, inflight)
        if thread is not None:
            bg_threads.append(thread)
        return thread

    monkeypatch.setattr(_wsd, "_start_plugins_hub_background_refresh", tracking_start_bg)

    def discover():
        seen_homes.append(_cfg_mod.get_hermes_home())
        if version["n"] > 1:
            bg_started.set()
            assert bg_release.wait(timeout=5.0)
        return [("demo", f"{version['n']}.0.0", "demo", "user", str(tmp_path / "demo"), "demo")]

    _patch_minimal_hub(monkeypatch, discover_all_plugins=discover)

    profile_home = tmp_path / "profile-a"
    profile_home.mkdir()
    token = set_hermes_home_override(profile_home)
    try:
        first = _wsd._merged_plugins_hub()
        assert first["plugins"][0]["version"] == "1.0.0"

        # Expire TTL without invalidating the cached payload.
        _wsd._mark_plugins_hub_cache_stale()
        version["n"] = 2

        t0 = time.monotonic()
        stale_1 = _wsd._merged_plugins_hub()
        stale_2 = _wsd._merged_plugins_hub()
        elapsed = time.monotonic() - t0

        # Both callers return the cached v1 payload immediately while only one background refresh runs.
        assert stale_1 is first
        assert stale_2 is first
        assert elapsed < 0.5
        assert len(bg_threads) == 1
        assert bg_started.wait(timeout=5.0)

        bg_release.set()
        bg_threads[0].join(timeout=5.0)

        fresh = _wsd._merged_plugins_hub()
        assert fresh["plugins"][0]["version"] == "2.0.0"
        assert seen_homes == [profile_home, profile_home]
    finally:
        bg_release.set()
        for t in bg_threads:
            t.join(timeout=2.0)
        reset_hermes_home_override(token)


def test_invalidation_mid_rebuild_discards_stale_result(monkeypatch, tmp_path):
    """If a plugin mutation invalidates the cache while a rebuild is in flight, the stale
    in-flight build must not overwrite the cache or be served to post-invalidation readers."""
    tools_registry.invalidate_check_fn_cache()
    _wsd._invalidate_plugins_hub_cache()

    build_num = 0
    build_lock = threading.Lock()
    first_started = threading.Event()
    release_first = threading.Event()

    def discover():
        nonlocal build_num
        with build_lock:
            build_num += 1
            my_num = build_num
        if my_num == 1:
            first_started.set()
            assert release_first.wait(timeout=5.0)
        return [("demo", f"{my_num}.0.0", "demo", "user", str(tmp_path / "demo"), "demo")]

    _patch_minimal_hub(monkeypatch, discover_all_plugins=discover, hermes_home=tmp_path)

    first_result: list[dict] = []
    t1 = threading.Thread(target=lambda: first_result.append(_wsd._merged_plugins_hub()))
    t1.start()
    assert first_started.wait(timeout=5.0)

    # Mutation invalidates while build #1 is still running.
    _wsd._invalidate_plugins_hub_cache()

    # Post-invalidation caller must run build #2 instead of coalescing onto stale build #1.
    second_result = _wsd._merged_plugins_hub()
    assert second_result["plugins"][0]["version"] == "2.0.0"

    # Finishing build #1 must not clobber build #2 in the cache.
    release_first.set()
    t1.join(timeout=5.0)
    assert first_result[0]["plugins"][0]["version"] == "1.0.0"
    assert _wsd._merged_plugins_hub()["plugins"][0]["version"] == "2.0.0"


def test_completed_check_fn_probe_marks_hub_cache_stale(monkeypatch, tmp_path):
    """With a longer hub TTL, finishing a cold check_fn probe must mark the hub cache stale
    so the next fetch schedules SWR and surfaces auth_required without waiting 60s."""
    tools_registry.invalidate_check_fn_cache()
    _wsd._invalidate_plugins_hub_cache()

    probe_threads: list[threading.Thread] = []
    real_probe = _wsd._schedule_check_fn_probe

    def tracking_probe(fn):
        t = real_probe(fn)
        if t is not None:
            probe_threads.append(t)
        return t

    bg_threads: list[threading.Thread] = []
    real_bg = _wsd._start_plugins_hub_background_refresh

    def tracking_bg(cache_key, inflight):
        t = real_bg(cache_key, inflight)
        if t is not None:
            bg_threads.append(t)
        return t

    monkeypatch.setattr(_wsd, "_schedule_check_fn_probe", tracking_probe)
    monkeypatch.setattr(_wsd, "_start_plugins_hub_background_refresh", tracking_bg)
    _patch_minimal_hub(
        monkeypatch,
        discover_all_plugins=lambda: [("demo", "1.0.0", "demo", "user", str(tmp_path / "demo"), "demo")],
        check_fn=lambda: False,
        hermes_home=tmp_path,
    )

    try:
        cold = _wsd._merged_plugins_hub()
        assert cold["plugins"][0]["auth_required"] is False
        assert len(probe_threads) == 1
        probe_threads[0].join(timeout=5.0)

        # Next fetch returns immediately and triggers background refresh to pick up the False verdict.
        _ = _wsd._merged_plugins_hub()
        assert len(bg_threads) == 1
        bg_threads[0].join(timeout=5.0)

        updated = _wsd._merged_plugins_hub()
        assert updated["plugins"][0]["auth_required"] is True
        assert updated["plugins"][0]["auth_command"] == "hermes auth demo"
    finally:
        for t in probe_threads + bg_threads:
            t.join(timeout=2.0)


def test_rescan_endpoint_invalidates_plugins_hub_cache(monkeypatch, tmp_path):
    """GET /api/dashboard/plugins/rescan must drop the hub cache so rescanned plugins show up."""
    tools_registry.invalidate_check_fn_cache()
    _wsd._invalidate_plugins_hub_cache()

    calls = 0

    def discover():
        nonlocal calls
        calls += 1
        return [("demo", f"{calls}.0.0", "demo", "user", str(tmp_path / "demo"), "demo")]

    _patch_minimal_hub(monkeypatch, discover_all_plugins=discover, hermes_home=tmp_path)

    assert _wsd._merged_plugins_hub()["plugins"][0]["version"] == "1.0.0"
    assert _wsd._merged_plugins_hub()["plugins"][0]["version"] == "1.0.0"
    assert calls == 1

    asyncio.run(_rt_dashboard_ui.rescan_dashboard_plugins())

    assert _wsd._merged_plugins_hub()["plugins"][0]["version"] == "2.0.0"
    assert calls == 2
