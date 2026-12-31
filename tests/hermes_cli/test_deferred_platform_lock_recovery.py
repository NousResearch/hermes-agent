"""Behaviour contracts for deferred platform lock freedom and timeout recovery (#175013).

Deferred platform loads must not hold ``PluginManager._discovery_lock`` across their
load deadline, and a deferred platform that overran ``plugins.load_timeout_seconds``
must recover automatically once its abandoned worker exits, without auto-retrying
non-timeout failures or leaking across profile scopes.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import types
from pathlib import Path

import pytest
import hermes_yaml as yaml


def _worker_name(platform: str) -> str:
    return f"plugin-load:{platform}-platform"


def _load_workers(platform: str) -> list[threading.Thread]:
    name = _worker_name(platform)
    return [
        thread
        for thread in threading.enumerate()
        if thread is not threading.current_thread() and thread.name == name and thread.is_alive()
    ]


def _all_load_workers() -> list[threading.Thread]:
    return [
        thread
        for thread in threading.enumerate()
        if thread is not threading.current_thread()
        and thread.name.startswith("plugin-load:")
        and thread.is_alive()
    ]


def _join_threads(threads: list[threading.Thread], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    for thread in threads:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            thread.join(remaining)


def _wait_workers_exit(platform: str, timeout: float = 3.0) -> None:
    _join_threads(_load_workers(platform), timeout)
    assert not _load_workers(platform), f"plugin-load worker for {platform} is still alive"


def _join_load_workers(timeout: float = 5.0) -> None:
    _join_threads(_all_load_workers(), timeout)


def _write_home(home: Path, timeout: float) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"load_timeout_seconds": timeout}}),
        encoding="utf-8",
    )


def _write_platform_plugin(home: Path, platform: str, source: str) -> object:
    from hermes_cli.plugins import PluginManifest

    plugin_dir = home / "plugins" / f"{platform}-platform"
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.yaml").write_text(
        yaml.safe_dump(
            {"name": f"{platform}-platform", "version": "0.1.0", "kind": "platform"}
        ),
        encoding="utf-8",
    )
    (plugin_dir / "__init__.py").write_text(source, encoding="utf-8")
    return PluginManifest(
        name=f"{platform}-platform",
        kind="platform",
        source="bundled",
        path=str(plugin_dir),
        key=f"{platform}-platform",
    )


def _install_probe(monkeypatch, platform: str, **attrs) -> tuple[str, types.ModuleType]:
    module_name = f"_lock_recovery_probe_{platform}"
    module = types.ModuleType(module_name)
    module.loads = 0
    module.imports = 0
    module.registers = 0
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, module_name, module)
    return module_name, module


def _make_manager(home: Path):
    from hermes_cli.plugins import PluginManager

    return PluginManager(scope_key=str(home.resolve()), owner_home=home)


def _cleanup_manager(manager, *platforms: str) -> None:
    from gateway.platform_registry import platform_registry

    try:
        _join_load_workers()
    finally:
        try:
            manager.unload()
        finally:
            for platform in platforms:
                platform_registry.unregister(platform, scope=manager.scope_key)
            platform_registry.forget_failed_loads(manager.scope_key)


def _blocking_then_register_source(probe_name: str, platform: str) -> str:
    return (
        f"import {probe_name} as probe\n\n"
        "def register(ctx):\n"
        "    probe.loads += 1\n"
        "    if probe.loads == 1:\n"
        "        probe.started.set()\n"
        "        probe.gate.wait(5)\n"
        "        return\n"
        "    ctx.register_platform(\n"
        f"        {platform!r}, 'Recovered', lambda config: object(), lambda: True,\n"
        "    )\n"
    )


def _always_blocking_source(probe_name: str) -> str:
    return (
        f"import {probe_name} as probe\n\n"
        "def register(ctx):\n"
        "    probe.loads += 1\n"
        "    gate = probe.gate\n"
        "    probe.started.set()\n"
        "    gate.wait(5)\n"
    )


def _blocking_then_late_register_source(probe_name: str, platform: str) -> str:
    return (
        f"import {probe_name} as probe\n\n"
        "def register(ctx):\n"
        "    probe.loads += 1\n"
        "    probe.started.set()\n"
        "    probe.gate.wait(5)\n"
        "    ctx.register_platform(\n"
        f"        {platform!r}, 'Late', lambda config: object(), lambda: True,\n"
        "    )\n"
    )


def _run_timeout_recovery_case(
    tmp_path: Path, monkeypatch, platform: str, recover
) -> None:
    from gateway.platform_registry import PlatformEntry

    home = tmp_path / f"home_{platform}"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    probe_name, probe = _install_probe(
        monkeypatch,
        platform,
        started=threading.Event(),
        gate=threading.Event(),
    )
    manifest = _write_platform_plugin(
        home, platform, _blocking_then_register_source(probe_name, platform)
    )
    manager = _make_manager(home)
    try:
        manager._register_deferred_platform(manifest)
        initial_entry, initial_failed = recover(platform)
        assert initial_entry is None
        if initial_failed is not None:
            assert initial_failed is True
        assert probe.started.is_set()
        assert _load_workers(platform), "expected the timed-out worker to still be blocked"

        started_at = time.monotonic()
        live_entry, live_failed = recover(platform)
        elapsed = time.monotonic() - started_at
        assert elapsed < 0.15, f"repeat lookup blocked for {elapsed:.3f}s while worker alive"
        assert live_entry is None
        if live_failed is not None:
            assert live_failed is True
        assert probe.loads == 1

        probe.gate.set()
        _wait_workers_exit(platform)
        recovered, recovered_failed = recover(platform)
        assert probe.loads == 2
        assert isinstance(recovered, PlatformEntry) and recovered.name == platform
        if recovered_failed is not None:
            assert recovered_failed is False
    finally:
        probe.gate.set()
        _cleanup_manager(manager, platform)


def _recover_via_all_entries(platform: str):
    from gateway.platform_registry import platform_registry

    entries = platform_registry.all_entries()
    entry = next((candidate for candidate in entries if candidate.name == platform), None)
    return entry, None


def _recover_via_configured_load(platform: str):
    from gateway.platform_registry import platform_registry

    entries, failed = platform_registry.configured_load(lambda name: name == platform)
    entry = next((candidate for candidate in entries if candidate.name == platform), None)
    return entry, failed


def _recover_via_get(platform: str):
    from gateway.platform_registry import platform_registry

    return platform_registry.get(platform), None


def test_timed_out_deferred_platform_recovers_across_all_entries_configured_load_and_get(
    tmp_path, monkeypatch
):
    _run_timeout_recovery_case(tmp_path, monkeypatch, "entryslow", _recover_via_all_entries)
    _run_timeout_recovery_case(tmp_path, monkeypatch, "configslow", _recover_via_configured_load)
    _run_timeout_recovery_case(tmp_path, monkeypatch, "getslow", _recover_via_get)


def test_slow_deferred_load_leaves_discovery_lock_free_for_unrelated_callers(
    tmp_path, monkeypatch
):
    from gateway.platform_registry import platform_registry

    home = tmp_path / "home_lockfree"
    timeout = 0.5
    _write_home(home, timeout=timeout)
    monkeypatch.setenv("HERMES_HOME", str(home))
    slow_platform = "gate_slow"
    fast_platform = "gate_fast"
    probe_name, probe = _install_probe(
        monkeypatch,
        slow_platform,
        started=threading.Event(),
        gate=threading.Event(),
    )
    slow_manifest = _write_platform_plugin(
        home, slow_platform, _always_blocking_source(probe_name)
    )
    fast_manifest = _write_platform_plugin(
        home,
        fast_platform,
        "def register(ctx):\n"
        f"    ctx.register_platform({fast_platform!r}, 'Fast', lambda config: object(), lambda: True)\n",
    )
    manager = _make_manager(home)
    slow_result: dict[str, object] = {}

    def read_slow() -> None:
        slow_result["entry"] = platform_registry.get(slow_platform)

    slow_thread = threading.Thread(target=read_slow, daemon=True)
    try:
        manager._register_deferred_platform(slow_manifest)
        manager._register_deferred_platform(fast_manifest)
        slow_thread.start()
        assert probe.started.wait(1.0), "slow deferred load never entered register()"

        acquired = manager._discovery_lock.acquire(timeout=0.1)
        if acquired:
            manager._discovery_lock.release()

        fast_started = time.monotonic()
        fast_entry = platform_registry.get(fast_platform)
        fast_elapsed = time.monotonic() - fast_started

        rearm_started = time.monotonic()
        rearmed = manager.rearm_failed_platform("nonexistent_platform")
        rearm_elapsed = time.monotonic() - rearm_started

        assert slow_thread.is_alive(), "probes did not run while slow load was still in flight"
        assert acquired is True, "discovery lock was held across the slow deferred load"
        assert fast_entry is not None and fast_entry.name == fast_platform
        assert fast_elapsed < timeout * 0.6, f"unrelated platform get waited {fast_elapsed:.3f}s"
        assert rearmed is False
        assert rearm_elapsed < timeout * 0.6, f"rearm_failed_platform waited {rearm_elapsed:.3f}s"
    finally:
        probe.gate.set()
        slow_thread.join(3.0)
        _join_load_workers()
        _cleanup_manager(manager, slow_platform, fast_platform)


def test_discovery_lock_holder_calling_get_during_deferred_load_does_not_deadlock(
    tmp_path, monkeypatch
):
    from gateway.platform_registry import PlatformEntry, platform_registry

    home = tmp_path / "home_holder"
    _write_home(home, timeout=2.0)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "holderx"
    probe_name, probe = _install_probe(
        monkeypatch,
        platform,
        started=threading.Event(),
        gate=threading.Event(),
    )
    manifest = _write_platform_plugin(
        home,
        platform,
        f"import {probe_name} as probe\n\n"
        "def register(ctx):\n"
        "    probe.started.set()\n"
        "    probe.gate.wait(5)\n"
        f"    ctx.register_platform({platform!r}, 'Holder X', lambda config: object(), lambda: True)\n",
    )
    manager = _make_manager(home)
    results: dict[str, object] = {}
    holding_lock = threading.Event()

    def read_platform() -> None:
        results["b"] = platform_registry.get(platform)

    def hold_discovery_lock_and_read() -> None:
        with manager._discovery_lock:
            holding_lock.set()
            results["a"] = platform_registry.get(platform)

    thread_b = threading.Thread(target=read_platform, daemon=True)
    thread_a = threading.Thread(target=hold_discovery_lock_and_read, daemon=True)
    try:
        manager._register_deferred_platform(manifest)
        thread_b.start()
        assert probe.started.wait(1.0), "deferred load never entered register()"
        thread_a.start()
        assert holding_lock.wait(1.0), "thread A never acquired the discovery lock"

        probe.gate.set()
        thread_a.join(3.0)
        thread_b.join(3.0)

        assert not thread_a.is_alive(), "discovery-lock holder deadlocked during deferred load"
        assert not thread_b.is_alive(), "deferred load thread deadlocked behind discovery lock"
        assert isinstance(results.get("b"), PlatformEntry)
        assert isinstance(results.get("a"), PlatformEntry)
        assert results["a"] is results["b"]
        assert results["a"].name == platform
    finally:
        probe.gate.set()
        thread_a.join(3.0)
        thread_b.join(3.0)
        if not thread_a.is_alive() and not thread_b.is_alive():
            _join_load_workers()
            _cleanup_manager(manager, platform)


def _trigger_get(platform: str):
    from gateway.platform_registry import platform_registry

    return platform_registry.get(platform)


def _release_attempt(probe, platform: str) -> None:
    assert probe.started.is_set(), "load attempt did not enter register()"
    gate = probe.gate
    probe.gate = threading.Event()
    probe.started = threading.Event()
    gate.set()
    _wait_workers_exit(platform)


def test_persistent_timeout_auto_rearm_is_rate_limited_and_capped(tmp_path, monkeypatch):
    from hermes_cli import plugins_loader

    home = tmp_path / "home_persistent"
    _write_home(home, timeout=0.2)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_loader, "_AUTO_REARM_BACKOFF_SECS", (0.0, 5.0, 7.0))
    clock = [100.0]
    monkeypatch.setattr(
        plugins_loader, "time", types.SimpleNamespace(monotonic=lambda: clock[0])
    )
    platform = "persistent_rearm"
    probe_name, probe = _install_probe(
        monkeypatch,
        platform,
        started=threading.Event(),
        gate=threading.Event(),
    )
    manifest = _write_platform_plugin(home, platform, _always_blocking_source(probe_name))
    manager = _make_manager(home)
    try:
        manager._register_deferred_platform(manifest)

        assert _trigger_get(platform) is None
        assert probe.loads == 1
        _release_attempt(probe, platform)

        # First auto-rearm has 0s cooldown and happens with the clock unchanged.
        assert _trigger_get(platform) is None
        assert probe.loads == 2
        _release_attempt(probe, platform)

        # Second retry is rate-limited until the first backoff elapses.
        clock[0] += 4.0
        assert _trigger_get(platform) is None
        assert probe.loads == 2
        clock[0] += 1.0
        assert _trigger_get(platform) is None
        assert probe.loads == 3
        _release_attempt(probe, platform)

        # Third retry waits out the second backoff.
        clock[0] += 6.0
        assert _trigger_get(platform) is None
        assert probe.loads == 3
        clock[0] += 1.0
        assert _trigger_get(platform) is None
        assert probe.loads == 4
        _release_attempt(probe, platform)

        # Cap reached: even a much later lookup never auto-rearms again.
        clock[0] += 1000.0
        assert _trigger_get(platform) is None
        assert probe.loads == 4

        # Explicit re-arm still works once the abandoned worker exits.
        assert manager.rearm_failed_platform(platform) is True
    finally:
        probe.gate.set()
        _cleanup_manager(manager, platform)


def _non_timeout_plugin_never_rearms(
    tmp_path: Path, monkeypatch, platform: str, source: str
):
    from gateway.platform_registry import platform_registry

    home = tmp_path / f"home_{platform}"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    _, probe = _install_probe(monkeypatch, platform)
    manifest = _write_platform_plugin(home, platform, source)
    manager = _make_manager(home)
    try:
        manager._register_deferred_platform(manifest)
        assert platform_registry.get(platform) is None
        assert probe.imports == 1 and probe.registers <= 1
        platform_registry.all_entries()
        assert probe.imports == 1 and probe.registers <= 1
        assert platform_registry.get(platform) is None
        assert probe.imports == 1 and probe.registers <= 1
        return probe
    finally:
        _cleanup_manager(manager, platform)


def test_non_timeout_failure_and_disabled_after_timeout_are_not_auto_rearmed(
    tmp_path, monkeypatch
):
    from hermes_cli import plugins_discovery

    import_fail_platform = "import_fail_plat"
    import_probe = _non_timeout_plugin_never_rearms(
        tmp_path,
        monkeypatch,
        import_fail_platform,
        f"import _lock_recovery_probe_{import_fail_platform} as probe\n"
        "probe.imports += 1\n"
        "raise ImportError('missing sdk')\n",
    )

    register_fail_platform = "register_fail_plat"
    register_probe = _non_timeout_plugin_never_rearms(
        tmp_path,
        monkeypatch,
        register_fail_platform,
        f"import _lock_recovery_probe_{register_fail_platform} as probe\n"
        "probe.imports += 1\n\n"
        "def register(ctx):\n"
        "    probe.registers += 1\n"
        "    raise RuntimeError('register exploded')\n",
    )
    assert import_probe.imports == 1 and import_probe.registers == 0
    assert register_probe.imports == 1 and register_probe.registers == 1

    from gateway.platform_registry import platform_registry

    disabled_platform = "disabled_after_timeout"
    home = tmp_path / "home_disabled"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    probe_name, probe = _install_probe(
        monkeypatch,
        disabled_platform,
        started=threading.Event(),
        gate=threading.Event(),
    )
    manifest = _write_platform_plugin(home, disabled_platform, _always_blocking_source(probe_name))
    manager = _make_manager(home)
    try:
        manager._register_deferred_platform(manifest)
        assert platform_registry.get(disabled_platform) is None
        assert probe.loads == 1
        monkeypatch.setattr(
            plugins_discovery,
            "_get_disabled_plugins",
            lambda: {f"{disabled_platform}-platform"},
        )
        probe.gate.set()
        _wait_workers_exit(disabled_platform)

        platform_registry.all_entries()
        assert platform_registry.get(disabled_platform) is None
        assert probe.loads == 1
    finally:
        probe.gate.set()
        _cleanup_manager(manager, disabled_platform)


def _exercise_unload_race(
    tmp_path: Path, monkeypatch, platform: str, *, unload_all: bool
) -> None:
    from gateway.platform_registry import platform_registry

    home = tmp_path / f"home_{platform}"
    _write_home(home, timeout=0.5)
    monkeypatch.setenv("HERMES_HOME", str(home))
    probe_name, probe = _install_probe(
        monkeypatch,
        platform,
        started=threading.Event(),
        gate=threading.Event(),
    )
    manifest = _write_platform_plugin(
        home, platform, _blocking_then_late_register_source(probe_name, platform)
    )
    manager = _make_manager(home)
    lookup_result: dict[str, object] = {}

    def lookup() -> None:
        lookup_result["value"] = platform_registry.get(platform)

    lookup_thread = threading.Thread(target=lookup, daemon=True)
    try:
        manager._register_deferred_platform(manifest)
        lookup_thread.start()
        assert probe.started.wait(1.0), "deferred load never entered register()"

        unload_started = time.monotonic()
        unloaded = manager.unload() if unload_all else manager.unload(manifest)
        unload_elapsed = time.monotonic() - unload_started

        probe.gate.set()
        _wait_workers_exit(platform)
        lookup_thread.join(3.0)

        assert unload_elapsed < 0.15, f"unload blocked for {unload_elapsed:.3f}s on slow load"
        assert unloaded is True
        assert not lookup_thread.is_alive()
        loaded_names = {entry.name for entry in platform_registry.loaded_entries()}
        assert platform not in loaded_names
        assert f"{platform}-platform" not in manager._plugins
    finally:
        probe.gate.set()
        lookup_thread.join(3.0)
        _cleanup_manager(manager, platform)


def test_unload_during_inflight_deferred_load_does_not_block_and_fences_late_writes(
    tmp_path, monkeypatch
):
    _exercise_unload_race(tmp_path, monkeypatch, "unload_target", unload_all=False)
    _exercise_unload_race(tmp_path, monkeypatch, "unload_all", unload_all=True)


def test_auto_rearm_respects_profile_scope_isolation(tmp_path, monkeypatch):
    from gateway.platform_registry import platform_registry

    platform = "isoplat"
    home_a = tmp_path / "profile_a"
    home_b = tmp_path / "profile_b"
    _write_home(home_a, timeout=0.25)
    _write_home(home_b, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    probe_name, probe = _install_probe(
        monkeypatch,
        platform,
        started=threading.Event(),
        gate=threading.Event(),
    )
    manifest = _write_platform_plugin(
        home_a, platform, _blocking_then_register_source(probe_name, platform)
    )
    manager_a = _make_manager(home_a)
    manager_b = _make_manager(home_b)
    try:
        manager_a._register_deferred_platform(manifest)
        assert platform_registry.get(platform) is None
        assert probe.started.is_set()
        assert _load_workers(platform)
        probe.gate.set()
        _wait_workers_exit(platform)

        monkeypatch.setenv("HERMES_HOME", str(home_b))
        entries_b = platform_registry.all_entries()
        assert all(entry.name != platform for entry in entries_b)
        assert probe.loads == 1
        assert f"{platform}-platform" not in manager_b._plugins

        monkeypatch.setenv("HERMES_HOME", str(home_a))
        entries_a = platform_registry.all_entries()
        assert any(entry.name == platform for entry in entries_a)
        assert probe.loads == 2
    finally:
        probe.gate.set()
        _join_load_workers()
        try:
            manager_a.unload()
        finally:
            try:
                manager_b.unload()
            finally:
                platform_registry.unregister(platform, scope=manager_a.scope_key)
                platform_registry.unregister(platform, scope=manager_b.scope_key)
                platform_registry.forget_failed_loads(manager_a.scope_key)
                platform_registry.forget_failed_loads(manager_b.scope_key)


def test_holder_first_discovery_lock_holder_and_concurrent_get_do_not_deadlock(
    tmp_path, monkeypatch
):
    """Thread A holds _discovery_lock first, thread B starts loading x (marking it in flight),
    then thread A resolves x inside the lock (run_platform_reconcile.py / run_plugin_platforms.py)."""
    from gateway.platform_registry import PlatformEntry, platform_registry

    home = tmp_path / "home_holder_first"
    _write_home(home, timeout=1.5)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "holder_first_x"
    manifest = _write_platform_plugin(
        home,
        platform,
        "def register(ctx):\n"
        f"    ctx.register_platform({platform!r}, 'HolderFirst', lambda config: object(), lambda: True)\n",
    )
    manager = _make_manager(home)
    scope = manager.scope_key
    holding = threading.Event()
    inflight_seen = threading.Event()
    results: dict[str, object] = {}

    def holder() -> None:
        with manager._discovery_lock:
            holding.set()
            inflight_seen.wait(2.0)
            results["a"] = platform_registry.get(platform)

    def loader() -> None:
        results["b"] = platform_registry.get(platform)

    thread_a = threading.Thread(target=holder, daemon=True)
    thread_b = threading.Thread(target=loader, daemon=True)
    try:
        manager._register_deferred_platform(manifest)
        thread_a.start()
        assert holding.wait(1.0)
        thread_b.start()
        deadline = time.monotonic() + 2.0
        while (scope, platform) not in platform_registry._inflight and time.monotonic() < deadline:
            time.sleep(0.005)
        inflight_seen.set()
        thread_a.join(3.0)
        thread_b.join(3.0)
        assert not thread_a.is_alive(), "holder-first discovery lock holder deadlocked"
        assert not thread_b.is_alive(), "concurrent deferred loader deadlocked"
        assert isinstance(results.get("a"), PlatformEntry) and results["a"].name == platform
        assert results.get("b") is results["a"]
    finally:
        inflight_seen.set()
        thread_a.join(1.0)
        thread_b.join(1.0)
        if not thread_a.is_alive() and not thread_b.is_alive():
            _cleanup_manager(manager, platform)


def test_plugin_load_worker_calling_get_on_timed_out_platform_does_not_deadlock(
    tmp_path, monkeypatch
):
    """An unrelated eager plugin whose register() calls platform_registry.get() on a previously
    timed-out platform must not re-arm under _discovery_lock and kill itself at its own deadline."""
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import PluginManifest

    home = tmp_path / "home_worker_rearm"
    _write_home(home, timeout=0.4)
    monkeypatch.setenv("HERMES_HOME", str(home))
    slow_platform = "worker_slow"
    probe_name, probe = _install_probe(
        monkeypatch, slow_platform, started=threading.Event(), gate=threading.Event()
    )
    slow_manifest = _write_platform_plugin(home, slow_platform, _always_blocking_source(probe_name))
    innocent_dir = home / "plugins" / "innocent-plugin"
    innocent_dir.mkdir(parents=True, exist_ok=True)
    (innocent_dir / "plugin.yaml").write_text(
        yaml.safe_dump({"name": "innocent-plugin", "version": "0.1.0", "kind": "standalone"}),
        encoding="utf-8",
    )
    (innocent_dir / "__init__.py").write_text(
        "def register(ctx):\n"
        "    from gateway.platform_registry import platform_registry as reg\n"
        f"    reg.get({slow_platform!r})\n",
        encoding="utf-8",
    )
    innocent_manifest = PluginManifest(
        name="innocent-plugin", kind="standalone", source="bundled",
        path=str(innocent_dir), key="innocent-plugin",
    )
    manager = _make_manager(home)
    try:
        manager._register_deferred_platform(slow_manifest)
        assert platform_registry.get(slow_platform) is None
        probe.gate.set()
        _wait_workers_exit(slow_platform)

        started = time.monotonic()
        manager._load_plugin(innocent_manifest)
        elapsed = time.monotonic() - started
        loaded = manager._plugins["innocent-plugin"]
        assert loaded.enabled is True, f"innocent plugin failed: {loaded.error!r}"
        assert loaded.error is None
        assert elapsed < 0.25, f"innocent plugin waited {elapsed:.3f}s on worker re-arm"
        assert probe.loads == 1
    finally:
        probe.gate.set()
        _cleanup_manager(manager, slow_platform)


def test_deferred_register_and_concurrent_lease_transaction_do_not_abba_deadlock(
    tmp_path, monkeypatch
):
    """Forcing a concurrent _lease_deferred_platform (holding replacement_coordinator._lock) and
    a deferred worker calling ctx.register_platform() must not ABBA deadlock."""
    from gateway.platform_registry import PlatformEntry, platform_registry

    home = tmp_path / "home_abba"
    _write_home(home, timeout=1.5)
    monkeypatch.setenv("HERMES_HOME", str(home))
    busy_platform = "abba_busy"
    other_platform = "abba_other"
    in_reg = threading.Event()
    leasing = threading.Event()
    release_lease = threading.Event()
    probe_name, _ = _install_probe(monkeypatch, busy_platform, in_reg=in_reg, leasing=leasing)
    busy_manifest = _write_platform_plugin(
        home,
        busy_platform,
        f"import {probe_name} as probe\n\n"
        "def register(ctx):\n"
        "    probe.in_reg.set()\n"
        "    probe.leasing.wait(3.0)\n"
        f"    ctx.register_platform({busy_platform!r}, 'Busy', lambda config: object(), lambda: True)\n",
    )
    other_manifest = _write_platform_plugin(
        home,
        other_platform,
        "def register(ctx):\n"
        f"    ctx.register_platform({other_platform!r}, 'Other', lambda config: object(), lambda: True)\n",
    )
    orig_note = platform_registry.note_activation_env

    def paused_note(name: str, env_names) -> None:
        if name == other_platform:
            leasing.set()
            # Hold replacement_coordinator._lock briefly while busy's worker enters ctx.register_platform.
            release_lease.wait(0.2)
        orig_note(name, env_names)

    monkeypatch.setattr(platform_registry, "note_activation_env", paused_note)
    manager = _make_manager(home)
    results: dict[str, object] = {}

    def load_busy() -> None:
        results["busy"] = platform_registry.get(busy_platform)

    def lease_other() -> None:
        assert in_reg.wait(3.0)
        with manager._discovery_lock:
            manager._register_deferred_platform(other_manifest)
        results["lease"] = True

    t_load = threading.Thread(target=load_busy, daemon=True)
    t_lease = threading.Thread(target=lease_other, daemon=True)
    try:
        manager._register_deferred_platform(busy_manifest)
        t_load.start()
        t_lease.start()
        t_load.join(4.0)
        t_lease.join(4.0)
        assert not t_load.is_alive(), "deferred worker deadlocked on ABBA lock inversion"
        assert not t_lease.is_alive(), "leasing thread deadlocked on ABBA lock inversion"
        assert results.get("lease") is True
        assert isinstance(results.get("busy"), PlatformEntry) and results["busy"].name == busy_platform
    finally:
        in_reg.set()
        leasing.set()
        release_lease.set()
        t_load.join(1.0)
        t_lease.join(1.0)
        if not t_load.is_alive() and not t_lease.is_alive():
            _cleanup_manager(manager, busy_platform, other_platform)


def test_running_event_loop_skips_auto_rearm_for_get_and_all_entries_while_off_loop_recovers(
    tmp_path, monkeypatch
):
    """Neither platform_registry.get() nor all_entries()/configured_load() may block a running
    asyncio event loop to auto-rearm a timed-out platform; off-loop callers recover it cleanly."""
    from gateway.platform_registry import PlatformEntry, platform_registry

    home = tmp_path / "home_evloop"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "loopplat"
    probe_name, probe = _install_probe(
        monkeypatch, platform, started=threading.Event(), gate=threading.Event()
    )
    manifest = _write_platform_plugin(
        home, platform, _blocking_then_register_source(probe_name, platform)
    )
    manager = _make_manager(home)
    try:
        manager._register_deferred_platform(manifest)
        assert platform_registry.get(platform) is None
        probe.gate.set()
        _wait_workers_exit(platform)

        async def _check_on_loop():
            got = platform_registry.get(platform)
            all_list = platform_registry.all_entries()
            cfg_list, cfg_failed = platform_registry.configured_load(lambda name: name == platform)
            return got, all_list, cfg_list, cfg_failed

        got, all_list, cfg_list, cfg_failed = asyncio.run(_check_on_loop())
        assert got is None
        assert all(e.name != platform for e in all_list)
        assert all(e.name != platform for e in cfg_list)
        assert cfg_failed is True
        assert probe.loads == 1

        entries = platform_registry.all_entries()
        recovered = next((e for e in entries if e.name == platform), None)
        assert isinstance(recovered, PlatformEntry) and recovered.name == platform
        assert probe.loads == 2
    finally:
        probe.gate.set()
        _cleanup_manager(manager, platform)


def test_plugin_hung_inside_registrar_still_honors_load_deadline_and_unwinds_late_handles(
    tmp_path, monkeypatch
):
    """A plugin stuck inside a PluginContext registrar (e.g. a blocking property read) must not
    block _abandon_load() or defeat plugins.load_timeout_seconds, and late handles unwind on return."""
    from gateway.platform_registry import platform_registry

    home = tmp_path / "home_hung_registrar"
    timeout = 0.25
    _write_home(home, timeout=timeout)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "hungreg"
    gate = threading.Event()
    entered = threading.Event()
    probe_name, _ = _install_probe(monkeypatch, platform, gate=gate, entered=entered)
    manifest = _write_platform_plugin(
        home,
        platform,
        f"import {probe_name} as probe\n"
        "from agent.context_references import ContextReferenceProvider\n\n"
        "class BlockingProvider(ContextReferenceProvider):\n"
        "    @property\n"
        "    def prefix(self):\n"
        "        probe.entered.set()\n"
        "        probe.gate.wait(5.0)\n"
        "        return 'hungreg_ref'\n"
        "    name = prefix\n"
        "    async def autocomplete(self, q, *, limit=10):\n"
        "        return []\n"
        "    async def expand(self, t):\n"
        "        return None\n\n"
        "def register(ctx):\n"
        "    ctx.register_context_reference(BlockingProvider())\n",
    )
    manager = _make_manager(home)
    try:
        manager._register_deferred_platform(manifest)
        started = time.monotonic()
        assert platform_registry.get(platform) is None
        elapsed = time.monotonic() - started
        assert entered.is_set()
        assert elapsed < timeout + 0.5, f"load deadline defeated: took {elapsed:.2f}s (timeout={timeout}s)"
        loaded = manager._plugins[f"{platform}-platform"]
        assert loaded.load_failed is True and loaded.load_timed_out is True

        gate.set()
        _wait_workers_exit(platform)
        assert not manager._ownership_ledger.get(f"{platform}-platform")
    finally:
        gate.set()
        _cleanup_manager(manager, platform)


def test_reload_midload_fences_first_generation_and_keeps_second_generation_consistent(
    tmp_path, monkeypatch
):
    """Unloading and re-registering while generation 1 is mid-import must not block unload and
    must leave generation 2's entry and module live after generation 1 finishes."""
    from gateway.platform_registry import PlatformEntry, platform_registry

    home = tmp_path / "home_reload_mid"
    _write_home(home, timeout=1.5)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "reloadmid"
    gen1_entered = threading.Event()
    gen1_gate = threading.Event()
    probe_name, _ = _install_probe(
        monkeypatch, platform, gen1_entered=gen1_entered, gen1_gate=gen1_gate
    )
    manifest = _write_platform_plugin(
        home,
        platform,
        f"import {probe_name} as probe\n\n"
        "def register(ctx):\n"
        "    probe.loads += 1\n"
        "    if probe.loads == 1:\n"
        "        probe.gen1_entered.set()\n"
        "        probe.gen1_gate.wait(5.0)\n"
        f"    ctx.register_platform({platform!r}, 'Gen', lambda config: object(), lambda: True)\n",
    )
    manager = _make_manager(home)
    first_result: dict[str, object] = {}

    def run_first() -> None:
        first_result["entry"] = platform_registry.get(platform)

    t1 = threading.Thread(target=run_first, daemon=True)
    try:
        manager._register_deferred_platform(manifest)
        t1.start()
        assert gen1_entered.wait(1.0)

        t_unload = time.monotonic()
        assert manager.unload(manifest) is True
        assert (time.monotonic() - t_unload) < 0.2

        manager._register_deferred_platform(manifest)
        gen1_gate.set()
        entry_after_reload = platform_registry.get(platform)
        t1.join(3.0)
        _wait_workers_exit(platform)

        assert not t1.is_alive()
        assert isinstance(entry_after_reload, PlatformEntry)
        stable = platform_registry.get(platform)
        assert stable is entry_after_reload
        loaded = manager._plugins.get(f"{platform}-platform")
        assert loaded is not None and loaded.enabled is True
        assert loaded.module is not None
        assert entry_after_reload.adapter_factory.__globals__ is loaded.module.__dict__
    finally:
        gen1_gate.set()
        t1.join(3.0)
        _cleanup_manager(manager, platform)


@pytest.mark.parametrize("after_timeout", [False, True])
def test_stale_abandoned_registrar_returning_after_reload_keeps_new_generation(
    tmp_path, monkeypatch, after_timeout
):
    """When generation 1 is stuck inside a registrar (mid-load or after load timeout), and the
    plugin is unloaded and reloaded into generation 2, generation 1 unwinding on return must only
    dispose its own ctx handles and leave generation 2's platform and subscriptions intact."""
    from gateway.platform_registry import PlatformEntry, platform_registry

    home = tmp_path / f"home_stale_unwind_{after_timeout}"
    timeout = 0.25 if after_timeout else 2.0
    _write_home(home, timeout=timeout)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = f"staleunwind_{int(after_timeout)}"
    gen1_entered = threading.Event()
    gen1_gate = threading.Event()
    gen1_done = threading.Event()
    probe_name, _ = _install_probe(
        monkeypatch,
        platform,
        gen1_entered=gen1_entered,
        gen1_gate=gen1_gate,
        gen1_done=gen1_done,
        gen2_events=[],
    )
    manifest = _write_platform_plugin(
        home,
        platform,
        f"import {probe_name} as probe\n"
        "from agent.context_references import ContextReferenceProvider\n\n"
        "class SlowProvider(ContextReferenceProvider):\n"
        f"    name = '{platform}_ref'\n"
        "    @property\n"
        "    def prefix(self):\n"
        "        probe.gen1_entered.set()\n"
        "        probe.gen1_gate.wait(5.0)\n"
        f"        return '{platform}_ref'\n"
        "    async def autocomplete(self, q, *, limit=10):\n"
        "        return []\n"
        "    async def expand(self, t):\n"
        "        return None\n\n"
        "def register(ctx):\n"
        "    probe.loads += 1\n"
        "    if probe.loads == 1:\n"
        "        ctx.register_context_reference(SlowProvider())\n"
        "        probe.gen1_done.set()\n"
        "        return\n"
        f"    ctx.register_platform({platform!r}, 'Gen2', lambda config: object(), lambda: True)\n"
        f"    ctx.subscribe('{platform}-platform:ping', lambda payload: probe.gen2_events.append(payload))\n",
    )
    manager = _make_manager(home)
    gen1_thread = threading.Thread(target=lambda: platform_registry.get(platform), daemon=True)
    try:
        manager._register_deferred_platform(manifest)
        gen1_thread.start()
        assert gen1_entered.wait(1.0), "gen1 never entered SlowProvider.prefix"
        if after_timeout:
            gen1_thread.join(2.0)
            assert not gen1_thread.is_alive(), "gen1 did not time out at deadline"

        manager.unload(manifest)
        manager._register_deferred_platform(manifest)
        gen2_before = platform_registry.get(platform)
        assert isinstance(gen2_before, PlatformEntry) and gen2_before.name == platform

        gen1_gate.set()
        assert gen1_done.wait(3.0), "gen1 registrar never finished after release"
        gen1_thread.join(3.0)
        _wait_workers_exit(platform)

        gen2_after = platform_registry.get(platform)
        assert gen2_after is gen2_before, "stale generation 1 unwind deleted generation 2's platform"
        assert manager._subscriptions.get(f"{platform}-platform:ping"), (
            "stale generation 1 unwind cleared generation 2's subscription"
        )
    finally:
        gen1_gate.set()
        gen1_thread.join(2.0)
        if not gen1_thread.is_alive():
            _cleanup_manager(manager, platform)


def test_failed_deferred_load_cancels_spawned_background_task(tmp_path, monkeypatch):
    """A background task created via ctx.spawn_task() before register() raises must be cancelled
    and removed from the ownership ledger on load failure."""
    from gateway.platform_registry import platform_registry

    home = tmp_path / "home_spawn_fail"
    _write_home(home, timeout=1.5)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "spawnfail"
    probe_name, probe = _install_probe(monkeypatch, platform, loop=None)
    manifest = _write_platform_plugin(
        home,
        platform,
        f"import asyncio, {probe_name} as probe\n\n"
        "def register(ctx):\n"
        "    async def forever():\n"
        "        await asyncio.sleep(60)\n"
        "    async def _spawn():\n"
        "        ctx.spawn_task(forever(), name='bg')\n"
        "    fut = asyncio.run_coroutine_threadsafe(_spawn(), probe.loop)\n"
        "    fut.result(1.0)\n"
        "    raise RuntimeError('boom')\n",
    )
    manager = _make_manager(home)

    async def _exercise():
        probe.loop = asyncio.get_running_loop()
        await asyncio.to_thread(platform_registry.get, platform)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        live = sum(
            1 for task in asyncio.all_tasks() if task is not asyncio.current_task() and not task.done()
        )
        left = [r.kind for r in manager._ownership_ledger.get(f"{platform}-platform", ())]
        return live, left, manager._plugins[f"{platform}-platform"].error

    try:
        manager._register_deferred_platform(manifest)
        live, left, err = asyncio.run(_exercise())
        assert live == 0, f"background task survived failed load ({live} still live)"
        assert left == [], f"ledger still holds {left}"
        assert "boom" in str(err)
    finally:
        _cleanup_manager(manager, platform)


def test_hung_abandoned_worker_in_profile_a_does_not_block_profile_b_recovery(
    tmp_path, monkeypatch
):
    """Two profiles sharing the same bundled plugin key must track abandoned workers per scope so
    profile A's hung worker does not stop profile B from recovering once B's worker exits."""
    from gateway.platform_registry import PlatformEntry, platform_registry

    platform = "sharedkey"
    home_a = tmp_path / "multi_a"
    home_b = tmp_path / "multi_b"
    _write_home(home_a, timeout=0.25)
    _write_home(home_b, timeout=0.25)
    gate_a = threading.Event()
    gate_b = threading.Event()
    probe_a_name, _ = _install_probe(monkeypatch, "shared_a", started=threading.Event(), gate=gate_a)
    probe_b_name, probe_b = _install_probe(monkeypatch, "shared_b", started=threading.Event(), gate=gate_b)
    man_a = _write_platform_plugin(home_a, platform, _always_blocking_source(probe_a_name))
    man_b = _write_platform_plugin(home_b, platform, _blocking_then_register_source(probe_b_name, platform))
    mgr_a = _make_manager(home_a)
    mgr_b = _make_manager(home_b)
    try:
        monkeypatch.setenv("HERMES_HOME", str(home_a))
        mgr_a._register_deferred_platform(man_a)
        assert platform_registry.get(platform) is None

        monkeypatch.setenv("HERMES_HOME", str(home_b))
        mgr_b._register_deferred_platform(man_b)
        assert platform_registry.get(platform) is None
        gate_b.set()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if not any(
                t.is_alive() and getattr(t, "_hermes_scope_key", None) == mgr_b.scope_key
                for t in _load_workers(platform)
            ):
                break
            time.sleep(0.02)

        # Profile A's abandoned worker is still alive, yet Profile B must recover immediately.
        assert any(
            t.is_alive() and getattr(t, "_hermes_scope_key", None) == mgr_a.scope_key
            for t in _load_workers(platform)
        )
        recovered = platform_registry.get(platform)
        assert isinstance(recovered, PlatformEntry) and recovered.name == platform
        assert probe_b.loads == 2
    finally:
        gate_a.set()
        gate_b.set()
        _join_load_workers()
        mgr_a.unload()
        mgr_b.unload()
        platform_registry.unregister(platform, scope=mgr_a.scope_key)
        platform_registry.unregister(platform, scope=mgr_b.scope_key)
        platform_registry.forget_failed_loads(mgr_a.scope_key)
        platform_registry.forget_failed_loads(mgr_b.scope_key)


def test_abandoned_loader_cap_refusal_does_not_burn_auto_rearm_budget(tmp_path, monkeypatch):
    """When all _MAX_ABANDONED_LOADERS slots are occupied, refusing platform y must not consume its
    auto-rearm attempts so the very first lookup after the hung workers exit recovers y."""
    from gateway.platform_registry import PlatformEntry, platform_registry
    from hermes_cli import plugins_loader

    home = tmp_path / "home_slotcap"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "slotcap_y"
    manifest = _write_platform_plugin(
        home,
        platform,
        "def register(ctx):\n"
        f"    ctx.register_platform({platform!r}, 'Y', lambda config: object(), lambda: True)\n",
    )
    stop = threading.Event()
    hung = [
        threading.Thread(target=stop.wait, daemon=True, name=f"plugin-load:cap_dummy_{i}")
        for i in range(plugins_loader._MAX_ABANDONED_LOADERS)
    ]
    manager = _make_manager(home)
    try:
        for t in hung:
            t.start()
        monkeypatch.setattr(plugins_loader, "_ABANDONED_LOADERS", list(hung))
        manager._register_deferred_platform(manifest)
        for _ in range(3):
            assert platform_registry.get(platform) is None
        assert manager._platform_auto_rearm.get(f"{platform}-platform", (0, 0.0))[0] == 0

        stop.set()
        _join_threads(hung, 2.0)
        entry = platform_registry.get(platform)
        assert isinstance(entry, PlatformEntry) and entry.name == platform
    finally:
        stop.set()
        _join_threads(hung, 2.0)
        _cleanup_manager(manager, platform)


def test_targeted_unload_drops_platform_rearmer_from_registry(tmp_path, monkeypatch):
    """Targeted unload of a failed platform plugin must drop its rearmer closure from platform_registry."""
    from gateway.platform_registry import platform_registry

    home = tmp_path / "home_drop_rearmer"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "drop_rearmer_plat"
    probe_name, probe = _install_probe(
        monkeypatch, platform, started=threading.Event(), gate=threading.Event()
    )
    manifest = _write_platform_plugin(home, platform, _always_blocking_source(probe_name))
    manager = _make_manager(home)
    try:
        manager._register_deferred_platform(manifest)
        assert platform_registry.get(platform) is None
        assert (manager.scope_key, platform) in platform_registry._rearmers

        probe.gate.set()
        _wait_workers_exit(platform)
        assert manager.unload(manifest) is True
        assert (manager.scope_key, platform) not in platform_registry._rearmers
        assert (manager.scope_key, platform) not in platform_registry._failed_loads
    finally:
        probe.gate.set()
        _cleanup_manager(manager, platform)


@pytest.mark.parametrize("succeed", [True, False])
def test_targeted_unload_between_loader_check_and_phase1_leaves_nothing_live(
    tmp_path, monkeypatch, succeed
):
    """If targeted unload starts after _loader's cancelled check but before Phase 1 records ctx as
    in flight (and is busy disposing an earlier handle), the deferred load must not publish a live
    platform, active handles, or a stale _plugins record whether it succeeds or fails."""
    from gateway.platform_registry import platform_registry

    home = tmp_path / f"home_unload_vs_{succeed}"
    _write_home(home, timeout=1.5)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = f"unloadvs_{int(succeed)}"
    body = (
        "def register(ctx):\n"
        f"    ctx.register_platform({platform!r}, 'U', lambda config: object(), lambda: True)\n"
        if succeed
        else "def register(ctx):\n    raise RuntimeError('boom')\n"
    )
    manifest = _write_platform_plugin(home, platform, body)
    manager = _make_manager(home)
    disposing = threading.Event()
    loaded_done = threading.Event()
    passed = threading.Event()

    def slow_release() -> None:
        disposing.set()
        loaded_done.wait(3.0)

    orig_load = manager._load_plugin_scoped

    def paused_load(*args, **kwargs):
        passed.set()
        disposing.wait(2.0)
        try:
            return orig_load(*args, **kwargs)
        finally:
            loaded_done.set()

    t_load = threading.Thread(target=lambda: platform_registry.get(platform), daemon=True)
    t_unload = threading.Thread(target=lambda: manager.unload(f"{platform}-platform"), daemon=True)
    try:
        manager._register_deferred_platform(manifest)
        manager._track_registration(manifest, "callback", "slow", slow_release)
        monkeypatch.setattr(manager, "_load_plugin_scoped", paused_load)
        t_load.start()
        assert passed.wait(2.0)
        t_unload.start()
        t_load.join(5.0)
        t_unload.join(5.0)
        assert not t_load.is_alive() and not t_unload.is_alive()
        assert disposing.is_set(), "overlap with targeted unload dispose was not forced"
        assert f"{platform}-platform" not in manager._plugins
        assert platform_registry.get(platform) is None
        active_handles = [
            r.kind for r in manager._ownership_ledger.get(f"{platform}-platform", ()) if r.active
        ]
        assert active_handles == []
    finally:
        disposing.set()
        loaded_done.set()
        t_load.join(2.0)
        t_unload.join(2.0)
        if not t_load.is_alive() and not t_unload.is_alive():
            _cleanup_manager(manager, platform)


def test_contended_discovery_lock_skips_auto_rearm_without_blocking(tmp_path, monkeypatch):
    """When another thread holds _discovery_lock, failed-platform lookups (timed-out or ImportError)
    and all_entries() must return immediately without blocking or burning retry budget, then recover
    on the next lookup once the lock is released."""
    from gateway.platform_registry import platform_registry

    home = tmp_path / "home_contended_rearm"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    slow = "contended_slow"
    broken = "contended_broken"
    probe_name, probe = _install_probe(
        monkeypatch, slow, started=threading.Event(), gate=threading.Event()
    )
    slow_manifest = _write_platform_plugin(
        home, slow, _blocking_then_register_source(probe_name, slow)
    )
    broken_manifest = _write_platform_plugin(
        home, broken, "raise ImportError('missing optional sdk')\n"
    )
    manager = _make_manager(home)
    lock_held = threading.Event()
    release_lock = threading.Event()

    def _hold_lock() -> None:
        with manager._discovery_lock:
            lock_held.set()
            release_lock.wait(2.0)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    try:
        manager._register_deferred_platform(slow_manifest)
        manager._register_deferred_platform(broken_manifest)
        assert platform_registry.get(slow) is None
        assert platform_registry.get(broken) is None
        probe.gate.set()
        _wait_workers_exit(slow)

        holder.start()
        assert lock_held.wait(2.0)

        for label, call in (
            ("get_timeout", lambda: platform_registry.get(slow)),
            ("get_import_error", lambda: platform_registry.get(broken)),
            ("all_entries", platform_registry.all_entries),
        ):
            t0 = time.monotonic()
            result = call()
            elapsed = time.monotonic() - t0
            assert elapsed < 0.2, f"{label} blocked on contended _discovery_lock ({elapsed:.3f}s)"
            if label != "all_entries":
                assert result is None
            else:
                assert all(e.name != slow for e in result)

        assert holder.is_alive()
        assert probe.loads == 1
        assert getattr(manager, "_platform_auto_rearm", {}).get(f"{slow}-platform") is None

        release_lock.set()
        holder.join(2.0)
        assert not holder.is_alive()

        recovered = platform_registry.get(slow)
        assert recovered is not None
        assert recovered.name == slow
        assert probe.loads == 2
    finally:
        probe.gate.set()
        release_lock.set()
        holder.join(2.0)
        _cleanup_manager(manager, slow, broken)


def test_discovery_lock_holder_skips_auto_rearm_instead_of_loading_under_lock(
    tmp_path, monkeypatch
):
    """A thread that already holds _discovery_lock (e.g., settled_plugin_registrations()) must not
    auto-rearm and load a timed-out platform under its outer lock hold; the next lookup after
    releasing _discovery_lock recovers."""
    from gateway.platform_registry import platform_registry

    home = tmp_path / "home_holder_rearm"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "holder_rearm_plat"
    probe_name, probe = _install_probe(
        monkeypatch, platform, started=threading.Event(), gate=threading.Event()
    )
    manifest = _write_platform_plugin(
        home, platform, _blocking_then_register_source(probe_name, platform)
    )
    manager = _make_manager(home)
    try:
        manager._register_deferred_platform(manifest)
        assert platform_registry.get(platform) is None
        probe.gate.set()
        _wait_workers_exit(platform)
        assert probe.loads == 1

        with manager._discovery_lock:
            assert platform_registry.get(platform) is None
            assert all(e.name != platform for e in platform_registry.all_entries())
            assert probe.loads == 1
            assert getattr(manager, "_platform_auto_rearm", {}).get(f"{platform}-platform") is None

        recovered = platform_registry.get(platform)
        assert recovered is not None
        assert recovered.name == platform
        assert probe.loads == 2
    finally:
        probe.gate.set()
        _cleanup_manager(manager, platform)


def test_discovery_lock_holder_skips_already_rearmed_platform_for_off_lock_caller(
    tmp_path, monkeypatch
):
    """If thread B auto-rearms a timed-out platform and thread A (holding _discovery_lock) calls
    get() or configured_load() before B enters _resolve, A must skip the auto-rearmed loader in
    0.0s (leaving it pending and reporting unresolved on configured_load) and B must load it once
    with only 1 retry spent."""
    from gateway.platform_registry import platform_registry

    home = tmp_path / "home_rearm_then_holder"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform = "rearm_holder_plat"
    probe_name, probe = _install_probe(
        monkeypatch, platform, started=threading.Event(), gate=threading.Event()
    )
    manifest = _write_platform_plugin(
        home, platform, _blocking_then_register_source(probe_name, platform)
    )
    manager = _make_manager(home)
    rearmed = threading.Event()
    holder_done = threading.Event()
    b_result: dict[str, object] = {}

    orig_rearm = getattr(manager, "_rearm_timed_out_platform", None)
    tb = threading.Thread(
        target=lambda: b_result.__setitem__("entry", platform_registry.get(platform)),
        name="rearm-caller-B",
        daemon=True,
    )
    try:
        manager._register_deferred_platform(manifest)
        assert platform_registry.get(platform) is None
        probe.gate.set()
        _wait_workers_exit(platform)
        assert probe.loads == 1

        rearm_successes = 0
        if orig_rearm is not None:
            def _paused_rearm(name: str) -> bool:
                nonlocal rearm_successes
                ok = orig_rearm(name)
                if ok:
                    rearm_successes += 1
                    if threading.current_thread() is tb:
                        rearmed.set()
                        holder_done.wait(3.0)
                return ok

            monkeypatch.setattr(manager, "_rearm_timed_out_platform", _paused_rearm)
            for key in list(platform_registry._rearmers):
                if key == (manager.scope_key, platform):
                    platform_registry._rearmers[key] = lambda: _paused_rearm(platform)

        tb.start()
        if orig_rearm is not None:
            assert rearmed.wait(2.0), "thread B did not pause after auto-rearm"

        with manager._discovery_lock:
            t0 = time.monotonic()
            assert platform_registry.get(platform) is None
            entries, failed = platform_registry.configured_load(lambda n: n == platform)
            elapsed = time.monotonic() - t0
            assert elapsed < 0.2, f"holder blocked while skipping re-armed platform ({elapsed:.3f}s)"
            assert all(e.name != platform for e in entries)
            assert failed is True
            assert probe.loads == 1
            if orig_rearm is not None:
                assert manager._platform_auto_rearm.get(f"{platform}-platform", (0, 0.0))[0] == 1

        holder_done.set()
        tb.join(3.0)
        assert not tb.is_alive()
        assert b_result.get("entry") is not None
        assert probe.loads == 2
        assert rearm_successes == 1
        assert getattr(manager, "_platform_auto_rearm", {}).get(f"{platform}-platform") is None
    finally:
        probe.gate.set()
        holder_done.set()
        tb.join(2.0)
        _cleanup_manager(manager, platform)


def test_all_entries_recovers_two_timed_out_platforms_without_holder_loading_second(
    tmp_path, monkeypatch
):
    """When two platforms timed out and exited, all_entries() re-arms and loads them one at a time
    so a _discovery_lock holder calling get() on the second while the first is retrying returns
    None immediately, and the single all_entries() call still recovers both platforms."""
    from gateway.platform_registry import platform_registry

    home = tmp_path / "home_two_failed_holder"
    _write_home(home, timeout=0.25)
    monkeypatch.setenv("HERMES_HOME", str(home))
    plat_a = "twofail_a"
    plat_b = "twofail_b"
    probe_a_name, probe_a = _install_probe(
        monkeypatch,
        plat_a,
        started=threading.Event(),
        gate=threading.Event(),
        second_started=threading.Event(),
        second_gate=threading.Event(),
    )
    probe_b_name, probe_b = _install_probe(
        monkeypatch, plat_b, started=threading.Event(), gate=threading.Event()
    )
    src_a = (
        f"import {probe_a_name} as probe\n\n"
        "def register(ctx):\n"
        "    probe.loads += 1\n"
        "    if probe.loads == 1:\n"
        "        probe.started.set()\n"
        "        probe.gate.wait(5)\n"
        "        return\n"
        "    probe.second_started.set()\n"
        "    probe.second_gate.wait(5)\n"
        "    ctx.register_platform(\n"
        f"        {plat_a!r}, 'A', lambda config: object(), lambda: True,\n"
        "    )\n"
    )
    man_a = _write_platform_plugin(home, plat_a, src_a)
    man_b = _write_platform_plugin(home, plat_b, _blocking_then_register_source(probe_b_name, plat_b))
    manager = _make_manager(home)
    b_entries: dict[str, list[str]] = {}
    tb = threading.Thread(
        target=lambda: b_entries.__setitem__("names", [e.name for e in platform_registry.all_entries()]),
        daemon=True,
    )
    try:
        manager._register_deferred_platform(man_a)
        manager._register_deferred_platform(man_b)
        assert platform_registry.get(plat_a) is None
        assert platform_registry.get(plat_b) is None
        probe_a.gate.set()
        probe_b.gate.set()
        _wait_workers_exit(plat_a)
        _wait_workers_exit(plat_b)
        assert probe_a.loads == 1 and probe_b.loads == 1

        rearm_counts: dict[str, int] = {plat_a: 0, plat_b: 0}
        orig_rearm = getattr(manager, "_rearm_timed_out_platform", None)
        if orig_rearm is not None:
            def _counted_rearm(name: str) -> bool:
                ok = orig_rearm(name)
                if ok and name in rearm_counts:
                    rearm_counts[name] += 1
                return ok

            monkeypatch.setattr(manager, "_rearm_timed_out_platform", _counted_rearm)
            for plat in (plat_a, plat_b):
                key = (manager.scope_key, plat)
                if key in platform_registry._rearmers:
                    platform_registry._rearmers[key] = lambda p=plat: _counted_rearm(p)

        tb.start()
        if orig_rearm is not None:
            assert probe_a.second_started.wait(2.0), "all_entries() did not start retrying first platform"

        with manager._discovery_lock:
            t0 = time.monotonic()
            assert platform_registry.get(plat_b) is None
            elapsed = time.monotonic() - t0
            assert elapsed < 0.2, f"holder ran second platform load under lock ({elapsed:.3f}s)"
            assert probe_b.loads == 1
            if orig_rearm is not None:
                assert rearm_counts[plat_a] == 1 and rearm_counts[plat_b] == 0

        probe_a.second_gate.set()
        tb.join(5.0)
        assert not tb.is_alive()
        names = set(b_entries.get("names", []))
        assert plat_a in names and plat_b in names
        assert probe_a.loads == 2 and probe_b.loads == 2
        assert rearm_counts == {plat_a: 1, plat_b: 1}
    finally:
        probe_a.gate.set()
        probe_a.second_gate.set()
        probe_b.gate.set()
        tb.join(2.0)
        _cleanup_manager(manager, plat_a, plat_b)



