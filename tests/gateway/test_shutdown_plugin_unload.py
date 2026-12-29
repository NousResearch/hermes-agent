"""Gateway shutdown must unload loaded plugins and stop plugin host processes.

``_exit_after_graceful_shutdown()`` ends with ``os._exit()`` (bypassing ``atexit``), so plugins
that register cleanup via ``ctx.on_unload()`` or run inside a ``PluginHost`` child process never
got graceful teardown on ``hermes gateway stop`` / ``hermes gateway restart``.

These tests pin the invariants:
- ``GatewayRunner._stop_release_runtime_state()`` runs ``ctx.on_unload`` callbacks off the event
  loop under the owning profile's home scope.
- ``shutdown_all_plugins()`` tears down every cached profile manager and live ``PluginHost``,
  isolating failures per manager.
- ``ashutdown_all_plugins()`` bounds a wedged callback with a timeout so shutdown cannot hang.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.run_shutdown import GatewayShutdownMixin
import hermes_cli.plugins as plugins_mod
from tests.gateway.restart_test_helpers import make_restart_runner


def _make_ctx() -> GatewayShutdownMixin._StopContext:
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    ctx.started_at = time.monotonic()
    return ctx


def _write_test_plugin(plugins_dir: Path, name: str, marker: Path, thread_file: Path) -> None:
    plugin_dir = plugins_dir / name
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.yaml").write_text(f"name: {name}\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "import os\n"
        "import threading\n"
        "from pathlib import Path\n\n"
        "def register(ctx):\n"
        f"    marker = Path({str(marker)!r})\n"
        f"    thread_file = Path({str(thread_file)!r})\n"
        "    def _cleanup():\n"
        "        marker.write_text(os.environ.get('HERMES_HOME', ''), encoding='utf-8')\n"
        "        thread_file.write_text(str(threading.get_ident()), encoding='utf-8')\n"
        "    ctx.on_unload(_cleanup)\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_gateway_shutdown_runs_plugin_on_unload_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real plugin loaded via discovery has ctx.on_unload fired off-loop during gateway teardown."""
    home = tmp_path / "profile-home"
    plugins_dir = home / "plugins"
    marker = tmp_path / "unloaded_home.txt"
    thread_file = tmp_path / "unloaded_thread.txt"
    _write_test_plugin(plugins_dir, "shutdown-probe", marker, thread_file)
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - shutdown-probe\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(home))
    plugins_mod._reset_plugin_managers_for_tests()
    try:
        manager = plugins_mod.get_plugin_manager()
        plugins_mod.discover_plugins()
        assert any(
            loaded.manifest.name == "shutdown-probe" and loaded.enabled
            for loaded in manager._plugins.values()
        )

        runner, _adapter = make_restart_runner()
        monkeypatch.setattr(
            GatewayShutdownMixin,
            "_stop_kill_tool_subprocesses_off_loop",
            staticmethod(lambda _phase: _noop_coro()),
        )
        monkeypatch.setattr("agent.auxiliary_client.shutdown_cached_clients", lambda: None)

        loop_thread_id = threading.get_ident()
        await runner._stop_release_runtime_state(_make_ctx())

        assert marker.exists(), "ctx.on_unload callback did not run during gateway shutdown"
        assert Path(marker.read_text(encoding="utf-8")).resolve() == home.resolve()
        assert int(thread_file.read_text(encoding="utf-8")) != loop_thread_id, (
            "plugin shutdown ran on the event-loop thread; must run off-loop"
        )
    finally:
        plugins_mod._reset_plugin_managers_for_tests()


async def _noop_coro() -> list:
    return []


def test_shutdown_all_plugins_unloads_all_managers_stops_hosts_and_isolates_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One failing manager must not prevent remaining managers or live plugin hosts from stopping."""
    events: list[str] = []

    host_a = MagicMock()
    host_a.pid = 4242
    host_a.shutdown.side_effect = lambda: events.append("host_a.shutdown")

    mgr_a = SimpleNamespace(
        scope_key="profile-a",
        _plugin_host_instance=host_a,
        unload=MagicMock(side_effect=RuntimeError("boom")),
    )

    host_b = MagicMock()
    host_b.pid = 4343
    host_b.shutdown.side_effect = lambda: events.append("host_b.shutdown")

    def _unload_b() -> bool:
        events.append("mgr_b.unload")
        return True

    mgr_b = SimpleNamespace(
        scope_key="profile-b",
        _plugin_host_instance=host_b,
        unload=_unload_b,
    )

    mgr_idle = SimpleNamespace(
        scope_key="profile-idle",
        _plugin_host_instance=None,
        unload=lambda: False,
    )

    monkeypatch.setattr(plugins_mod, "_known_plugin_managers", lambda: [mgr_a, mgr_b, mgr_idle])

    count = plugins_mod.shutdown_all_plugins()

    assert count == 2
    assert events == ["host_a.shutdown", "mgr_b.unload", "host_b.shutdown"]


@pytest.mark.asyncio
async def test_ashutdown_all_plugins_bounds_wedged_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocking on_unload callback must not wedge gateway shutdown past the timeout."""
    started = threading.Event()
    release = threading.Event()

    def _wedged_unload() -> bool:
        started.set()
        release.wait(timeout=5.0)
        return True

    mgr = SimpleNamespace(
        scope_key="wedged-profile",
        _plugin_host_instance=None,
        unload=_wedged_unload,
    )
    monkeypatch.setattr(plugins_mod, "_known_plugin_managers", lambda: [mgr])

    try:
        t0 = time.monotonic()
        result = await plugins_mod.ashutdown_all_plugins(timeout=0.05)
        elapsed = time.monotonic() - t0
        assert started.is_set()
        assert result == 0
        assert elapsed < 2.0, f"ashutdown_all_plugins took {elapsed:.2f}s instead of timing out"
    finally:
        release.set()
