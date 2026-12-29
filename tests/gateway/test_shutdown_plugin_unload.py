"""Gateway shutdown must finalize loaded plugins and stop plugin host processes.

``_exit_after_graceful_shutdown()`` ends with ``os._exit()`` (bypassing ``atexit``), so plugins
that register cleanup via ``ctx.on_unload()`` or run inside a ``PluginHost`` child process never
got graceful teardown on ``hermes gateway stop`` / ``hermes gateway restart``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.run_shutdown import GatewayShutdownMixin
import hermes_cli.plugins as plugins_mod
from tests.gateway.restart_test_helpers import make_restart_runner


@pytest.mark.asyncio
async def test_gateway_shutdown_runs_plugin_on_unload_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real plugin loaded via discovery has ctx.on_unload fired off-loop during gateway teardown."""
    home = tmp_path / "profile-home"
    plugin_dir = home / "plugins" / "shutdown-probe"
    plugin_dir.mkdir(parents=True)
    marker = tmp_path / "unloaded.txt"
    (plugin_dir / "plugin.yaml").write_text("name: shutdown-probe\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "import os, threading\n"
        "from pathlib import Path\n\n"
        "def register(ctx):\n"
        "    ctx.on_unload(lambda: Path("
        f"{str(marker)!r}"
        ").write_text(f\"{os.environ.get('HERMES_HOME', '')}\\n{threading.get_ident()}\", encoding='utf-8'))\n",
        encoding="utf-8",
    )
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
            AsyncMock(return_value=[]),
        )
        monkeypatch.setattr("agent.auxiliary_client.shutdown_cached_clients", lambda: None)

        ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
        ctx.started_at = time.monotonic()
        loop_thread_id = threading.get_ident()
        await runner._stop_release_runtime_state(ctx)

        assert marker.exists(), "ctx.on_unload callback did not run during gateway shutdown"
        recorded_home, recorded_tid = marker.read_text(encoding="utf-8").splitlines()
        assert Path(recorded_home).resolve() == home.resolve()
        assert int(recorded_tid) != loop_thread_id, (
            "plugin shutdown ran on the event-loop thread; must run off-loop"
        )
    finally:
        plugins_mod._reset_plugin_managers_for_tests()


@pytest.mark.asyncio
async def test_ashutdown_all_plugins_finalizes_all_managers_and_isolates_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One failing manager must not prevent remaining managers from finalizing."""
    finalized: list[str] = []
    mgr_a = SimpleNamespace(
        scope_key="profile-a",
        finalize=MagicMock(side_effect=RuntimeError("boom")),
    )
    mgr_b = SimpleNamespace(
        scope_key="profile-b",
        finalize=lambda: finalized.append("profile-b"),
    )
    monkeypatch.setattr(plugins_mod, "_known_plugin_managers", lambda: [mgr_a, mgr_b])

    await plugins_mod.ashutdown_all_plugins()

    assert finalized == ["profile-b"]


@pytest.mark.asyncio
async def test_ashutdown_all_plugins_bounds_wedged_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocking finalize/on_unload must not wedge gateway shutdown past the timeout."""
    started = threading.Event()
    release = threading.Event()

    def _wedged_finalize() -> None:
        started.set()
        release.wait(timeout=5.0)

    mgr = SimpleNamespace(scope_key="wedged-profile", finalize=_wedged_finalize)
    monkeypatch.setattr(plugins_mod, "_known_plugin_managers", lambda: [mgr])

    try:
        await asyncio.wait_for(plugins_mod.ashutdown_all_plugins(timeout=0.05), timeout=2.0)
        assert started.is_set()
    finally:
        release.set()
