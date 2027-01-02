"""Gateway shutdown must finalize loaded plugins and stop plugin host processes.

``_exit_after_graceful_shutdown()`` ends with ``os._exit()`` (bypassing ``atexit``), so plugins
that register cleanup via ``ctx.on_unload()`` or run inside a ``PluginHost`` child process never
got graceful teardown on ``hermes gateway stop`` / ``hermes gateway restart``.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.run_shutdown import GatewayShutdownMixin
import hermes_cli.plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManifest
from hermes_cli.plugins_loader import _plugin_home_scope
from tests.gateway.restart_test_helpers import make_restart_runner


def _make_profile_ctx(tmp_path: Path, name: str) -> tuple[plugins_mod.PluginManager, PluginContext]:
    home = tmp_path / name
    home.mkdir(parents=True, exist_ok=True)
    with _plugin_home_scope(home):
        manager = plugins_mod.get_plugin_manager()
    ctx = PluginContext(PluginManifest(name=name, version="1.0", description="", source="user"), manager)
    return manager, ctx


def _make_stop_ctx() -> GatewayShutdownMixin._StopContext:
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    ctx.started_at = time.monotonic()
    return ctx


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
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: bundled)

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

        ctx = _make_stop_ctx()
        loop_thread_id = threading.get_ident()
        await runner._stop_release_runtime_state(ctx)

        assert ctx.plugin_shutdown_unresolved == 0
        assert marker.exists(), "ctx.on_unload callback did not run during gateway shutdown"
        recorded_home, recorded_tid = marker.read_text(encoding="utf-8").splitlines()
        assert Path(recorded_home).resolve() == home.resolve()
        assert int(recorded_tid) != loop_thread_id, (
            "plugin shutdown ran on the event-loop thread; must run off-loop"
        )
    finally:
        plugins_mod._reset_plugin_managers_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_first", [True, False], ids=["stalled_before_host", "host_before_stalled"])
@pytest.mark.parametrize("stall_callback", [True, False], ids=["stalled", "prompt"])
async def test_gateway_shutdown_isolates_stalled_profile_from_real_hosted_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    slow_first: bool,
    stall_callback: bool,
) -> None:
    """A stalled callback in profile A must not starve profile B's hosted plugin teardown or DB guard."""
    plugins_mod._reset_plugin_managers_for_tests()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "a"))
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: bundled)

    started = threading.Event()
    release = threading.Event()
    parent_b_unloaded = threading.Event()
    a_calls = 0

    def _setup_slow() -> plugins_mod.PluginManager:
        mgr_a, ctx_a = _make_profile_ctx(tmp_path, "a")

        def _slow_cleanup() -> None:
            nonlocal a_calls
            a_calls += 1
            started.set()
            if stall_callback:
                release.wait(timeout=30.0)

        ctx_a.on_unload(_slow_cleanup)
        return mgr_a

    def _setup_hosted() -> tuple[plugins_mod.PluginManager, Path, object]:
        b_home = tmp_path / "b"
        b_home.mkdir(parents=True, exist_ok=True)
        marker = tmp_path / "host-unloaded.txt"
        plug = b_home / "plugins" / "host-probe"
        plug.mkdir(parents=True)
        (plug / "plugin.yaml").write_text("name: host-probe\n", encoding="utf-8")
        (plug / "__init__.py").write_text(
            "from pathlib import Path\n"
            "def register(ctx):\n"
            f"    ctx.on_unload(lambda: Path({str(marker)!r}).write_text('done', encoding='utf-8'))\n",
            encoding="utf-8",
        )
        (b_home / "config.yaml").write_text(
            "plugins:\n  enabled: [host-probe]\n  isolation: host\n", encoding="utf-8"
        )
        with _plugin_home_scope(b_home):
            mgr_b = plugins_mod.get_plugin_manager()
            mgr_b.discover_and_load()
        assert mgr_b._plugins["host-probe"].enabled, mgr_b._plugins["host-probe"].error
        host = mgr_b._plugin_host()
        proc = host._proc
        assert proc is not None and proc.poll() is None
        PluginContext(
            PluginManifest(name="b-marker", version="1.0", description="", source="user"), mgr_b
        ).on_unload(parent_b_unloaded.set)
        return mgr_b, marker, proc

    if slow_first:
        mgr_a = _setup_slow()
        mgr_b, marker, proc = _setup_hosted()
        assert plugins_mod._known_plugin_managers() == [mgr_a, mgr_b]
    else:
        mgr_b, marker, proc = _setup_hosted()
        mgr_a = _setup_slow()
        assert plugins_mod._known_plugin_managers() == [mgr_b, mgr_a]

    runner, _ = make_restart_runner()
    # Clamp total watchdog leash so the real production release phase has a fast ~3s plugin budget
    # (1.5s per profile) while exercising the actual leash clamping code path.
    runner._restart_drain_timeout = 0.0
    monkeypatch.setattr("gateway.run_shutdown._effective_watchdog_leash", lambda _r: 5.0)
    monkeypatch.setattr(
        GatewayShutdownMixin,
        "_stop_kill_tool_subprocesses_off_loop",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr("agent.auxiliary_client.shutdown_cached_clients", lambda: None)

    ctx = _make_stop_ctx()
    try:
        await runner._stop_release_runtime_state(ctx)

        assert started.is_set()
        assert parent_b_unloaded.is_set(), "healthy profile B parent on_unload did not run"
        assert marker.exists(), "healthy profile B hosted plugin on_unload marker was not written"
        assert proc.poll() is not None, "healthy profile B plugin host process was not reaped"

        if stall_callback:
            assert ctx.plugin_shutdown_unresolved >= 1
            # Re-invoking shutdown while A is still stuck must not start a duplicate unload on A.
            second = await plugins_mod.ashutdown_all_plugins(timeout=0.05)
            assert a_calls == 1
            assert mgr_a.scope_key in second.timed_out

            # Unresolved plugin teardown must prevent destructive SessionDB close.
            from gateway.run import GatewayRunner

            fake_db = SimpleNamespace(close=MagicMock())
            runner._session_db = fake_db
            runner.session_store = SimpleNamespace(_db=None)
            monkeypatch.setattr(GatewayRunner, "_shutdown_executor", lambda _self, drain_timeout=0.0: 0)
            monkeypatch.setattr(runner, "_active_cron_job_count", lambda: 0)
            monkeypatch.setattr(runner, "_active_api_worker_count", lambda: 0)
            monkeypatch.setattr(
                GatewayRunner, "_delegation_ledger_ops_live", staticmethod(lambda _b: 0)
            )
            runner._stop_quiesce_and_close_session_dbs(0.0, ctx)
            fake_db.close.assert_not_called()
        else:
            assert ctx.plugin_shutdown_unresolved == 0
    finally:
        release.set()
        if proc.poll() is None:
            mgr_b._plugin_host().shutdown()
        plugins_mod._reset_plugin_managers_for_tests()


@pytest.mark.asyncio
async def test_ashutdown_all_plugins_finalizes_all_managers_and_isolates_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One failing manager must not prevent its host or remaining managers from finalizing."""
    events: list[str] = []
    host_a = MagicMock()
    host_a.pid = 4242
    host_a.shutdown.side_effect = lambda: events.append("host_a.shutdown")

    mgr_a = SimpleNamespace(
        scope_key="profile-a",
        _plugin_host_instance=host_a,
        finalize=MagicMock(side_effect=RuntimeError("boom")),
    )
    mgr_b = SimpleNamespace(
        scope_key="profile-b",
        _plugin_host_instance=None,
        finalize=lambda: events.append("profile-b.finalize"),
    )
    monkeypatch.setattr(plugins_mod, "_known_plugin_managers", lambda: [mgr_a, mgr_b])

    result = await plugins_mod.ashutdown_all_plugins(timeout=2.0)

    assert result.failed == ("profile-a",)
    assert result.settled == ("profile-b",)
    assert result.unresolved_count == 0
    assert events == ["host_a.shutdown", "profile-b.finalize"]


@pytest.mark.parametrize("mode", ["same-loop", "worker-normal", "worker-debug", "reload-off-loop"])
def test_supervised_task_settles_without_thread_error(
    tmp_path: Path, mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    """ctx.spawn_task cancels thread-safely on off-loop unload/shutdown, including asyncio debug mode."""
    plugins_mod._reset_plugin_managers_for_tests()
    manager, ctx = _make_profile_ctx(tmp_path, f"task-{mode}")
    loop = asyncio.new_event_loop()
    loop.set_debug(mode == "worker-debug")
    task: asyncio.Task[object] | None = None
    cancelled: list[str] = []

    async def _scenario() -> tuple[bool, list[str], int, int]:
        nonlocal task
        blocker = asyncio.Event()

        async def _parked() -> None:
            try:
                await blocker.wait()
            except asyncio.CancelledError:
                cancelled.append("settled")
                raise

        task = ctx.spawn_task(_parked(), name="review-parked")
        await asyncio.sleep(0)

        unresolved = 0
        if mode == "same-loop":
            manager.finalize()
            await asyncio.wait([task], timeout=2.0)
        elif mode == "reload-off-loop":
            await asyncio.to_thread(manager.unload)
            await asyncio.wait([task], timeout=2.0)
        else:
            res = await plugins_mod.ashutdown_all_plugins(timeout=2.0)
            unresolved = res.unresolved_count
        return task.done(), cancelled[:], len(manager._registration_order), unresolved

    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            done, markers, remaining_regs, unresolved = loop.run_until_complete(_scenario())
    finally:
        if task is not None and not task.done():
            loop.set_debug(False)
            task.get_coro().close()
            task._log_destroy_pending = False
        loop.close()
        plugins_mod._reset_plugin_managers_for_tests()

    assert (done, markers, remaining_regs, unresolved) == (True, ["settled"], 0, 0)
    assert "Non-thread-safe" not in caplog.text


@pytest.mark.asyncio
async def test_supervised_task_on_foreign_loop_settles_on_shutdown(tmp_path: Path) -> None:
    """A supervised task owned by a second running event loop is marshalled and settled on shutdown."""
    plugins_mod._reset_plugin_managers_for_tests()
    _manager, ctx = _make_profile_ctx(tmp_path, "foreign-loop-profile")
    other_loop = asyncio.new_event_loop()
    other_loop.set_debug(True)
    ready = threading.Event()
    settled_marker = threading.Event()
    task_holder: list[asyncio.Task[object]] = []

    def _run_other_loop() -> None:
        asyncio.set_event_loop(other_loop)

        async def _spawn() -> None:
            blocker = asyncio.Event()

            async def _parked() -> None:
                try:
                    await blocker.wait()
                except asyncio.CancelledError:
                    settled_marker.set()
                    raise

            task_holder.append(ctx.spawn_task(_parked(), name="foreign-parked"))
            await asyncio.sleep(0)
            ready.set()

        other_loop.create_task(_spawn())
        other_loop.run_forever()

    thread = threading.Thread(target=_run_other_loop, daemon=True)
    thread.start()
    try:
        assert await asyncio.to_thread(ready.wait, 5.0)
        result = await plugins_mod.ashutdown_all_plugins(timeout=2.0)
        assert result.unresolved_count == 0
        assert settled_marker.is_set()
        assert task_holder[0].done()
    finally:
        other_loop.call_soon_threadsafe(other_loop.stop)
        await asyncio.to_thread(thread.join, 5.0)
        other_loop.close()
        plugins_mod._reset_plugin_managers_for_tests()


@pytest.mark.asyncio
async def test_unsettled_supervised_task_remains_visible_on_timeout(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A task that ignores cancellation beyond the budget is reported as unresolved."""
    plugins_mod._reset_plugin_managers_for_tests()
    _manager, ctx = _make_profile_ctx(tmp_path, "stubborn-task-profile")
    release = asyncio.Event()
    entered = asyncio.Event()

    async def _stubborn() -> None:
        entered.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue

    task = ctx.spawn_task(_stubborn(), name="stubborn-task")
    await entered.wait()
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            result = await plugins_mod.ashutdown_all_plugins(timeout=0.05)
        assert result.unresolved_tasks == 1
        assert result.unresolved_count == 1
        assert not task.done()
        assert "did not settle" in caplog.text
    finally:
        release.set()
        await asyncio.wait([task], timeout=2.0)
        plugins_mod._reset_plugin_managers_for_tests()


@pytest.mark.asyncio
async def test_supervised_task_async_cleanup_is_not_double_cancelled_same_loop(
    tmp_path: Path,
) -> None:
    """Settlement must wait for an already-requested cancellation instead of issuing a second one."""
    plugins_mod._reset_plugin_managers_for_tests()
    _manager, ctx = _make_profile_ctx(tmp_path, "f3-same-loop")
    entered_cleanup = threading.Event()
    cleanup_marker = tmp_path / "same-loop-cleanup.txt"
    cancel_errors = 0

    # Registered before spawn_task so reverse-order teardown cancels the task first, then waits
    # until the task is actually suspended inside its async cancellation handler.
    ctx.on_unload(lambda: entered_cleanup.wait(timeout=2.0))

    loop = asyncio.get_running_loop()
    parked_evt = asyncio.Event()
    cleanup_gate = asyncio.Event()

    async def _worker() -> None:
        nonlocal cancel_errors
        try:
            await parked_evt.wait()
        except asyncio.CancelledError:
            cancel_errors += 1
            entered_cleanup.set()
            loop.call_later(0.05, cleanup_gate.set)
            try:
                await cleanup_gate.wait()
                cleanup_marker.write_text("flushed", encoding="utf-8")
            except asyncio.CancelledError:
                cancel_errors += 1
                raise
            raise

    task = ctx.spawn_task(_worker(), name="f3-same-loop-task")
    await asyncio.sleep(0)
    try:
        result = await plugins_mod.ashutdown_all_plugins(timeout=2.0)
        assert result.unresolved_count == 0
        assert task.done()
        assert cancel_errors == 1, f"expected a single CancelledError, saw {cancel_errors}"
        assert cleanup_marker.exists() and cleanup_marker.read_text(encoding="utf-8") == "flushed"
    finally:
        cleanup_gate.set()
        if not task.done():
            task.cancel()
            await asyncio.wait([task], timeout=2.0)
        plugins_mod._reset_plugin_managers_for_tests()


@pytest.mark.asyncio
async def test_supervised_task_async_cleanup_is_not_double_cancelled_foreign_loop(
    tmp_path: Path,
) -> None:
    """Foreign-loop settlement must watch without issuing a second cancel into running cleanup."""
    plugins_mod._reset_plugin_managers_for_tests()
    _manager, ctx = _make_profile_ctx(tmp_path, "f3-foreign-loop")
    entered_cleanup = threading.Event()
    cleanup_marker = tmp_path / "foreign-loop-cleanup.txt"
    ready = threading.Event()
    cancel_errors = 0
    task_holder: list[asyncio.Task[object]] = []

    ctx.on_unload(lambda: entered_cleanup.wait(timeout=2.0))

    other_loop = asyncio.new_event_loop()
    other_loop.set_debug(True)

    def _run_other() -> None:
        asyncio.set_event_loop(other_loop)

        async def _spawn() -> None:
            parked_evt = asyncio.Event()
            cleanup_gate = asyncio.Event()

            async def _worker() -> None:
                nonlocal cancel_errors
                try:
                    await parked_evt.wait()
                except asyncio.CancelledError:
                    cancel_errors += 1
                    entered_cleanup.set()
                    other_loop.call_later(0.05, cleanup_gate.set)
                    try:
                        await cleanup_gate.wait()
                        cleanup_marker.write_text("flushed", encoding="utf-8")
                    except asyncio.CancelledError:
                        cancel_errors += 1
                        raise
                    raise

            task_holder.append(ctx.spawn_task(_worker(), name="f3-foreign-task"))
            await asyncio.sleep(0)
            ready.set()

        other_loop.create_task(_spawn())
        other_loop.run_forever()

    thread = threading.Thread(target=_run_other, daemon=True)
    thread.start()
    try:
        assert await asyncio.to_thread(ready.wait, 5.0)
        result = await plugins_mod.ashutdown_all_plugins(timeout=2.0)
        assert result.unresolved_count == 0
        assert task_holder[0].done()
        assert cancel_errors == 1, f"expected a single CancelledError, saw {cancel_errors}"
        assert cleanup_marker.exists() and cleanup_marker.read_text(encoding="utf-8") == "flushed"
    finally:
        other_loop.call_soon_threadsafe(other_loop.stop)
        await asyncio.to_thread(thread.join, 5.0)
        other_loop.close()
        plugins_mod._reset_plugin_managers_for_tests()


def test_queued_executor_timeout_releases_ticket_so_retry_succeeds(tmp_path: Path) -> None:
    """Timeout before executor admission must abandon the ticket so a later shutdown can run."""
    plugins_mod._reset_plugin_managers_for_tests()
    manager, ctx = _make_profile_ctx(tmp_path, "f4-queue-timeout")
    calls = 0

    def _cleanup() -> None:
        nonlocal calls
        calls += 1

    ctx.on_unload(_cleanup)

    loop = asyncio.new_event_loop()
    pool = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(pool)
    occupier_started = threading.Event()
    release_occupier = threading.Event()

    def _occupy_sole_worker() -> None:
        occupier_started.set()
        release_occupier.wait(timeout=5.0)

    async def _scenario() -> tuple[plugins_mod.PluginShutdownResult, plugins_mod.PluginShutdownResult]:
        occupier_fut = loop.run_in_executor(None, _occupy_sole_worker)
        while not occupier_started.is_set():
            await asyncio.sleep(0)

        first = await plugins_mod.ashutdown_all_plugins(timeout=0.06)
        assert calls == 0
        assert manager.scope_key in first.timed_out
        assert id(manager) not in plugins_mod._finalizing_tickets

        release_occupier.set()
        await occupier_fut

        second = await plugins_mod.ashutdown_all_plugins(timeout=2.0)
        return first, second

    try:
        first, second = loop.run_until_complete(_scenario())
        assert first.unresolved_count == 1
        assert calls == 1
        assert manager.scope_key in second.settled
        assert second.unresolved_count == 0
        assert id(manager) not in plugins_mod._finalizing_tickets
    finally:
        release_occupier.set()
        pool.shutdown(wait=True)
        loop.close()
        plugins_mod._reset_plugin_managers_for_tests()


def test_executor_submission_rejection_releases_ticket_so_retry_succeeds(tmp_path: Path) -> None:
    """Executor rejection before admission must abandon the ticket so a healthy retry succeeds."""
    plugins_mod._reset_plugin_managers_for_tests()
    manager, ctx = _make_profile_ctx(tmp_path, "f4b-submit-reject")
    calls = 0

    def _cleanup() -> None:
        nonlocal calls
        calls += 1

    ctx.on_unload(_cleanup)

    loop = asyncio.new_event_loop()
    closed_pool = ThreadPoolExecutor(max_workers=1)
    closed_pool.shutdown(wait=True)
    live_pool = ThreadPoolExecutor(max_workers=1)
    try:
        loop.set_default_executor(closed_pool)
        with pytest.raises(RuntimeError):
            loop.run_until_complete(plugins_mod.ashutdown_all_plugins(timeout=1.0))
        assert calls == 0
        assert id(manager) not in plugins_mod._finalizing_tickets

        loop.set_default_executor(live_pool)
        res = loop.run_until_complete(plugins_mod.ashutdown_all_plugins(timeout=2.0))
        assert calls == 1
        assert manager.scope_key in res.settled
        assert res.unresolved_count == 0
        assert id(manager) not in plugins_mod._finalizing_tickets
    finally:
        live_pool.shutdown(wait=True)
        loop.close()
        plugins_mod._reset_plugin_managers_for_tests()


def test_foreign_loop_task_settlement_honors_coordinator_deadline_when_executor_busy(
    tmp_path: Path,
) -> None:
    """Foreign-loop settlement must enforce the coordinator's deadline without waiting on the executor."""
    plugins_mod._reset_plugin_managers_for_tests()
    _manager, ctx = _make_profile_ctx(tmp_path, "f5-foreign-deadline")
    coord_loop = asyncio.new_event_loop()
    other_loop = asyncio.new_event_loop()
    other_loop.set_debug(True)
    pool = ThreadPoolExecutor(max_workers=1)
    coord_loop.set_default_executor(pool)

    ready = threading.Event()
    entered_cleanup = threading.Event()
    release_cleanup = threading.Event()
    release_occupier = threading.Event()
    occupier_futs: list[asyncio.Future[object]] = []
    task_holder: list[asyncio.Task[object]] = []
    cleanup_marker = tmp_path / "f5-cleanup.txt"
    cancel_errors = 0

    def _occupy_pool() -> None:
        release_occupier.wait(timeout=5.0)

    def _after_cancel_occupy_executor() -> None:
        entered_cleanup.wait(timeout=2.0)
        # Queue an occupier onto the sole default-executor worker right as finalize() finishes.
        coord_loop.call_soon_threadsafe(
            lambda: occupier_futs.append(coord_loop.run_in_executor(None, _occupy_pool))
        )

    # Reverse-order teardown cancels the foreign task first, then schedules the executor occupier.
    ctx.on_unload(_after_cancel_occupy_executor)

    def _run_other() -> None:
        asyncio.set_event_loop(other_loop)

        async def _spawn() -> None:
            parked_evt = asyncio.Event()
            cleanup_gate = asyncio.Event()

            def _watch_release() -> None:
                release_cleanup.wait(timeout=5.0)
                if not other_loop.is_closed():
                    other_loop.call_soon_threadsafe(cleanup_gate.set)

            async def _worker() -> None:
                nonlocal cancel_errors
                try:
                    await parked_evt.wait()
                except asyncio.CancelledError:
                    cancel_errors += 1
                    entered_cleanup.set()
                    threading.Thread(target=_watch_release, daemon=True).start()
                    try:
                        await cleanup_gate.wait()
                        cleanup_marker.write_text("flushed", encoding="utf-8")
                    except asyncio.CancelledError:
                        cancel_errors += 1
                        raise
                    raise

            task_holder.append(ctx.spawn_task(_worker(), name="f5-foreign-task"))
            await asyncio.sleep(0)
            ready.set()

        other_loop.create_task(_spawn())
        other_loop.run_forever()

    thread = threading.Thread(target=_run_other, daemon=True)
    thread.start()

    async def _scenario() -> tuple[plugins_mod.PluginShutdownResult, float, bool]:
        t0 = coord_loop.time()
        res = await plugins_mod.ashutdown_all_plugins(timeout=0.15)
        elapsed = coord_loop.time() - t0
        done_at_return = task_holder[0].done()
        return res, elapsed, done_at_return

    try:
        assert ready.wait(timeout=5.0)
        res, elapsed, done_at_return = coord_loop.run_until_complete(_scenario())
        assert elapsed < 0.4, f"foreign settlement overran 150ms budget: {elapsed:.3f}s"
        assert res.unresolved_tasks == 1
        assert res.unresolved_count == 1
        assert not done_at_return

        # Release the foreign task and ensure late notification after timeout is safe and F3 holds.
        release_cleanup.set()
        late_done = threading.Event()
        other_loop.call_soon_threadsafe(
            lambda: (
                late_done.set()
                if task_holder[0].done()
                else task_holder[0].add_done_callback(lambda _t: late_done.set())
            )
        )
        assert late_done.wait(timeout=5.0)
        assert cancel_errors == 1
        assert cleanup_marker.exists() and cleanup_marker.read_text(encoding="utf-8") == "flushed"
    finally:
        release_cleanup.set()
        release_occupier.set()
        if occupier_futs:
            coord_loop.run_until_complete(asyncio.gather(*occupier_futs, return_exceptions=True))
        other_loop.call_soon_threadsafe(other_loop.stop)
        thread.join(timeout=5.0)
        other_loop.close()
        pool.shutdown(wait=True)
        coord_loop.close()
        plugins_mod._reset_plugin_managers_for_tests()


@pytest.mark.asyncio
async def test_rebased_shutdown_settles_owners_and_retained_release_lifecycle_before_db_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Combined-head acceptance: ordinary owners A/B and _on_released lifecycles settle with distinct receipts."""
    from gateway.run import GatewayRunner

    plugins_mod._reset_plugin_managers_for_tests()
    mgr_a, ctx_a = _make_profile_ctx(tmp_path, "owner-a")
    mgr_b, ctx_b = _make_profile_ctx(tmp_path, "owner-b")

    order_a: list[str] = []
    order_b: list[str] = []
    # Mirrors SDK activation ordering: retained-lifecycle _on_released registered before on_unload,
    # so reverse-order teardown runs on_unload first and releases retained resources second.
    ctx_a._on_released(lambda: order_a.append("released"))
    ctx_a.on_unload(lambda: order_a.append("unload"))
    ctx_b._on_released(lambda: order_b.append("released"))
    ctx_b.on_unload(lambda: order_b.append("unload"))

    results: list[plugins_mod.PluginShutdownResult] = []
    real_shutdown = plugins_mod.ashutdown_all_plugins

    async def _capture_shutdown(*args: object, **kwargs: object) -> plugins_mod.PluginShutdownResult:
        res = await real_shutdown(*args, **kwargs)
        results.append(res)
        return res

    runner, _adapter = make_restart_runner()
    monkeypatch.setattr(plugins_mod, "ashutdown_all_plugins", _capture_shutdown)
    monkeypatch.setattr(
        GatewayShutdownMixin,
        "_stop_kill_tool_subprocesses_off_loop",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr("agent.auxiliary_client.shutdown_cached_clients", lambda: None)

    ctx = _make_stop_ctx()
    try:
        await runner._stop_release_runtime_state(ctx)

        assert len(results) == 1
        res = results[0]
        # Distinct positive receipts per cached profile owner; _on_released is not a separate manager.
        assert res.settled == (mgr_a.scope_key, mgr_b.scope_key)
        assert res.timed_out == ()
        assert res.failed == ()
        assert res.unresolved_count == 0
        assert ctx.plugin_shutdown_unresolved == 0
        assert order_a == ["unload", "released"]
        assert order_b == ["unload", "released"]

        # Positive storage-readiness gate: settled plugin ownership allows SessionDB close.
        fake_db = SimpleNamespace(close=MagicMock())
        runner._session_db = fake_db
        runner.session_store = SimpleNamespace(_db=None)
        monkeypatch.setattr(GatewayRunner, "_shutdown_executor", lambda _self, drain_timeout=0.0: 0)
        monkeypatch.setattr(runner, "_active_cron_job_count", lambda: 0)
        monkeypatch.setattr(runner, "_active_api_worker_count", lambda: 0)
        monkeypatch.setattr(
            GatewayRunner, "_delegation_ledger_ops_live", staticmethod(lambda _b: 0)
        )
        monkeypatch.setattr(
            GatewayRunner, "close_all_session_db_handles", lambda _self: None
        )
        monkeypatch.setattr("persistence_assembly.close_all_stores", lambda: 0)

        runner._stop_quiesce_and_close_session_dbs(0.0, ctx)
        fake_db.close.assert_called_once()
    finally:
        plugins_mod._reset_plugin_managers_for_tests()
