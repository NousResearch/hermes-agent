"""The groups.changed poller must leave the profile stores before the gateway closes them."""

import asyncio
import threading
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch


def test_first_socket_profile_does_not_follow_the_process_watcher(tmp_path):
    from agent.runtime_scope import bind_profile_scope
    from hermes_constants import get_hermes_home_override
    from tui_gateway import server

    work = tmp_path / "profiles" / "work"
    work.mkdir(parents=True)
    polled = threading.Event()
    observed = []

    def poll():
        observed.append(get_hermes_home_override())
        polled.set()

    with patch.multiple(server, _skin_watcher_started=False, _change_watcher_stop=threading.Event(),
                        _change_watcher_thread=None, _model_catalog_sig=Mock(), _note_skin_broadcast=Mock(),
                        _change_sigs={}, _broadcast_skin_if_changed=Mock(), _broadcast_watched_changes=poll,
                        _wake_room_drivers=Mock()), bind_profile_scope(work, hydrate_secrets=False):
        server._ensure_skin_watcher()
        worker = server._change_watcher_thread
        try:
            assert polled.wait(5)
            assert Path(get_hermes_home_override() or "") == work
            assert observed[0] is None
        finally:
            server._change_watcher_stop.set()
            worker.join(5)


def test_direct_watcher_release_cannot_unseal_a_live_server_reader():
    from tui_gateway import change_watcher, server

    stop = threading.Event()
    reader = Mock()
    reader.is_alive.return_value = True
    with patch.multiple(server, _skin_watcher_started=True, _change_watcher_stop=stop,
                        _change_watcher_thread=reader), patch.multiple(
            change_watcher, _change_watcher_stop=stop, _change_watcher_thread=None, _skin_watcher_started=False):
        assert server._stop_change_watcher() is reader
        change_watcher._release_change_watcher_stop()
        assert stop.is_set()
        assert change_watcher._stop_change_watcher() is reader
        reader.is_alive.return_value = False
        change_watcher._release_change_watcher_stop()
        assert not stop.is_set()
        assert server._change_watcher_thread is None
        assert not server._skin_watcher_started


def test_shutdown_drains_the_rebound_change_watcher_before_store_close():
    from gateway.run import GatewayRunner
    from gateway.run_shutdown import GatewayShutdownMixin
    from gateway.run_shutdown_stores import stop_watcher_and_close
    from tui_gateway import change_watcher, server

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    closed = []

    def poll():
        entered.set()
        release.wait(5)
        finished.set()

    async def shutdown():
        ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
        task = asyncio.create_task(stop_watcher_and_close(object(), 60, ctx))
        try:
            await asyncio.sleep(0)
            assert server._change_watcher_stop.is_set()
            assert not closed
            server._ensure_skin_watcher()
            assert server._change_watcher_thread is worker
        finally:
            release.set()
            await task

    def close(*args):
        closed.append((finished.is_set(), worker.is_alive()))

    with patch.multiple(server, _skin_watcher_started=False, _change_watcher_stop=threading.Event(),
                        _change_watcher_thread=None, _model_catalog_sig=Mock(), _note_skin_broadcast=Mock(),
                        _broadcast_skin_if_changed=Mock(), _broadcast_watched_changes=poll,
                        _wake_room_drivers=Mock()), patch.object(
            GatewayRunner, "_stop_quiesce_and_close_session_dbs", close):
        server._ensure_skin_watcher()
        worker = server._change_watcher_thread
        try:
            assert entered.wait(5)
            change_watcher._ensure_skin_watcher()
            assert server._change_watcher_thread is worker
            assert not change_watcher._skin_watcher_started
            asyncio.run(shutdown())
            assert closed == [(True, False)]
            assert not server._skin_watcher_started
        finally:
            server._change_watcher_stop.set()
            release.set()
            worker.join(5)


def test_watcher_timeout_still_quiesces_executor_but_skips_database_close():
    from gateway import run
    from gateway.run_shutdown import GatewayShutdownMixin
    from gateway.run_shutdown_stores import stop_watcher_and_close
    from tui_gateway import server

    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    runner = Mock()
    reader = Mock()
    reader.is_alive.return_value = True
    with patch.multiple(server, _skin_watcher_started=True, _change_watcher_stop=threading.Event(),
                        _change_watcher_thread=reader), patch.object(
            run, "_await_thread_exit", AsyncMock(return_value=False)) as wait, patch.object(
            run.GatewayRunner, "_shutdown_executor", return_value=0) as quiesce, patch(
            "persistence_assembly.close_all_stores") as sweep:
        asyncio.run(stop_watcher_and_close(runner, 60, ctx))
        assert ctx.change_watcher_live
        wait.assert_awaited_once_with(reader, timeout=3.0)
        quiesce.assert_called_once()
        runner.session_store.close_all_db_handles.assert_not_called()
        sweep.assert_not_called()
        assert server._change_watcher_stop.is_set()
        reader.is_alive.return_value = False
        server._release_change_watcher_stop()
        assert not server._change_watcher_stop.is_set()
        assert server._change_watcher_thread is None


def test_no_ui_loaded_still_runs_the_normal_store_sweep():
    import sys
    from gateway.run import GatewayRunner
    from gateway.run_shutdown import GatewayShutdownMixin
    from gateway.run_shutdown_stores import stop_watcher_and_close

    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    runner = Mock()
    with patch.dict(sys.modules, {"tui_gateway.server": None}), patch.object(
            GatewayRunner, "_stop_quiesce_and_close_session_dbs") as close:
        asyncio.run(stop_watcher_and_close(runner, 60, ctx))
        close.assert_called_once_with(runner, 60, ctx)
