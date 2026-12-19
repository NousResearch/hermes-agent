"""The groups.changed poller must leave the profile stores before the gateway closes them."""

import asyncio
import threading
from unittest.mock import AsyncMock, Mock, patch


def test_shutdown_drains_the_rebound_change_watcher_before_store_close():
    from gateway.run import GatewayRunner
    from gateway.run_shutdown import GatewayShutdownMixin
    from tui_gateway import server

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
        task = asyncio.create_task(GatewayShutdownMixin._stop_change_watcher_and_close(object(), 60, ctx))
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
    from tui_gateway import server

    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    runner = Mock()
    with patch.object(server, "_stop_change_watcher", return_value=Mock()), patch.object(
            server, "_release_change_watcher_stop"), patch.object(
            run, "_await_thread_exit", AsyncMock(return_value=False)), patch.object(
            run.GatewayRunner, "_shutdown_executor", return_value=0) as quiesce, patch(
            "persistence_assembly.close_all_stores") as sweep:
        asyncio.run(GatewayShutdownMixin._stop_change_watcher_and_close(runner, 60, ctx))
        assert ctx.change_watcher_live
        quiesce.assert_called_once()
        runner.session_store.close_all_db_handles.assert_not_called()
        sweep.assert_not_called()
