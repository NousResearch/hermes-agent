"""An idle gateway's event loop sleeps between once-a-second ticks, and a stop still ends it at once
(#174046). Timers are counted, not timed: one short poll loop is ten timers a second."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway.kanban_watchers import GatewayKanbanWatchersMixin
from gateway.run_shutdown import GatewayShutdownMixin
from hermes_cli.web_server_lifecycle import build_listener_server


def _record_timers(monkeypatch, loop):
    delays, call_at = [], loop.call_at

    def recording(when, *args, **kwargs):
        delays.append(when - loop.time())
        return call_at(when, *args, **kwargs)
    monkeypatch.setattr(loop, "call_at", recording)
    return delays


async def _settle():
    for _ in range(20):
        await asyncio.sleep(0)


@pytest.mark.platforms("posix")  # Windows keeps uvicorn's own loop: its 0.1 s poll bounds Ctrl+C there
@pytest.mark.asyncio
@pytest.mark.parametrize("stop_from", ["loop", "thread"])
async def test_an_idle_listener_waits_a_whole_tick_and_any_should_exit_ends_the_wait(monkeypatch, stop_from):
    async def app(scope, receive, send):
        """Never called."""
    _config, server = build_listener_server(app, "127.0.0.1", 0, auth_required=False)
    delays = _record_timers(monkeypatch, asyncio.get_running_loop())
    serving = asyncio.create_task(server.main_loop())
    await _settle()
    assert delays and min(delays) > 0.9, delays
    assert dict(server.server_state.default_headers)[b"date"]  # uvicorn's own tick ran
    armed = len(delays)

    if stop_from == "loop":
        server.should_exit = True
    else:
        setter = threading.Thread(target=setattr, args=(server, "should_exit", True))
        setter.start()
        setter.join()
    await _settle()
    assert serving.done() and len(delays) == armed  # woken by the setter, no further timer


@pytest.mark.asyncio
async def test_a_sleeping_watcher_arms_one_timer_and_stop_ends_it(monkeypatch):
    class Runner(GatewayKanbanWatchersMixin):
        _running, _restart_requested = True, False

        def _clear_plugin_message_injector(self):
            raise InterruptedError  # the rest of the teardown is not under test

    runner = Runner()
    delays = _record_timers(monkeypatch, asyncio.get_running_loop())
    sleeping = asyncio.create_task(runner._sleep_between_ticks(300.0))
    await _settle()
    assert len(delays) == 1 and delays[0] > 299, delays

    with pytest.raises(InterruptedError):
        await GatewayShutdownMixin._stop_begin_teardown(runner, SimpleNamespace())
    await _settle()
    assert sleeping.done() and len(delays) == 1
