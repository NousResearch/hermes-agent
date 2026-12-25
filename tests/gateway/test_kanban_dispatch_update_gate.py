import asyncio

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_common as c
from gateway.run import GatewayRunner
from hermes_cli import kanban_db, kanban_db_dispatch, update_lock


def test_dispatch_blocked_while_update_in_progress(monkeypatch):
    monkeypatch.setattr("agent.estop.check_paused", lambda *a, **k: False)
    monkeypatch.setattr("hermes_cli.update_lock.update_in_progress", lambda *a, **k: True)
    assert c._kanban_dispatch_allowed() is False


def test_dispatch_allowed_when_idle(monkeypatch):
    monkeypatch.setattr("agent.estop.check_paused", lambda *a, **k: False)
    monkeypatch.setattr("hermes_cli.update_lock.update_in_progress", lambda *a, **k: False)
    assert c._kanban_dispatch_allowed() is True


def test_update_starting_during_auto_decomposition_defers_dispatch(tmp_path, monkeypatch):
    install = tmp_path / "checkout"
    install.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(update_lock, "_default_install_root", lambda: install)
    lock = update_lock.UpdateLock(install_root=install)

    stage = 1
    dispatches = []
    decompose = []

    class Dispatcher(kw._KanbanDispatcher):
        def auto_decompose_tick(self, _per_tick):
            decompose.append(stage)
            if stage == 1:
                assert lock.acquire()
            return 0

        def tick_once(self):
            dispatches.append((stage, update_lock.update_in_progress()))
            return []

        def ready_nonempty(self):
            return True

    monkeypatch.setattr(kw, "_KanbanDispatcher", Dispatcher)
    monkeypatch.setattr(kanban_db_dispatch, "reap_worker_zombies", list)
    monkeypatch.setattr("agent.estop.check_paused", lambda *_a, **_k: False)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _loader: (True, 1))
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: real_sleep(0))

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._kanban_dispatcher_boot = lambda: (dict, kanban_db, {})
    runner._release_kanban_dispatcher_lock = lambda: None

    async def next_tick(_interval):
        nonlocal stage
        if stage < 3:
            assert update_lock.update_in_progress()
        if stage == 2:
            lock.release()
        if stage == 3:
            runner._running = False
        stage += 1

    runner._sleep_between_ticks = next_tick
    try:
        asyncio.run(runner._kanban_dispatcher_watcher())
    finally:
        lock.release()

    assert decompose == [1, 3]
    assert dispatches == [(3, False)]
