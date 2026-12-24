"""Dispatcher sweep dispositions belong to the tick that produced them."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd


def test_concurrent_ticks_keep_sweep_dispositions(monkeypatch):
    reached_hook = Event()
    other_finished = Event()

    def sweep(conn, board=None):
        if board == "first":
            return kbd._CrashSweep(
                crashed=["crashed"], rate_limited=["quota"],
                crash_details=[("blocked",)],
                exited_hook_payloads=[{"task_id": "crashed"}],
            )
        return kbd._CrashSweep()

    def hook(*args, **kwargs):
        reached_hook.set()
        assert other_finished.wait(10)

    monkeypatch.setattr(kbd, "_reclaim_dead_workers", sweep)
    monkeypatch.setattr(kbd, "_account_crashes", lambda conn, details: ["blocked"])
    monkeypatch.setattr(kb, "_kanban_observer_consumed", lambda event: True)
    monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", hook)
    monkeypatch.setattr(kb, "get_current_board", lambda: None)
    monkeypatch.setattr(kbd, "reap_worker_zombies", list)
    monkeypatch.setattr(kbd, "reap_terminal_workers", lambda conn: [])
    monkeypatch.setattr(kb, "release_stale_claims", lambda conn, **kwargs: 0)
    monkeypatch.setattr(kbd, "detect_stale_running", lambda conn, **kwargs: [])
    monkeypatch.setattr(kbd, "enforce_max_runtime", lambda conn: [])
    monkeypatch.setattr(kb, "recompute_ready", lambda conn, **kwargs: 0)

    def tick(board):
        result = kbd.DispatchResult()
        kbd._run_reclaim_phase(None, result, stale_timeout_seconds=0,
                               failure_limit=3, reconcile_orphans=False, board=board)
        return result

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(tick, "first")
        try:
            assert reached_hook.wait(10)
            second = tick("second")
        finally:
            other_finished.set()
        result = first.result(timeout=10)

    assert second.auto_blocked == []
    assert second.rate_limited == []
    assert result.crashed == ["crashed"]
    assert result.auto_blocked == ["blocked"]
    assert result.rate_limited == ["quota"]
