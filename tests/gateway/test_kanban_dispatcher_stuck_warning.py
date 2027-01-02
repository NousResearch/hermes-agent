"""The stuck-queue warning the gateway dispatcher actually emits.

"ready queue non-empty, 0 workers spawned" came with one piece of advice —
profile health — whatever the reason. On a busy fleet that is backwards: the
host may be running every worker its caps allow, and the line would still send
the responder to check venv, PATH and credentials.

These drive the real watcher loop with a recording dispatcher, so the assertions
are on the emitted log line: the cause, the classification tag, the per-board
running counts, the host-wide total — and that the reclaim path still runs while
the warning is being written.
"""

from __future__ import annotations

import asyncio
import logging

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.config import load_config


def _home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("kanban:\n  max_in_progress: 4\n", encoding="utf-8")
    return load_config().get("kanban", {})


def _host_hold(running, cap, board_running, other_running):
    return kbd.CapacityHold(
        scope="host", running=running, cap=cap,
        board_running=board_running, other_running=other_running,
    )


def _stuck_lines(tmp_path, monkeypatch, caplog, pairs) -> tuple[list[str], dict]:
    """Run the real watcher loop over ``pairs`` until it has warned; return its lines."""
    kanban_cfg = _home(tmp_path, monkeypatch)
    seen = {"ticks": 0}

    class _StallDispatcher(kwd._KanbanDispatcher):
        def auto_decompose_tick(self, _auto_decompose_per_tick):
            return 0

        def ready_nonempty(self):
            return True  # a real backlog, and never a spawn

        def tick_once(self):
            seen["ticks"] += 1
            seen["dispatcher"] = self
            if seen["ticks"] >= kw._HEALTH_WINDOW + 2:
                runner._running = False
            return [(slug, res) for slug, res in pairs]

    monkeypatch.setattr(kw, "_KanbanDispatcher", _StallDispatcher)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (False, 3))
    monkeypatch.setattr(kw, "_log_spawn_results", lambda _results: False)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: real_sleep(0))

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, kanban_cfg)
    runner._release_kanban_dispatcher_lock = lambda: None

    async def _no_wait(interval):
        return None

    runner._sleep_between_ticks = _no_wait
    caplog.set_level(logging.WARNING, logger=kwd.logger.name)

    asyncio.run(runner._kanban_dispatcher_watcher())

    lines = [r.getMessage() for r in caplog.records if "dispatcher stuck" in r.getMessage()]
    return lines, seen


def test_a_full_host_warns_about_occupancy_with_per_board_counts(tmp_path, monkeypatch, caplog):
    """The saturated case: cause + counts, and no profile-health guess."""
    res_tower = kbd.DispatchResult(capacity_hold=_host_hold(4, 4, 3, 1))
    res_monitoring = kbd.DispatchResult(capacity_hold=_host_hold(4, 4, 1, 3))

    lines, seen = _stuck_lines(
        tmp_path, monkeypatch, caplog,
        [("tower", res_tower), ("monitoring", res_monitoring)],
    )

    assert seen["ticks"] == kw._HEALTH_WINDOW + 2
    assert len(lines) == 1, "the 5-minute warn throttle must still apply"
    line = lines[0]
    assert "dispatcher stuck" in line and "0 workers spawned" in line
    assert "host_occupancy_saturated" in line
    # Host-wide capacity context, then the per-board split. Every board ticked,
    # so the split is the whole picture; no second "elsewhere" figure is added.
    assert "running=4/4" in line and "kanban.max_in_progress" in line
    assert "per board: monitoring=1, tower=3" in line
    assert "on other boards" not in line
    # And the misdirection is gone.
    assert "Check profile health" not in line


def test_a_board_at_its_own_cap_says_so(tmp_path, monkeypatch, caplog):
    res = kbd.DispatchResult(capacity_hold=kbd.CapacityHold(
        scope="board", running=2, cap=2, board_running=2,
    ))

    lines, _seen = _stuck_lines(tmp_path, monkeypatch, caplog, [("tower", res)])

    assert len(lines) == 1
    assert "board_occupancy_saturated" in lines[0]
    assert "running=2/2" in lines[0] and "kanban.max_spawn" in lines[0]
    assert "tower=2" in lines[0]
    assert "Check profile health" not in lines[0]


def test_a_paused_board_does_not_claim_saturation(tmp_path, monkeypatch, caplog):
    res = kbd.DispatchResult(capacity_hold=kbd.CapacityHold(
        scope="board", running=0, cap=0, board_running=0,
    ))

    lines, _seen = _stuck_lines(tmp_path, monkeypatch, caplog, [("tower", res)])

    assert len(lines) == 1
    assert "spawning_paused" in lines[0] and "kanban.max_spawn: 0" in lines[0]
    assert "host_occupancy_saturated" not in lines[0]


def test_an_unexplained_zero_still_sends_the_operator_to_profile_health(
    tmp_path, monkeypatch, caplog,
):
    """No cap bound, no failure recorded: the original advice is the right one."""
    lines, _seen = _stuck_lines(tmp_path, monkeypatch, caplog, [("tower", kbd.DispatchResult())])

    assert len(lines) == 1
    assert "profile_health" in lines[0]
    assert "Check profile health (venv, PATH, credentials)" in lines[0]


def test_a_suppressed_tick_still_names_what_held_work_back(tmp_path, monkeypatch, caplog):
    """The guard clause the warning already carried must survive the rewrite."""
    res = kbd.DispatchResult(respawn_guarded=[("t_1", "active_pr")])

    lines, _seen = _stuck_lines(tmp_path, monkeypatch, caplog, [("tower", res)])

    assert len(lines) == 1
    assert "deferred_by_guard" in lines[0]
    assert "Last tick held back: active_pr=1." in lines[0]


def test_the_warning_reads_the_tick_without_disturbing_it(tmp_path, monkeypatch, caplog):
    """Claim/reclaim bookkeeping is untouched: the warning only reads the tick.

    A ``reclaimed`` card is the reclaim path's own output — the classifier must
    not treat it as a stuck reason, and the watcher must keep ticking on one
    dispatcher instance while it warns.
    """
    res = kbd.DispatchResult(capacity_hold=_host_hold(4, 4, 4, 0), reclaimed=["t_old"])

    lines, seen = _stuck_lines(tmp_path, monkeypatch, caplog, [("tower", res)])

    assert len(lines) == 1
    assert "host_occupancy_saturated" in lines[0]
    assert "t_old" not in lines[0]
    assert seen["ticks"] == kw._HEALTH_WINDOW + 2
    assert isinstance(seen["dispatcher"], kwd._KanbanDispatcher)
