"""/loop covers /heartbeat's command surface: its interval spellings and stop word, and status / pause /
resume / stop of the session's heartbeat (which keeps its own row and admission path, side by side with a loop)."""

from __future__ import annotations

import time

import pytest


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.goals import manager as goals
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


def test_loop_takes_heartbeat_interval_spellings_and_off(hermes_home):
    from hermes_cli.loops import LoopManager, dispatch_loop_command, parse_loop_args

    for token, seconds in (("1.5h", 5400), ("10min", 600), ("2hours", 7200), ("1d", 86400), ("90sec", 90)):
        assert parse_loop_args(f"{token} check CI")["interval_seconds"] == seconds
        assert parse_loop_args(f"every {token} check CI")["prompt"] == "check CI"
    dispatch_loop_command(LoopManager("s1"), "10min check CI")
    assert dispatch_loop_command(LoopManager("s1"), "off")["output"] == "✓ Loop stopped."
    assert not LoopManager("s1").has_loop()


def test_forever_lifts_the_run_cap_and_status_says_no_limit(hermes_home):
    from hermes_cli.loops import DEFAULT_MAX_TICKS, LoopManager, dispatch_loop_command

    dispatch_loop_command(LoopManager("s3"), "1m check CI --forever")
    mgr = LoopManager("s3")
    assert mgr.state.prompt == "check CI" and mgr.state.max_ticks == 0
    for _ in range(DEFAULT_MAX_TICKS + 1):  # past the default cap
        mgr.state.next_due_at = time.time() - 1
        assert mgr.fire_tick() is not None
        assert mgr.complete_tick("still checking")["status"] == "active"
    assert "no limit" in LoopManager("s3").status_line()
    dispatch_loop_command(LoopManager("s4"), "1m check CI")  # the default cap is unchanged
    assert LoopManager("s4").state.max_ticks == DEFAULT_MAX_TICKS


def test_later_holds_the_first_run_one_interval(hermes_home):
    from hermes_cli.loops import LoopManager, dispatch_loop_command

    out = dispatch_loop_command(LoopManager("s5"), "10m check CI --later --forever")["output"]
    mgr = LoopManager("s5")
    assert mgr.state.prompt == "check CI" and "First wakeup in 10m" in out
    assert not mgr.is_due() and not mgr.is_due(time.time() + 590) and mgr.is_due(time.time() + 601)
    dispatch_loop_command(LoopManager("s6"), "10m check CI")  # without --later: first run now
    assert LoopManager("s6").is_due()


def test_loop_controls_reach_the_sessions_heartbeat_beside_a_loop(hermes_home):
    from hermes_cli.heartbeat import HeartbeatManager, HeartbeatState, load_heartbeat, save_heartbeat
    from hermes_cli.loops import LoopManager, dispatch_loop_command

    # The row exactly as main's /heartbeat wrote it.
    save_heartbeat("s2", HeartbeatState(prompt="ping the queue", interval_seconds=120, created_at=time.time() - 300))

    def loop(arg):
        return dispatch_loop_command(LoopManager("s2"), arg, heartbeat=HeartbeatManager("s2"))

    assert HeartbeatManager("s2").due_prompt() is not None  # still fires through its own engine
    assert "↻ Loop (active, every 2m, no limit" in loop("status")["output"]
    assert loop("pause")["heartbeat"] == "pause" and load_heartbeat("s2").status == "paused"
    assert loop("resume")["heartbeat"] == "resume" and load_heartbeat("s2").status == "active"
    loop("5m watch the deploy")  # side by side: setting a loop leaves the heartbeat alone
    status = loop("status")["output"]
    assert "5m" in status and "every 2m, no limit" in status
    assert loop("stop")["output"] == "✓ Loop stopped." and load_heartbeat("s2") is not None
    # The stopped loop's row stays on disk; a fresh manager must not let it swallow the heartbeat's resume.
    assert loop("pause")["heartbeat"] == "pause" and load_heartbeat("s2").status == "paused"
    assert loop("resume")["heartbeat"] == "resume" and load_heartbeat("s2").status == "active"
    assert loop("stop")["output"] == "✓ Loop stopped." and load_heartbeat("s2") is None
