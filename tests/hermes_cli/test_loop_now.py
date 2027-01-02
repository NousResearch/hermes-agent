"""Tests for ``/loop now`` (alias ``fire``) — fire the next wakeup immediately; ``/loop realign`` moves the clock instead."""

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

    from hermes_cli import goals

    cache = getattr(goals, "_DB_CACHE", None)
    if cache is None:
        from hermes_cli.goals import manager as goals_manager

        cache = goals_manager._DB_CACHE
    cache.clear()
    yield home
    cache.clear()


def _mgr(session_id="now-s"):
    from hermes_cli.loops import LoopManager

    return LoopManager(session_id=session_id)


class TestNow:
    def test_fires_a_loop_that_grace_would_defer(self, hermes_home):
        """The baseline first: grace defers a due tick — then /loop now overrides it once."""
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr()
        state = mgr.set("check the deploy", interval_seconds=1800, grace=900)
        state.ticks_fired = 1  # grace only applies after the first wakeup
        state.created_at = time.time() - 100000
        state.next_due_at = time.time()
        now = time.time()
        assert mgr.apply_activity_grace(last_user_at=now - 5, now=now) is True
        state.next_due_at = time.time() + 1800  # as if grace pushed it far out

        out = dispatch_loop_command(mgr, "now")
        assert "Firing now" in out["output"]
        state = mgr.state
        assert state.next_due_at <= time.time() + 1 and mgr.is_due() is True
        assert state.grace_skip_once is True

    def test_the_bypass_is_consumed_once(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr()
        mgr.set("check the deploy", interval_seconds=1800, grace=900)
        mgr.state.ticks_fired = 1
        mgr.state.created_at = time.time() - 100000
        mgr.state.next_due_at = time.time() + 1800
        dispatch_loop_command(mgr, "now")

        assert mgr.apply_activity_grace(last_user_at=time.time(), now=time.time()) is False
        assert mgr.state.grace_skip_once is False
        # …and grace is back on for the next tick
        assert mgr.apply_activity_grace(last_user_at=time.time(), now=time.time()) is True

    @pytest.mark.parametrize("word", ["fire"])
    def test_aliases(self, hermes_home, word):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr(f"alias-{word}")
        mgr.set("x", interval_seconds=300)
        mgr.state.next_due_at = time.time() + 999
        out = dispatch_loop_command(mgr, word)
        assert "Firing now" in out["output"] and mgr.is_due() is True

    def test_a_running_wakeup_is_refused(self, hermes_home):
        """A tick awaiting its reply IS the wakeup being asked for — never fire a second one."""
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("inflight")
        mgr.set("check", interval_seconds=300)
        mgr.state.next_due_at = time.time() - 1
        assert mgr.fire_tick()  # claims the tick and sets awaiting_response
        due_before = mgr.state.next_due_at

        out = dispatch_loop_command(mgr, "now")
        assert out["output"] == "Loop is already running."
        assert mgr.state.awaiting_response is True and mgr.state.next_due_at == due_before
        assert mgr.state.grace_skip_once is False

    def test_a_finished_loop_is_refused(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("done-cap")
        mgr.set("check", interval_seconds=300, times=1)
        mgr.state.next_due_at = time.time() - 1
        assert mgr.fire_tick()
        mgr.complete_tick("all done")
        assert mgr.state.status == "done"

        out = dispatch_loop_command(mgr, "now")
        assert out["output"] == "No active loop — /loop again restarts the last loop."
        assert mgr.state.status == "done"

    def test_firing_early_warns_that_a_hold_is_replaced(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("hold-warn")
        mgr.set("check", interval_seconds=1800)
        mgr.state.next_due_at = time.time() + 7200  # a pending --later/--delay hold
        out = dispatch_loop_command(mgr, "now")
        assert "Firing now" in out["output"] and "in 2h" in out["output"]
        assert "rearm with --later 2h" in out["output"]

    def test_a_loop_already_due_gets_no_warning(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("hold-quiet")
        mgr.set("check", interval_seconds=1800)
        mgr.state.next_due_at = time.time() - 5
        out = dispatch_loop_command(mgr, "now")
        assert "Firing now" in out["output"] and "⚠" not in out["output"]

    def test_paused_loop_is_refused(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("paused")
        mgr.set("y", interval_seconds=300)
        mgr.pause()
        out = dispatch_loop_command(mgr, "now")
        assert out["output"] == "Loop is paused — /loop resume first."
        assert mgr.state.status == "paused" and mgr.is_due() is False

    def test_no_loop_is_a_message(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        out = dispatch_loop_command(_mgr("none"), "now")
        assert out["output"] == "No active loop — /loop again restarts the last loop."

    def test_self_paced_delay_is_untouched(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("self-paced")
        mgr.set("z")
        mgr.state.current_delay = 120
        mgr.state.next_due_at = time.time() + 999
        dispatch_loop_command(mgr, "now")
        assert mgr.state.current_delay == 120 and mgr.is_due() is True


class TestRealign:
    def test_realign_moves_the_clock_without_firing(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("realign-a")
        mgr.set("x", interval_seconds=300)
        mgr.state.next_due_at = time.time() + 999
        out = dispatch_loop_command(mgr, "realign")
        assert "Realigned" in out["output"]
        assert mgr.is_due() is False
        assert abs((mgr.state.next_due_at - time.time()) - 300) < 3

    def test_realign_never_arms_the_grace_bypass(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("realign-b")
        mgr.set("x", interval_seconds=300)
        dispatch_loop_command(mgr, "realign")
        assert mgr.state.grace_skip_once is False

    def test_self_paced_realign_uses_the_current_delay(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("realign-c")
        mgr.set("z")
        mgr.state.current_delay = 120
        mgr.state.next_due_at = time.time() + 999
        dispatch_loop_command(mgr, "realign")
        assert abs((mgr.state.next_due_at - time.time()) - 120) < 3

    def test_no_loop(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        out = dispatch_loop_command(_mgr("realign-none"), "realign")
        assert "No loop to realign." in out["output"]
