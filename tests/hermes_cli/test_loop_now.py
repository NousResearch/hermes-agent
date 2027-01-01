"""Tests for ``/loop now`` (aliases ``fire``, ``realign``) — fire the next wakeup immediately."""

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
        mgr.state.next_due_at = time.time() + 1800
        dispatch_loop_command(mgr, "now")

        assert mgr.apply_activity_grace(last_user_at=time.time(), now=time.time()) is False
        assert mgr.state.grace_skip_once is False
        # …and grace is back on for the next tick
        assert mgr.apply_activity_grace(last_user_at=time.time(), now=time.time()) is True

    @pytest.mark.parametrize("word", ["fire", "realign"])
    def test_aliases(self, hermes_home, word):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr(f"alias-{word}")
        mgr.set("x", interval_seconds=300)
        mgr.state.next_due_at = time.time() + 999
        out = dispatch_loop_command(mgr, word)
        assert "Firing now" in out["output"] and mgr.is_due() is True

    def test_paused_loop_is_un_paused(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("paused")
        mgr.set("y", interval_seconds=300)
        mgr.pause()
        out = dispatch_loop_command(mgr, "now")
        assert "Firing now" in out["output"]
        assert mgr.state.status == "active" and mgr.is_due() is True

    def test_no_loop_is_a_message(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        out = dispatch_loop_command(_mgr("none"), "now")
        assert "No loop to fire." in out["output"]

    def test_self_paced_delay_is_untouched(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("self-paced")
        mgr.set("z")
        mgr.state.current_delay = 120
        mgr.state.next_due_at = time.time() + 999
        dispatch_loop_command(mgr, "now")
        assert mgr.state.current_delay == 120 and mgr.is_due() is True
