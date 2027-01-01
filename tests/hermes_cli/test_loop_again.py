"""Tests for ``/loop again`` (alias ``last``) — restore the last loop set in this profile."""

from __future__ import annotations

import pytest

ROUTE = {"platform": "telegram", "chat_id": "-1", "chat_type": "group"}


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
    yield tmp_path
    cache.clear()


def _mgr(session_id="again-s"):
    from hermes_cli.loops import LoopManager

    return LoopManager(session_id=session_id)


class TestRemember:
    def test_set_records_the_spec(self, hermes_home):
        from hermes_cli.loops import _load_last_loop

        _mgr().set("check the deploy", interval_seconds=300, grace=900, later=True)
        recorded = _load_last_loop()
        assert recorded["prompt"] == "check the deploy"
        assert recorded["interval_seconds"] == 300
        assert recorded["grace"] == 900
        assert recorded["later"] is True

    def test_the_record_is_a_file_in_hermes_home(self, hermes_home):
        _mgr().set("x", interval_seconds=60)
        assert (hermes_home / ".hermes" / "loop_last.json").exists()


class TestAgain:
    def test_restores_the_last_loop_in_another_session(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        _mgr("first").set("check the deploy", interval_seconds=300, grace=900, later=True)

        other = _mgr("second")
        out = dispatch_loop_command(other, "again", route=ROUTE)
        assert out["created"] is True
        assert "Restored last loop" in out["output"]
        state = other.state
        assert state.prompt == "check the deploy"
        assert state.interval_seconds == 300.0
        assert state.grace_seconds == 900
        assert state.route.get("chat_id") == "-1"

    def test_last_alias(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        _mgr("a").set("thing", interval_seconds=60)
        out = dispatch_loop_command(_mgr("b"), "last")
        assert out["created"] is True

    def test_self_paced_stays_self_paced(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        _mgr("a").set("self paced thing")
        restored = _mgr("b")
        out = dispatch_loop_command(restored, "again")
        assert out["created"] is True and restored.state.mode == "self_paced"

    def test_no_record_is_a_message_not_a_loop(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        out = dispatch_loop_command(_mgr("c"), "again")
        assert out["created"] is False
        assert "No previous loop" in out["output"]


class TestStatus:
    def test_status_mentions_the_last_loop_when_none_is_set(self, hermes_home):
        mgr = _mgr("d")
        state = mgr.set("x", interval_seconds=60)
        state.status = "cleared"
        mgr._state = state
        line = mgr.status_line()
        assert "Last loop" in line and "/loop again" in line


class TestDialogue:
    def test_a_prompt_that_merely_starts_with_again_is_still_a_loop(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr("e")
        out = dispatch_loop_command(mgr, "5m again and again")
        assert out["created"] is True and mgr.state.prompt == "again and again"
