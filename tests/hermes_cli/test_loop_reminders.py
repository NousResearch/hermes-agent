"""/loop reminders: independent one-shots that never replace the session's loop."""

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


def test_two_reminders_cancel_compress_fire_once_loop_intact(hermes_home):
    from hermes_cli.loops import LoopManager, dispatch_loop_command, load_loop
    from hermes_cli.wake import due_reminder_prompt, list_reminders, migrate_wake_to_session

    loop = LoopManager("parent")
    dispatch_loop_command(loop, "5m poll the deploy", reminders=True)
    first = dispatch_loop_command(loop, "remind 1m check the canary", reminders=True)
    second = dispatch_loop_command(loop, "remind 2m page the on-call", reminders=True)
    assert "r1" in first["output"] and "r2" in second["output"] and not second["created"]
    assert "Reminder r1 cancelled" in dispatch_loop_command(loop, "remind cancel r1", reminders=True)["output"]

    # Compression rotates the session id; the reminders travel with it, the loop stays as it was.
    assert migrate_wake_to_session("parent", "child")
    later = time.time() + 3600
    fired = [due_reminder_prompt("child", later) for _ in range(3)]
    once = fired[0]
    assert once is not None and fired[1:] == [None, None]
    assert "page the on-call" in once and "check the canary" not in once
    assert [r["status"] for r in list_reminders("child")] == ["cancelled", "fired"]
    state = load_loop("parent")
    assert state is not None and state.prompt == "poll the deploy" and state.status == "active"


def test_reminder_words_refused_where_no_driver_fires_them(hermes_home):
    from hermes_cli.loops import LoopManager, dispatch_loop_command, load_loop

    loop = LoopManager("s")
    dispatch_loop_command(loop, "5m poll the deploy")
    out = dispatch_loop_command(loop, "remind 1m check the canary")
    assert not out["created"] and "classic CLI" in out["output"]
    state = load_loop("s")
    assert state is not None and state.prompt == "poll the deploy"
