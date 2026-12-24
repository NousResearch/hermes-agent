"""Regression tests for stale GoalManager.is_waiting() expiry (#175295).

Checking an expired wait on a stale GoalManager must never overwrite a newer
wait, undo a pause, resurrect a cleared/replaced goal, or authorize a stale
continuation/judgement.
"""

from __future__ import annotations

import queue
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.cli_loops_mixin import CLILoopsMixin
from hermes_cli.goals import manager as goals
from hermes_cli.goals.manager import GoalManager
from persistence.core.errors import StoreUnavailable


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


@pytest.fixture
def fake_clock(monkeypatch):
    now = [1_700_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    return now


class _Cli(CLILoopsMixin):
    def __init__(self, mgr):
        self._pending_input = queue.Queue()
        self._mgr = mgr
        self._last_goal_barrier_check = 0.0

    def _get_goal_manager(self):
        return self._mgr


def test_stale_expired_wait_does_not_clear_replacement_wait(hermes_home, fake_clock):
    sid = "wait-replacement"
    owner = GoalManager(sid)
    owner.set("test")
    owner.wait_for_seconds(1, reason="old")
    reader = GoalManager(sid)

    owner.wait_for_seconds(3600, reason="new")
    fake_clock[0] += 2.0

    assert GoalManager(sid).is_waiting() is True
    assert reader.is_waiting() is True
    assert reader.state is not None and reader.state.waiting_reason == "new"

    fresh = GoalManager(sid)
    assert fresh.is_waiting() is True
    assert fresh.state is not None and fresh.state.waiting_reason == "new"


def test_expiry_does_not_retry_an_unconditional_save_when_store_returns(hermes_home, fake_clock):
    sid = "wait-store-recovery"
    owner = GoalManager(sid)
    owner.set("test")
    owner.wait_for_seconds(1, reason="old")
    reader = GoalManager(sid)
    owner.pause("user-paused")
    fake_clock[0] += 2.0

    db = goals._get_session_db()
    with patch.object(goals, "_get_session_db", side_effect=[None, db]):
        reader.is_waiting()

    fresh = GoalManager(sid)
    assert fresh.state is not None and fresh.state.status == "paused"
    assert fresh.state.paused_reason == "user-paused"


def test_expiry_stays_parked_until_the_store_can_confirm_the_wait(hermes_home, fake_clock):
    mgr = GoalManager("wait-store-error")
    mgr.set("test")
    mgr.wait_for_seconds(1, reason="old")
    fake_clock[0] += 2.0

    with patch.object(goals.rotation, "claimed_write", side_effect=StoreUnavailable("offline")):
        assert mgr.is_waiting() is True
        assert mgr.state.waiting_reason == "old"

    assert mgr.is_waiting() is False
    assert mgr.state.waiting_reason is None


def test_stale_expired_wait_does_not_undo_pause(hermes_home, fake_clock):
    sid = "wait-vs-pause"
    owner = GoalManager(sid)
    owner.set("test")
    owner.wait_for_seconds(1, reason="old")
    reader = GoalManager(sid)

    owner.pause("user-paused")
    fake_clock[0] += 2.0

    assert reader.is_waiting() is False
    assert reader.state is not None and reader.state.status == "paused"
    assert reader.is_active() is False

    fresh = GoalManager(sid)
    assert fresh.state is not None
    assert fresh.state.status == "paused"
    assert fresh.state.paused_reason == "user-paused"


@pytest.mark.parametrize("action", ["replace", "clear"])
def test_stale_expired_wait_preserves_replaced_or_cleared_goal(hermes_home, fake_clock, action):
    sid = f"wait-vs-{action}"
    owner = GoalManager(sid)
    owner.set("old goal")
    owner.wait_for_seconds(1, reason="old")
    reader = GoalManager(sid)

    fake_clock[0] += 0.5
    if action == "replace":
        owner.set("new goal")
    else:
        owner.clear()
    fake_clock[0] += 2.0

    assert reader.is_waiting() is False
    fresh = GoalManager(sid)
    assert fresh.state is not None
    if action == "replace":
        assert fresh.state.goal == "new goal" and fresh.state.status == "active"
        assert reader.state is not None and reader.state.goal == "new goal"
    else:
        assert fresh.state.status == "cleared"
        assert reader.has_goal() is False


def test_normal_expired_wait_clears_and_persists(hermes_home, fake_clock):
    sid = "wait-normal-expiry"
    mgr = GoalManager(sid)
    mgr.set("ship it")
    mgr.wait_for_seconds(10, reason="cooldown")
    assert mgr.is_waiting() is True

    fake_clock[0] += 11.0
    assert mgr.is_waiting() is False
    assert mgr.state is not None
    assert mgr.state.waiting_until == 0.0
    assert mgr.state.waiting_reason is None
    assert mgr.state.status == "active"

    fresh = GoalManager(sid)
    assert fresh.is_waiting() is False
    assert fresh.state is not None
    assert fresh.state.waiting_until == 0.0
    assert fresh.state.status == "active"


def test_stale_expired_wait_inside_unless_replaced(hermes_home, fake_clock):
    sid = "wait-unless-replaced-new"
    owner = GoalManager(sid)
    owner.set("test")
    owner.wait_for_seconds(1, reason="old")
    reader = GoalManager(sid)
    owner.wait_for_seconds(3600, reason="new")
    fake_clock[0] += 2.0

    with reader.unless_replaced():
        assert reader.is_waiting() is True
    assert reader.superseded is True
    assert reader.state is not None and reader.state.waiting_reason == "new"
    fresh = GoalManager(sid)
    assert fresh.is_waiting() is True
    assert fresh.state is not None and fresh.state.waiting_reason == "new"

    sid_paused = "wait-unless-replaced-pause"
    owner2 = GoalManager(sid_paused)
    owner2.set("test")
    owner2.wait_for_seconds(1, reason="old")
    reader2 = GoalManager(sid_paused)
    owner2.pause("user-paused")
    fake_clock[0] += 2.0

    with reader2.unless_replaced():
        assert reader2.is_waiting() is False
    assert reader2.superseded is True
    assert reader2.state is not None and reader2.state.status == "paused"
    assert GoalManager(sid_paused).state.status == "paused"


def test_stale_expired_wait_preserves_concurrent_edit(hermes_home, fake_clock):
    # Inside unless_replaced(): never overwrite the concurrently edited row.
    sid_guarded = "wait-edit-guarded"
    owner = GoalManager(sid_guarded)
    owner.set("old title")
    owner.wait_for_seconds(1, reason="old")
    reader = GoalManager(sid_guarded)
    owner.edit("new title", expected_title="old title")
    fake_clock[0] += 2.0

    with reader.unless_replaced():
        assert reader.is_waiting() is False
    assert reader.superseded is True
    assert GoalManager(sid_guarded).state.goal == "new title"

    # Outside unless_replaced(): refreshes, keeps the edit, and clears the genuinely expired wait.
    sid_direct = "wait-edit-direct"
    owner2 = GoalManager(sid_direct)
    owner2.set("old title")
    owner2.wait_for_seconds(1, reason="old")
    reader2 = GoalManager(sid_direct)
    owner2.edit("new title", expected_title="old title")
    fake_clock[0] += 2.0

    assert reader2.is_waiting() is False
    fresh2 = GoalManager(sid_direct)
    assert fresh2.state is not None
    assert fresh2.state.goal == "new title"
    assert fresh2.state.waiting_until == 0.0


def test_stale_expired_pid_wait_does_not_undo_pause(hermes_home, monkeypatch):
    alive = [True]
    monkeypatch.setattr(goals, "_pid_alive", lambda _pid: alive[0])
    sid = "pid-wait-vs-pause"
    owner = GoalManager(sid)
    owner.set("wait for build")
    owner.wait_on(4242, reason="build")
    reader = GoalManager(sid)

    owner.pause("user-paused")
    alive[0] = False

    assert reader.is_waiting() is False
    assert reader.state is not None and reader.state.status == "paused"
    assert GoalManager(sid).state.status == "paused"


@pytest.mark.parametrize("mutation", ["new_wait", "pause", "replace"])
def test_cli_parked_resume_does_not_wake_on_stale_wait_conflict(hermes_home, fake_clock, mutation):
    sid = f"cli-stale-{mutation}"
    owner = GoalManager(sid)
    owner.set("original goal")
    owner.wait_for_seconds(1, reason="old")
    reader = GoalManager(sid)
    cli = _Cli(reader)

    fake_clock[0] += 0.5
    if mutation == "new_wait":
        owner.wait_for_seconds(3600, reason="new")
    elif mutation == "pause":
        owner.pause("user-paused")
    else:
        owner.set("brand new goal")
    fake_clock[0] += 2.0

    with patch("cli._cprint"), patch("cli._DIM", ""), patch("cli._RST", ""):
        cli._maybe_resume_parked_goal()

    assert cli._pending_input.empty()
    fresh = GoalManager(sid)
    assert fresh.state is not None
    if mutation == "new_wait":
        assert fresh.is_waiting() is True and fresh.state.waiting_reason == "new"
    elif mutation == "pause":
        assert fresh.state.status == "paused"
    else:
        assert fresh.state.goal == "brand new goal"


@pytest.mark.parametrize("mutation", ["new_wait", "pause", "replace"])
def test_evaluate_after_turn_honors_newer_state_on_stale_wait_expiry(hermes_home, fake_clock, mutation):
    sid = f"eval-stale-{mutation}"
    owner = GoalManager(sid)
    owner.set("original goal")
    owner.wait_for_seconds(1, reason="old")
    reader = GoalManager(sid)

    fake_clock[0] += 0.5
    if mutation == "new_wait":
        owner.wait_for_seconds(3600, reason="new")
    elif mutation == "pause":
        owner.pause("user-paused")
    else:
        owner.set("brand new goal")
    fake_clock[0] += 2.0

    judge = MagicMock(return_value=("continue", "keep going", False, None, False))
    with patch.object(goals, "judge_goal", judge):
        decision = reader.evaluate_after_turn("old turn output")

    judge.assert_not_called()
    assert decision["should_continue"] is False
    fresh = GoalManager(sid)
    assert fresh.state is not None
    assert fresh.state.turns_used == 0
    if mutation == "new_wait":
        assert decision["verdict"] == "waiting" and "new" in decision["message"]
        assert fresh.is_waiting() is True and fresh.state.waiting_reason == "new"
    elif mutation == "pause":
        assert fresh.state.status == "paused"
    else:
        assert decision["verdict"] == "superseded"
        assert fresh.state.goal == "brand new goal"


def test_stale_expired_wait_clears_newer_also_expired_wait_without_clobbering_edits(hermes_home, fake_clock):
    sid = "wait-both-expired"
    owner = GoalManager(sid)
    owner.set("original")
    owner.wait_for_seconds(1, reason="old")
    reader = GoalManager(sid)

    owner.wait_for_seconds(3, reason="second")
    fake_clock[0] += 5.0

    assert reader.is_waiting() is False
    fresh = GoalManager(sid)
    assert fresh.state is not None
    assert fresh.state.status == "active"
    assert fresh.state.waiting_until == 0.0
    assert fresh.state.waiting_reason is None


def test_goal_blocks_loop_tick_does_not_undo_concurrent_pause(hermes_home, fake_clock, monkeypatch):
    from hermes_cli.loops import goal_blocks_loop_tick
    from persistence.sqlite.housekeeping.state_meta import SQLiteStateMetaRepository

    sid = "loop-vs-pause-race"
    owner = GoalManager(sid)
    owner.set("ship it")
    owner.wait_for_seconds(1, reason="old")
    fake_clock[0] += 2.0

    # Pause commits right after goal_blocks_loop_tick loads its GoalManager, before is_waiting() expires the timer.
    armed = [True]
    real_get = SQLiteStateMetaRepository.get

    def get(self, key):
        raw = real_get(self, key)
        if armed and key == f"goal:{sid}":
            armed.clear()
            GoalManager(sid).pause("user-paused")
        return raw

    monkeypatch.setattr(SQLiteStateMetaRepository, "get", get)
    assert goal_blocks_loop_tick(sid) is False
    assert GoalManager(sid).state.status == "paused"

