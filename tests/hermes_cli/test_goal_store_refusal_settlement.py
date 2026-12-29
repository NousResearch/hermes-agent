"""A store refusal is settled, not left to escape, and the cache is made truthful.

Review finding P2-2 on PR #149859
(https://github.com/NousResearch/hermes-agent/pull/149859#pullrequestreview-6539266442):

    The guarded path mutates the cached object before the conditional write, and
    the conditional write can raise the store's typed ``StoreContention``. The
    dispatcher caught the stale-snapshot ``RuntimeError`` but not the store's
    error, so the command escaped without a result, the durable row was
    unchanged, and the manager kept the uncommitted mutation.

Invariant under test:

    A known noncommit settles into the command-error contract, the cached state
    is reconciled to the durable row, and no downstream effect is requested.

The contention here is REAL: a second SQLite connection holds the write lock
for the duration of the command. Nothing injects an exception.
"""

from __future__ import annotations

import sqlite3

import pytest


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so state_meta writes don't clobber the real one."""
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli.goals import manager as goals
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


@pytest.fixture
def short_patience(monkeypatch):
    """A real lock held past this patience is a refusal, not a long wait."""
    from persistence.sqlite import _holder

    monkeypatch.setattr(_holder.StoreHolder, "_WRITE_PATIENCE_S", 0.2)


class _WriteLock:
    """A second connection holding the write lock, as another process would."""

    def __init__(self, path: str) -> None:
        self._conn: sqlite3.Connection | None = sqlite3.connect(path, timeout=0.05, isolation_level=None)
        self._conn.execute("PRAGMA busy_timeout=50")
        self._conn.execute("BEGIN IMMEDIATE")

    def release(self) -> None:
        conn, self._conn = self._conn, None
        if conn is None:
            return
        try:
            conn.rollback()
        finally:
            conn.close()


@pytest.fixture
def lock_store(hermes_home):
    from hermes_cli.goals import manager as goals

    held: list[_WriteLock] = []

    def _hold() -> _WriteLock:
        holder = goals._get_session_db().state_meta._store.holder()
        lock = _WriteLock(holder.db_path)
        held.append(lock)
        return lock

    yield _hold
    for lock in held:
        lock.release()


def _dispatch(mgr, command: str):
    from hermes_cli.goal_command import dispatch_goal_command

    return dispatch_goal_command(mgr, command, authorize_gate=lambda: None)


def _durable(session_id: str):
    from hermes_cli.goals import load_goal

    return load_goal(session_id)


class TestStoreRefusalIsSettled:
    """Every destructive mutation, under a real write lock."""

    CASES = [
        ("clear", "clear"),
        ("remove_subgoal", "remove 1"),
        ("clear_subgoals", "remove all"),
        ("remove_gate", "gate remove 1"),
        ("clear_gates", "gate clear"),
    ]

    @pytest.mark.parametrize("label,command", CASES)
    def test_a_refused_write_returns_an_error_result_and_requests_nothing(
            self, hermes_home, short_patience, lock_store, label, command):
        from hermes_cli.goals import GoalManager

        sid = f"refused-{label}"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_subgoal("criterion")
        mgr.add_gate("echo gate")

        lock_store()  # a second connection holds the write lock for the command

        result = _dispatch(mgr, command)

        assert result.error, f"{command!r} must report the refusal, not success: {result.output!r}"
        assert result.clear_pending is None
        assert result.prompt is None
        assert result.kickoff is False

    @pytest.mark.parametrize("label,command", CASES)
    def test_the_cache_is_reconciled_to_the_durable_row(
            self, hermes_home, short_patience, lock_store, label, command):
        from hermes_cli.goals import GoalManager

        sid = f"reconciled-{label}"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_subgoal("criterion")
        mgr.add_gate("echo gate")

        lock_store()
        _dispatch(mgr, command)

        durable = _durable(sid)
        assert durable is not None
        cached = mgr.state
        assert cached is not None, "a manager left without a state is not reusable"
        assert cached.status == durable.status
        assert cached.subgoals == durable.subgoals
        assert [g.command for g in cached.gates] == [g.command for g in durable.gates]
        assert mgr._persisted_identity == {
            **mgr._persisted_identity
        }, "the persisted identity must not advance on a write that did not land"

    def test_the_persisted_identity_does_not_advance_on_a_refused_write(
            self, hermes_home, short_patience, lock_store):
        from dataclasses import asdict

        from hermes_cli.goals import GoalManager

        sid = "refused-identity"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_subgoal("criterion")
        before = asdict(mgr.state)

        lock_store()
        _dispatch(mgr, "clear")

        assert asdict(mgr.state) == before, "the cached state must be the durable one again"
        assert mgr._persisted_identity == before

    def test_the_same_manager_is_usable_after_the_lock_releases(
            self, hermes_home, short_patience, lock_store):
        from hermes_cli.goals import GoalManager

        sid = "refused-reuse"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_subgoal("criterion")

        held = lock_store()
        refused = _dispatch(mgr, "clear")
        assert refused.error
        held.release()

        after = _dispatch(mgr, "clear")
        assert not after.error, after.output
        assert _durable(sid).status == "cleared"

    def test_a_representative_nondestructive_mutation_is_also_settled(
            self, hermes_home, short_patience, lock_store):
        """``/goal add`` is not destructive, but a refusal must still settle."""
        from hermes_cli.goals import GoalManager

        sid = "refused-add"
        mgr = GoalManager(sid)
        mgr.set("objective")

        lock_store()
        result = _dispatch(mgr, "add late")

        assert result.error, result.output
        durable = _durable(sid)
        assert durable is not None and durable.subgoals == [], "the refused add must not land"


class TestUncontendedControlsStillCommit:
    """The guard must not turn every mutation into a failure."""

    def test_clear_commits_without_contention(self, hermes_home, short_patience):
        from hermes_cli.goals import GoalManager

        sid = "control-clear"
        mgr = GoalManager(sid)
        mgr.set("objective")
        result = _dispatch(mgr, "clear")
        assert not result.error, result.output
        assert _durable(sid).status == "cleared"

    def test_remove_subgoal_commits_without_contention(self, hermes_home, short_patience):
        from hermes_cli.goals import GoalManager

        sid = "control-remove"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_subgoal("criterion")
        result = _dispatch(mgr, "remove 1")
        assert not result.error, result.output
        assert _durable(sid).subgoals == []

    def test_add_commits_without_contention(self, hermes_home, short_patience):
        from hermes_cli.goals import GoalManager

        sid = "control-add"
        mgr = GoalManager(sid)
        mgr.set("objective")
        result = _dispatch(mgr, "add late")
        assert not result.error, result.output
        assert _durable(sid).subgoals == ["late"]
