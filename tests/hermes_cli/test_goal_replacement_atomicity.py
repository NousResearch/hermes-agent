"""A refused goal REPLACEMENT must never become durable through a later command.

Independent review finding HGA-01 on PR #149859:

    ``GoalManager.set()`` installed the proposed replacement into the live cache before the write
    succeeded. When the store refused it, the cache held a goal the row did not, and the next
    unrelated mutation — an add, a pause, a clear — wrote that rejected candidate through a
    compare-and-set that legitimately passed against the real row. The conditional write was
    correct; the candidate it was given was already contaminated.

Invariant under test:

    A replacement is published only after the store confirms it. A refused one leaves the
    previous goal authoritative in memory and on disk.

The contention here is REAL: a second SQLite connection holds the write lock across the command.
Nothing injects an exception.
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
        self._conn = sqlite3.connect(path, timeout=0.05, isolation_level=None)
        self._conn.execute("PRAGMA busy_timeout=50")
        self._conn.execute("BEGIN IMMEDIATE")

    def release(self) -> None:
        if self._conn is None:
            return
        conn, self._conn = self._conn, None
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


def _hold_and_dispatch(mgr, command: str, lock_store):
    """Hold the write lock for exactly the duration of one command, then release it."""
    lock = lock_store()
    try:
        return _dispatch(mgr, command)
    finally:
        lock.release()


class TestRefusedReplacementIsNotPublished:
    def test_refused_replacement_preserves_previous_goal(self, hermes_home, short_patience, lock_store):
        from hermes_cli.goals import GoalManager

        sid = "replacement-preserved"
        mgr = GoalManager(sid)
        mgr.set("first")

        result = _hold_and_dispatch(mgr, "second", lock_store)

        assert result.error, result.output
        assert mgr.state is not None and mgr.state.goal == "first", (
            "a refused replacement must not stay in the working state")
        assert _durable(sid).goal == "first"

    def test_refused_replacement_does_not_escape_dispatcher(self, hermes_home, short_patience, lock_store):
        from hermes_cli.goals import GoalManager

        sid = "replacement-settled"
        mgr = GoalManager(sid)
        mgr.set("first")

        result = _hold_and_dispatch(mgr, "second", lock_store)

        # A refusal is a settled command result, never a raised store error.
        assert result.error
        assert result.prompt is None
        assert result.kickoff is False
        assert result.clear_pending is None
        assert result.target_round is None

    def test_refused_replacement_requests_no_kickoff(self, hermes_home, short_patience, lock_store):
        """A refused replacement must not start a turn for a goal that was never set."""
        from hermes_cli.goals import GoalManager

        sid = "replacement-no-kickoff"
        mgr = GoalManager(sid)
        mgr.set("first")

        result = _hold_and_dispatch(mgr, "second", lock_store)

        assert result.error
        assert result.prompt is None, "no continuation may be enqueued for a refused replacement"
        assert result.kickoff is False

    @pytest.mark.parametrize("later", ["add late", "pause", "clear"])
    def test_refused_replacement_cannot_land_via_a_later_command(
            self, hermes_home, short_patience, lock_store, later):
        """The exact sequence the review demonstrated: refused replacement, then an unrelated command."""
        from hermes_cli.goals import GoalManager

        sid = f"replacement-then-{later.split()[0]}"
        mgr = GoalManager(sid)
        mgr.set("first")

        _hold_and_dispatch(mgr, "second", lock_store)

        _dispatch(mgr, later)

        durable = _durable(sid)
        assert durable is not None
        assert durable.goal == "first", (
            f"the later {later!r} committed the refused replacement 'second'")

    def test_refused_replacement_cannot_land_via_a_later_add(
            self, hermes_home, short_patience, lock_store):
        from hermes_cli.goals import GoalManager

        sid = "replacement-then-add"
        mgr = GoalManager(sid)
        mgr.set("first")

        _hold_and_dispatch(mgr, "second", lock_store)
        added = _dispatch(mgr, "add late")

        assert not added.error, added.output  # the add itself is fine
        durable = _durable(sid)
        assert durable is not None
        assert durable.goal == "first"
        assert durable.subgoals == ["late"]

    def test_refused_initial_creation_leaves_no_phantom_goal(self, hermes_home, short_patience, lock_store):
        """No row existed, so a refused create must leave nothing behind — not even a cached goal."""
        from hermes_cli.goals import GoalManager

        sid = "refused-create"
        mgr = GoalManager(sid)

        result = _hold_and_dispatch(mgr, "first", lock_store)

        assert result.error, result.output
        assert mgr.state is None, "a refused first goal must not leave a working state"
        assert _durable(sid) is None

    def test_successful_replacement_updates_persisted_identity(self, hermes_home, short_patience):
        """Uncontended replacement must still work, and must advance the identity it judges against."""
        from hermes_cli.goals import GoalManager

        sid = "replacement-ok"
        mgr = GoalManager(sid)
        mgr.set("first")
        before = mgr._persisted_identity

        mgr.set("second")

        assert _durable(sid).goal == "second"
        assert mgr._persisted_identity is not None and mgr._persisted_identity != before
        assert mgr._persisted_identity["goal"] == "second"

    def test_replacement_after_a_successful_guarded_mutation(self, hermes_home, short_patience):
        """A replacement following a committed guarded mutation is not refused as stale."""
        from hermes_cli.goals import GoalManager

        sid = "replacement-after-mutation"
        mgr = GoalManager(sid)
        mgr.set("first")
        _dispatch(mgr, "add criterion")
        assert _durable(sid).subgoals == ["criterion"]

        _dispatch(mgr, "second")

        assert _durable(sid).goal == "second"
        assert _durable(sid).subgoals == [], "a replacement starts a fresh goal"
