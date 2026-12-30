"""Persistence outcome classification, identity advancement and strict reconciliation.

Independent review findings HGA-02, HGA-03, HGA-05 and HGA-07 on PR #149859.

HGA-02 — the settlement caught the persistence base class, so an error raised AFTER a successful
commit was reported as "not saved" while the row had in fact landed. The store cannot prove a
noncommit from the exception class alone; only the write path knows whether its transaction was
still open.

HGA-03 — the best-effort branch advanced ``_persisted_identity`` when the database was absent, so
a goal that was never written became a "persisted snapshot" the next write judged against.

HGA-05 — ``load_goal`` answers ``None`` for both a missing row and an unreadable one, so a failed
reconciliation could present itself as "no goal exists" and let a later write recreate it.

HGA-07 — the nested guard detected a landed write by snapshot equality, which a refresh, a
reconciliation or an invalidation also satisfies.

Every test here asserts the observable outcome, not the exception class alone.
"""

from __future__ import annotations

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


def _dispatch(mgr, command: str):
    from hermes_cli.goal_command import dispatch_goal_command

    return dispatch_goal_command(mgr, command, authorize_gate=lambda: None)


def _durable(session_id: str):
    from hermes_cli.goals import load_goal

    return load_goal(session_id)


class _LateFailure:
    """Raise from the write AFTER the real write returned: the commit has landed."""

    def __init__(self, monkeypatch, error) -> None:
        from hermes_cli.goals import manager as goals

        self._error = error
        self._real = goals.write_goal

        def late_failure(db, key, state, new_blocker, *, expected=None, outcome=None):
            self._real(db, key, state, new_blocker, expected=expected, outcome=outcome)
            raise error

        monkeypatch.setattr(goals, "write_goal", late_failure)


class TestUncertainOutcomeIsNotReportedAsNoncommit:
    def test_post_commit_error_is_not_reported_as_noncommit(self, hermes_home, monkeypatch):
        from persistence.core.errors import TransientStoreError

        from hermes_cli.goals import GoalManager

        sid = "post-commit"
        mgr = GoalManager(sid)
        mgr.set("objective")

        _LateFailure(monkeypatch, TransientStoreError("injected after the write returned"))
        result = _dispatch(mgr, "clear")

        assert result.error
        assert "not saved" not in result.output, (
            f"a committed clear was denied: {result.output!r}")
        assert "could not confirm" in result.output
        # The row proves the write landed; the report must not contradict it.
        assert _durable(sid).status == "cleared"

    def test_unknown_outcome_does_not_emit_effects(self, hermes_home, monkeypatch):
        from persistence.core.errors import TransientStoreError

        from hermes_cli.goals import GoalManager

        sid = "post-commit-effects"
        mgr = GoalManager(sid)
        mgr.set("objective")

        _LateFailure(monkeypatch, TransientStoreError("injected after the write returned"))
        result = _dispatch(mgr, "clear")

        assert result.error
        assert result.clear_pending is None
        assert result.target_round is None
        assert result.prompt is None
        assert result.kickoff is False

    def test_post_commit_error_does_not_retry_the_mutation(self, hermes_home, monkeypatch):
        from persistence.core.errors import TransientStoreError

        from hermes_cli.goals import GoalManager

        sid = "no-retry"
        mgr = GoalManager(sid)
        mgr.set("objective")
        calls = {"n": 0}

        def late_failure(db, key, state, new_blocker, *, expected=None, outcome=None):
            calls["n"] += 1
            raise TransientStoreError("injected after the write returned")

        monkeypatch.setattr("hermes_cli.goals.manager.write_goal", late_failure)
        result = _dispatch(mgr, "clear")

        assert result.error
        assert calls["n"] == 1, f"an ambiguous commit was retried {calls['n']} times"

    def test_store_refusal_preserves_the_original_cause(self, hermes_home, monkeypatch):
        """A proven noncommit is chained, so the operator sees the store's own message."""
        from persistence.core.errors import TransientStoreError

        from hermes_cli.goals import GoalManager

        sid = "cause"
        mgr = GoalManager(sid)
        mgr.set("objective")

        cause = TransientStoreError("the disk is on fire")

        def refused(db, key, state, new_blocker, *, expected=None, outcome=None):
            if outcome is not None:
                outcome.rolled_back()
                outcome.attempt_settled(True)
            raise cause

        monkeypatch.setattr("hermes_cli.goals.manager.write_goal", refused)
        result = _dispatch(mgr, "clear")

        assert result.error
        assert "the disk is on fire" in result.output

    def test_mark_done_preserves_an_unknown_outcome(self, hermes_home, monkeypatch):
        from persistence.core.errors import TransientStoreError

        from hermes_cli.goals import GoalManager
        from hermes_cli.goals.manager import GoalOutcomeUnknown

        sid = "mark-done-unknown"
        mgr = GoalManager(sid)
        mgr.set("objective")

        _LateFailure(monkeypatch, TransientStoreError("injected after the write returned"))
        with pytest.raises(GoalOutcomeUnknown):
            mgr.mark_done("done")

        # The row landed; the manager must not claim otherwise or keep an uncommitted snapshot.
        assert _durable(sid).status == "done"
        assert mgr.state is not None and mgr.state.status == "done"


class TestIdentityOnlyAdvancesOnConfirmedWrite:
    def test_missing_database_does_not_advance_identity(self, hermes_home, monkeypatch):
        from hermes_cli.goals import GoalManager
        from hermes_cli.goals import manager as goals

        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        mgr = GoalManager("no-db")

        mgr.set("probe")

        assert mgr.state is not None and mgr.state.goal == "probe"  # working state survives
        assert mgr._persisted_identity is None, (
            "a goal that was never written must not be a persisted snapshot")

    def test_memory_only_goal_is_not_a_persisted_snapshot(self, hermes_home, monkeypatch):
        """The bootstrap window is preserved, but it must not read as durability."""
        from hermes_cli.goals import GoalManager
        from hermes_cli.goals import manager as goals

        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        mgr = GoalManager("memory-only")
        mgr.set("in memory only")
        assert mgr._persisted_identity is None

        monkeypatch.setattr(goals, "_get_session_db", real)
        # With the store back, the manager re-reads the real row rather than assuming its own.
        mgr.refresh()
        assert mgr.state is None and mgr._persisted_identity is None

    def test_database_recovery_does_not_invent_a_row(self, hermes_home, monkeypatch):
        from hermes_cli.goals import GoalManager
        from hermes_cli.goals import manager as goals

        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        mgr = GoalManager("recovery")
        mgr.set("unpersisted")

        monkeypatch.setattr(goals, "_get_session_db", real)
        mgr.refresh()
        assert _durable("recovery") is None

    def test_best_effort_save_cannot_confirm_persistence(self, hermes_home, monkeypatch):
        """The dropped-write warning is emitted and nothing is claimed as persisted."""
        from hermes_cli.goals import GoalManager
        from hermes_cli.goals import manager as goals

        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        mgr = GoalManager("dropped")
        mgr.set("first")
        assert mgr._persisted_identity is None

        mgr.set("second")
        assert mgr._persisted_identity is None


class TestReconciliationIsNotAbsence:
    def test_a_broken_store_is_not_reported_as_no_goal(self, hermes_home, monkeypatch):
        from hermes_cli.goals import manager as goals

        class Broken:
            class state_meta:
                @staticmethod
                def get(key):
                    raise RuntimeError("disk went away")

        status, state = goals.read_goal_strict("anything", goals._get_session_db, goals.GoalState.from_json)
        assert status is goals.GoalRowStatus.ABSENT  # baseline: a real absence

        monkeypatch.setattr(goals, "_get_session_db", lambda: Broken())
        status, state = goals.read_goal_strict("anything", goals._get_session_db, goals.GoalState.from_json)
        assert status is goals.GoalRowStatus.UNAVAILABLE, "a read failure was reported as absence"
        assert state is None

    def test_a_corrupt_row_is_not_reported_as_no_goal(self, hermes_home, monkeypatch):
        from hermes_cli.goals import manager as goals

        class Corrupt:
            class state_meta:
                @staticmethod
                def get(key):
                    return "{not json"

        monkeypatch.setattr(goals, "_get_session_db", lambda: Corrupt())
        status, _ = goals.read_goal_strict("corrupt", goals._get_session_db, goals.GoalState.from_json)
        assert status is goals.GoalRowStatus.INVALID

    def test_refusal_followed_by_read_failure_invalidates_the_manager(self, hermes_home, monkeypatch):
        """A refusal whose reconciliation cannot read the row must not leave usable authority."""
        from persistence.core.errors import TransientStoreError

        from hermes_cli.goals import GoalManager
        from hermes_cli.goals import manager as goals

        sid = "invalidate"
        mgr = GoalManager(sid)
        mgr.set("objective")
        assert mgr._authority_invalid is False

        class Broken:
            class state_meta:
                @staticmethod
                def get(key):
                    raise RuntimeError("the store stopped answering")

        real = goals._get_session_db
        real_write = goals.write_goal

        def refused(db, key, state, new_blocker, *, expected=None, outcome=None):
            if outcome is not None:
                outcome.rolled_back()
                outcome.attempt_settled(True)
            raise TransientStoreError("refused")

        monkeypatch.setattr(goals, "write_goal", refused)
        monkeypatch.setattr(goals, "_get_session_db", lambda: Broken())
        result = _dispatch(mgr, "clear")

        assert result.error
        assert mgr._authority_invalid is True

        # It holds no authority, so it must not settle a clear: no success, and no write.
        # The store answers again and the write path is the real one; only the manager's own
        # authority state can refuse now.
        monkeypatch.setattr(goals, "_get_session_db", real)
        monkeypatch.setattr(goals, "write_goal", real_write)
        with pytest.raises(goals.GoalStoreUnavailable):
            mgr.clear()
        durable = _durable(sid)
        assert durable is not None and durable.status == "active", (
            "an invalid manager must not write at all")

    def test_a_successful_refresh_restores_usability(self, hermes_home, monkeypatch):
        from persistence.core.errors import TransientStoreError

        from hermes_cli.goals import GoalManager
        from hermes_cli.goals import manager as goals

        sid = "restored"
        mgr = GoalManager(sid)
        mgr.set("objective")

        class Broken:
            class state_meta:
                @staticmethod
                def get(key):
                    raise RuntimeError("down")

        real = goals._get_session_db
        real_write = goals.write_goal

        def refused(db, key, state, new_blocker, *, expected=None, outcome=None):
            if outcome is not None:
                outcome.rolled_back()
                outcome.attempt_settled(True)
            raise TransientStoreError("refused")

        monkeypatch.setattr(goals, "write_goal", refused)
        monkeypatch.setattr(goals, "_get_session_db", lambda: Broken())
        _dispatch(mgr, "clear")
        assert mgr._authority_invalid is True

        monkeypatch.setattr(goals, "_get_session_db", real)
        monkeypatch.setattr(goals, "write_goal", real_write)
        mgr.refresh()

        assert mgr._authority_invalid is False
        assert mgr.state is not None and mgr.state.goal == "objective"
        assert not _dispatch(mgr, "clear").error


class TestNestedGuardAuthority:
    def test_outermost_guard_exits_with_expected_authority(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "outermost"
        mgr = GoalManager(sid)
        mgr.set("objective")
        before = mgr._persisted_identity

        with mgr.unless_replaced():
            mgr.add_subgoal("criterion")

        # The write landed, so the persisted identity moved — but the guard is OVER. Carrying its
        # judged identity into the next command would make an unguarded save judge against a
        # snapshot it never took (R3/R7 HGA-22), so the exit releases it and the persisted
        # identity is what a later save compares against.
        assert mgr._persisted_identity != before
        assert mgr._judged is None

    def test_nested_refresh_does_not_grant_new_authority(self, hermes_home, monkeypatch):
        """A refresh inside a guard moves the identity but is not a local commit."""
        from hermes_cli.goals import GoalManager
        from hermes_cli.goals import manager as goals

        sid = "nested-refresh"
        mgr = GoalManager(sid)
        mgr.set("objective")

        outer, commits = mgr._judged, mgr._writes_committed
        with mgr.unless_replaced():
            mgr.refresh()
            # A refresh is not a write: the counter must not move.
            assert mgr._writes_committed == commits
        # The caller's own snapshot is restored, not the refreshed one.
        assert mgr._judged == outer

    def test_nested_refusal_does_not_advance_the_outer_snapshot(self, hermes_home, monkeypatch):
        from persistence.core.errors import TransientStoreError

        from hermes_cli.goals import GoalManager
        from hermes_cli.goals import manager as goals

        sid = "nested-refusal"
        mgr = GoalManager(sid)
        mgr.set("objective")

        def refused(db, key, state, new_blocker, *, expected=None, outcome=None):
            if outcome is not None:
                outcome.rolled_back()
                outcome.attempt_settled(True)
            raise TransientStoreError("refused")

        monkeypatch.setattr(goals, "write_goal", refused)

        outer, commits = mgr._judged, mgr._writes_committed
        with mgr.unless_replaced():
            with pytest.raises(goals.GoalStoreUnavailable):
                with mgr.unless_replaced():
                    mgr.add_subgoal("criterion")
            assert mgr._writes_committed == commits
            # The enclosing block is still guarded: an inner settlement must not clear it.
            assert mgr._judged is not None, "an inner refusal left the enclosing block unguarded"
        assert mgr._judged == outer

    def test_nested_supersession_does_not_adopt_the_competing_writer(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "nested-supersede"
        GoalManager(sid).set("objective")
        stale = GoalManager(sid)
        GoalManager(sid).pause()  # the competing writer wins

        with stale.unless_replaced():
            outer, commits = stale._judged, stale._writes_committed
            with pytest.raises(RuntimeError):
                stale.add_subgoal("criterion")
            assert stale._writes_committed == commits
            # The refusal refreshes to the row that won, but the enclosing block keeps its snapshot.
            assert stale._persisted_identity != outer
            assert stale._persisted_identity["status"] == "paused"
            assert stale._judged == outer

    def test_nested_commit_advances_the_outer_snapshot(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "nested-commit"
        mgr = GoalManager(sid)
        mgr.set("objective")

        with mgr.unless_replaced():
            before = mgr._writes_committed
            mgr.add_subgoal("inner")
            assert mgr._writes_committed == before + 1
            mgr.add_subgoal("second")  # would be refused against a stale outer snapshot

        assert _durable(sid).subgoals == ["inner", "second"]
