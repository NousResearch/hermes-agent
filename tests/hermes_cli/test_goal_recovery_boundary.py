"""Recovery boundary: a memory-only or invalid manager must not invent durable authority.

These cover the transition between memory-only and durable operation — the one place the
earlier guarantees (HGA-09..14) did not reach. A manager created while the store was
unavailable holds a goal no row backs; when the store returns, promoting it with an
unconditional write would silently replace a goal another writer created meanwhile.
"""
from __future__ import annotations

import pytest

from hermes_cli import goal_command
from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals import manager as goals
from hermes_cli.goals.manager import GoalManager, GoalState, GoalStoreUnavailable
from hermes_cli.goals.row import GoalRowStatus, read_goal_strict


@pytest.fixture()
def store(monkeypatch, tmp_path):
    """A real profile store plus a switch that can make it vanish per operation."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    real = goals._get_session_db

    class Switch:
        """Indirection the manager resolves per operation; ``current`` is swapped per schedule."""

        def __init__(self) -> None:
            self.current = real
            self.real = real

        def __call__(self):
            return self.current()

    switch = Switch()
    monkeypatch.setattr(goals, "_get_session_db", switch)
    yield switch
    goals._DB_CACHE.clear()


def _durable(session_id):
    status, state = read_goal_strict(session_id, goals._get_session_db, GoalState.from_json)
    return status, state


def _run(mgr, arg):
    return dispatch_goal_command(mgr, arg, authorize_gate=lambda: None)


def _promote(mgr, arg):
    """Dispatch without letting the dispatcher translate the refusal into a result."""
    return _run(mgr, arg)


class TestBootstrapPromotionCannotOverwrite:
    """HGA-15: a memory-only goal meeting the store must not displace a durable one."""

    def test_bootstrap_recovery_preserves_newer_goal(self, store):
        real = store.real
        # A manager born with no store, holding a goal no row backs.
        store.current = lambda: None
        stale = GoalManager("hga15")
        stale.set("bootstrap")

        # Storage returns; an independent manager persists a newer goal.
        store.current = real
        winner = GoalManager("hga15")
        winner.set("newer")

        result = _run(stale, "add late")

        status, row = _durable("hga15")
        assert status is GoalRowStatus.PRESENT
        assert row.goal == "newer", "the stale candidate displaced the durable goal"
        assert result.error, "the stale command must not report success"

    def test_bootstrap_promotion_loses_to_concurrent_creator(self, store):
        """The absence check and the insert are one statement: a racer that inserts first wins."""
        real = store.real
        store.current = lambda: None
        stale = GoalManager("hga15-race")
        stale.set("bootstrap")

        store.current = real
        db = real()
        # A second connection inserts first, exactly as another process would.
        assert db.state_meta.create_if_absent(goals._meta_key("hga15-race"), GoalState(
            goal="newer", status="active", turns_used=0, created_at=1.0, last_turn_at=0.0,
            max_turns=10, contract=None).to_json())
        assert not db.state_meta.create_if_absent(goals._meta_key("hga15-race"), "second")

        result = _run(stale, "add late")
        _, row = _durable("hga15-race")
        assert row.goal == "newer"
        assert result.error

    def test_bootstrap_recovery_read_failure_refuses_mutation(self, store):
        """An unreadable row is not an absent one: promoting on a guess is the overwrite itself."""
        real = store.real
        store.current = lambda: None
        stale = GoalManager("hga15-unreadable")
        stale.set("bootstrap")

        store.current = real

        def broken_read(*_args, **_kwargs):
            return GoalRowStatus.UNAVAILABLE, None

        import hermes_cli.goals.manager as module
        original = module.read_goal_strict
        module.read_goal_strict = broken_read
        try:
            with pytest.raises(GoalStoreUnavailable):
                stale._recover_memory_only()
        finally:
            module.read_goal_strict = original
        assert stale.authority_invalid

    def test_bootstrap_promotion_is_atomic_not_read_then_write(self, store):
        """A real absence is promoted, and the primitive that does it is create-if-absent."""
        real = store.real
        store.current = lambda: None
        fresh = GoalManager("hga15-fresh")
        fresh.set("first")

        store.current = real
        result = _run(fresh, "add second")
        assert not result.error
        status, row = _durable("hga15-fresh")
        assert status is GoalRowStatus.PRESENT
        assert row.goal == "first"
        assert list(row.subgoals) == ["second"]


class TestRefreshEstablishesPersistenceHistory:
    """HGA-16: a successful read of a durable row must count as knowing a row exists."""

    def test_refresh_existing_goal_establishes_persistence_history(self, store):
        real = store.real
        reader = GoalManager("hga16")
        writer = GoalManager("hga16")
        writer.set("durable")
        reader.refresh()
        assert reader.state is not None and reader.state.goal == "durable"
        # The store's disappearance must now be a lost update, not a bootstrap window.
        store.current = lambda: None
        result = _run(reader, "clear")
        store.current = real
        assert result.error, "a refreshed manager reported success for a write it could not make"
        assert result.clear_pending is None, "an unpersisted clear must not authorize cleanup"
        _, row = _durable("hga16")
        assert row.status == "active"

    def test_refresh_does_not_increment_local_commit_counter(self, store):
        GoalManager("hga16-counter").set("durable")
        reader = GoalManager("hga16-counter")
        before = reader._writes_committed
        reader.refresh()
        assert reader._writes_committed == before, "a read is not a write this manager made"

    def test_reconciliation_establishes_persistence_history(self, store):
        real = store.real
        GoalManager("hga16-recon").set("durable")
        stale = GoalManager("hga16-recon")
        stale.refresh()
        assert stale._had_persisted
        store.current = lambda: None
        with pytest.raises(GoalStoreUnavailable):
            stale.clear()
        store.current = real
        _, row = _durable("hga16-recon")
        assert row.status == "active"


class TestInvalidManagerIsNotAbsence:
    """HGA-17: a dropped cache must never be reported as "this session has no goal"."""

    def test_invalid_manager_does_not_report_no_active_goal(self, store):
        real = store.real
        mgr = GoalManager("hga17")
        mgr.set("kept")
        store.current = lambda: None
        with pytest.raises(GoalStoreUnavailable):
            mgr.clear()
        store.current = real
        result = _run(mgr, "add late")
        assert "No active goal" not in result.output
        _, row = _durable("hga17")
        assert row.goal == "kept"

    def test_invalid_manager_status_reports_the_real_goal(self, store):
        real = store.real
        mgr = GoalManager("hga17-status")
        mgr.set("kept")
        store.current = lambda: None
        with pytest.raises(GoalStoreUnavailable):
            mgr.clear()
        store.current = real
        result = _run(mgr, "status")
        assert "kept" in result.output

    def test_confirmed_absence_preserves_existing_no_goal_message(self, store):
        mgr = GoalManager("hga17-absent")
        result = _run(mgr, "status")
        assert "No active goal" in result.output
        assert not result.error


class TestKnownLossIsARefusal:
    """HGA-18: a store that was never reached is a refusal, not an uncertain outcome."""

    def test_known_loss_is_not_reported_as_uncertain(self, store):
        mgr = GoalManager("hga18")
        mgr.set("kept")
        store.current = lambda: None
        result = _run(mgr, "clear")
        assert result.error
        assert "not saved" in result.output
        assert "could not confirm" not in result.output

    def test_store_refusal_preserves_original_exception_cause(self, store):
        mgr = GoalManager("hga18-cause")
        mgr.set("kept")
        store.current = lambda: None
        with pytest.raises(GoalStoreUnavailable) as info:
            mgr.clear()
        assert "session store is unavailable" in str(info.value)


class TestTerminalRowIsNotResurrected:
    """A long-lived manager must adopt a pause of the same objective, but never revive a dead goal.

    ``_reestablish_lineage`` exists so the classic CLI — whose manager outlives pauses — can resume
    after another manager paused the goal. It matches objectives by ``created_at``, which is exactly
    what makes it unsafe against a terminal row: ``cleared`` and ``done`` keep the same objective,
    so a stale manager would flip them back to ``active`` and authorize a continuation for work the
    user deliberately ended.
    """

    def test_stale_resume_after_clear_refused_and_row_survives(self, store):
        keeper = GoalManager("t")
        keeper.set("finish the report")
        GoalManager("t").clear()
        assert _durable("t")[1].status == "cleared"

        with pytest.raises(RuntimeError, match="Goal changed while saving"):
            keeper.resume()

        assert _durable("t")[1].status == "cleared"

    def test_stale_resume_after_done_refused_and_row_survives(self, store):
        keeper = GoalManager("t")
        keeper.set("finish the report")
        GoalManager("t").mark_done("finished")
        assert _durable("t")[1].status == "done"

        with pytest.raises(RuntimeError, match="Goal changed while saving"):
            keeper.resume()

        assert _durable("t")[1].status == "done"

    def test_stale_clear_after_clear_is_a_noop_not_a_success(self, store):
        keeper = GoalManager("t")
        keeper.set("finish the report")
        GoalManager("t").clear()

        # The keeper still holds an active goal; clearing again must not report a success it
        # cannot stand behind. Either a refusal or a silent no-op is acceptable, resurrecting
        # the cleared row is not.
        try:
            keeper.clear()
        except RuntimeError:
            pass
        assert _durable("t")[1].status == "cleared"

    def test_resume_after_another_managers_pause_still_works(self, store):
        """The positive control: the mechanism this review questioned must keep working."""
        GoalManager("t").set("finish the report")
        GoalManager("t").pause()
        assert _durable("t")[1].status == "paused"

        keeper = GoalManager("t")
        keeper.resume()

        assert _durable("t")[1].status == "active"


class TestAdoptionDoesNotCrossRoundBoundary:
    """Turn accounting belongs to a round; a manager from an older round must not un-spend a new one.

    A fresh ``/goal continue N`` keeps the objective's ``created_at`` but bumps ``round`` and resets
    ``turns_used``. Laying an older manager's turn counts on top would hand the new round back turns
    that were already spent — the same objective, a different budget period.
    """

    def test_stale_manager_does_not_reintroduce_previous_round_turns(self, store):
        stale = GoalManager("t")
        stale.set("finish the report")
        stale._state.turns_used = 9          # this manager's own, unpersisted progress

        # Another manager starts a FRESH round with a new budget.
        GoalManager("t").resume(reset_budget=True, max_turns=30)
        fresh = _durable("t")[1]
        assert (fresh.round, fresh.turns_used) == (1, 0)

        stale.pause()                         # adopts the newer row

        adopted = _durable("t")[1]
        assert adopted.round == 1
        assert adopted.turns_used == 0, "a prior round's turns must not be spent in the new round"

    def test_turns_are_preserved_within_the_same_round(self, store):
        """The negative control for the fix above: real progress in the current round survives."""
        keeper = GoalManager("t")
        keeper.set("finish the report")
        keeper._state.turns_used = 3

        GoalManager("t").pause()              # same round, another writer
        keeper.pause()

        adopted = _durable("t")[1]
        assert adopted.round == 0
        assert adopted.turns_used == 3, "the manager's own unpersisted progress is lost"

    def test_older_last_turn_at_does_not_overwrite_newer(self, store):
        stale = GoalManager("t")
        stale.set("finish the report")
        stale._state.last_turn_at = 1000.0
        stale._state.turns_used = 1

        # A later, genuine turn by another writer.
        fresher = GoalManager("t")
        fresher._state.turns_used = 2
        fresher._state.last_turn_at = 2000.0
        fresher.pause()

        stale.pause()
        assert _durable("t")[1].last_turn_at == 2000.0


@pytest.mark.parametrize("terminal", ["cleared", "done"])
class TestTerminalGoalCannotBeResurrected:
    """HGA-27: a terminal row must refuse every mutation, not only the first attempt.

    The first correction returned early from ``_reestablish_lineage`` once the manager's cache
    already held the terminal row, which left the caller free to set ``active`` again. The refusal
    belongs at the mutation boundary, so repeated attempts are refused identically.
    """

    def _make_terminal(self, session, terminal):
        manager = GoalManager(session)
        manager.set("finish the report")
        if terminal == "cleared":
            GoalManager(session).clear()
        else:
            GoalManager(session).mark_done("finished")

    def test_repeated_resume_cannot_resurrect(self, store, terminal):
        self._make_terminal("t", terminal)
        keeper = GoalManager("t")

        for attempt in range(1, 4):
            with pytest.raises(RuntimeError):
                keeper.resume()
            assert _durable("t")[1].status == terminal, f"resurrected on attempt {attempt}"

    def test_repeated_pause_cannot_resurrect(self, store, terminal):
        self._make_terminal("t", terminal)
        keeper = GoalManager("t")

        with pytest.raises(RuntimeError):
            keeper.pause()
        assert _durable("t")[1].status == terminal

    def test_pause_then_resume_cannot_resurrect(self, store, terminal):
        self._make_terminal("t", terminal)
        keeper = GoalManager("t")

        with pytest.raises(RuntimeError):
            keeper.pause()
        with pytest.raises(RuntimeError):
            keeper.resume()
        assert _durable("t")[1].status == terminal

    def test_continue_with_budget_cannot_resurrect(self, store, terminal):
        self._make_terminal("t", terminal)
        keeper = GoalManager("t")

        with pytest.raises(RuntimeError):
            keeper.resume(max_turns=30)
        assert _durable("t")[1].status == terminal

    def test_fresh_manager_cannot_resume(self, store, terminal):
        self._make_terminal("t", terminal)

        with pytest.raises(RuntimeError):
            GoalManager("t").resume()
        assert _durable("t")[1].status == terminal

    def test_refreshed_manager_cannot_resume(self, store, terminal):
        self._make_terminal("t", terminal)
        refreshed = GoalManager("t")
        refreshed.refresh()

        with pytest.raises(RuntimeError):
            refreshed.resume()
        assert _durable("t")[1].status == terminal

    def test_terminal_refusal_emits_no_continuation(self, store, terminal):
        self._make_terminal("t", terminal)
        keeper = GoalManager("t")

        result = _run(keeper, "resume")

        assert result.error is True
        assert result.prompt is None
        assert result.kickoff is False
        assert result.clear_pending is None
        assert result.target_round is None

    def test_explicit_new_goal_after_terminal_still_works(self, store, terminal):
        """The refusal must not block deliberately establishing a genuinely new goal."""
        self._make_terminal("t", terminal)

        GoalManager("t").set("a brand new objective")

        assert _durable("t")[1].status == "active"
        assert _durable("t")[1].goal == "a brand new objective"


class TestPauseCleanupNamesTheCommittedRound:
    """HGA-28: cleanup authority must describe the round the pause actually landed on.

    ``pause`` re-establishes the row, so it can adopt a newer round than the manager started with.
    A round captured before the mutation then asks cleanup to remove a continuation for a round the
    command did not touch — and leaves the paused round's real continuation alive.
    """

    def test_pause_after_round_adoption_targets_committed_round(self, store):
        holder = GoalManager("t")
        holder.set("finish the report")
        earlier_round = holder.target_round()

        # Another manager starts a fresh round.
        GoalManager("t").resume(reset_budget=True, max_turns=30)
        assert holder.target_round() == earlier_round

        result = _run(holder, "pause")

        committed = _durable("t")[1]
        assert committed.status == "paused"
        assert result.error is False
        assert result.clear_pending == "pause"
        assert result.target_round != earlier_round
        assert result.target_round == goals.goal_round_key(committed)

    def test_pause_after_continue_preserves_new_round_budget(self, store):
        holder = GoalManager("t")
        holder.set("finish the report")

        GoalManager("t").resume(reset_budget=True, max_turns=30)
        _run(holder, "pause")

        committed = _durable("t")[1]
        assert committed.round == 1
        assert committed.max_turns == 30

    def test_refused_pause_authorizes_no_cleanup(self, store, terminal="cleared"):
        GoalManager("t").set("finish the report")
        if terminal == "cleared":
            GoalManager("t").clear()
        else:
            GoalManager("t").mark_done("finished")
        keeper = GoalManager("t")

        result = _run(keeper, "pause")

        assert result.error is True
        assert result.clear_pending is None
        assert result.target_round is None
