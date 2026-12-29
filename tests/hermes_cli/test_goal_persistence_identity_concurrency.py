"""Concurrency qualification: independent stores, barriers, durable assertions.

The persistence identity fence (`_persisted_identity` + `unless_replaced`) is
only meaningful if it holds when two writers are genuinely independent. These
tests exercise that directly:

- **Cross-connection** — two `Persistence` handles over the same database file,
  each used by its own manager, so a write through one must invalidate the
  other's snapshot.
- **Barrier-synchronised** — threads released together, not staggered by sleeps,
  so both writers really do contend for the same row.

Durable state is always re-read through a handle that did NOT perform the write.
"""

from __future__ import annotations

import os
import threading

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


def _second_store(home):
    """An independent Persistence handle over the same database file."""
    from pathlib import Path

    from persistence_assembly import open_persistence, profile_scope

    return open_persistence(profile_scope(home=Path(home)), eager=True)


class _StoreSwitcher:
    """Route `manager._get_session_db()` to a chosen handle per operation."""

    def __init__(self, monkeypatch, home):
        from hermes_cli.goals import manager as goals

        self._goals = goals
        self._home = home
        self.store_a = _second_store(home)
        self.store_b = _second_store(home)
        self.current = self.store_a
        monkeypatch.setattr(goals, "_get_session_db", lambda: self.current)

    def use_a(self):
        self.current = self.store_a

    def use_b(self):
        self.current = self.store_b


class TestCrossConnectionFence:
    def test_a_write_through_one_store_invalidates_another(self, hermes_home, monkeypatch):
        sw = _StoreSwitcher(monkeypatch, hermes_home)
        from hermes_cli.goals import GoalManager, load_goal

        sw.use_a()
        mgr_a = GoalManager("cross-conn")
        mgr_a.set("objective A")

        # A second, independent store replaces the goal.
        sw.use_b()
        GoalManager("cross-conn").set("objective B")

        # A's snapshot is now stale and its write must be refused.
        sw.use_a()
        with pytest.raises(RuntimeError):
            mgr_a.pause()

        sw.use_b()
        durable = load_goal("cross-conn")
        assert durable is not None
        assert durable.goal == "objective B", f"a cross-connection stale write landed: {durable.goal!r}"
        assert durable.status == "active"

    def test_both_handles_see_the_same_committed_row(self, hermes_home, monkeypatch):
        sw = _StoreSwitcher(monkeypatch, hermes_home)
        from hermes_cli.goals import GoalManager, load_goal

        sw.use_a()
        GoalManager("shared-row").set("objective")

        sw.use_b()
        assert load_goal("shared-row") is not None, "an independent handle must see the committed row"
        assert load_goal("shared-row").goal == "objective"


class TestBarrierSynchronisedContention:
    def test_concurrent_mutation_and_pause_leave_a_coherent_row(self, hermes_home, monkeypatch):
        """Two writers released together: the row ends in one of the legal states, never a blend."""
        from hermes_cli.goals import GoalManager, load_goal

        mgr = GoalManager("barrier-race")
        mgr.set("objective")

        results: dict[str, object] = {}
        barrier = threading.Barrier(2)

        def writer(name, fn):
            barrier.wait(timeout=10)
            try:
                fn()
                results[name] = "ok"
            except Exception as exc:  # recording the refusal is the point
                results[name] = type(exc).__name__

        t1 = threading.Thread(target=writer, args=("pause", lambda: mgr.pause()))
        t2 = threading.Thread(target=writer, args=("resume", lambda: mgr.resume()))
        t1.start(); t2.start(); t1.join(timeout=15); t2.join(timeout=15)

        durable = load_goal("barrier-race")
        assert durable is not None, "the row must survive contention"
        assert durable.status in {"active", "paused"}, f"unexpected status after contention: {durable.status!r}"
        assert durable.goal == "objective", "contention must not corrupt the objective"

    def test_two_managers_racing_on_the_same_goal_never_double_land(self, hermes_home):
        """Both start from generation-1; at most one of their writes may commit."""
        from hermes_cli.goals import GoalManager, load_goal

        GoalManager("double-land").set("objective")

        first = GoalManager("double-land")
        second = GoalManager("double-land")

        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        lock = threading.Lock()

        def attempt(mgr, label):
            barrier.wait(timeout=10)
            try:
                # A mutation that actually changes the serialized state. A
                # no-op mutation (e.g. set_contract(GoalContract()) on a goal
                # that already has the default contract) writes identical bytes,
                # so the CAS matches trivially and proves nothing.
                mgr.add_gate(f"echo {label}")
                with lock:
                    outcomes.append(f"{label}:ok")
            except Exception as exc:
                with lock:
                    outcomes.append(f"{label}:{type(exc).__name__}")

        t1 = threading.Thread(target=attempt, args=(first, "first"))
        t2 = threading.Thread(target=attempt, args=(second, "second"))
        t1.start(); t2.start(); t1.join(timeout=15); t2.join(timeout=15)

        durable = load_goal("double-land")
        assert durable is not None
        assert durable.goal == "objective", "a racing write must not revert the objective"

        # At most one "ok": the second writer's snapshot must have gone stale.
        oks = [o for o in outcomes if o.endswith(":ok")]
        assert len(oks) <= 1, f"both writers committed from the same snapshot: {outcomes}"


class TestIdentityLifecycle:
    """The `_persisted_identity` contract itself."""

    def test_identity_tracks_successful_writes(self, hermes_home):
        from hermes_cli.goals import GoalManager

        mgr = GoalManager("identity-lifecycle")
        mgr.set("objective")
        after_set = mgr._persisted_identity
        assert after_set is not None
        assert after_set["goal"] == "objective"

        mgr.add_subgoal("criterion")
        after_add = mgr._persisted_identity
        assert after_add is not None
        assert after_add != after_set, "a committed write must advance the persisted identity"

    def test_a_refused_write_does_not_advance_identity(self, hermes_home):
        from hermes_cli.goals import GoalManager

        GoalManager("identity-refused").set("objective A")
        stale = GoalManager("identity-refused")
        before = stale._persisted_identity

        GoalManager("identity-refused").set("objective B")

        with pytest.raises(RuntimeError):
            stale.pause()

        # A refusal must not adopt the REFUSED mutation. `_mutate` refreshes on
        # supersede, so the manager should end up on the durable row -- which is
        # the newer goal, not its own rejected state.
        assert stale._persisted_identity is not None
        assert stale._persisted_identity["goal"] == "objective B", (
            "after a refusal the manager must resynchronise to the durable row, "
            f"got {stale._persisted_identity['goal']!r}"
        )
        assert stale._persisted_identity != before, "refresh should have advanced the baseline"

    def test_refresh_resynchronises_identity_to_the_durable_row(self, hermes_home):
        from hermes_cli.goals import GoalManager

        GoalManager("identity-refresh").set("objective A")
        stale = GoalManager("identity-refresh")

        GoalManager("identity-refresh").set("objective B")
        stale.refresh()

        assert stale._persisted_identity is not None
        assert stale._persisted_identity["goal"] == "objective B", (
            "refresh must adopt the durable row as the new identity baseline"
        )
        # And a subsequent write on the refreshed manager must now be accepted.
        stale.pause()
        assert stale.superseded is False
