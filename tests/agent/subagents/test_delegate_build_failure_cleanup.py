#!/usr/bin/env python3
"""A failed batch construction must not leak half-built children or eat the one-shot budget.

``delegate_task`` charges the one-shot spawn budget BEFORE building children (atomic
check-and-charge against concurrent calls) and ``_build_children`` aborts mid-loop when a
child fails to construct (e.g. provider preflight that passed for the batch turns out to
fail per-child). Two consequences, both fixed here:

* the charged budget stuck even though nothing ran — one failed call could permanently
  exhaust ``delegation.oneshot_max_children`` for the whole one-shot run;
* the already-built siblings were dropped on the floor without ``close()`` — their
  dedicated SessionDB handles, task resources and parent attachments leaked.
"""

import json
import unittest
from unittest.mock import MagicMock, patch

import pytest

from agent.subagents import spawn
from agent.subagents.routes import TaskRoute
from agent.subagents.spawn import _build_children, delegate_task

GOAL_A = "Refactor the login handler to use the new session helper"
GOAL_B = "Write regression tests for the session expiry watcher"

_CREDS = {
    "model": "test/model", "provider": "openrouter", "base_url": "https://openrouter.ai/api/v1",
    "api_key": "k", "api_mode": "chat_completions", "request_overrides": None,
}

# Upstream routes each task through a TaskRoute (creds + owning config block); the batch
# builder consumes ``routes[i]`` per task, so every task under test gets its own route.
_ROUTE = TaskRoute(creds=_CREDS, routing_cfg={})


class TestBuildFailureClosesPartialChildren(unittest.TestCase):
    """``_build_children`` must close the children it already built when a later task fails."""

    def test_partial_children_closed_on_midway_valueerror(self):
        built = MagicMock(name="child-0")
        with patch.object(spawn, "_build_child_preserving_parent_tools", side_effect=[built, ValueError("no endpoint")]):
            children, err = _build_children(
                [{"goal": GOAL_A}, {"goal": GOAL_B}], [], [_ROUTE, _ROUTE], top_role="leaf", max_iterations=10,
                parent_agent=MagicMock(), live_deleg_id=None, live_writers=[],
            )
        self.assertEqual((children, err), ([], "no endpoint"))
        built.close.assert_called_once()

    def test_no_children_no_close_on_first_task_failure(self):
        with patch.object(spawn, "_build_child_preserving_parent_tools", side_effect=ValueError("boom")):
            children, err = _build_children(
                [{"goal": GOAL_A}], [], [_ROUTE], top_role="leaf", max_iterations=10,
                parent_agent=MagicMock(), live_deleg_id=None, live_writers=[],
            )
        self.assertEqual((children, err), ([], "boom"))


    def test_partial_children_closed_on_midway_baseexception(self):
        """A KeyboardInterrupt mid-build must close the already-built siblings too, then propagate:
        cleanup scope matches the session-db release inside _build_child_agent."""
        built = MagicMock(name="child-0")
        with patch.object(
            spawn, "_build_child_preserving_parent_tools", side_effect=[built, KeyboardInterrupt("^C")]
        ):
            with self.assertRaises(KeyboardInterrupt):
                _build_children(
                    [{"goal": GOAL_A}, {"goal": GOAL_B}], [], [_ROUTE, _ROUTE], top_role="leaf", max_iterations=10,
                    parent_agent=MagicMock(), live_deleg_id=None, live_writers=[],
                )
        built.close.assert_called_once()


class TestBuildFailureRefundsOneshotBudget(unittest.TestCase):
    """The one-shot budget charged up front is rolled back when construction fails; the retry still spawns."""

    def _delegate(self, parent):
        return delegate_task(tasks=[{"goal": GOAL_A}], parent_agent=parent)

    def test_failed_build_does_not_exhaust_budget(self):
        parent = MagicMock()
        parent._delegate_depth = 0
        parent._session_db = None
        parent.persistence = None
        parent.session_id = "s1"
        parent._oneshot_children_spawned = 0

        with patch.dict("os.environ", {"HERMES_SINGLE_QUERY_SESSION": "1"}), \
             patch.object(spawn, "_routes_for", return_value=([TaskRoute(creds=dict(_CREDS), routing_cfg={})], None)), \
             patch.object(spawn, "_get_oneshot_max_children", lambda: 1), \
             patch("agent.subagents.live_log.create_live_transcripts", return_value=(None, [], [])), \
             patch.object(spawn, "_announce_batch"), \
             patch.object(spawn, "_capture_origin", return_value=("", "", None, None, False)), \
             patch.object(spawn, "_build_children", return_value=([], "pinned command missing")):
            first = json.loads(self._delegate(parent))
            second = json.loads(self._delegate(parent))
        self.assertEqual(first.get("error"), "pinned command missing")
        # Before the fix the retry hit "Delegation budget ... exhausted": the failed
        # build had charged the cap away with children that never ran.
        self.assertEqual(second.get("error"), "pinned command missing")
        self.assertNotIn("budget", second.get("error", ""))

    def test_raised_build_failure_refunds_the_charge(self):
        """A construction failure that RAISES never reached a runner either: ``_spawn`` releases
        the reservation before propagating, so the charge is refunded for the retry."""
        parent = MagicMock()
        parent._delegate_depth = 0
        parent._session_db = None
        parent.persistence = None
        parent.session_id = "s1"
        parent._oneshot_children_spawned = 0

        with patch.dict("os.environ", {"HERMES_SINGLE_QUERY_SESSION": "1"}), \
             patch.object(spawn, "_routes_for", return_value=([TaskRoute(creds=dict(_CREDS), routing_cfg={})], None)), \
             patch.object(spawn, "_get_oneshot_max_children", lambda: 1), \
             patch("agent.subagents.live_log.create_live_transcripts", return_value=(None, [], [])), \
             patch.object(spawn, "_announce_batch"), \
             patch.object(spawn, "_capture_origin", return_value=("", "", None, None, False)), \
             patch.object(spawn, "_build_children", side_effect=RuntimeError("disk full")):
            with self.assertRaises(RuntimeError):
                self._delegate(parent)
        self.assertEqual(parent._oneshot_children_spawned, 0)

    def test_double_release_refunds_once(self):
        """``release()`` is once-only: a second call must never drive the count below zero."""
        import types

        parent = types.SimpleNamespace(_oneshot_children_spawned=1)
        r = spawn._SpawnReservation(parent, 1)
        r.release()
        r.release()
        self.assertEqual(parent._oneshot_children_spawned, 0)


class TestBudgetRMWSerialized(unittest.TestCase):
    """Charge and refund are read-modify-write on ``_oneshot_children_spawned``; both must run
    under ``_oneshot_budget_lock`` or a refunding caller can overwrite a concurrent caller's
    later charge (and two charges can double-spend the cap)."""

    def _budget_env(self):
        return patch.dict("os.environ", {"HERMES_SINGLE_QUERY_SESSION": "1"}), \
               patch.object(spawn, "_get_oneshot_max_children", lambda: 1_000_000)

    def test_refund_cannot_overwrite_a_later_charge(self):
        """The interleaving called out in review: A charges, B charges, A refunds — B's charge survives."""
        import types

        parent = types.SimpleNamespace(_oneshot_children_spawned=0)
        with self._budget_env()[0], self._budget_env()[1]:
            self.assertIsNone(spawn._oneshot_spawn_budget(parent, 3))
            self.assertIsNone(spawn._oneshot_spawn_budget(parent, 2))  # B's later charge
            spawn._refund_oneshot_spawn_budget(parent, 3)  # A's failure refund
        self.assertEqual(parent._oneshot_children_spawned, 2)

    def test_concurrent_charges_and_refunds_conserve(self):
        """Refunding threads (net zero) race pure charging threads; lost updates make the
        final count drift either way, so it must land exactly on the pure-charge total."""
        import sys
        import threading
        import types

        parent = types.SimpleNamespace(_oneshot_children_spawned=0)
        rounds, refunders, chargers = 300, 6, 2

        def churn():
            for _ in range(rounds):
                spawn._oneshot_spawn_budget(parent, 2)
                spawn._refund_oneshot_spawn_budget(parent, 2)

        def spend():
            for _ in range(rounds):
                spawn._oneshot_spawn_budget(parent, 2)

        old_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)  # maximize RMW interleaving without relying on wall-clock timing
        try:
            with self._budget_env()[0], self._budget_env()[1]:
                threads = [threading.Thread(target=churn) for _ in range(refunders)] + \
                          [threading.Thread(target=spend) for _ in range(chargers)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
        finally:
            sys.setswitchinterval(old_interval)
        self.assertEqual(parent._oneshot_children_spawned, chargers * rounds * 2)


class TestMixedRouteRefundAmountMatchesCharge(unittest.TestCase):
    """A failed build must refund exactly what it charged. Mixed-route batches charge
    ``len(runnable)`` (refused routes never reach construction), so the refund must also be
    ``len(runnable)`` — refunding ``len(task_list)`` over-credits siblings' prior spend
    (or, bounded by the guard, leaves the failed charge stuck when prior spend is smaller)."""

    def _delegate_two_tasks(self, parent, routes):
        return delegate_task(tasks=[{"goal": GOAL_A}, {"goal": GOAL_B}], parent_agent=parent)

    def _mixed_route_patches(self, cap, routes):
        refused, ok = routes
        return patch.dict("os.environ", {"HERMES_SINGLE_QUERY_SESSION": "1"}), \
               patch.object(spawn, "_get_oneshot_max_children", lambda: cap), \
               patch.object(spawn, "_routes_for", return_value=([refused, ok], None)), \
               patch("agent.subagents.live_log.create_live_transcripts", return_value=(None, [], [])), \
               patch.object(spawn, "_announce_batch"), \
               patch.object(spawn, "_capture_origin", return_value=("", "", None, None, False)), \
               patch.object(spawn, "_build_children", return_value=([], "child construction failed"))

    def _parent_with_prior_spend(self):
        parent = MagicMock()
        parent._delegate_depth = 0
        parent._session_db = None
        parent.persistence = None
        parent.session_id = "s1"
        # one prior child already spawned successfully this one-shot run
        parent._oneshot_children_spawned = 1
        return parent

    def test_mixed_route_failure_refunds_only_the_runnable_charge(self):
        """Review sequence: cap 2, prior successful child (spent=1), then a two-task batch
        with one refused route and one runnable one. Charging the runnable route makes
        spent=2; when its construction fails, refunding 1 keeps spent=1 — the prior
        child's usage must survive the failed batch."""
        refused = TaskRoute(creds=dict(_CREDS), routing_cfg={}, error="backend refused this task")
        ok = TaskRoute(creds=dict(_CREDS), routing_cfg={})
        parent = self._parent_with_prior_spend()
        env, cap, routes_m, live, announce, origin, build = self._mixed_route_patches(2, (refused, ok))
        with env, cap, routes_m, live, announce, origin, build:
            result = json.loads(self._delegate_two_tasks(parent, (refused, ok)))
        self.assertEqual(result.get("error"), "child construction failed")
        self.assertEqual(parent._oneshot_children_spawned, 1)

    def test_all_runnable_failure_refunds_the_full_charge(self):
        """Negative control: with every route runnable, charge == refund == len(task_list),
        so the prior spend comes back untouched."""
        ok_a = TaskRoute(creds=dict(_CREDS), routing_cfg={})
        ok_b = TaskRoute(creds=dict(_CREDS), routing_cfg={})
        parent = self._parent_with_prior_spend()
        env, cap, routes_m, live, announce, origin, build = self._mixed_route_patches(5, (ok_a, ok_b))
        with env, cap, routes_m, live, announce, origin, build:
            result = json.loads(self._delegate_two_tasks(parent, (ok_a, ok_b)))
        self.assertEqual(result.get("error"), "child construction failed")
        self.assertEqual(parent._oneshot_children_spawned, 1)


# TestContinuationRefundsOneshotBudget — the continue path (action='continue') must refund the
# charged one-shot budget on every exit where no child starts. These drive
# ``continuation._start`` with the same recipe as
# tests/agent/subagents/test_resume_effect_fence.py::test_continuation_transient_lineage_failure_does_not_strand_child,
# written as module-level pytest functions: a monkeypatch fixture cannot live inside a unittest.TestCase.

def _continue_env(monkeypatch):
    """Stub transcript store + non-empty history + a one-shot session charged with cap 1."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from agent.subagents import continuation as cont_mod

    history = [{"role": "user", "content": "do the work"}]
    parent = SimpleNamespace(session_id="seg-after-compact", _session_db=None, persistence=None,
                             _oneshot_children_spawned=0)
    row = SimpleNamespace(model_config={})  # read up front for the rebuild's ``delegated_from``
    store = SimpleNamespace(sessions=SimpleNamespace(get=lambda s: row))
    monkeypatch.setattr(cont_mod, "_transcript_store", lambda p: nullcontext(store))
    monkeypatch.setattr(cont_mod, "_segment_tip", lambda db, s, orig: orig)
    monkeypatch.setattr(cont_mod, "_conversation", lambda db, s: history)
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    monkeypatch.setattr("agent.subagents.spawn._get_oneshot_max_children", lambda: 1)
    route = SimpleNamespace(creds={"provider": "p", "model": "m"})
    spec = {"session_id": "child-continue", "goal": "g", "model": "m", "toolsets": [], "route": route}
    return cont_mod, parent, spec


def test_continue_refunds_when_lineage_verification_fails(monkeypatch):
    """A transient lineage failure refuses the continue before anything runs: the charged
    one-shot budget must be refunded."""
    from agent.subagents import owner_identity

    cont_mod, parent, spec = _continue_env(monkeypatch)

    def _flaky_owner(session_id, parent_agent, store=None, *, strict=False):
        if strict:
            raise RuntimeError("transient db error")
        return str(session_id)

    monkeypatch.setattr(owner_identity, "durable_owner_id", _flaky_owner)
    child, err = cont_mod._start("sa-continue-refund", "continue", spec, parent, background=False)
    assert child is None and "lineage" in (err or "").lower()
    assert parent._oneshot_children_spawned == 0


def test_continue_refunds_when_rebuild_returns_error(monkeypatch):
    """A rebuild that reports an error tuple never ran a child: refund the charge."""
    from agent.subagents import owner_identity

    cont_mod, parent, spec = _continue_env(monkeypatch)
    monkeypatch.setattr(owner_identity, "durable_owner_id",
                        lambda session_id, parent_agent, store=None, *, strict=False: "root-owner")
    monkeypatch.setattr(cont_mod, "effect_fence_note", lambda *a, **kw: "")
    monkeypatch.setattr("agent.subagents.spawn._build_children", lambda *a, **kw: ([], "rebuild failed"))
    monkeypatch.setattr("agent.subagents.live_log.create_live_transcripts", lambda *a, **kw: (None, [], []))
    child, err = cont_mod._start("sa-continue-refund", "continue", spec, parent, background=False)
    assert err == "rebuild failed" and child is None
    assert parent._oneshot_children_spawned == 0


def test_continue_refunds_when_rebuild_raises(monkeypatch):
    """A rebuild that RAISES never ran a child: release the reservation, then propagate."""
    from agent.subagents import owner_identity

    cont_mod, parent, spec = _continue_env(monkeypatch)
    monkeypatch.setattr(owner_identity, "durable_owner_id",
                        lambda session_id, parent_agent, store=None, *, strict=False: "root-owner")
    monkeypatch.setattr(cont_mod, "effect_fence_note", lambda *a, **kw: "")

    def _boom(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr("agent.subagents.spawn._build_children", _boom)
    monkeypatch.setattr("agent.subagents.live_log.create_live_transcripts", lambda *a, **kw: (None, [], []))
    with pytest.raises(RuntimeError):
        cont_mod._start("sa-continue-refund", "continue", spec, parent, background=False)
    assert parent._oneshot_children_spawned == 0


if __name__ == "__main__":
    unittest.main()
