"""Opt-in aggregate iteration accounting and turn ownership (regression for #175727)."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

from hypothesis import given, strategies as st
import pytest

from agent.iteration_budget import IterationBudget, allows_another_model_call


@given(st.lists(st.tuples(st.integers(0, 1), st.sampled_from(["consume", "grace", "refund"])), max_size=100))
def test_shared_reservations_and_refunds_conserve_charged_iterations(operations):
    root = IterationBudget(7)
    children = [IterationBudget(3, shared=root), IterationBudget(5, shared=root)]
    used = [0, 0]
    for index, operation in operations:
        child = children[index]
        if operation == "refund":
            child.refund()
            used[index] = max(0, used[index] - 1)
        else:
            allowed = sum(used) < 7 and (operation == "grace" or used[index] < child.max_total)
            assert (child.consume_grace() if operation == "grace" else child.consume()) == allowed
            used[index] += int(allowed)
        assert root.used == sum(used)
        assert [child.used for child in children] == used
        assert 0 <= root.used <= root.max_total


def test_concurrent_children_cannot_spend_or_refund_another_childs_capacity():
    root = IterationBudget(7)
    children = [IterationBudget(4, shared=root) for _ in range(16)]
    start = Barrier(len(children))

    def reserve(child):
        start.wait(timeout=10)
        return child.consume()

    with ThreadPoolExecutor(max_workers=len(children)) as pool:
        admitted = list(pool.map(reserve, children))
    assert sum(admitted) == root.used == 7
    for child, allowed in zip(children, admitted):
        if not allowed:
            child.refund()
    assert root.used == 7
    owner = children[admitted.index(True)]
    owner.refund()
    owner.refund()
    assert root.used == 6
    with ThreadPoolExecutor(max_workers=len(children)) as pool:
        assert sum(pool.map(reserve, children)) == 1
    assert root.used == 7


@pytest.mark.parametrize("limit", [None, 2, 3])
def test_real_delegation_inherits_root_and_retains_its_turn(tmp_path, monkeypatch, limit):
    from agent.conversation_loop import _run_phase
    from agent.subagents.child_run import _close_child, _detach_child
    from agent.subagents.spawn import _build_child_agent
    from agent.turn_context import _reset_per_turn_agent_state
    from agent.turn_iteration_prep import begin_iteration
    from agent.turn_api_request import refund_unsent_api_attempt
    from persistence_assembly import open_persistence, profile_scope
    from persistence.conversation.sessions import NewSession
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        f"agent:\n  max_total_iterations: {limit or 'null'}\n", encoding="utf-8"
    )
    parent = AIAgent(
        persistence=open_persistence(profile_scope(home=tmp_path)),
        model="test-model", provider="openai-compat", api_key="test",
        base_url="http://127.0.0.1:1/v1", max_iterations=3,
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    child = None
    try:
        parent.persistence.sessions.create(NewSession(session_id=parent.session_id, source="cli"))
        _reset_per_turn_agent_state(parent)
        assert parent.iteration_budget.consume()
        child = _build_child_agent(
            0, "budget probe", None, [], None, 1, 1, parent,
        )
        _reset_per_turn_agent_state(child)
        assert child.iteration_budget.consume()
        child._budget_grace_call = True
        assert allows_another_model_call(child, 1) is (limit != 2)
        # begin_iteration is the atomic reservation even if another child
        # exhausts capacity after the outer loop's optimistic check.
        state = SimpleNamespace(
            messages=[], conversation_history=[], original_user_message="probe",
            api_call_count=1, interrupted=False, _turn_exit_reason="unknown", retry_count=0,
        )
        verdict = _run_phase(begin_iteration, child, state)
        assert verdict.action == ("break" if limit == 2 else "fallthrough")
        if limit != 2:
            refund_unsent_api_attempt(child, state)
            assert child.iteration_budget.used == 1
            if limit == 3:
                assert child.root_iteration_budget.used == 2
                assert child.iteration_budget.consume_grace()
        if limit is not None:
            old_root = child.root_iteration_budget
            assert old_root.used == limit
            _reset_per_turn_agent_state(parent)
            assert parent.iteration_budget.consume()
            _reset_per_turn_agent_state(child)
            assert not child.iteration_budget.consume()
            assert parent.root_iteration_budget.used == 1
            assert old_root.used == limit
        else:
            assert parent.iteration_budget.consume()
            assert getattr(parent, "root_iteration_budget", None) is None
    finally:
        if child is not None:
            _detach_child(parent, child)
            _close_child(child, "Failed to close budget test child")
        parent.close()
