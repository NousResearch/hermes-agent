"""``subagent_stop`` releases a delegated child's shared-metrics session through the lifecycle dispatcher."""

from __future__ import annotations

import contextvars

from agent import relay_runtime
from hermes_cli import lifecycle
from hermes_cli.observability import relay_shared_metrics
from tests.hermes_cli.test_relay_shared_metrics_runtime import direct_runtime

_CHILD = {"session_id": "child", "task_id": "child-task", "parent_session_id": "parent"}


def _sessions() -> dict:
    return relay_shared_metrics._get_runtime(retry_failed=True)._sessions


def _start_child_turn() -> None:
    lifecycle.invoke_hook("pre_llm_call", **_CHILD, platform="subagent")
    lifecycle.invoke_hook("pre_api_request", **_CHILD, api_request_id="r1", provider="p", model="m")


def _task_outcomes(fake) -> list:
    return [event[2]["output"]["outcome"] for event in fake.events
            if event[0] == "scope.pop" and event[1][1] == relay_shared_metrics.TASK_SCOPE]


def _stop_child() -> None:
    lifecycle.invoke_hook("subagent_stop", parent_session_id="parent", child_session_id="child")


def test_subagent_stop_releases_a_finished_child_session(direct_runtime):  # health: allow F811 -- pytest injects the imported direct_runtime fixture by parameter name
    _start_child_turn()
    lifecycle.invoke_hook("post_api_request", **_CHILD, api_request_id="r1", provider="p", model="m", usage=None)
    relay_shared_metrics.finish_task_run(
        session_id="child", task_id="child-task", platform="subagent", result={"completed": True})
    assert "child" in _sessions()

    _stop_child()
    assert "child" not in _sessions()
    _stop_child()  # a repeated stop is a no-op
    assert "child" not in _sessions()


def test_subagent_stop_waits_for_a_child_turn_still_unwinding(direct_runtime):  # health: allow F811 -- pytest injects the imported direct_runtime fixture by parameter name
    # A timed-out child: the parent reports it stopped while its worker is still mid-turn.
    _start_child_turn()
    _stop_child()
    assert "child" in _sessions()

    lifecycle.invoke_hook("post_api_request", **_CHILD, api_request_id="r1", provider="p", model="m", usage=None)
    relay_shared_metrics.finish_task_run(
        session_id="child", task_id="child-task", platform="subagent", result={"interrupted": True})
    assert "child" not in _sessions()
    assert _task_outcomes(direct_runtime) == ["cancelled"]  # the task ends once, with its own outcome


def _run_coordinated_child_turn(coordinator, *, turn_id: str, task_id: str, req_id: str) -> None:
    profile_key = relay_runtime.current_profile_key()
    lease = coordinator.acquire_conversation(
        profile_key=profile_key, session_id="child", parent_session_id="parent", platform="subagent",
    )
    turn = coordinator.begin_turn(lease, turn_id=turn_id, task_id=task_id)
    try:
        child = {"session_id": "child", "task_id": task_id, "parent_session_id": "parent"}
        lifecycle.invoke_hook("pre_llm_call", **child, platform="subagent")
        lifecycle.invoke_hook("pre_api_request", **child, api_request_id=req_id, provider="p", model="m")
        lifecycle.invoke_hook(
            "post_api_request", **child, api_request_id=req_id, provider="p", model="m", usage=None,
        )
        relay_shared_metrics.finish_task_run(
            session_id="child", task_id=task_id, platform="subagent", result={"completed": True},
        )
    finally:
        coordinator.end_turn(turn, outcome="success")
        coordinator.release_conversation(lease)


def test_subagent_stop_releases_child_from_closed_parent_turn_context(direct_runtime):  # health: allow F811 -- pytest injects the imported direct_runtime fixture by parameter name
    # Background delegations copy the parent turn's ContextVars; the parent turn ends as soon as
    # delegate_task returns "dispatched", so parent_turn.closed is True when subagent_stop fires.
    coordinator = relay_runtime.SESSION_COORDINATOR
    profile_key = relay_runtime.current_profile_key()
    parent_lease = coordinator.acquire_conversation(
        profile_key=profile_key, session_id="parent", platform="cli",
    )
    parent_turn = coordinator.begin_turn(parent_lease, turn_id="parent-t1", task_id="parent-task")
    background_ctx = contextvars.copy_context()

    # Parent turn ends immediately after dispatching background delegation.
    coordinator.end_turn(parent_turn, outcome="success")
    coordinator.release_conversation(parent_lease)
    assert parent_turn.closed is True
    assert background_ctx.run(relay_runtime.relay_instrumentation_enabled) is False

    # Child runs under its own coordinated turn (closing its RelaySession on end_turn).
    contextvars.Context().run(
        _run_coordinated_child_turn, coordinator, turn_id="child-t1", task_id="child-task-1", req_id="r1",
    )
    assert "child" in _sessions()

    # Background worker fires subagent_stop under the inherited closed parent turn context.
    background_ctx.run(_stop_child)
    assert "child" not in _sessions()

    # A subsequent continue turn reuses child_session_id and records cleanly on a fresh session.
    contextvars.Context().run(
        _run_coordinated_child_turn, coordinator, turn_id="child-t2", task_id="child-task-2", req_id="r2",
    )
    assert "child" in _sessions()
    assert _task_outcomes(direct_runtime) == ["success", "success"]
    background_ctx.run(_stop_child)
    assert "child" not in _sessions()


def test_subagent_stop_releases_child_when_parent_turn_skipped_relay(direct_runtime):  # health: allow F811 -- pytest injects the imported direct_runtime fixture by parameter name
    coordinator = relay_runtime.SESSION_COORDINATOR
    profile_key = relay_runtime.current_profile_key()
    parent_lease = coordinator.acquire_conversation(
        profile_key=profile_key, session_id="parent", platform="cli",
    )
    first = coordinator.begin_turn(parent_lease, turn_id="parent-t1", task_id="parent-task-1")
    second = coordinator.begin_turn(parent_lease, turn_id="parent-t2", task_id="parent-task-2")
    assert second.relay_enabled is False
    skipped_parent_ctx = contextvars.copy_context()

    try:
        contextvars.Context().run(
            _run_coordinated_child_turn, coordinator, turn_id="child-t1", task_id="child-task-1", req_id="r1",
        )
        assert "child" in _sessions()

        skipped_parent_ctx.run(_stop_child)
        assert "child" not in _sessions()
    finally:
        coordinator.end_turn(second, outcome="success")
        coordinator.end_turn(first, outcome="success")
        coordinator.release_conversation(parent_lease)


def test_teardown_hooks_do_not_create_runtime(direct_runtime):  # health: allow F811 -- pytest injects the imported direct_runtime fixture by parameter name
    assert relay_shared_metrics._RUNTIMES == {}
    _stop_child()
    lifecycle.invoke_hook("on_session_finalize", session_id="unknown", platform="cli")
    lifecycle.invoke_hook("on_session_reset", session_id="unknown", platform="cli")
    assert relay_shared_metrics._RUNTIMES == {}
