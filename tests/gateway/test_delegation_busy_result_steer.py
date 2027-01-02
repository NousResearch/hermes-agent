"""delegation.busy_result_mode=steer on the gateway (the runtime classic CLI now runs on): a subagent
result finishing while the session's turn runs rides that turn's next tool result instead of
becoming a new turn, and a result no tool batch carried still arrives as the next turn."""
from __future__ import annotations

import asyncio
import queue
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

from agent.background_results import BACKGROUND_RESULT_MARKER, attach_to_tool_tail, confirm_attached, confirm_in_api_messages
from tests.gateway.test_completion_delivery import AdmittingHandler, _async_event, _runner


@pytest.fixture
def steering_runner(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import terminal_backends.process_registry as pr_module
    registry = pr_module.ProcessRegistry()
    registry.completion_queue = queue.Queue()
    monkeypatch.setattr(pr_module, "process_registry", registry)
    monkeypatch.setattr("gateway.run._load_gateway_config",
                        lambda *a, **k: {"delegation": {"busy_result_mode": "steer"}})
    settled = []
    from agent.subagents import background as async_delegation
    for op in ("complete", "defer", "release"):
        monkeypatch.setattr(async_delegation, f"{op}_completion_delivery",
                            lambda delegation_id, _claim, op=op: settled.append((op, delegation_id)) or True)
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    agent = SimpleNamespace(steer=lambda text: True)
    runner._peek_session_state = lambda key: SimpleNamespace(turn=SimpleNamespace(agent=agent))
    return runner, adapter, agent, registry, settled


def test_busy_result_rides_the_running_turns_tool_result_not_a_new_turn(steering_runner):
    runner, adapter, agent, _registry, settled = steering_runner

    delivered = asyncio.run(runner._deliver_completion_notification("subagent report", _async_event("deleg_a")))

    assert delivered is True
    adapter.handle_message.assert_not_awaited()  # no queued next turn
    messages = [{"role": "tool", "tool_call_id": "c1", "content": "tool output"}]
    attached = attach_to_tool_tail(agent, messages)
    assert len(attached) == 1
    assert BACKGROUND_RESULT_MARKER in messages[-1]["content"] and "subagent report" in messages[-1]["content"]
    confirm_attached(agent, attached, True)  # the tool-progress flush persisted this row
    confirm_in_api_messages(agent, messages)  # and the carried text survived into the next request
    asyncio.run(runner._settle_carried_completions())
    assert settled == [("complete", "deleg_a")]


def test_a_carry_that_lands_during_the_final_settle_is_still_settled(steering_runner, monkeypatch):
    """run_turn settles while the agent slot is still held, so a delivery landing mid-settle sees
    that agent and registers a new carry; the final drain has to pick it up, not park its waiter."""
    import gateway.run_notifications_busy_result as busy_result

    runner, adapter, agent, _registry, settled = steering_runner

    assert asyncio.run(runner._deliver_completion_notification("subagent report", _async_event("deleg_a"))) is True
    msgs_a = [{"role": "tool", "tool_call_id": "c1", "content": "out"}]
    confirm_attached(agent, attach_to_tool_tail(agent, msgs_a), True)
    confirm_in_api_messages(agent, msgs_a)

    original = busy_result._settle_carried_batch
    landed = []

    async def settle_and_land_another(mixin, delivered, undelivered):
        await original(mixin, delivered, undelivered)
        if landed:
            return
        landed.append(True)
        assert await runner._deliver_completion_notification("late report", _async_event("deleg_b")) is True
        msgs_b = [{"role": "tool", "tool_call_id": "c2", "content": "out"}]
        attached = attach_to_tool_tail(agent, msgs_b)
        confirm_attached(agent, attached, True)
        confirm_in_api_messages(agent, msgs_b)

    monkeypatch.setattr(busy_result, "_settle_carried_batch", settle_and_land_another)
    asyncio.run(runner._settle_carried_completions(agent, final=True))

    assert settled == [("complete", "deleg_a"), ("complete", "deleg_b")]
    assert id(agent) not in runner._carrying_agents
    assert adapter.handle_message.await_count == 0  # both rode the turn, neither queued a new one


def test_result_the_turn_never_carried_returns_as_the_next_turn(steering_runner):
    runner, adapter, agent, registry, settled = steering_runner

    asyncio.run(runner._deliver_completion_notification("subagent report", _async_event("deleg_b")))
    asyncio.run(runner._settle_carried_completions(agent, final=True))  # turn ended, no tool call

    assert settled == [("defer", "deleg_b")]  # no delivery attempt spent
    requeued = registry.completion_queue.get_nowait()
    assert requeued["delegation_id"] == "deleg_b" and "completion_ids" not in requeued
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancel_during_final_settle_finishes_taken_results_and_releases_slot(steering_runner, monkeypatch):
    runner, adapter, agent, registry, settled = steering_runner
    runner._draining = False
    loop = asyncio.get_running_loop()
    settle = runner._settle_durable_claim
    main_thread = get_ident()
    writes = []
    released = []
    started, resume = asyncio.Event(), Event()

    def hold_first_write(op, delegation_id, claim_id):
        writes.append(get_ident())
        if delegation_id == "deleg_a":
            loop.call_soon_threadsafe(started.set)
            if get_ident() != main_thread:
                resume.wait(timeout=10)
        settle(op, delegation_id, claim_id)

    monkeypatch.setattr(runner, "_settle_durable_claim", hold_first_write)
    monkeypatch.setattr(runner, "_release_running_agent_state",
                        lambda key, run_generation: released.append((key, run_generation)))
    await runner._deliver_completion_notification("first", _async_event("deleg_a"))
    messages = [{"role": "tool", "tool_call_id": "c1", "content": "out"}]
    confirm_attached(agent, attach_to_tool_tail(agent, messages), True)
    confirm_in_api_messages(agent, messages)
    await runner._deliver_completion_notification("second", _async_event("deleg_b"))

    turn = SimpleNamespace(stream_consumer_holder=[None], streaming_tts_consumer_holder=[None],
                           session_key="session", run_generation=7, agent_holder=[agent])
    task = asyncio.create_task(runner._run_agent_cleanup_turn_tasks(
        turn, progress_task=None, log_task=None, interrupt_monitor=None, _notify_task=None,
        tracking_task=asyncio.create_task(asyncio.sleep(0)), stream_task=None))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert task.cancel()
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert main_thread not in writes
    assert settled == [("complete", "deleg_a"), ("defer", "deleg_b")]
    assert registry.completion_queue.get_nowait()["delegation_id"] == "deleg_b"
    assert registry.completion_queue.empty() and not runner._completion_deliveries_inflight
    assert released == [("session", 7)]
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_turn_cancel_survives_stream_flush_or_child_join(steering_runner, monkeypatch, streaming):
    runner, _, agent, _, _ = steering_runner
    runner._draining = False
    released = []
    monkeypatch.setattr(runner, "_release_running_agent_state",
                        lambda key, run_generation: released.append((key, run_generation)))
    turn = SimpleNamespace(stream_consumer_holder=[object()], streaming_tts_consumer_holder=[None],
                           session_key="session", run_generation=7, agent_holder=[agent])
    stream = asyncio.create_task(asyncio.Event().wait()) if streaming else None
    tracker = asyncio.create_task(asyncio.Event().wait())
    cleanup = asyncio.create_task(runner._run_agent_cleanup_turn_tasks(
        turn, progress_task=None, log_task=None, interrupt_monitor=None, _notify_task=None,
        tracking_task=tracker, stream_task=stream))
    await asyncio.sleep(0)  # cleanup now awaits either the live stream or the just-cancelled tracker
    assert cleanup.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cleanup
    assert tracker.done() and (stream is None or stream.done())
    assert released == [("session", 7)]
