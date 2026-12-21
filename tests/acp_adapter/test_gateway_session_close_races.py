"""Concurrency regression tests for ACP session/close."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import acp
import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionState
from hermes_cli.gateway_client import GatewayClientError


def _make_gateway_agent() -> tuple[GatewayACPAgent, list[tuple[str, dict]]]:
    agent = GatewayACPAgent()
    rpcs: list[tuple[str, dict]] = []

    class _FakeClient:
        async def rpc(self, method: str, **params):
            rpcs.append((method, dict(params)))
            if method == "session.detach":
                return {"ok": True}
            return {"status": "ok"}

    fake = _FakeClient()
    agent._gateway = fake
    agent._client = AsyncMock(return_value=fake)
    agent._snapshots["s1"] = {"subscription_id": "sub-1", "info": {}}
    return agent, rpcs


@pytest.mark.asyncio
async def test_close_cancels_both_running_and_queued_admissions():
    agent, _ = _make_gateway_agent()
    agent._inflight[("s1", "adm-running")] = None
    agent._inflight[("s1", "adm-queued")] = None
    # Queued submit overwrote _admissions["s1"], hiding adm-running from single-id cancel().
    agent._admissions["s1"] = "adm-queued"

    cancelled: list[tuple[str, str]] = []

    async def fake_cancel(sid: str, aid: str):
        cancelled.append((sid, aid))
        agent._inflight.pop((sid, aid), None)
        async with agent._changed:
            agent._changed.notify_all()

    agent._cancel_admission = fake_cancel

    await agent.close_session("s1")

    assert set(cancelled) == {("s1", "adm-queued"), ("s1", "adm-running")}
    assert "s1" not in agent._snapshots


@pytest.mark.asyncio
async def test_close_during_pending_prompt_submit_cancels_late_ack():
    agent, _ = _make_gateway_agent()
    submit_started = asyncio.Event()
    release_submit = asyncio.Event()
    cancelled: list[tuple[str, str]] = []

    class _SlowSubmitClient:
        async def rpc(self, method: str, **params):
            if method == "prompt.submit":
                submit_started.set()
                await release_submit.wait()
                return {"admission_id": "adm-late", "status": "queued"}
            if method == "session.detach":
                return {"ok": True}
            return {"status": "ok"}

    fake = _SlowSubmitClient()
    agent._gateway = fake
    agent._client = AsyncMock(return_value=fake)
    agent._prepare_submit = AsyncMock(return_value=("rk", "inp-1", ("hello", []), False))

    async def fake_cancel(sid: str, aid: str):
        cancelled.append((sid, aid))

    agent._cancel_admission = fake_cancel

    prompt_task = asyncio.create_task(agent.prompt([{"type": "text", "text": "hello"}], "s1"))
    await submit_started.wait()

    close_task = asyncio.create_task(agent.close_session("s1"))
    await asyncio.sleep(0)
    assert "s1" in agent._closing
    assert not close_task.done()

    release_submit.set()
    with pytest.raises(GatewayClientError, match="session_closed"):
        await prompt_task
    await close_task

    assert cancelled == [("s1", "adm-late")]
    assert "s1" not in agent._snapshots
    assert "s1" not in agent._submitting


@pytest.mark.asyncio
async def test_close_during_replay_gap_does_not_crash_gap_guard():
    agent, _ = _make_gateway_agent()
    resume_started = asyncio.Event()
    release_resume = asyncio.Event()
    detached: list[str] = []

    class _GapClient:
        async def rpc(self, method: str, **params):
            if method == "session.resume":
                resume_started.set()
                await release_resume.wait()
                return {"subscription_id": "sub-2", "pending": []}
            if method == "session.detach":
                detached.append(params["subscription_id"])
                return {"ok": True}
            return {"status": "ok"}

    fake = _GapClient()
    agent._gateway = fake
    agent._client = AsyncMock(return_value=fake)

    gap_task = asyncio.create_task(agent._gap_guard("session.replay_gap", "s1", None))
    await resume_started.wait()

    await agent.close_session("s1")
    release_resume.set()

    assert await gap_task is True
    assert "s1" not in agent._snapshots
    assert set(detached) == {"sub-1", "sub-2"}


@pytest.mark.asyncio
async def test_inprocess_close_waits_for_running_turn_before_memory_shutdown():
    events: list[str] = []
    turn_can_finish = threading.Event()

    class _FakeAgent:
        def __init__(self):
            self._session_messages = [{"role": "user", "content": "hi"}]

        def interrupt(self):
            events.append("interrupt")

        def shutdown_memory_provider(self, msgs=None):
            events.append(f"shutdown:{len(msgs or [])}")

    state = SessionState(
        session_id="s-inproc",
        agent=_FakeAgent(),
        cancel_event=threading.Event(),
        is_running=True,
    )
    state.turn_idle.clear()

    def _finish_turn():
        turn_can_finish.wait(timeout=5.0)
        state.agent._session_messages.append({"role": "assistant", "content": "partial"})
        events.append("turn_done")
        with state.runtime_lock:
            state.is_running = False
            state.turn_idle.set()

    worker = threading.Thread(target=_finish_turn, daemon=True)
    worker.start()

    srv = object.__new__(HermesACPAgent)
    srv.session_manager = SimpleNamespace(remove_session=lambda sid: state if sid == "s-inproc" else None)

    close_task = asyncio.create_task(srv.close_session("s-inproc"))
    await asyncio.sleep(0)
    assert events == ["interrupt"]
    turn_can_finish.set()
    await close_task
    worker.join(timeout=5.0)

    assert events == ["interrupt", "turn_done", "shutdown:2"]


@pytest.mark.asyncio
async def test_after_ack_unblocks_on_close_during_replay_gap():
    agent, _ = _make_gateway_agent()
    agent._resumes["s1"] = 2
    agent._adopted["s1"] = 1

    wait_task = asyncio.create_task(agent._after_ack("s1", "adm-1", agent._link, resumes=1))
    await asyncio.sleep(0)
    assert not wait_task.done()

    await agent.close_session("s1")
    with pytest.raises(GatewayClientError, match="session_closed"):
        await wait_task


@pytest.mark.asyncio
async def test_inprocess_close_clears_queue_and_defers_shutdown_on_timeout(monkeypatch):
    events: list[str] = []

    class _FakeAgent:
        def __init__(self):
            self._session_messages = [{"role": "user", "content": "hi"}]

        def interrupt(self):
            events.append("interrupt")

        def shutdown_memory_provider(self, msgs=None):
            events.append(f"shutdown:{len(msgs or [])}")

    state = SessionState(
        session_id="s-slow",
        agent=_FakeAgent(),
        cancel_event=threading.Event(),
        is_running=True,
        queued_prompts=["queued-after-close"],
    )
    state.turn_idle.clear()
    monkeypatch.setattr(state.turn_idle, "wait", lambda timeout=None: False)

    srv = object.__new__(HermesACPAgent)
    srv.session_manager = SimpleNamespace(remove_session=lambda sid: state if sid == "s-slow" else None)

    await srv.close_session("s-slow")

    assert state.closed is True
    assert state.queued_prompts == []
    assert state.deferred_memory_shutdown is True
    assert events == ["interrupt"], "memory shutdown must not race a still-running worker"
    assert srv._claim_turn_or_queue(state, "s-slow", "late", "late", True) == "Session is closed."


@pytest.mark.asyncio
async def test_close_during_adopt_and_queued_recover_do_not_crash():
    agent, _ = _make_gateway_agent()
    adopt_started = asyncio.Event()
    release_adopt = asyncio.Event()

    async def slow_adopt(sid, snapshot, resume_gen=None):
        adopt_started.set()
        await release_adopt.wait()

    agent._adopt = slow_adopt
    fake = agent._gateway
    orig_rpc = fake.rpc

    async def gap_rpc(method, **params):
        if method == "session.resume":
            return {"subscription_id": "sub-2", "pending": [{"admission_id": "adm-1", "status": "started"}]}
        return await orig_rpc(method, **params)

    fake.rpc = gap_rpc

    gap_task = asyncio.create_task(agent._gap_guard("session.replay_gap", "s1", None))
    await adopt_started.wait()
    await agent.close_session("s1")
    release_adopt.set()

    assert await gap_task is True
    # Queued post-ack recovery tuple processed after close must also no-op cleanly (no KeyError).
    await agent._recover("s1", "adm-1")


@pytest.mark.asyncio
async def test_inprocess_drain_does_not_restore_closed_session_after_notify():
    prompt_called = []
    notify_started = asyncio.Event()
    release_notify = asyncio.Event()

    class _SlowConn:
        async def session_update(self, sid, update):
            notify_started.set()
            await release_notify.wait()

    state = SessionState(
        session_id="s-drain",
        agent=SimpleNamespace(interrupt=lambda: None, shutdown_memory_provider=lambda *a: None),
        cancel_event=threading.Event(),
        is_running=False,
        queued_prompts=["after-close"],
    )
    sessions = {"s-drain": state}
    srv = object.__new__(HermesACPAgent)
    srv.session_manager = SimpleNamespace(
        _sessions=sessions,
        remove_session=lambda sid: sessions.pop(sid, None),
    )
    srv.prompt = AsyncMock(side_effect=lambda **kw: prompt_called.append(kw))

    drain_task = asyncio.create_task(srv._drain_queued_prompts(state, "s-drain", _SlowConn()))
    await notify_started.wait()
    await srv.close_session("s-drain")
    release_notify.set()
    await drain_task

    assert prompt_called == []


@pytest.mark.asyncio
async def test_inprocess_close_waits_for_command_op_before_memory_shutdown():
    events: list[str] = []
    cmd_can_finish = threading.Event()

    class _FakeAgent:
        def __init__(self):
            self._session_messages = [{"role": "user", "content": "hi"}]

        def interrupt(self):
            events.append("interrupt")

        def shutdown_memory_provider(self, msgs=None):
            events.append(f"shutdown:{len(msgs or [])}")

    state = SessionState(
        session_id="s-cmd",
        agent=_FakeAgent(),
        cancel_event=threading.Event(),
        is_running=False,
        command_op=True,
    )
    state.turn_idle.clear()

    def _finish_cmd():
        cmd_can_finish.wait(timeout=5.0)
        events.append("cmd_done")
        with state.runtime_lock:
            state.command_op = False
            state.turn_idle.set()

    worker = threading.Thread(target=_finish_cmd, daemon=True)
    worker.start()

    srv = object.__new__(HermesACPAgent)
    srv.session_manager = SimpleNamespace(remove_session=lambda sid: state if sid == "s-cmd" else None)

    close_task = asyncio.create_task(srv.close_session("s-cmd"))
    await asyncio.sleep(0)
    assert events == ["interrupt"]
    cmd_can_finish.set()
    await close_task
    worker.join(timeout=5.0)

    assert events == ["interrupt", "cmd_done", "shutdown:1"]


@pytest.mark.asyncio
async def test_close_clears_pending_cancel_so_reloaded_thread_accepts_next_prompt():
    agent, _ = _make_gateway_agent()
    agent._submitting["s1"] = 1
    await agent.cancel("s1")
    waiter = asyncio.create_task(agent._wait_for_cancel("s1"))

    # Yield once so close_session enters wait before submitting clears.
    async def _release():
        await asyncio.sleep(0)
        await agent._exit_submitting("s1")

    releaser = asyncio.create_task(_release())
    await agent.close_session("s1")
    await releaser
    await asyncio.wait_for(waiter, 2)

    assert "s1" not in agent._pending_cancels


@pytest.mark.asyncio
@pytest.mark.parametrize("late_receipt", [False, True])
async def test_close_does_not_carry_queued_cancel_text_into_reopened_session(late_receipt):
    agent, _ = _make_gateway_agent()
    submitted, cancel_sent, release_cancel = asyncio.Event(), asyncio.Event(), asyncio.Event()
    texts = []

    async def complete(admission_id, outcome):
        await agent._project({"session_id": "s1", "type": "message.complete", "admission_id": admission_id,
                              "payload": {"outcome": outcome}})

    async def rpc(method, **params):
        if method == "prompt.submit":
            texts.append(params["text"])
            admission_id = "first" if len(texts) == 1 else "second"
            if admission_id == "first":
                submitted.set()
            else:
                await complete(admission_id, "completed")
            return {"admission_id": admission_id, "status": "queued"}
        if method == "prompt.cancel":
            await complete(params["admission_id"], "cancelled")
            cancel_sent.set()
            await release_cancel.wait()
            return {"status": "terminal", "outcome": "cancelled", "execution_generation": None}
        assert method == "session.detach"
        return {"ok": True}

    agent._gateway.rpc = rpc
    first = asyncio.create_task(agent.prompt([acp.text_block("before close")], "s1"))
    await asyncio.wait_for(submitted.wait(), 2)
    stop = asyncio.create_task(agent.cancel("s1"))
    await asyncio.wait_for(cancel_sent.wait(), 2)
    assert (await asyncio.wait_for(first, 2)).stop_reason == "cancelled"
    if not late_receipt:
        release_cancel.set()
        await asyncio.wait_for(stop, 2)
    await asyncio.wait_for(agent.close_session("s1"), 2)
    await agent._adopt("s1", {"subscription_id": "sub-2", "info": {}}, allow_open=True)
    release_cancel.set()
    await asyncio.wait_for(stop, 2)
    assert (await asyncio.wait_for(agent.prompt([acp.text_block("after reopen")], "s1"), 2)).stop_reason == "end_turn"
    assert texts == ["before close", "after reopen"]


@pytest.mark.asyncio
async def test_adopt_refuses_closed_session_and_detaches_stale_subscription():
    agent, rpcs = _make_gateway_agent()
    await agent.close_session("s1")
    rpcs.clear()

    adopted = await agent._adopt("s1", {"subscription_id": "sub-stale", "info": {}})

    assert adopted is False
    assert "s1" not in agent._snapshots
    assert ("session.detach", {"session_id": "s1", "subscription_id": "sub-stale"}) in rpcs


def test_slash_command_deferred_memory_shutdown_error_does_not_replace_reply():
    class _FailingMemoryAgent:
        def shutdown_memory_provider(self, msgs=None):
            raise RuntimeError("boom")

    state = SessionState(
        session_id="s-slash",
        agent=_FailingMemoryAgent(),
        closed=False,
        deferred_memory_shutdown=True,
    )
    srv = object.__new__(HermesACPAgent)
    srv._cmd_compress = lambda args, st: "compressed ok"

    reply = srv._handle_slash_command("/compress", state)

    assert reply == "compressed ok"
    assert state.command_op is False
    assert state.deferred_memory_shutdown is False
