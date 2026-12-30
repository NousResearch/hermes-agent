"""Concurrency regression tests for ACP session/close."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from acp_adapter.gateway_server import GatewayACPAgent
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

    async def fake_rpc(method: str, **params):
        if method == "prompt.cancel":
            for aid in params.get("admission_ids") or ([params["admission_id"]] if "admission_id" in params else []):
                cancelled.append((params["session_id"], aid))
                agent._inflight.pop((params["session_id"], aid), None)
            async with agent._changed:
                agent._changed.notify_all()
            return {"admission_id": "", "status": "terminal", "outcome": "cancelled"}
        return {}

    assert agent._gateway is not None
    agent._gateway.rpc = fake_rpc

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
            if method == "prompt.cancel":
                for aid in params.get("admission_ids") or ([params["admission_id"]] if "admission_id" in params else []):
                    cancelled.append((params["session_id"], aid))
                return {"admission_id": "", "status": "terminal", "outcome": "cancelled"}
            if method == "session.detach":
                return {"ok": True}
            return {"status": "ok"}

    fake = _SlowSubmitClient()
    agent._gateway = fake
    agent._client = AsyncMock(return_value=fake)
    agent._prepare_submit = AsyncMock(return_value=("rk", "inp-1", ("hello", [])))
    agent._run_slash = AsyncMock(return_value=(False, "hello"))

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
async def test_close_clears_pending_cancel_so_reloaded_thread_accepts_next_prompt():
    agent, _ = _make_gateway_agent()
    agent._submitting["s1"] = 1
    agent._unacked_inputs["s1"] = ["stale-inp"]

    # Yield once so close_session enters wait before submitting clears.
    async def _release():
        await asyncio.sleep(0)
        await agent._exit_submitting("s1")

    releaser = asyncio.create_task(_release())
    await agent.close_session("s1")
    await releaser

    assert "s1" not in agent._unacked_inputs


@pytest.mark.asyncio
async def test_adopt_refuses_closed_session_and_detaches_stale_subscription():
    agent, rpcs = _make_gateway_agent()
    await agent.close_session("s1")
    rpcs.clear()

    adopted = await agent._adopt("s1", {"subscription_id": "sub-stale", "info": {}})

    assert adopted is False
    assert "s1" not in agent._snapshots
    assert ("session.detach", {"session_id": "s1", "subscription_id": "sub-stale"}) in rpcs


@pytest.mark.asyncio
@pytest.mark.parametrize("late_receipt", [False, True])
async def test_close_does_not_carry_queued_cancel_text_into_reopened_session(late_receipt):
    from acp.schema import TextContentBlock

    agent, _ = _make_gateway_agent()
    agent._conn = AsyncMock()
    cancel_started = asyncio.Event()
    release_cancel = asyncio.Event()
    sent: list[str] = []

    async def fake_rpc(method: str, **params):
        if method == "prompt.submit":
            sent.append(params["text"])
            return {"admission_id": "adm-reopened"}
        if method == "prompt.cancel":
            if late_receipt and not cancel_started.is_set():
                cancel_started.set()
                await release_cancel.wait()
            agent._inflight.pop(("s1", "adm-queued"), None)
            async with agent._changed:
                agent._changed.notify_all()
            return {
                "admission_id": "", "status": "terminal", "outcome": "cancelled",
                "cancelled_queued_admission_ids": ["adm-queued"],
                "cancelled_queued_input_ids": [],
            }
        if method == "session.resume":
            return {"subscription_id": "sub-2", "pending": []}
        if method == "session.detach":
            return {"ok": True}
        return {"status": "ok"}

    agent._gateway.rpc = fake_rpc
    agent._inflight[("s1", "adm-queued")] = "queued before close"
    agent._admissions["s1"] = "adm-queued"

    if late_receipt:
        cancel_task = asyncio.create_task(agent.cancel("s1"))
        await asyncio.wait_for(cancel_started.wait(), 2)
        await agent.close_session("s1")
        release_cancel.set()
        await asyncio.wait_for(cancel_task, 2)
    else:
        await agent.close_session("s1")

    assert "s1" not in agent._cancelled_queued
    agent._closed_sessions.discard("s1")
    agent._snapshots["s1"] = {"subscription_id": "sub-2", "pending": []}

    reopened = asyncio.create_task(agent.prompt([TextContentBlock(type="text", text="fresh")], "s1"))
    from tests.waiting import async_wait_until

    await async_wait_until(
        lambda: ("s1", "adm-reopened") in agent._inflight,
        timeout=2, what="reopened prompt acked",
    )
    await agent._project({
        "session_id": "s1", "type": "message.complete", "admission_id": "adm-reopened",
        "payload": {"outcome": "completed", "text": ""},
    })
    await asyncio.wait_for(reopened, 2)
    assert sent == ["fresh"]
