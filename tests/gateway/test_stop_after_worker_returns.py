"""A Stop or steer that arrives after a turn's agent run returned, while the turn still shapes,
persists and delivers its answer, has no live turn to reach (Bear's review of #174571).

The result reaches ``pending_results`` only once the whole handler returns, so until then the
returned-turn rule could not tell: the finished agent was hard-interrupted, the run marked stopped,
and a steer accepted onto an agent that will never read it. Real GatewayRunner, Telegram adapter,
session authority and drain; only the agent run is a stand-in.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway.platforms.event import MessageEvent
from tests.gateway.test_goal_busy_followup import _reply, _telegram_gateway


# Cases that run _run_agent's own worker sequence (real start_turn_worker and worker await).
LOCAL_WORKER = ("streaming_delivery", "follow_up_worker", "follow_up_decided")


class _Agent:
    def __init__(self, children=()):
        self.interrupts, self.steers = [], []
        self._active_children, self._active_children_lock = list(children), threading.Lock()

    def interrupt(self, message=None):
        self.interrupts.append(message)

    def steer(self, text, **_kwargs):
        self.steers.append(text)
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("worker", ["returned", "cancelled", "timed_out", "streaming_delivery", "follow_up_worker",
                                    "follow_up_decided"])
async def test_stop_and_steer_after_the_agent_run_returned_reach_only_its_children(tmp_path, monkeypatch, worker):
    from gateway import session_ingress
    from gateway.session_busy_controls import correct
    from gateway.session_contract import SessionActor, SessionRef

    runner, authority, adapter, db, _sent = await _telegram_gateway(tmp_path, monkeypatch, "worker-returned")
    child = _Agent()  # a background review the turn's agent registered: it can outlive the turn
    agent = _Agent([child])
    parked, release, answered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    stuck_released = threading.Event()
    claim = {}

    async def run_agent(**kw):
        sid = authority.logical_owner(kw["session_id"])
        claim["sid"], claim["generation"] = sid, authority.sessions[sid].event_stream.execution["execution_generation"]
        authority.adopt_agent(sid, claim["generation"], agent)  # as run_turn_runner does for its claim
        if worker == "cancelled":
            raise asyncio.CancelledError  # the await was cancelled: the worker may still be running
        if worker == "timed_out":
            # An inactivity timeout: _run_agent returns its synthetic result while the turn's worker
            # thread is still stuck (hard-interrupted, but not yet out of its tool or agent build).
            from gateway.session_runtime_workers import start_turn_worker
            stuck = SimpleNamespace(worker_done=threading.Event())

            def run_sync():
                stuck_released.wait(10)
                stuck.worker_done.set()
            start_turn_worker(runner, stuck, [agent], run_sync)
        if worker in LOCAL_WORKER:
            # _run_agent's own sequence: a real turn worker finishes, the real await returns its result,
            # then the turn still has delivery (or a follow-up) ahead before _run_agent returns.
            from gateway.session_runtime_workers import start_turn_worker
            finished = SimpleNamespace(worker_done=threading.Event(), agent_timeout=None)

            def run_sync():
                finished.worker_done.set()  # as _run_sync_with_timeout_lifecycle's finally
                return _reply("the answer")
            start_turn_worker(runner, finished, [agent], run_sync)
            response = await runner._run_agent_await_turn_worker(
                finished, SimpleNamespace(agent_holder=[agent]), asyncio.Event(), None)
            if worker == "streaming_delivery":
                await adapter.send("42", "the streamed answer")  # parked in the platform send
            elif worker == "follow_up_worker":  # a queued follow-up's worker starts under the same claim
                start_turn_worker(runner, SimpleNamespace(worker_done=threading.Event()), [agent],
                                  lambda: stuck_released.wait(10))
                await park()
            else:  # the claim has decided to run a drained follow-up next
                source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
                with runner._follow_up_turn_event(source, runner._session_key_for_source(source), source, None,
                                                  "follow-up"):
                    await park()
            return response
        return _reply("the answer")

    async def park():
        parked.set()
        await asyncio.wait_for(release.wait(), 10)

    if worker in ("returned", "timed_out"):
        post_turn_hooks = runner._hmwa_post_turn_hooks

        async def parked_hooks(*args, **kwargs):  # a later step of the same turn
            await park()
            return await post_turn_hooks(*args, **kwargs)
        monkeypatch.setattr(runner, "_hmwa_post_turn_hooks", parked_hooks)
    elif worker == "cancelled":
        release_marker = session_ingress._release_turn_marker

        async def parked_unwind(*args):  # the claim unwinding from the cancelled await
            await park()
            return await release_marker(*args)
        monkeypatch.setattr(session_ingress, "_release_turn_marker", parked_unwind)
    monkeypatch.setattr(runner, "_run_agent", run_agent)
    send = adapter.send

    async def recording_send(chat_id, content, reply_to=None, metadata=None):
        if content == "the streamed answer":
            await park()  # the stream consumer's platform send is slow
        result = await send(chat_id, content, reply_to, metadata)
        if content == "the answer":
            answered.set()
        return result
    monkeypatch.setattr(adapter, "send", recording_send)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    try:
        await adapter.handle_message(MessageEvent(text="question", source=source, message_id="1"))
        await asyncio.wait_for(parked.wait(), 10)
        ref = SessionRef(authority.profile_id, claim["sid"])
        actor = SessionActor("human", authority.profile_id, frozenset({"session:submit", "session:control"}), "desktop")
        assert authority._handle(ref).execution_state == "running"
        await authority.interrupt(actor, ref, claim["generation"])
        steer = await correct(SimpleNamespace(authority=authority, actor=actor), ref, {
            "session_id": ref.session_id, "text": "also this", "execution_generation": claim["generation"]}, verb="steer")
        if worker in ("returned", "streaming_delivery"):
            assert agent.interrupts == [], "the Stop interrupted an agent whose run had already returned"
            assert agent.steers == [] and steer["status"] == "rejected", steer
            assert authority.delivered_stops.get(ref.session_id) != claim["generation"]
            assert child.interrupts == [None], "the Stop must still end the children the turn registered"
            release.set()
            await asyncio.wait_for(answered.wait(), 10)  # the turn still delivers its own answer
        else:
            assert agent.interrupts == [None], f"a {worker} agent run may still be running: the Stop must reach it"
            assert agent.steers == ["also this"]
            stuck_released.set()
            release.set()
        drain = authority.sessions[ref.session_id].task
        await asyncio.wait([drain], timeout=10)  # the cancelled one unwinds as cancelled
        assert drain.done()
    finally:
        stuck_released.set()
        release.set()
        db.close()
