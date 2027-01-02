"""A Stop or steer that arrives after a turn's agent run returned, while the turn still shapes,
persists and delivers its answer, finds a finished agent (Bear's review of #174571).

The rule: the worker-returned mark changes exactly one thing about a Stop, whether that finished
agent itself is hard-interrupted. Every other effect (the latch for the generation, a follow-up being
stopped, children interrupted, the caller's answer) is main's. A steer is refused, so it becomes the
next prompt instead of being buffered on an agent that will never read it.

The first test uses real GatewayRunner, Telegram adapter, session authority and drain with a stand-in
agent run (its worker-await seams are real); the second runs the whole real path: ``_run_agent``, the
stream consumer and an ``AIAgent`` against a loopback SSE provider.
"""
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from gateway.platforms.event import MessageEvent
from tests.gateway.test_goal_busy_followup import _reply, _telegram_gateway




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
@pytest.mark.parametrize("worker", ["returned", "cancelled", "timed_out", "follow_up_adopted"])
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
        if worker == "follow_up_adopted":
            # The worker finished (the claim is marked), then a drained follow-up under the same claim
            # adopts its agent: it is working again, so a Stop must hard-interrupt it.
            from gateway.session_runtime_workers import start_turn_worker
            finished = SimpleNamespace(worker_done=threading.Event(), agent_timeout=None)

            def run_sync():
                finished.worker_done.set()  # as _run_sync_with_timeout_lifecycle's finally
                return _reply("the answer")
            start_turn_worker(runner, finished, [agent], run_sync)
            response = await runner._run_agent_await_turn_worker(
                finished, SimpleNamespace(agent_holder=[agent], persist_user_display_metadata=None, poll_timeout=lambda: 5.0), asyncio.Event(), None)
            authority.adopt_agent(sid, claim["generation"], agent)  # the follow-up's TurnRunner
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
        if worker == "returned":
            # The mark changes one thing: the finished agent itself is not hard-interrupted. The Stop is
            # still recorded for the generation, as on main, and still ends the children it registered.
            assert agent.interrupts == [], "the Stop interrupted an agent whose run had already returned"
            assert authority.delivered_stops.get(ref.session_id) == claim["generation"]
            assert child.interrupts == [None], "the Stop must still end the children the turn registered"
            assert agent.steers == [] and steer["status"] == "rejected", steer  # it becomes the next prompt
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


class _SlowSSE(BaseHTTPRequestHandler):
    """Loopback OpenAI-compatible provider: the main turn streams eight words, then holds END until
    ``gate`` is set, so input can land while the agent still works. Records each main request's last
    user text."""
    requests: list = []
    gate = threading.Event()

    def log_message(self, *_args):
        pass

    def _chunk(self, delta, finish=None, usage=None):
        body = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "fake-model",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **({"usage": usage} if usage else {})}
        self.wfile.write(f"data: {json.dumps(body)}\n\n".encode())
        self.wfile.flush()

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        last = next((m.get("content") for m in reversed(req.get("messages") or []) if m.get("role") == "user"), "")
        if isinstance(last, list):
            last = " ".join(part.get("text", "") for part in last if isinstance(part, dict))
        main = bool(req.get("tools"))
        if main:
            type(self).requests.append(str(last))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for part in ([f"word{i} " for i in range(8)] + ["END"]) if main else ["Title"]:
            if part == "END":
                assert type(self).gate.wait(30)  # the test lets the stream end once its mid-turn input is in
            self._chunk({"role": "assistant", "content": part})
        self._chunk({}, "stop", {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_GET(self):
        body = b'{"object":"list","data":[]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["stop_with_follow_up", "stop_no_follow_up", "steer"])
async def test_a_stop_or_steer_while_the_streamed_reply_is_delivered_keeps_mains_outcome(tmp_path, monkeypatch, case):
    """The real path: GatewayRunner, Telegram adapter, session authority and drain, the real ``_run_agent``,
    stream consumer and ``AIAgent`` against a loopback SSE provider. The final streamed text's platform
    send is slow, so a Stop or steer lands after the agent's worker returned, while delivery is still
    running. ``stop_with_follow_up``: a steer sent while the agent still worked left a follow-up queued.
    Every outcome is main's except that the finished agent itself is not hard-interrupted: the Stop is
    recorded for the generation, the follow-up never reaches the model, the reply is delivered. A steer in
    that window is refused (``rejected``), so the client sends it as the next prompt."""
    import gateway.run as gr
    from gateway.config import GatewayConfig, Platform, PlatformConfig, StreamingConfig
    from gateway.platforms.base import SendResult
    from gateway.session_authority import initialize_session_authority
    from gateway.session_busy_controls import correct
    from gateway.session_contract import SessionActor, SessionRef
    from gateway.session_ingress_context import register_transport_home
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from tests.waiting import async_wait_until

    _SlowSSE.requests, _SlowSSE.gate = [], threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowSSE)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (tmp_path / "config.yaml").write_text(
        f"model:\n  provider: custom\n  base_url: http://127.0.0.1:{server.server_port}/v1\n  default: fake-model\n"
        "agent:\n  api_max_retries: 1\nauxiliary:\n  title_generation:\n    enabled: false\n"
        "streaming:\n  enabled: true\n  transport: edit\n  edit_interval: 0.2\n")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-fake\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "42")
    monkeypatch.setenv("HERMES_TELEGRAM_FOLLOWUP_GRACE_SECONDS", "0")
    runner = gr.GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions",
                                            streaming=StreamingConfig(enabled=True, transport="edit", edit_interval=0.2)))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="real-" + case)
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fixture", typing_indicator=False))
    adapter.gateway_runner, runner.adapters = runner, {Platform.TELEGRAM: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    sent, parked, release, worker_back = [], asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow(content):
        if "END" in (content or "") and not release.is_set():
            parked.set()
            await asyncio.wait_for(release.wait(), 30)  # the platform send of the final text is slow

    async def send(chat_id, content, reply_to=None, metadata=None, **_kw):
        sent.append(content)
        await slow(content)
        return SendResult(success=True, message_id=str(len(sent)))

    async def edit_message(chat_id, message_id, content, *_a, **_kw):
        sent.append(content)
        await slow(content)
        return SendResult(success=True, message_id=message_id)

    monkeypatch.setattr(adapter, "send", send)
    monkeypatch.setattr(adapter, "edit_message", edit_message)
    real_await = runner._run_agent_await_turn_worker

    async def noted_await(*args, **kwargs):  # instrumentation: when the worker's result came back
        result = await real_await(*args, **kwargs)
        worker_back.set()
        return result
    monkeypatch.setattr(runner, "_run_agent_await_turn_worker", noted_await)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    actor = SessionActor("human", authority.profile_id, frozenset({"session:submit", "session:control"}), "desktop")
    try:
        await adapter.handle_message(MessageEvent(text="question", source=source, message_id="1"))
        await async_wait_until(lambda: _SlowSSE.requests, timeout=30, what="the turn's provider request")
        sid = next(iter(authority.sessions))
        ref, controls = SessionRef(authority.profile_id, sid), SimpleNamespace(authority=authority, actor=actor)
        generation = authority._handle(ref).execution_generation
        if case == "stop_with_follow_up":  # steered while the agent still streams: a leftover follow-up
            steered = await correct(controls, ref, {"session_id": sid, "text": "also this",
                                                    "execution_generation": generation}, verb="steer")
            assert steered["status"] == "queued", steered
        _SlowSSE.gate.set()
        await asyncio.wait_for(worker_back.wait(), 60)
        await asyncio.wait_for(parked.wait(), 30)
        _generation, agent = authority.adopted[sid]
        assert authority._handle(ref).execution_state == "running"
        if case == "steer":
            steer = await correct(controls, ref, {"session_id": sid, "text": "late steer",
                                                  "execution_generation": generation}, verb="steer")
            assert steer["status"] == "rejected", steer  # the client sends it as the next prompt
            assert not agent._pending_steer
        else:
            await authority.interrupt(actor, ref, generation)
            assert authority.delivered_stops.get(sid) == generation  # recorded for the generation, as on main
        assert agent._interrupt_requested is False  # the only difference from main
        release.set()
        drain = authority.sessions[sid].task
        await asyncio.wait([drain], timeout=40)
        assert drain.done()
        assert [text.startswith("question") for text in _SlowSSE.requests] == [True], \
            "a follow-up reached the model after the Stop"
        assert any("END" in (text or "") for text in sent), "the reply was not delivered"
    finally:
        _SlowSSE.gate.set()
        release.set()
        server.shutdown()
        server.server_close()
