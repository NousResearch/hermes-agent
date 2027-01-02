"""Legacy /v1/chat/completions streams surface approval requests that the client can resolve
through ``POST /v1/runs/{completion_id}/approval`` (#51871)."""
import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from tests.gateway.test_api_server import _create_app, _make_adapter
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session


def _approval_agent(decisions):
    agent = MagicMock()
    agent.session_prompt_tokens = agent.session_completion_tokens = agent.session_total_tokens = 0

    def run_conversation(**_kw):
        # The real blocking wait the terminal guard uses, reached through the turn's contextvar.
        from approval.gate import _gateway_notify_cb
        from approval.context import get_current_session_key
        from approval.gateway_wait import _await_gateway_decision
        key = get_current_session_key(default="")
        decisions.append(_await_gateway_decision(
            key, _gateway_notify_cb(key), {"command": "rm -rf /tmp/x", "description": "dangerous",
                                           "pattern_key": "rm"}))
        return {"final_response": "ok", "messages": []}
    agent.run_conversation.side_effect = run_conversation
    return agent


@pytest.mark.asyncio
async def test_streamed_completion_approval_resolves_via_runs_endpoint(monkeypatch):
    # Bound the agent thread's blocking wait so a regression fails fast instead of holding teardown.
    monkeypatch.setattr("approval.context._get_approval_timeout", lambda: 5)
    adapter, decisions = _make_adapter(), []
    app = _create_app(adapter)
    app.router.add_post("/v1/runs/{run_id}/approval", adapter._handle_run_approval)
    async with TestClient(TestServer(app)) as cli:
        with patch.object(adapter, "_create_agent", side_effect=lambda **_k: _approval_agent(decisions)):
            resp = await cli.post("/v1/chat/completions", json={
                "model": "hermes-agent", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
            assert resp.status == 200
            async def _first_approval():
                event = None
                async for raw in resp.content:
                    line = raw.decode().strip()
                    if line == "event: approval.request":
                        event = "next"
                    elif event == "next" and line.startswith("data: "):
                        return json.loads(line[6:])
                return None
            event = await asyncio.wait_for(_first_approval(), 10)
            assert event and event["run_id"].startswith("chatcmpl") and event["command"]
            approval = await cli.post(f"/v1/runs/{event['run_id']}/approval", json={"choice": "once"})
            assert approval.status == 200, await approval.text()
            assert "[DONE]" in (await asyncio.wait_for(resp.text(), 10))
    assert decisions and decisions[0]["choice"] == "once"
    assert event["run_id"] not in adapter._run_approval_sessions
    assert adapter._run_statuses[event["run_id"]]["status"] == "completed"


def _canonical_approval_turn(owner, decisions):
    """A controlled canonical turn: the real blocking gateway wait, published through the
    authority's shared controls exactly as ``TurnRunner._approval_notify_sync`` does."""
    async def handle(event):
        from gateway.session_results import execution_result
        from approval.gateway_wait import _await_gateway_decision
        sid = event.source.chat_id
        live, generation = owner.sessions[sid], session_row(owner.persistence, sid)['runtime_generation']

        def notify(data):
            owner.register_approval(sid, generation, live.route, data)
        decisions.append(await asyncio.to_thread(_await_gateway_decision, live.route, notify, {
            "command": "rm -rf /tmp/x", "description": "dangerous", "pattern_key": "rm"}))
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'
    return handle


async def _sse_event(resp, name):
    pending = None
    async for raw in resp.content:
        line = raw.decode().strip()
        if line == f"event: {name}":
            pending = True
        elif pending and line.startswith("data: "):
            return json.loads(line[6:])
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat_completions", "session_stream"])
async def test_canonical_streamed_approval_reaches_sse_and_resolves_via_runs_endpoint(api, owner, monkeypatch, surface):
    """Under the session authority the advertised stream run id is bound to its exact durable
    admission: the shared approval prompt reaches the SSE, and the generation-fenced reply to
    ``POST /v1/runs/{run_id}/approval`` resolves the same waiter WS viewers see."""
    monkeypatch.setattr("approval.context._get_approval_timeout", lambda: 5)
    decisions = []
    owner.runner._handle_message = _canonical_approval_turn(owner, decisions)
    app = _create_app(api)
    app.router.add_post("/v1/runs/{run_id}/approval", api._handle_run_approval)
    async with TestClient(TestServer(app)) as cli:
        if surface == "chat_completions":
            resp = await cli.post("/v1/chat/completions", json={
                "model": "hermes-agent", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
            prefix = "chatcmpl"
        else:
            seed_session(owner.persistence, "api-stream", "api_server")
            resp = await cli.post("/api/sessions/api-stream/chat/stream", json={"message": "hi"})
            prefix = "run_"
        assert resp.status == 200, await resp.text()
        event = await asyncio.wait_for(_sse_event(resp, "approval.request"), 10)
        assert event and event["run_id"].startswith(prefix) and event["command"], event
        assert set(event["choices"]) == {"once", "session", "always", "deny"}
        stale = await cli.post(f"/v1/runs/{event['run_id']}/approval", json={
            "request_id": event["request_id"], "execution_generation": event["execution_generation"] + 1,
            "choice": "once"})
        assert stale.status == 409 and (await stale.json())["error"]["code"] == "stale_generation"
        approval = await cli.post(f"/v1/runs/{event['run_id']}/approval", json={
            "request_id": event["request_id"], "execution_generation": event["execution_generation"],
            "choice": "once"})
        assert approval.status == 200, await approval.text()
        assert (await approval.json())["status"] == "resolved"
        await asyncio.wait_for(resp.text(), 10)
    assert decisions and decisions[0]["choice"] == "once"


@pytest.mark.asyncio
async def test_exact_streamed_retry_replays_the_already_pending_approval(api, owner, monkeypatch):
    """A client that disconnects while an approval is pending and retries the unchanged request
    (same session, Idempotency-Key, auth scope) reuses the admission under a new completion id.
    The prompt was published before the retry subscribed, so the retry stream must replay it from
    the authority's pending controls, or an SSE-only client waits on a prompt it never sees."""
    monkeypatch.setattr("approval.context._get_approval_timeout", lambda: 15)
    decisions = []
    owner.runner._handle_message = _canonical_approval_turn(owner, decisions)
    api._api_key = "pending-retry-key-long-enough"
    headers = {"Authorization": "Bearer " + api._api_key, "X-Hermes-Session-Id": "retry-sse",
               "Idempotency-Key": "retry-once"}
    body = {"model": "hermes-agent", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    app = _create_app(api)
    app.router.add_post("/v1/runs/{run_id}/approval", api._handle_run_approval)
    async with TestClient(_ProductionServer(app)) as cli:
        first = await cli.post("/v1/chat/completions", json=body, headers=headers)
        assert first.status == 200, await first.text()
        original = await asyncio.wait_for(_sse_event(first, "approval.request"), 10)
        assert original, "first stream never saw the approval"
        retry = await cli.post("/v1/chat/completions", json=body, headers=headers)
        assert retry.status == 200, await retry.text()
        replayed = await asyncio.wait_for(_sse_event(retry, "approval.request"), 5)
        first.close()  # first stream leaves once the retry is observing the same admission
        assert replayed["request_id"] == original["request_id"]
        assert replayed["execution_generation"] == original["execution_generation"]
        assert replayed["run_id"].startswith("chatcmpl") and replayed["run_id"] != original["run_id"]
        approval = await cli.post(f"/v1/runs/{replayed['run_id']}/approval", json={
            "request_id": replayed["request_id"], "execution_generation": replayed["execution_generation"],
            "choice": "once"}, headers={"Authorization": headers["Authorization"]})
        assert approval.status == 200, await approval.text()
        assert (await approval.json())["status"] == "resolved"
        text = await asyncio.wait_for(retry.text(), 10)
    assert "[DONE]" in text and text.count("event: approval.request") == 0  # replayed exactly once
    assert [d["choice"] for d in decisions] == ["once"]
    with raw_holder(owner.persistence)._read_ctx() as conn:
        rows = conn.execute("SELECT status FROM session_admissions WHERE principal_id='api'").fetchall()
    assert [r[0] for r in rows] == ["terminal"]


class _ProductionServer(TestServer):
    """``TestServer`` cancels a handler when its client leaves; production's ``AppRunner`` does not."""

    async def _make_runner(self, **kwargs):
        return await super()._make_runner(**{**kwargs, "handler_cancellation": False})


class _StoppableTurn:
    """A canonical turn that holds after its first step until a Stop reaches its agent."""

    def __init__(self):
        self.started, self.release, self.steps, self.interrupted = asyncio.Event(), asyncio.Event(), [], False

    def hard_interrupt(self, _message=None, **_kw):
        self.interrupted = True
        self.release.set()

    async def execute(self, authority, ref, row):
        authority.adopt_agent(ref.session_id, row["generation"], self)
        self.steps.append("first step")
        self.started.set()
        await self.release.wait()
        if not self.interrupted:
            self.steps.append("second step")
        result = {"final_response": "done", "messages": [], "interrupted": self.interrupted}
        authority.pending_results[row["admission_id"]] = {"result": result, "usage": {}}
        return "done"


@pytest.mark.asyncio
@pytest.mark.parametrize(("during_admission", "overlap"), [(False, False), (True, False), (False, True)])
async def test_canonical_chat_stream_disconnect_stops_its_turn(api, owner, monkeypatch, during_admission, overlap):
    """#145750: a disconnected streaming chat client stops its canonical turn: a running claim is
    interrupted, a row still being admitted is cancelled, and an attached retry keeps the turn alive."""
    from gateway import session_finite
    from gateway.platforms import api_server
    from tests.waiting import async_wait_until
    turn, abandoned, abandon = _StoppableTurn(), asyncio.Event(), api_server._abandon_agent_task

    async def noticed(*args, **kwargs):
        abandoned.set()
        return await abandon(*args, **kwargs)
    monkeypatch.setattr(session_finite, "execute_finite_admission", turn.execute)
    monkeypatch.setattr(api_server, "_abandon_agent_task", noticed)
    monkeypatch.setattr(api_server, "CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS", 0.05)
    lock = owner._api_admissions = asyncio.Lock()

    def rows():
        with raw_holder(owner.persistence)._read_ctx() as conn:
            return [tuple(r) for r in conn.execute(
                "SELECT status, outcome FROM session_admissions WHERE principal_id='api'").fetchall()]
    async with TestClient(_ProductionServer(_create_app(api))) as cli:
        if during_admission:
            await lock.acquire()  # the admission commits only after the client has gone
        body = {"model": "hermes-agent", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        headers = {}
        if overlap:
            api._api_key = "test-stream-retry-key"
            headers = {"Authorization": "Bearer " + api._api_key, "X-Hermes-Session-Id": "shared-stream",
                       "Idempotency-Key": "retry-once"}
        resp = await cli.post("/v1/chat/completions", json=body, headers=headers)
        assert resp.status == 200, await resp.text()
        if overlap:
            retry = await cli.post("/v1/chat/completions", json=body, headers=headers)
            await async_wait_until(
                lambda: any(len(group) == 2 for group in getattr(owner, "api_observers", {}).values()),
                timeout=5, what="retry observing the same admission",
            )
        if not during_admission:
            await asyncio.wait_for(turn.started.wait(), 5)
        resp.close()
        await asyncio.wait_for(abandoned.wait(), 5)  # a keepalive write noticed the closed client
        if overlap:
            try:
                await async_wait_until(
                    lambda: len(api._run_admission_aliases) <= 1,
                    timeout=5, what="first stream detached",
                )
                assert not turn.interrupted, "disconnect stopped the retry's active turn"
            finally:
                turn.release.set()
            assert "[DONE]" in await asyncio.wait_for(retry.text(), 5)
            assert turn.steps == ["first step", "second step"]
            return
        if during_admission:
            lock.release()
        try:
            await async_wait_until(lambda: rows() and rows()[0][0] == "terminal", timeout=3,
                                   what="the disconnected stream's turn was stopped")
        finally:
            turn.release.set()
    assert turn.steps == ([] if during_admission else ["first step"])
    assert rows() == [("terminal", "cancelled" if during_admission else "interrupted")]
    assert not api._run_admission_aliases and not api._stopping_run_ids and not getattr(owner, "api_observers", None)
