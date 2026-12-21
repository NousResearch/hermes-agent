"""A streaming client that leaves stops its API turn as a system producer, not the user.

`run_api_turn` cancels the turn of a streaming chat request whose client disconnected
(#145750). It fired the same generation-fenced Stop as `POST /v1/runs/{id}/stop` with no
label, so the interrupt defaulted to an explicit user Stop and the turn record read
`interrupted_by_user` — a person pressing Stop that never happened (#112647).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionRef
from tests.gateway.test_api_unknown_resolution import _AUTH_HEADERS, _runs_client


@pytest.mark.asyncio
async def test_cancelled_stream_stops_with_the_client_disconnect_label(monkeypatch):
    """The CancelledError branch of `run_api_turn` labels the Stop it issues."""
    import gateway.platforms.api_server_authority_runs as authority_runs
    from gateway import session_api_turn

    calls = []
    started, release = asyncio.Event(), asyncio.Event()

    async def fake_admit(adapter, **kwargs):
        started.set()
        await release.wait()
        return (SimpleNamespace(api_observers={}), None, {'admission_id': 'admission-1'})

    async def fake_stop_run(adapter, run_id, **kwargs):
        calls.append((adapter, run_id, kwargs))

    monkeypatch.setattr(session_api_turn, 'admit_api_turn_async', fake_admit)
    monkeypatch.setattr(authority_runs, 'stop_run', fake_stop_run)

    adapter = SimpleNamespace(_run_admission_aliases={}, _stopping_run_ids={'completion-1'})
    task = asyncio.create_task(session_api_turn.run_api_turn(
        adapter, approval_notify_callback=lambda event: None,
        approval_session_key='completion-1', stop_on_cancel=True))
    await started.wait()
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == [(adapter, 'completion-1', {'tool_reason': 'api stream client disconnected'})]


@pytest.fixture
def _bare_agent():
    from tests.agent.test_interrupt_issuer_attribution import _bare_agent as make_agent
    return make_agent()


@pytest.mark.asyncio
async def test_stop_run_tool_reason_reaches_the_agents_interrupt_issuer(api, owner, _bare_agent):
    """`stop_run(tool_reason=...)` reaches the agent, so the exit reason names the producer."""
    from agent.interrupt_control import interrupt_issuer
    from gateway.platforms.api_server_authority_runs import stop_run

    agent = _bare_agent
    owner.runner._cached_agent_for = lambda route: agent
    owner._schedule = lambda ref: None
    client = _runs_client(api)
    await client.start_server()
    try:
        accepted = await client.post('/v1/runs', json={'input': 'HEAD', 'session_id': 'api-session'},
                                     headers={**_AUTH_HEADERS, 'Idempotency-Key': 'disconnect-run'})
        assert accepted.status == 202, await accepted.text()
        run_id = (await accepted.json())['run_id']
        receipt = owner.receipt

        async def drain_claims_before_stop(actor, target, admission_id):
            # The run must be `started` for stop_run to take the interrupt path.
            seen = await receipt(actor, target, admission_id)
            owner.persistence.admissions.claim(epoch=owner.epoch, session_id='api-session')
            return seen

        owner.receipt = drain_claims_before_stop
        assert (await stop_run(api, run_id, tool_reason='api stream client disconnected'))['status'] == 'stopping'
        assert interrupt_issuer(agent) == 'api_stream_client_disconnected'
    finally:
        from tools.context import set_interrupt
        set_interrupt(False)
        for task in list(api._active_run_tasks.values()):
            task.cancel()
        await client.close()


@pytest.mark.asyncio
async def test_stop_run_without_a_tool_reason_stays_the_users_stop(api, owner, _bare_agent):
    """`POST /v1/runs/{id}/stop` keeps its default: no tool_reason is the person's own Stop."""
    from agent.interrupt_control import interrupt_issuer
    from gateway.platforms.api_server_authority_runs import stop_run

    agent = _bare_agent
    owner.runner._cached_agent_for = lambda route: agent
    owner._schedule = lambda ref: None
    client = _runs_client(api)
    await client.start_server()
    try:
        accepted = await client.post('/v1/runs', json={'input': 'HEAD', 'session_id': 'api-session'},
                                     headers={**_AUTH_HEADERS, 'Idempotency-Key': 'user-stop-run'})
        assert accepted.status == 202, await accepted.text()
        run_id = (await accepted.json())['run_id']
        receipt = owner.receipt

        async def drain_claims_before_stop(actor, target, admission_id):
            seen = await receipt(actor, target, admission_id)
            owner.persistence.admissions.claim(epoch=owner.epoch, session_id='api-session')
            return seen

        owner.receipt = drain_claims_before_stop
        assert (await stop_run(api, run_id))['status'] == 'stopping'
        assert interrupt_issuer(agent) is None
    finally:
        from tools.context import set_interrupt
        set_interrupt(False)
        for task in list(api._active_run_tasks.values()):
            task.cancel()
        await client.close()
