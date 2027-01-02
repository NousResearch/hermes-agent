"""Stop of a queued API run that the drain claims mid-stop interrupts the claim, never 409s."""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionRef
from tests.gateway.test_api_unknown_resolution import _AUTH_HEADERS, _runs_client


@pytest.mark.asyncio
async def test_stop_of_queued_run_claimed_before_cancel_commit_interrupts_the_claim(api, owner):
    interrupted = []
    agent = SimpleNamespace(interrupt=lambda *a: interrupted.append(True))
    owner.runner._cached_agent_for = lambda route: agent
    owner._schedule = lambda ref: None
    client = _runs_client(api)
    await client.start_server()
    try:
        accepted = await client.post('/v1/runs', json={'input': 'HEAD', 'session_id': 'api-session'},
                                     headers={**_AUTH_HEADERS, 'Idempotency-Key': 'race-run'})
        assert accepted.status == 202, await accepted.text()
        run_id = (await accepted.json())['run_id']
        ref = SessionRef(owner.profile_id, 'api-session')
        receipt = owner.receipt

        async def drain_claims_after_stop_read(actor, target, admission_id):
            # The drain claims the head after stop_run read it `queued`, before the cancel commits.
            seen = await receipt(actor, target, admission_id)
            owner.persistence.admissions.claim(epoch=owner.epoch, session_id='api-session')
            return seen
        owner.receipt = drain_claims_after_stop_read

        stopped = await client.post(f'/v1/runs/{run_id}/stop', headers=_AUTH_HEADERS)
        body = await stopped.json()
        assert stopped.status == 200, body
        assert body['status'] == 'stopping', body
        row = owner.persistence.admissions.list(session_id='api-session')[0]
        assert row.status == 'started'
        assert interrupted == [True]  # the claimed generation was told to stop
        assert owner.pending_stops.get(ref.session_id) == row.generation
        assert row.admission_id not in owner.waiters or not owner.waiters[row.admission_id].done()
    finally:
        for task in list(api._active_run_tasks.values()):
            task.cancel()
        await client.close()


@pytest.mark.asyncio
async def test_a_cancelled_stream_stops_its_turn_as_the_client_leaving(monkeypatch):
    """The person pressed nothing: the turn a departed stream leaves behind is stopped by name (#112647)."""
    import gateway.platforms.api_server_authority_runs as authority_runs
    from gateway import session_api_turn

    stops, admitting, release = [], asyncio.Event(), asyncio.Event()

    async def admit(adapter, **kwargs):
        admitting.set()
        await release.wait()
        return SimpleNamespace(api_observers={}), None, {'admission_id': 'a1'}

    async def stop_run(adapter, run_id, **kwargs):
        stops.append((run_id, kwargs))

    monkeypatch.setattr(session_api_turn, 'admit_api_turn_async', admit)
    monkeypatch.setattr(authority_runs, 'stop_run', stop_run)
    adapter = SimpleNamespace(_run_admission_aliases={}, _stopping_run_ids=set())
    turn = asyncio.create_task(session_api_turn.run_api_turn(
        adapter, approval_notify_callback=lambda event: None, approval_session_key='run-1', stop_on_cancel=True))
    await admitting.wait()
    turn.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert stops == [('run-1', {'tool_reason': 'api stream client disconnected'})]


@pytest.mark.asyncio
@pytest.mark.parametrize(('asked', 'issuer'), [
    ({'tool_reason': 'api stream client disconnected'}, 'api_stream_client_disconnected'), ({}, None)])
async def test_stop_run_names_its_issuer_to_the_agent(api, owner, asked, issuer):
    from agent.interrupt_control import interrupt_issuer
    from gateway.platforms.api_server_authority_runs import stop_run
    from tests.agent.test_interrupt_issuer_attribution import _bare_agent
    from tools.context import set_interrupt

    agent = _bare_agent()
    owner.runner._cached_agent_for = lambda route: agent
    owner._schedule = lambda ref: None
    client = _runs_client(api)
    await client.start_server()
    try:
        accepted = await client.post('/v1/runs', json={'input': 'HEAD', 'session_id': 'api-session'},
                                     headers={**_AUTH_HEADERS, 'Idempotency-Key': 'named-stop'})
        run_id = (await accepted.json())['run_id']
        owner.persistence.admissions.claim(epoch=owner.epoch, session_id='api-session')
        assert (await stop_run(api, run_id, **asked))['status'] == 'stopping'
        assert agent._interrupt_requested is True
        assert interrupt_issuer(agent) == issuer
    finally:
        set_interrupt(False)
        for task in list(api._active_run_tasks.values()):
            task.cancel()
        await client.close()
