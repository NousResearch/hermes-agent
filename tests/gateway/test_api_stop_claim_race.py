"""Stop of a queued API run that the drain claims mid-stop interrupts the claim, never 409s."""
import asyncio
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.session_api_turn import admit_api_turn, observe_api_turn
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
async def test_interrupt_claim_reaps_the_adopted_turn_only_after_stop():
    """An authority Stop must clean up processes owned by the exact adopted turn."""
    from gateway.platforms.api_server_authority_runs import interrupt_claim

    ref = SessionRef("default", "api-session")
    agent = SimpleNamespace()

    async def interrupt(_actor, _ref, _generation, *, on_stopped):
        on_stopped(True)

    authority = SimpleNamespace(adopted={ref.session_id: (7, agent)}, interrupt=interrupt)
    with patch("gateway.platforms.api_server._reap_disconnected_agent_processes") as reap:
        assert await interrupt_claim(authority, object(), ref, 7) is True
    reap.assert_called_once_with(agent, source="api_server_run_stop")


@pytest.mark.asyncio
async def test_interrupt_claim_does_not_reap_when_stop_did_not_land():
    """A Stop racing a finished turn must not reap the next turn's processes."""
    from gateway.platforms.api_server_authority_runs import interrupt_claim

    ref = SessionRef("default", "api-session")
    agent = SimpleNamespace()

    async def interrupt(_actor, _ref, _generation, *, on_stopped):
        on_stopped(False)

    authority = SimpleNamespace(adopted={ref.session_id: (7, agent)}, interrupt=interrupt)
    with patch("gateway.platforms.api_server._reap_disconnected_agent_processes") as reap:
        assert await interrupt_claim(authority, object(), ref, 7) is False
    reap.assert_not_called()


@pytest.mark.asyncio
async def test_session_stream_disconnect_detaches_without_cancelling_the_admission(api, owner):
    """Losing a session observer must leave its queued turn available to the drain."""
    scheduled = asyncio.Event()
    owner._schedule = lambda ref: scheduled.set()
    run_id = 'run-disconnect'
    admitted = admit_api_turn(api, session_id='session', request_id=run_id,
                              user_message='continue', conversation_history=[])
    admission_id = admitted[2]['admission_id']
    observer = asyncio.create_task(observe_api_turn(admitted))
    await asyncio.wait_for(scheduled.wait(), timeout=5)

    with suppress(asyncio.CancelledError):
        await api._drain_session_stream_task_on_disconnect(
            run_id, observer, interrupt_message='SSE client disconnected', shield_wait=False
        )

    assert owner.persistence.admissions.get(admission_id=admission_id).status == 'queued'
    assert not owner.waiters[admission_id].done()
    assert observer.cancelled()
