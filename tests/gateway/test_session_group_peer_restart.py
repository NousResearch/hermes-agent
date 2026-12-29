"""Discard and Disband resolve a restarted member's exact lost admission over HTTP."""

import asyncio

import pytest

from gateway import hosted_room_driver as driver, hosted_rooms
from gateway.run import _profile_runtime_scope
from gateway.session_authority import admission_row
from gateway.session_persistence import authority_persistence
from tests.gateway.test_api_unknown_resolution import (
    _AUTH_HEADERS, _close_fixture, _restarted_api_runs,
)
from tests.gateway import test_session_group_peers as peers
from tests.waiting import async_wait_until
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError
from tui_gateway.hosted_room_peer_transport import build_member_dispatch

gateway, linked_peer = peers.gateway, peers.linked_peer


def list_session_admissions(authority, *, session_id, pending_only=True):
    """The session's admission rows, as the member's store lists them."""
    return [admission_row(row) for row in authority_persistence(authority).admissions.list(
        session_id=session_id, pending_only=pending_only)]


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['discard', 'disband'])
@pytest.mark.parametrize('fault', ['none', 'resolve', 'run_id', 'admission_id', 'generation', 'offline'])
async def test_restart_stop_requires_the_members_exact_confirmation(
        gateway, linked_peer, monkeypatch, tmp_path, operation, fault):
    """A real member owner restart leaves an unknown head and a queued follower.

    Seed the home's deferred attempt with that admitted run's receipt; the existing
    peer-HTTP fixture supplies the route and grant revocation for canonical controls.
    """
    _, url, catalog, room = linked_peer
    assert (await peers._seat(gateway, room, url, catalog))[1]['registered']
    service, db = gateway.service, gateway.db
    assert (await peers.call(gateway.owner, 'groups.send', room_id='linked', event_id='ask',
                            payload={'text': '@reviewer review', 'thread_id': 'thread'}))['accepted']
    task, = driver.list_tasks(db, placement='profile', room_id='linked', status='queued')
    identity, binding = task['identity'], service.bindings()[0]
    now = [100.0]
    service.runtime.clock = lambda: now[0]
    lease = driver.acquire_lease(db, placement='profile', room_id='linked', gateway_id=binding.gateway_id,
        authority_epoch=binding.authority_epoch, process_generation='earlier-home',
        ttl_seconds=1, clock=service.runtime.clock)
    driver.start_task(db, identity, lease, placement='profile', expected_cancel_generation=0,
                      clock=service.runtime.clock)
    now[0] = 102.0
    lease = service.runtime._ensure_lease(binding)
    driver.recover_room(db, lease, placement='profile', clock=service.runtime.clock)
    driver.defer_indeterminate_task(db, identity, lease, placement='profile', expected_execution_generation=1,
        expected_cancel_generation=0, reason='member_unavailable', clock=service.runtime.clock)
    peer, route = service.peer_clients[('linked', 'reviewer')], service.peer_routes[('linked', 'reviewer')]
    dispatch = build_member_dispatch(binding=binding, route=route, room_id='linked',
        task_id=identity.task_id, target_profile='default', execution_generation=1,
        source_event_seq=task['payload']['source_event_seq'], prompt=task['payload']['prompt'],
        trace_id=route.trace_id)
    peer.bind_room_scope(**{key: getattr(dispatch, key) for key in (
        'room_id', 'home_install_id', 'authority_gateway_id', 'authority_epoch',
        'member_id', 'target_install_id', 'target_profile')})
    member_home = tmp_path / 'member'
    member_home.mkdir()
    client, adapters, store, owner, unknown, follower, executed, tasks = (
        await _restarted_api_runs(member_home, monkeypatch))
    monkeypatch.setenv('HERMES_HOME', str(gateway.home))
    peer._save_receipt(dispatch, run_id=unknown['request_id'], session_id='api-session')
    run_path = '/v1/runs/' + unknown['request_id']
    original, requests = peer._request, []
    loop = asyncio.get_running_loop()
    broken = [fault]

    def forward(path, *, method='GET', body=None, **kwargs):
        requests.append((method, path, body))
        if not path.startswith('/v1/runs/'):
            return original(path, method=method, body=body, **kwargs)
        if broken[0] == 'offline' or (broken[0] == 'resolve' and path.endswith('/resolve-unknown')):
            raise PeerRunsHTTPError('member response lost', retryable=True)

        async def request():
            with _profile_runtime_scope(member_home):
                response = await client.request(method, path, json=body, headers=_AUTH_HEADERS)
                result = await response.json()
                if response.status >= 400:
                    raise PeerRunsHTTPError(str(result), status_code=response.status,
                                            error_code=result['error']['code'])
                if method == 'GET' and result['status'] == 'unknown':
                    if broken[0] in {'run_id', 'admission_id'}:
                        result[broken[0]] = 'different-admission'
                    elif broken[0] == 'generation':
                        result['execution_generation'] += 1
                return result
        return asyncio.run_coroutine_threadsafe(request(), loop).result(10)

    monkeypatch.setattr(peer, '_request', forward)
    # An observation error is still in backoff when the member returns. Stop must
    # fetch fresh evidence instead of repeating that cached error or running status.
    peer.clock = lambda: 0.0
    record = peer._receipt(identity.task_id, 1)
    saved_fault, broken[0] = broken[0], 'offline'
    try:
        with pytest.raises(PeerRunsHTTPError, match='response lost'):
            await asyncio.to_thread(peer._poll_receipt, record, grant=route.grant)
        broken[0] = saved_fault
        params = {'room_id': 'linked'}
        if operation == 'discard':
            params.update(member_id='reviewer', task_id=identity.task_id, execution_generation=1)
        try:
            result = await peers.call(gateway.owner, 'groups.' + operation, **params)
        except RuntimeError as exc:
            # The base predates the separate typed Disband-refusal fix.
            assert fault != 'none' and 'still stopping' in str(exc)
            result = str(exc)
        if fault != 'none':
            assert not isinstance(result, dict), result
            assert driver.get_task(db, identity, placement='profile')['status'] == 'deferred'
            assert hosted_rooms.room_state(db, placement='profile', room_id='linked').get('disbanded_at') is None
            rows = list_session_admissions(owner, session_id='api-session')
            assert [row['status'] for row in rows] == ['unknown', 'queued']
            assert executed == []
            if fault == 'run_id':
                assert not any(path.endswith('/resolve-unknown') for _, path, _ in requests)
            broken[0] = 'none'
            result = await peers.call(gateway.owner, 'groups.' + operation, **params)
        assert isinstance(result, dict), result
        assert result.get('discarded') if operation == 'discard' else 'tombstone' in result
        settled = driver.get_task(db, identity, placement='profile')
        assert (settled['status'], settled['execution_generation']) == ('cancelled', 1)
        assert (identity.task_id, 1) in peer._terminal_receipts
        await async_wait_until(lambda: all(row['status'] == 'terminal' for row in
            list_session_admissions(owner, session_id='api-session', pending_only=False)),
            what='member follower completes after unknown acknowledgement')
        assert executed == ['FOLLOWER']
        rows = list_session_admissions(owner, session_id='api-session', pending_only=False)
        assert {row['admission_id'] for row in rows} == {unknown['admission_id'], follower['admission_id']}
        assert not any(path == '/v1/runs' for _, path, _ in requests)
        assert gateway.adapter._run_statuses == {}
        exact = {'admission_id': unknown['admission_id'], 'execution_generation': unknown['generation']}
        assert ('POST', run_path + '/resolve-unknown', exact) in requests
        # The same acknowledgement replays safely after the follower has completed.
        await asyncio.to_thread(forward, run_path + '/resolve-unknown', method='POST', body=exact)
        assert executed == ['FOLLOWER']
        if operation == 'discard':
            assert (await peers.call(gateway.owner, 'groups.discard', **params))['discarded']
    finally:
        with _profile_runtime_scope(member_home):
            await _close_fixture(client, adapters, store, tasks)


@pytest.mark.asyncio
async def test_a_changed_capability_digest_re_pins_the_member_seat(gateway, linked_peer, monkeypatch):
    """A member whose toolsets changed keeps its seat: same machine, new digest.

    The room pins the member's capability digest. When the member's toolsets change,
    its catalog digest moves and the pinned digest goes stale. ``register`` must repin
    the seat rather than refuse: the repin only runs after the target gate, so a stale
    pin would otherwise keep the seat refusing forever.
    """
    from gateway.hosted_room_peer import catalog_mapping
    from gateway.hosted_room_execution_policy import execution_policy_mapping
    from gateway.platforms import api_server_room_grants as room_grants

    _server, url, catalog, room = linked_peer
    # Seat the member first so a link record exists; then the member's capabilities
    # change and it re-registers. The stale digest is the only mismatch the repin absorbs.
    await peers._seat(gateway, room, url, catalog)
    # The member's advertised capabilities change: same machine, same profile, same
    # endpoint, one extra protocol version. The member gateway serves this new catalog
    # from its capabilities route, so the probe in ``register`` sees it live.
    changed = catalog_mapping(
        installation_id=catalog['installation_id'],
        protocol_versions=[1, 2],
        endpoint=catalog['endpoint'], link_modes=catalog['link_modes'],
        persistent_process=catalog['persistent_process'], text=catalog['text'],
        attachments=catalog['attachments'],
        target_profile=catalog['execution_policy']['target_profile'],
        execution_policy=execution_policy_mapping(
            target_profile=catalog['execution_policy']['target_profile']))
    assert changed['catalog_digest'] != catalog['catalog_digest'], changed['catalog_digest']
    monkeypatch.setattr(room_grants, '_local_room_catalog',
                        lambda self, profile, installation_id: (
                            execution_policy_mapping(target_profile=profile), changed))

    invitation = await peers.invite(gateway, room)
    registered = await peers.call(gateway.owner, 'groups.peer.register', room_id='linked', member_id='reviewer',
                                  target_url=url, target_profile='default',
                                  grant=invitation['grant'], catalog=changed)
    assert isinstance(registered, dict) and registered.get('registered') is True, registered

    state = await peers.call(gateway.owner, 'groups.state', room_id='linked')
    member = next(m for m in state['room']['members'] if m['member_id'] == 'reviewer')
    assert member['target']['capability_digest'] == changed['catalog_digest']
