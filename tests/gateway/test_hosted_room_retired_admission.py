"""A group member's queue never sticks behind the input of a turn the room has moved past.

Regression for #146567: the room deferred a member's turn while its input still sat queued at the
head of the member's session. Every later drain refused that head with ``permission_denied`` and
paused, so each new message to that member was saved and never answered.
"""
import asyncio
import time
from pathlib import Path

import pytest

from gateway.session_authority import admission_row
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.hosted_rooms import HostedTaskIdentity


def _admissions(store, *, session_id, pending_only=True):
    return [admission_row(record) for record in store.admissions.list(session_id=session_id, pending_only=pending_only)]


def _queued_member_turn(hosted_owner, monkeypatch, task_id, prompt):
    from gateway import hosted_room_driver as tasks
    from gateway.hosted_rooms import local_authority_gateway_id
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from tui_gateway.hosted_room_driver import HostedRoomBinding, _member_id
    authority, loop, _, _ = hosted_owner
    store = authority_persistence(authority)
    service = authority.hosted_room_service
    if not isinstance(service, CanonicalHostedRoomService):
        service = authority.hosted_room_service = CanonicalHostedRoomService(authority, loop)
        monkeypatch.setattr(service, 'profile_homes', lambda: {'default': Path(authority.profile_id)})
        service.insert_room(room_id='room', name='Room', owner='alice',
                            members=[{'member_id': 'one', 'profile': 'default', 'handle': 'one'}])
    gateway = local_authority_gateway_id()
    identity = HostedTaskIdentity('room', task_id, 'thread', task_id)
    tasks.admit_task(store, identity, placement='profile', clock=time.time, payload={
        'target_profile': 'default', 'target_member_id': 'one', 'source_event_seq': 1, 'prompt': prompt})
    lease = tasks.acquire_lease(store, placement='profile', room_id='room', gateway_id=gateway,
        authority_epoch=1, process_generation='test', ttl_seconds=120, clock=time.time)
    tasks.start_task(store, identity, lease, placement='profile', expected_cancel_generation=0, clock=time.time)
    task = tasks.get_task(store, identity, placement='profile')
    rpc = service._resolve_member_transport(HostedRoomBinding('room', gateway, 1), task)
    coords = dict(profile='default', source='bot_room')
    sid = rpc.create(**coords, title='Group: room')['session_id']  # the second call resumes the same session
    rpc.submit(**coords, session_id=sid, prompt=prompt, task=identity, member_id=_member_id(task),
               execution_generation=task['execution_generation'], on_terminal=lambda receipt: None)
    return service, rpc, identity, lease


def test_a_deferred_turn_s_queued_input_is_refused_and_the_next_turn_runs(hosted_owner, monkeypatch):
    from gateway import hosted_room_driver as tasks, session_authority
    authority, loop, _, _ = hosted_owner
    _, rpc, stale, lease = _queued_member_turn(hosted_owner, monkeypatch, 'stale', 'first ask')
    # The member is busy past the room's deadline: the room fences that turn as deferred.
    later, store = time.time() + 121, authority_persistence(authority)
    recovered = tasks.acquire_lease(store, placement='profile', room_id='room', gateway_id=lease.gateway_id,
        authority_epoch=1, process_generation='after', ttl_seconds=120, clock=lambda: later)
    tasks.recover_room(store, recovered, placement='profile', clock=lambda: later)
    tasks.defer_indeterminate_task(store, stale, recovered, placement='profile', expected_execution_generation=1,
        expected_cancel_generation=0, reason='member_unavailable', clock=lambda: later)
    tasks.release_lease(store, recovered, placement='profile', clock=lambda: later)
    _queued_member_turn(hosted_owner, monkeypatch, 'live', 'second ask')

    claimed = []
    original = session_authority.SessionAuthority._claim_next

    async def claim(self, ref, live):
        result = await original(self, ref, live)
        claimed.append(result[1]['payload']['text'] if result and result[1] else None)
        raise asyncio.CancelledError  # stop at the first real claim: the head it reached is the proof
    monkeypatch.setattr(session_authority.SessionAuthority, '_claim_next', claim)

    async def drain():
        live = authority.sessions[rpc.ref.session_id]
        try:
            await authority._claim_with_retry(rpc.ref, live)
        except asyncio.CancelledError:
            pass
    asyncio.run_coroutine_threadsafe(drain(), loop).result(10)

    rows = {r['payload']['text']: (r['status'], r['outcome'])
            for r in _admissions(authority_persistence(authority), session_id=rpc.ref.session_id, pending_only=False)}
    assert rows['first ask'] == ('terminal', 'cancelled')
    assert claimed and claimed[-1] == 'second ask'


def test_an_indeterminate_attempt_s_queued_input_is_refused_and_the_room_can_retry(hosted_owner, monkeypatch):
    """#150885: a new driver lease marked the attempt lost (``indeterminate``) while its input still sat
    queued here. It can never run at that generation (execute needs ``running``; a Retry starts a new
    generation), so pausing behind it stranded the member and kept the room's Retry refusing for good."""
    from gateway import hosted_room_driver as tasks
    authority, loop, _, _ = hosted_owner
    service, rpc, stale, lease = _queued_member_turn(hosted_owner, monkeypatch, 'stale', 'first ask')
    later, store = time.time() + 121, authority_persistence(authority)
    recovered = tasks.acquire_lease(store, placement='profile', room_id='room', gateway_id=lease.gateway_id,
        authority_epoch=1, process_generation='after', ttl_seconds=120, clock=lambda: later)
    tasks.recover_room(store, recovered, placement='profile', clock=lambda: later)
    assert tasks.get_task(store, stale, placement='profile')['status'] == 'indeterminate'
    tasks.release_lease(store, recovered, placement='profile', clock=lambda: later)

    async def drain():
        await authority._claim_with_retry(rpc.ref, authority.sessions[rpc.ref.session_id])
    asyncio.run_coroutine_threadsafe(drain(), loop).result(10)

    rows = {r['payload']['text']: (r['status'], r['outcome'])
            for r in _admissions(store, session_id=rpc.ref.session_id, pending_only=False)}
    assert rows['first ask'] == ('terminal', 'cancelled')
    # Nothing holds the attempt open any more: the room's Retry requeues it (a new generation)
    # instead of refusing "the original task attempt is still active".
    service.runtime.retry_indeterminate(stale)
    assert tasks.get_task(store, stale, placement='profile')['status'] == 'queued'


def test_a_running_turn_s_changed_input_is_still_a_hard_denial(hosted_owner, monkeypatch):
    """Only a retired attempt is refused as moved-on: a live one with altered input stays denied."""
    import pytest
    service, rpc, identity, _ = _queued_member_turn(hosted_owner, monkeypatch, 'task', 'frozen')
    authority = hosted_owner[0]
    row, = [r for r in _admissions(authority_persistence(authority), session_id=rpc.ref.session_id) if r['status'] == 'queued']
    with pytest.raises(AuthorityRefusal, match='permission_denied'):
        service.check_admission(rpc.ref, {**row, 'payload': {'text': 'changed'}})
    assert service.check_admission(rpc.ref, row)['identity'] == identity


def test_a_peer_home_moves_on_only_from_an_unchanged_retired_attempt(hosted_owner, tmp_path):
    """Across owner sockets the source's 'retired' answer carries the committed input and owner,
    so a changed row or owner is still a hard denial and only an unchanged one moves the queue on."""
    import pytest
    from types import SimpleNamespace
    from gateway.control_socket import GatewayControlServer
    from gateway.session_contract import SessionRef
    from gateway.session_hosted_transport import (
        HostedRoomOwnerRPC, check_remote_hosted_admission, install_hosted_transport)
    authority, loop, _, _ = hosted_owner
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir(mode=0o700)
    target.mkdir(mode=0o700)
    authority.profile_id = str(target)
    answer = {'owner': 'room-owner', 'retired': False}

    def attest(selector, operation, params):
        result = {'owner': answer['owner'], 'target_home': authority.profile_id, 'prompt': 'input', 'attachments': []}
        return {**result, 'retired': True} if operation == 'execute' and answer['retired'] else result

    def server(home):
        return GatewayControlServer(home, verb_handlers={'identify': lambda: {
            'runtime_protocol': 1, 'state': 'ready', 'instance_id': 'test', 'authority_epoch': 1,
            'served_profiles': [{'home': str(home), 'profile_id': str(home)}],
            'capabilities': ['session-authority-v1'], 'api_origin': 'http://127.0.0.1:1', 'supervisor': 'none'}})
    servers = [server(source), server(target)]
    install_hosted_transport(servers[0], SimpleNamespace(profile_id=str(source)), loop, attest=attest)
    install_hosted_transport(servers[1], authority, loop, attest=lambda *a: None)
    for s in servers:
        assert asyncio.run_coroutine_threadsafe(s.start(), loop).result()
    try:
        rpc = HostedRoomOwnerRPC(home=target, source_home=source, room_id='room', member_id='member', profile='default')
        coords = dict(profile='default', source='bot_room')
        sid = rpc.create(**coords, title='Group: room')['session_id']
        rpc.submit(**coords, session_id=sid, prompt='input', task=HostedTaskIdentity('room', 'task', 'thread', 'turn'),
                   execution_generation=1, member_id='member', on_terminal=lambda r: None)
        row, = _admissions(authority_persistence(authority), session_id=sid, pending_only=False)
        ref = SessionRef(authority.profile_id, sid)
        answer['retired'] = True
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            check_remote_hosted_admission(authority, ref, row)
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            check_remote_hosted_admission(authority, ref, {**row, 'payload': {'text': 'changed'}})
        answer['owner'] = 'someone-else'
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            check_remote_hosted_admission(authority, ref, row)
    finally:
        for s in servers:
            asyncio.run_coroutine_threadsafe(s.stop(), loop).result()


def test_an_attempt_nothing_can_run_reads_stale_and_every_hard_denial_stays(hosted_owner, monkeypatch):
    """#150885: a queued turn whose task row is gone or whose room was disbanded can never run (durable
    evidence), so both the local check and the cross-home ``attest`` say ``stale_hosted_task`` instead
    of the ``permission_denied`` the drain pauses behind for good. A changed input, a task id rebound to
    another turn, an unserved or re-seated member home and a new submit stay hard denials."""
    import json
    from dataclasses import asdict
    from gateway.hosted_rooms import disband_room, local_authority_gateway_id
    from persistence.gateway.hosted_rooms import RoomNotFoundError
    authority, _, _, _ = hosted_owner
    service, rpc, identity, _ = _queued_member_turn(hosted_owner, monkeypatch, 'task', 'frozen')
    ref = rpc.ref
    row, = [r for r in _admissions(authority_persistence(authority), session_id=ref.session_id) if r['status'] == 'queued']
    selector = {'room_id': 'room', 'member_id': 'one', 'profile': 'default'}
    params = {'_target_home': str(authority.profile_id), 'task': asdict(identity), 'execution_generation': 1}

    def reason(call, *args):
        with pytest.raises(AuthorityRefusal) as refused:
            call(*args)
        return refused.value.reason

    gone = HostedTaskIdentity('room', 'pruned', 'thread', 'pruned')
    pruned = {**row, 'request_id': 'hosted:' + json.dumps([asdict(gone), 1], sort_keys=True, separators=(',', ':'))}
    assert reason(service.check_admission, ref, pruned) == 'stale_hosted_task'
    assert reason(service.attest, selector, 'execute', {**params, 'task': asdict(gone)}) == 'stale_hosted_task'
    rebound = HostedTaskIdentity('room', identity.task_id, 'thread', 'another-turn')  # the id now names another turn
    assert reason(service.attest, selector, 'execute', {**params, 'task': asdict(rebound)}) == 'permission_denied'
    moved_turn = {**row, 'request_id': 'hosted:' + json.dumps([asdict(rebound), 1], sort_keys=True, separators=(',', ':'))}
    assert reason(service.check_admission, ref, moved_turn) == 'permission_denied'
    assert reason(service.check_admission, ref, {**row, 'payload': {'text': 'changed'}}) == 'permission_denied'

    # A member home missing from the roster (retirement, handoff) is not proof the attempt is dead:
    # both lanes keep the hard denial the drain pauses behind, so the queued turn survives.
    monkeypatch.setattr(service, 'profile_homes', dict)
    assert reason(service.attest, selector, 'execute', params) == 'permission_denied'
    assert reason(service.check_admission, ref, row) == 'permission_denied'
    moved = Path(authority.profile_id).parent / 'moved-home'
    monkeypatch.setattr(service, 'profile_homes', lambda: {'default': moved})
    assert reason(service.attest, selector, 'execute', params) == 'permission_denied'

    monkeypatch.setattr(service, 'profile_homes', lambda: {'default': Path(authority.profile_id)})
    disband_room(authority_persistence(authority), placement='profile', room_id='room',
                 expected_gateway_id=local_authority_gateway_id(), expected_epoch=1)
    assert reason(service.check_admission, ref, row) == 'stale_hosted_task'
    assert reason(service.attest, selector, 'execute', params) == 'stale_hosted_task'
    with pytest.raises(RoomNotFoundError):  # a new submit to a disbanded room is refused as before
        service.attest(selector, 'submit', params)


@pytest.mark.parametrize('verdict, head', [
    ('stale_hosted_task', ('terminal', 'cancelled', [])),
    ('permission_denied', ('queued', None, ['permission_denied'])),
])
def test_a_source_s_stale_verdict_crosses_the_owner_socket_and_settles_the_head(
        hosted_owner, tmp_path, monkeypatch, verdict, head):
    """Across owner sockets the target only learns the source's verdict through ``owner_request``, which
    maps every reason it does not know to ``runtime_draining`` -- a pause. ``stale_hosted_task`` must
    reach the target's drain intact so it settles the head; a source denial still pauses it."""
    from types import SimpleNamespace
    from gateway.control_socket import GatewayControlServer
    from gateway.session_contract import SessionRef
    from gateway.session_hosted_transport import HostedRoomOwnerRPC, install_hosted_transport
    authority, loop, _, _ = hosted_owner
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir(mode=0o700)
    target.mkdir(mode=0o700)
    authority.profile_id = str(target)
    pauses, pause = [], authority._pause
    monkeypatch.setattr(authority, '_pause', lambda ref, reason: (pauses.append(reason), pause(ref, reason)))

    def attest(selector, operation, params):
        if operation == 'execute':
            raise AuthorityRefusal(verdict)
        return {'owner': 'room-owner', 'target_home': authority.profile_id, 'prompt': 'pending ask', 'attachments': []}

    def server(home):
        return GatewayControlServer(home, verb_handlers={'identify': lambda: {
            'runtime_protocol': 1, 'state': 'ready', 'instance_id': 'test', 'authority_epoch': 1,
            'served_profiles': [{'home': str(home), 'profile_id': str(home)}],
            'capabilities': ['session-authority-v1'], 'api_origin': 'http://127.0.0.1:1', 'supervisor': 'none'}})
    servers = [server(source), server(target)]
    install_hosted_transport(servers[0], SimpleNamespace(profile_id=str(source)), loop, attest=attest)
    install_hosted_transport(servers[1], authority, loop, attest=lambda *a: None)
    for s in servers:
        assert asyncio.run_coroutine_threadsafe(s.start(), loop).result()
    try:
        rpc = HostedRoomOwnerRPC(home=target, source_home=source, room_id='room', member_id='member', profile='default')
        coords = dict(profile='default', source='bot_room')
        sid = rpc.create(**coords, title='Group: room')['session_id']
        rpc.submit(**coords, session_id=sid, prompt='pending ask', task=HostedTaskIdentity('room', 'task', 'thread', 'turn'),
                   execution_generation=1, member_id='member', on_terminal=lambda r: None)
        ref = SessionRef(authority.profile_id, sid)
        asyncio.run_coroutine_threadsafe(authority._claim_with_retry(ref, authority.sessions[sid]), loop).result(15)
        row, = _admissions(authority_persistence(authority), session_id=sid, pending_only=False)
        assert (row['status'], row['outcome'], pauses) == head
    finally:
        for s in servers:
            asyncio.run_coroutine_threadsafe(s.stop(), loop).result()


def test_a_room_cancel_withdraws_the_member_s_queued_input_at_once(hosted_owner, monkeypatch):
    """#150885: Stop on a deferred turn cancelled the room's task but left its input queued in the
    member's session until a drain happened to reach it. The cancel now withdraws it there too."""
    from gateway import hosted_room_driver as tasks
    authority, _, _, _ = hosted_owner
    service, rpc, stale, lease = _queued_member_turn(hosted_owner, monkeypatch, 'stale', 'first ask')
    later, store = time.time() + 121, authority_persistence(authority)
    recovered = tasks.acquire_lease(store, placement='profile', room_id='room', gateway_id=lease.gateway_id,
        authority_epoch=1, process_generation='after', ttl_seconds=120, clock=lambda: later)
    tasks.recover_room(store, recovered, placement='profile', clock=lambda: later)
    tasks.defer_indeterminate_task(store, stale, recovered, placement='profile', expected_execution_generation=1,
        expected_cancel_generation=0, reason='member_unavailable', clock=lambda: later)
    tasks.release_lease(store, recovered, placement='profile', clock=lambda: later)
    monkeypatch.setattr(service, 'confirm_deferred_stop', lambda room_id, task: True, raising=False)
    monkeypatch.setattr(service.runtime, 'confirm_deferred_stop', lambda room_id, task: True)
    assert service.runtime.cancel(stale, cancel_id='stop-1')['status'] == 'cancelled'
    rows = {r['payload']['text']: (r['status'], r['outcome'])
            for r in _admissions(store, session_id=rpc.ref.session_id, pending_only=False)}
    assert rows['first ask'] == ('terminal', 'cancelled'), rows
