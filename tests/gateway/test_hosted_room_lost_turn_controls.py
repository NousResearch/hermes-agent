"""A group turn a gateway restart lost must not wedge its bot: real owners over private sockets.

The restart leaves the turn's admission ``unknown`` at the head of the bot's room session, and that
head blocks every later turn of the bot, their Stop, and so Delete, until it is resolved.
"""
import time

import pytest

from gateway.session_authority import admission_row
from gateway.session_persistence import authority_persistence
from persistence.gateway.hosted_rooms import HostedTaskIdentity

pytest_plugins = ('tests.gateway.test_hosted_mux_runtime',)


def _admissions(authority, sid):
    return [admission_row(record) for record in authority_persistence(authority).admissions.list(
        session_id=sid, pending_only=False)]


def _seed_lost_turn(mux, member, retained=None):
    """A member turn admitted by a previous process that died mid-turn, recovered as indeterminate
    by this process: its bot's room session is headed by that ``unknown`` admission. With
    *retained*, the member had captured that answer before the restart."""
    from gateway import hosted_room_driver as tasks, hosted_rooms
    from gateway.session_authorities import owner_scope
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from gateway.session_hosted_transport import install_hosted_transport
    from tui_gateway.hosted_room_driver import HostedRoomBinding

    runner, homes, loop, _ = mux
    for authority in runner.session_authorities:
        with owner_scope(authority):
            if getattr(authority, 'hosted_room_service', None) is None:
                authority.hosted_room_service = service = CanonicalHostedRoomService(authority, loop)
                install_hosted_transport(runner.session_control_server, authority, loop, attest=service.attest)
    source = runner.session_authorities.require(homes['alpha'])
    service = source.hosted_room_service
    profile = {'host': 'alpha', 'helper': 'beta'}[member]
    with owner_scope(source):
        service.insert_room(room_id='room', name='Room', owner='alice',
            members=[{'member_id': 'host', 'profile': 'alpha', 'handle': 'host'},
                     {'member_id': 'helper', 'profile': 'beta', 'handle': 'helper'}])
        service.send(room_id='room', event_id='lost-input', payload={'text': f'@{member} lost', 'thread_id': 'thread'})
    store, placement = service.store, service.placement
    queued, = tasks.list_tasks(store, placement=placement, room_id='room')
    identity = queued['identity']
    binding = HostedRoomBinding('room', hosted_rooms.local_authority_gateway_id(), 1)
    old = tasks.acquire_lease(store, placement=placement, room_id='room', gateway_id=binding.gateway_id,
        authority_epoch=1, process_generation='previous-process', ttl_seconds=1, clock=lambda: time.time() - 60)
    tasks.start_task(store, identity, old, placement=placement, expected_cancel_generation=0,
        clock=lambda: time.time() - 60)
    rpc = service._resolve_member_transport(binding, tasks.get_task(store, identity, placement=placement))
    sid = rpc.create(profile=profile, source='bot_room', title='Group: room')['session_id']
    rpc.submit(profile=profile, source='bot_room', session_id=sid, prompt=queued['payload']['prompt'],
               task=identity, execution_generation=1, on_terminal=None)
    # The process died mid-turn: the member's next epoch recovers that claimed input as unknown.
    target = runner.session_authorities.require(homes[profile])
    target_store = authority_persistence(target)
    claimed = admission_row(target_store.admissions.claim(epoch=target.epoch, session_id=sid))
    if retained is None:
        target.epoch = target_store.runtime.begin_epoch(instance_id='restarted')
        assert target_store.admissions.recover(epoch=target.epoch) == 1
    else:
        from gateway.session_settlement_recovery import _mark_unknown
        target.pending_results[claimed['admission_id']] = {
            'result': {'final_response': retained, 'completed': True}, 'usage': {}}
        assert _mark_unknown(target, claimed) == 'unknown'
    target.sessions.pop(sid)
    service.runtime.publish_terminal = None
    lease = service.runtime._ensure_lease(binding)
    assert tasks.recover_room(store, lease, placement=placement, clock=time.time)['indeterminate'] == [identity]
    assert _admissions(target, sid)[0]['status'] == 'unknown'
    return service, binding, identity, rpc, target, sid, profile


def _admits_next_turn(service, binding, rpc, profile, sid):
    """The bot's queue moves: its next room turn is admitted and can be stopped."""
    from gateway import hosted_room_driver as tasks
    following = HostedTaskIdentity(binding.room_id, 'following-task', 'thread', 'following-turn')
    tasks.admit_task(service.store, following, placement=service.placement, payload={
        'target_profile': profile, 'target_member_id': 'host' if profile == 'alpha' else 'helper',
        'source_event_seq': 2, 'prompt': 'Continue.'}, clock=time.time)
    tasks.start_task(service.store, following, service.runtime._ensure_lease(binding), placement=service.placement,
                     expected_cancel_generation=0, clock=time.time)
    accepted = rpc.submit(profile=profile, source='bot_room', session_id=sid, prompt='Continue.', task=following,
                          execution_generation=1, on_terminal=None)
    assert accepted['admission_id']
    assert service.runtime.cancel(following, cancel_id='cleanup')['status'] == 'cancelled'


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('member', ['host', 'helper'])
def test_stop_and_delete_of_a_deferred_lost_turn_free_its_bot(mux, member):
    """A room an older build already deferred (Retry row, bot queue still blocked): Stop, the step
    Delete starts with, must resolve the lost admission, or Delete waits on later turns forever."""
    from gateway import hosted_room_driver as tasks

    service, binding, identity, rpc, target, sid, profile = _seed_lost_turn(mux, member)
    tasks.defer_indeterminate_task(service.store, identity, service.runtime._ensure_lease(binding),
        placement=service.placement, expected_execution_generation=1, expected_cancel_generation=0,
        reason='member_unavailable', clock=time.time)
    assert service.stop_room('room', cancel_id='room-disbanded', require_acknowledged=True) == 1
    assert tasks.get_task(service.store, identity, placement=service.placement)['status'] == 'cancelled'
    assert [row['status'] for row in _admissions(target, sid)] == ['terminal']
    _admits_next_turn(service, binding, rpc, profile, sid)


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('member', ['host', 'helper'])
def test_deferring_a_lost_turn_frees_its_bot_and_keeps_retry(mux, member):
    """Deferral releases the room for later messages; the bot's own queue must be released too, and
    the deferred turn's Retry must run instead of answering ``unknown_execution``."""
    from gateway import hosted_room_driver as tasks

    service, binding, identity, _rpc, target, sid, _profile = _seed_lost_turn(mux, member)
    service.runtime.indeterminate_defer_seconds = 0
    lease = service.runtime._ensure_lease(binding)
    for _ in range(2):  # the first pass only inspects a local session; the deadline has passed
        service.runtime._reconcile_indeterminate(binding, lease)
    assert tasks.get_task(service.store, identity, placement=service.placement)['status'] == 'deferred'
    assert [row['status'] for row in _admissions(target, sid)] == ['terminal']
    retried = service.retry_room_task('room', member_id=member, task_id=identity.task_id, execution_generation=1)
    assert retried['status'] == 'queued'  # its next start runs it under a new generation


@pytest.mark.platforms('linux')
def test_stop_keeps_a_deferred_lost_turn_until_its_attempt_is_resolved(mux, monkeypatch):
    """A Discard that fails must not count as resolved: cancelling then would leave the unknown
    admission heading the bot's session, and Delete would pass while every later turn waits."""
    from gateway import hosted_room_driver as tasks
    from persistence.gateway.hosted_rooms import RoomStopPendingError

    service, binding, identity, rpc, target, sid, profile = _seed_lost_turn(mux, 'host')
    tasks.defer_indeterminate_task(service.store, identity, service.runtime._ensure_lease(binding),
        placement=service.placement, expected_execution_generation=1, expected_cancel_generation=0,
        reason='member_unavailable', clock=time.time)
    transport = type(service._resolve_member_transport(binding, tasks.get_task(
        service.store, identity, placement=service.placement)))
    real_discard = transport.discard

    def failing_discard(self, **kwargs):
        raise OSError('member socket closed mid-discard')

    monkeypatch.setattr(transport, 'discard', failing_discard)
    with pytest.raises(RoomStopPendingError):
        service.stop_room('room', cancel_id='room-disbanded', require_acknowledged=True)
    assert tasks.get_task(service.store, identity, placement=service.placement)['status'] == 'deferred'
    assert _admissions(target, sid)[0]['status'] == 'unknown'

    monkeypatch.setattr(transport, 'discard', real_discard)
    assert service.stop_room('room', cancel_id='room-disbanded', require_acknowledged=True) == 1
    assert [row['status'] for row in _admissions(target, sid)] == ['terminal']
    _admits_next_turn(service, binding, rpc, profile, sid)


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('member', ['host', 'helper'])
def test_retry_of_a_deferred_lost_turn_resolves_its_attempt_and_runs_it_again(mux, member):
    """Retry of a deferred turn whose lost attempt still heads the bot's session resolves that exact
    attempt first, instead of refusing it as an unknown execution forever."""
    from gateway import hosted_room_driver as tasks
    from gateway.session_authorities import owner_scope

    service, binding, identity, _rpc, target, sid, _profile = _seed_lost_turn(mux, member)
    tasks.defer_indeterminate_task(service.store, identity, service.runtime._ensure_lease(binding),
        placement=service.placement, expected_execution_generation=1, expected_cancel_generation=0,
        reason='member_unavailable', clock=time.time)
    source = mux[0].session_authorities.require(mux[1]['alpha'])
    with owner_scope(source):
        retried = service.retry_room_task('room', member_id=member, task_id=identity.task_id,
                                          execution_generation=1)

    assert retried['status'] == 'queued'
    assert _admissions(target, sid)[0]['status'] == 'terminal'


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('member', ['host', 'helper'])
def test_stop_publishes_an_answer_whose_discard_reply_was_lost(mux, member):
    """A Discard committed the lost attempt's captured answer but its reply never reached the room:
    Stop publishes that answer once instead of cancelling the turn, for a bot of this gateway's own
    profile and of another profile's daemon alike."""
    from gateway import hosted_room_driver as tasks, hosted_rooms
    from gateway.session_authorities import owner_scope

    service, binding, identity, rpc, _target, sid, profile = _seed_lost_turn(mux, member, retained='kept')
    tasks.defer_indeterminate_task(service.store, identity, service.runtime._ensure_lease(binding),
        placement=service.placement, expected_execution_generation=1, expected_cancel_generation=0,
        reason='member_unavailable', clock=time.time)
    service.runtime.publish_terminal = service.publish_terminal
    source = mux[0].session_authorities.require(mux[1]['alpha'])
    with owner_scope(source):
        assert rpc.discard(profile=profile, source='bot_room', session_id=sid, expected_task_id=identity.task_id,
                           execution_generation=1)['text'] == 'kept'  # its reply is what got lost
        service.stop_room('room', cancel_id='room-disbanded', require_acknowledged=True)

    events = hosted_rooms.read_events(service.store, placement=service.placement, room_id='room')['events']
    assert tasks.get_task(service.store, identity, placement=service.placement)['status'] == 'settled'
    assert [e['payload'].get('text') for e in events if e['kind'] == 'message.member'] == ['kept']
