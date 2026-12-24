"""Real driver transitions retain passive evidence without becoming replay authority."""
import json

import pytest

from gateway import hosted_room_driver as driver
from persistence.gateway.hosted_rooms import (
    AuthorityHistoryError, HostedRoomError, HostedTaskIdentity, InvalidTaskTransitionError, TaskConflictError,
)
from persistence_assembly import open_persistence, profile_scope
from session_rules import hosted_rooms as work
from tests.fixtures.storage_holder import raw_holder


@pytest.fixture
def store(tmp_path):
    store = open_persistence(profile_scope(home=tmp_path))
    yield store
    store.close()


def snapshot(store):
    with raw_holder(store)._read_ctx() as conn:
        row = conn.execute(f"SELECT record_json FROM {work.SOURCE_TABLE} WHERE disposition='current'").fetchone()
        assert row is not None
        return work.validate(json.loads(row[0]))


def test_driver_transitions_capture_without_manual_publication(store):
    store.hosted_rooms.create_room(placement='profile', room_id='room', name='Room',
                                   members=[{'profile': 'ops', 'handle': 'ops'}], authority_gateway_id='owner', now=10)
    store.hosted_rooms.append_event(placement='profile', room_id='room', event_id='input', kind='message.user',
        actor={'kind': 'user', 'id': 'alice'}, payload={'text': 'hello'},
        authority_gateway_id='owner', authority_epoch=1)
    identity = HostedTaskIdentity('room', 'task', 'thread', 'turn')
    payload = {'target_profile': 'ops', 'prompt': 'private input', 'source_event_seq': 1}
    driver.admit_task(store, identity, placement='profile', payload=payload, clock=lambda: 10)
    queued = snapshot(store)
    assert queued['tasks'][0]['phase'] == 'queued'
    assert 'private input' not in work.encode(queued)
    driver.admit_task(store, identity, placement='profile', payload=payload, clock=lambda: 10)
    assert snapshot(store) == queued
    lease = driver.acquire_lease(store, placement='profile', room_id='room', gateway_id='owner', authority_epoch=1,
        process_generation='process-a', ttl_seconds=10, clock=lambda: 10)
    driver.start_task(store, identity, lease, placement='profile', expected_cancel_generation=0, clock=lambda: 10)
    running = snapshot(store)
    assert running['revision'] > queued['revision']
    assert running['tasks'][0]['phase'] == 'running'
    successor = driver.acquire_lease(store, placement='profile', room_id='room', gateway_id='owner', authority_epoch=1,
        process_generation='process-b', ttl_seconds=10, clock=lambda: 21)
    driver.recover_room(store, successor, placement='profile', clock=lambda: 21)
    unknown = snapshot(store)
    assert unknown['tasks'][0]['phase'] == 'indeterminate'
    with pytest.raises(InvalidTaskTransitionError):
        driver.start_task(store, identity, successor, placement='profile', expected_cancel_generation=0,
                          clock=lambda: 21)
    assert snapshot(store) == unknown
    driver.begin_task_cancel(store, identity, placement='profile', cancel_id='stop', expected_cancel_generation=0,
                             clock=lambda: 21)
    assert snapshot(store)['tasks'][0]['phase'] == 'stopping'
    driver.complete_task_cancel(store, identity, placement='profile', cancel_id='stop', expected_cancel_generation=1,
                                clock=lambda: 21)
    assert snapshot(store)['tasks'][0]['phase'] == 'cancelled'


def test_broken_passive_evidence_does_not_authorize_or_block_stop(store):
    store.hosted_rooms.create_room(placement='profile', room_id='room', name='Room',
                                   members=[{'profile': 'ops', 'handle': 'ops'}], authority_gateway_id='owner', now=10)
    store.hosted_rooms.append_event(placement='profile', room_id='room', event_id='input', kind='message.user',
        actor={'kind': 'user', 'id': 'alice'}, payload={'text': 'hello'},
        authority_gateway_id='owner', authority_epoch=1)
    identity = HostedTaskIdentity('room', 'task', 'thread', 'turn')
    driver.admit_task(store, identity, placement='profile',
                      payload={'target_profile': 'ops', 'prompt': 'hello', 'source_event_seq': 1}, clock=lambda: 10)
    snapshot(store)
    raw_holder(store)._execute_write(lambda conn: conn.execute(f"UPDATE {work.SOURCE_TABLE} SET record_json='broken'"))
    driver.cancel_task(store, identity, placement='profile', cancel_id='stop', expected_cancel_generation=0,
                       clock=lambda: 10)
    assert driver.get_task(store, identity, placement='profile')['status'] == 'cancelled'
    with raw_holder(store)._read_ctx() as conn:
        assert tuple(conn.execute(f"SELECT disposition,record_json FROM {work.SOURCE_TABLE}").fetchone()) == (
            'invalid', 'broken')


IDENTITY = HostedTaskIdentity('room', 'task', 'thread', 'turn')
CONTROL = json.dumps({'kind': 'system', 'id': 'authority-control'})
CLAIM = json.dumps({'previous_gateway_id': 'first', 'authority_gateway_id': 'owner', 'authority_epoch': 2})


def admit_with_corrupt_row(store, *corruption, extra_events=()):
    """Admit a task after the SQL in ``corruption`` damaged a room that is past one authority transfer."""
    store.hosted_rooms.create_room(placement='profile', room_id='room', name='Room',
                                   members=[{'profile': 'ops', 'handle': 'ops'}], authority_gateway_id='first', now=10)
    events = [('input', 'message.user', '{"kind":"user","id":"alice"}', 1, '{"text":"hello"}'),
              ('claim', 'authority.claimed', CONTROL, 2, CLAIM), *extra_events]

    def damage(conn):
        conn.execute("UPDATE hosted_rooms SET authority_gateway_id='owner',authority_epoch=2,next_seq=?", (len(events) + 1,))
        for seq, (event_id, kind, actor, epoch, payload) in enumerate(events, start=1):
            conn.execute("INSERT INTO hosted_room_events VALUES ('room',?,?,?,?,?,?,10)",
                         (seq, event_id, kind, actor, epoch, payload))
        for statement in corruption:
            conn.execute(statement)
    raw_holder(store)._execute_write(damage)
    driver.admit_task(store, IDENTITY, placement='profile',
                      payload={'target_profile': 'ops', 'prompt': 'hello', 'source_event_seq': 1}, clock=lambda: 10)


STOP = ('stop', 'room.stop_requested', '{"kind":"user","id":"alice"}', 2, '{"cancel_id":"c"}')
LAST = ('last', 'message.user', '{"kind":"user","id":"alice"}', 2, '{"text":"bye"}')


@pytest.mark.parametrize('corruption', [
    None,
    "UPDATE hosted_room_events SET payload_json='{bad' WHERE event_id='stop'",
    "UPDATE hosted_room_events SET payload_json='[]' WHERE event_id='stop'",
    "UPDATE hosted_room_events SET payload_json='{bad' WHERE event_id='last'",
    "UPDATE hosted_room_events SET actor_json='{bad' WHERE event_id='last'",
    "UPDATE hosted_room_events SET actor_json='{bad' WHERE event_id='input'",
    "UPDATE hosted_room_events SET actor_json='[]' WHERE event_id='input'",
])
def test_unreadable_stored_events_cost_the_evidence_not_the_room_write(store, corruption):
    """#175308, #175309: a stored event the capture cannot decode is a work-record failure, which it swallows."""
    admit_with_corrupt_row(store, *([corruption] if corruption else []), extra_events=[STOP, LAST])
    assert driver.get_task(store, IDENTITY, placement='profile')['status'] == 'queued'
    if corruption is None:
        assert snapshot(store)['stop']['cancel_id'] == 'c'


@pytest.mark.parametrize('extra_events', [(), (LAST,)])
@pytest.mark.parametrize(('corruption', 'error'), [
    ("UPDATE hosted_rooms SET members_json='{bad'", HostedRoomError),
    ("UPDATE hosted_room_events SET payload_json='{bad' WHERE event_id='claim'", AuthorityHistoryError),
    ("UPDATE hosted_room_events SET actor_json='{bad' WHERE event_id='claim'", AuthorityHistoryError),
])
def test_unreadable_roster_or_authority_history_rolls_the_write_back_with_its_own_error(
        store, corruption, error, extra_events):
    """#175308, #175309: these two escape the capture as their contract errors, never as a raw decode error."""
    with pytest.raises(error, match='is not valid JSON'):
        admit_with_corrupt_row(store, corruption, extra_events=extra_events)
    with pytest.raises(TaskConflictError, match='does not exist'):
        driver.get_task(store, IDENTITY, placement='profile')
