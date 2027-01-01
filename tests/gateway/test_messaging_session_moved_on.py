"""Messaging-session reads after the conversation moved on (RT-18, TUI-19 on messaging rows, #134889).

A messaging lane's control card (goal, loop, heartbeat) follows the conversation through compression,
and an old conversation opened read-only for a refused delete is not a live session.
"""
import pytest

from tests.gateway.test_authority_cold_route_recovery import _cold, _compressed_lane, _ref, _superseded
from tests.fixtures.storage_read import session_row


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))


@pytest.mark.asyncio
async def test_the_control_card_of_a_compressed_messaging_session_reads_its_current_segment(tmp_path):
    from hermes_cli.goals import GoalState
    from gateway.session_ancillary import control_snapshot
    _compressed_lane(tmp_path)
    cold = await _cold(tmp_path)
    cold.authority.authorize(cold.actor, _ref('lane-root'), 'session:read')
    # Compression moves automation state to the continuation and archives the root's copy.
    cold.authority.persistence.state_meta.set('goal:lane-root', GoalState('ROOT_GOAL', status='cleared').to_json())
    cold.authority.persistence.state_meta.set('goal:lane-tip', GoalState('TIP_GOAL').to_json())

    snapshot = control_snapshot(cold.authority, _ref('lane-root'))

    assert snapshot['goal']['title'] == 'TIP_GOAL'


@pytest.mark.asyncio
async def test_an_unviewed_superseded_mount_is_not_listed_live(tmp_path):
    """A refused delete of an old conversation leaves its read-only mount behind with no viewer."""
    from gateway.session_controls import AuthorityConnection
    cold, _successor = await _superseded(tmp_path)
    connection = AuthorityConnection(cold.authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'fixture', 'instance_id': 'cold',
        'capabilities': ['session:read']})
    resumed = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 'old'}})
    assert cold.authority.sessions['old'].detached, resumed
    listed = await connection.dispatch({'id': 2, 'method': 'session.list', 'params': {}})
    assert 'old' in {row['id'] for row in listed['result']['sessions']}, 'a viewed historic mount stays listed'

    await connection.dispatch({'id': 3, 'method': 'session.detach', 'params': {
        'session_id': 'old', 'subscription_id': resumed['result']['subscription_id']}})
    listed = await connection.dispatch({'id': 4, 'method': 'session.list', 'params': {}})
    active = await connection.dispatch({'id': 5, 'method': 'session.active_list', 'params': {}})

    assert 'old' not in {row['id'] for row in listed['result']['sessions']}
    assert 'old' not in {row.get('id') or row.get('session_id') for row in active['result']['sessions']}


@pytest.mark.asyncio
async def test_an_old_messaging_conversation_can_be_deleted_from_the_picker(tmp_path):
    """The picker reads the revision with ``session.resume`` (a read-only mount for a conversation its
    chat moved past), then deletes by ``session.mutate``; the delete removes this row only."""
    from gateway.session_controls import AuthorityConnection
    cold, successor = await _superseded(tmp_path)
    connection = AuthorityConnection(cold.authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'fixture', 'instance_id': 'cold',
        'capabilities': ['session:read', 'session:control']})
    resumed = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 'old'}})
    assert cold.authority.sessions['old'].detached, resumed
    lane = cold.store._generate_session_key(successor.origin)
    cold.authority.runner._evict_cached_agent = lambda key, **kw: key != lane or pytest.fail('evicted the chat route')

    deleted = await connection.dispatch({'id': 2, 'method': 'session.mutate', 'params': {
        'session_id': 'old', 'request_id': 'delete-old', 'operation': 'delete', 'payload': {},
        'expected_revision': resumed['result']['revision'],
        'expected_generation': resumed['result']['execution_generation']}})

    assert 'result' in deleted, deleted
    assert session_row(cold.authority.persistence, 'old') is None
    assert 'old' not in cold.authority.sessions
    assert cold.store.get_or_create_session(successor.origin).session_id == successor.session_id


@pytest.mark.asyncio
async def test_an_old_messaging_conversation_takes_every_other_write(tmp_path):
    from gateway.session_controls import AuthorityConnection
    cold, _successor = await _superseded(tmp_path)
    connection = AuthorityConnection(cold.authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'fixture', 'instance_id': 'cold',
        'capabilities': ['session:read', 'session:control']})
    resumed = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 'old'}})
    renamed = await connection.dispatch({'id': 2, 'method': 'session.mutate', 'params': {
        'session_id': 'old', 'request_id': 'rename-old', 'operation': 'rename', 'payload': {'title': 'x'},
        'expected_revision': resumed['result']['revision']}})
    assert 'result' in renamed, renamed  # Teknium's ruling: the apps keep a chat's old conversation


@pytest.mark.asyncio
async def test_an_unopened_old_messaging_conversation_deletes_on_the_first_attempt(tmp_path):
    """Desktop reads the revision from the stored row without mounting it; the delete itself mounts."""
    from gateway.session_controls import AuthorityConnection
    cold, _successor = await _superseded(tmp_path)
    connection = AuthorityConnection(cold.authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'fixture', 'instance_id': 'cold',
        'capabilities': ['session:read', 'session:control']})
    row = session_row(cold.authority.persistence, 'old')
    assert 'old' not in cold.authority.sessions

    deleted = await connection.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
        'session_id': 'old', 'request_id': 'delete-cold', 'operation': 'delete', 'payload': {},
        'expected_revision': row['runtime_revision'], 'expected_generation': row['runtime_generation']}})

    assert 'result' in deleted, deleted
    assert session_row(cold.authority.persistence, 'old') is None


@pytest.mark.asyncio
async def test_a_compressed_messaging_conversation_deletes_by_its_listed_segment(tmp_path):
    """Listings name a compressed conversation by its current segment; the delete authorizes on the
    lineage root, where the lane's session lives, and removes the whole conversation."""
    from gateway.session_controls import AuthorityConnection
    _compressed_lane(tmp_path)
    cold = await _cold(tmp_path)
    connection = AuthorityConnection(cold.authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'fixture', 'instance_id': 'cold',
        'capabilities': ['session:read', 'session:control']})
    row = session_row(cold.authority.persistence, 'lane-tip')

    deleted = await connection.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
        'session_id': 'lane-tip', 'request_id': 'delete-tip', 'operation': 'delete', 'payload': {},
        'expected_revision': row['runtime_revision'], 'expected_generation': row['runtime_generation']}})

    assert 'result' in deleted, deleted
    assert session_row(cold.authority.persistence, 'lane-tip') is None


@pytest.mark.asyncio
@pytest.mark.parametrize('tip_source', ['telegram', 'desktop'])
@pytest.mark.parametrize('opened', [False, True])
async def test_a_compressed_messaging_conversation_is_marked_read_by_its_listed_segment(tmp_path, opened, tip_source):
    """"Mark as read" names the segment the sidebar lists, whichever surface wrote it; it authorizes on the
    lineage root and marks the whole conversation, instead of answering ``not_found`` (#161582)."""
    from gateway.session_controls import AuthorityConnection
    _compressed_lane(tmp_path, tip_source)
    cold = await _cold(tmp_path)
    store = cold.authority.persistence
    await store.aio.sessions.set_read('lane-tip', read=False)
    assert session_row(store, 'lane-tip')['last_read_at'] == 0, 'marked unread'
    if opened:
        cold.authority.authorize(cold.actor, _ref('lane-root'), 'session:read')
    connection = AuthorityConnection(cold.authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'fixture', 'instance_id': 'cold',
        'capabilities': ['session:read', 'session:control']})
    row = session_row(store, 'lane-tip')

    def edit(request_id, revision, payload):
        return connection.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': 'lane-tip', 'request_id': request_id, 'operation': 'sidebar', 'payload': payload,
            'expected_revision': revision, 'expected_generation': row['runtime_generation']}})
    marked = await edit('read-tip', row['runtime_revision'], {'unread': False})

    assert 'result' in marked, marked
    assert session_row(store, 'lane-tip')['last_read_at'] > 0 and session_row(store, 'lane-root')['last_read_at'] > 0
    stale = await edit('stale-pin', row['runtime_revision'], {'pinned': True})
    assert stale['error']['data']['reason'] == 'revision_conflict', 'the requested segment keeps its revision check'
    pinned = await edit('pin-tip', marked['result']['revision'], {'pinned': True})
    assert 'result' in pinned and session_row(store, 'lane-tip')['pinned'], pinned
