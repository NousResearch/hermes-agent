"""The host-only room listing reads served profile stores, without taking ownership."""
import asyncio
from types import SimpleNamespace

import pytest

from gateway import hosted_rooms
from gateway.session_authorities import SessionAuthorities
from gateway.owner_identity import principal_subject
from gateway.session_controls import AuthorityConnection
from persistence.core.errors import StoreUnavailable
from persistence.gateway.hosted_rooms import HostedOwnerClaim
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.fixture
def group_host(tmp_path, monkeypatch):
    home = tmp_path / 'state'
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path))
    runner = SimpleNamespace(session_authorities=None)

    def serve(profile):
        path = home if profile == 'default' else home / 'profiles' / profile
        path.mkdir(parents=True)
        return SimpleNamespace(profile_id=str(path), instance_id=profile, events={}, sessions={},
                               runner=runner, persistence=storage_handle(path))

    primary, sibling = serve('default'), serve('writer')
    runner.session_authorities = SessionAuthorities(home)
    runner.session_authorities.add(primary.profile_id, primary)
    runner.session_authorities.add(sibling.profile_id, sibling, name='writer')
    return primary, sibling


def _room(authority, room_id, *, updated_at=1000.0, owner=None):
    return hosted_rooms.create_room(authority.persistence, placement='profile', room_id=room_id,
                                    name=room_id, members=[], authority_gateway_id='gw',
                                    now=updated_at, owner=owner)


def _list_all(authority, *, host_scope=True, **params):
    identity = {'user_id': 'reader', 'capabilities': ['session:read']}
    if host_scope:
        identity['profile_scope'] = 'host'
    connection = AuthorityConnection(authority, object(), identity)
    return asyncio.run(connection.dispatch({'id': 'r', 'method': 'groups.list_all', 'params': params}))


def test_lists_rooms_from_both_served_profiles(group_host):
    primary, sibling = group_host
    _room(primary, 'first')
    _room(sibling, 'second')
    reply = _list_all(primary)
    assert 'result' in reply, reply
    assert [(room['room_id'], room['profile']) for room in reply['result']['rooms']] == [
        ('first', 'default'), ('second', 'writer'),
    ]


def test_profile_bound_socket_cannot_list_the_host(group_host):
    primary, _ = group_host
    reply = _list_all(primary, host_scope=False)
    assert reply.get('error', {}).get('message') == 'permission_denied', reply


def test_listing_does_not_disclose_unclaimed_or_foreign_rooms(group_host):
    primary, sibling = group_host
    epoch = sibling.persistence.runtime.begin_epoch(instance_id=sibling.instance_id)
    subject = principal_subject({'user_id': 'reader'})
    _room(sibling, 'mine', owner=HostedOwnerClaim(epoch=epoch, actor=subject, rule=None))
    _room(sibling, 'foreign', owner=HostedOwnerClaim(epoch=epoch, actor='another-owner', rule=None))
    _room(sibling, 'unclaimed')

    def write_forbidden(*args, **kwargs):
        pytest.fail('listing must not claim ownership')

    sibling.hosted_room_service = SimpleNamespace(authorize_room=write_forbidden)
    reply = _list_all(primary)
    assert [room['room_id'] for room in reply['result']['rooms']] == ['mine']
    assert sibling.persistence.hosted_rooms.owner('unclaimed') is None


def test_keeps_other_profiles_when_one_store_fails(group_host, caplog):
    primary, sibling = group_host
    _room(primary, 'first')

    def unavailable(**kwargs):
        raise StoreUnavailable('store offline')

    sibling.persistence = SimpleNamespace(hosted_rooms=SimpleNamespace(list_rooms=unavailable))
    reply = _list_all(primary)
    assert [room['room_id'] for room in reply['result']['rooms']] == ['first']
    # Named, so a client keeps the rooms it saw there rather than treating them as gone.
    assert reply['result']['unread_profiles'] == ['writer']
    assert any(record.levelname == 'WARNING' and 'writer' in record.message for record in caplog.records)


def test_disbanded_rooms_are_opt_in(group_host):
    primary, sibling = group_host
    room = _room(sibling, 'ended')
    hosted_rooms.disband_room(sibling.persistence, placement='profile', room_id='ended',
                              expected_gateway_id='gw', expected_epoch=room['authority_epoch'], now=2000.0)
    assert _list_all(primary)['result'] == {'rooms': [], 'next_offset': None, 'unread_profiles': []}
    ended, = _list_all(primary, include_disbanded=True)['result']['rooms']
    assert (ended['room_id'], ended['profile'], ended['disbanded_at']) == ('ended', 'writer', 2000.0)


def test_paginates_the_merged_deduplicated_inventory(group_host):
    primary, sibling = group_host
    _room(primary, 'duplicate', updated_at=1000.0)
    _room(sibling, 'duplicate', updated_at=2000.0)
    _room(primary, 'alpha', updated_at=2000.0)
    _room(primary, 'last', updated_at=500.0)
    page = _list_all(primary, limit=2)['result']
    assert [(room['room_id'], room['profile']) for room in page['rooms']] == [
        ('alpha', 'default'), ('duplicate', 'writer'),
    ]
    assert page['next_offset'] == 2
    final = _list_all(primary, limit=1, offset=page['next_offset'])['result']
    assert [room['room_id'] for room in final['rooms']] == ['last']
    assert final['next_offset'] is None


def test_reaches_rows_past_one_full_page_of_a_profile(group_host, monkeypatch):
    """The merge sorts across profiles, so each profile's whole inventory is read, not one page."""
    primary, sibling = group_host
    monkeypatch.setattr(hosted_rooms, 'MAX_ROOM_LIST_LIMIT', 2)
    for index in range(3):
        _room(sibling, f'new-{index}', updated_at=2000.0 + index)
    _room(sibling, 'oldest', updated_at=1000.0)
    _room(primary, 'primary', updated_at=1500.0)

    seen, offset = [], 0
    while offset is not None:
        result = _list_all(primary, offset=offset)['result']
        seen += [room['room_id'] for room in result['rooms']]
        offset = result['next_offset']
    assert seen == ['new-2', 'new-1', 'new-0', 'primary', 'oldest']


def test_single_profile_gateway_labels_its_current_authority(group_host):
    primary, sibling = group_host
    sibling.runner.session_authorities = None
    _room(primary, 'first')
    _room(sibling, 'second')
    room, = _list_all(sibling)['result']['rooms']
    assert (room['room_id'], room['profile']) == ('second', 'writer')


def test_retiring_profile_rooms_are_not_listed(group_host):
    primary, sibling = group_host
    _room(sibling, 'second')
    sibling.retiring = True
    assert _list_all(primary)['result'] == {'rooms': [], 'next_offset': None, 'unread_profiles': []}


def test_list_all_caches_and_single_flights_large_fleet(tmp_path, monkeypatch):
    import threading
    import time
    from gateway import session_group_controls as controls

    home = tmp_path / 'fleet'
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path))
    controls._invalidate_groups_list_all_cache()
    runner = SimpleNamespace(session_authorities=SessionAuthorities(home))
    authorities = []
    for idx in range(10):
        name = 'default' if idx == 0 else f'bot-{idx}'
        path = home if idx == 0 else home / 'profiles' / name
        path.mkdir(parents=True)
        auth = SimpleNamespace(profile_id=str(path), instance_id=name, events={}, sessions={},
                               runner=runner, persistence=storage_handle(path))
        runner.session_authorities.add(auth.profile_id, auth, name=None if idx == 0 else name)
        authorities.append(auth)

    primary, last = authorities[0], authorities[-1]
    _room(primary, 'r0', updated_at=100.0)
    _room(last, 'r9', updated_at=200.0)

    calls = 0
    calls_lock = threading.Lock()
    real_rows = controls._profile_room_rows

    def counting_rows(sibling, store, subject, include_disbanded):
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.01)
        return real_rows(sibling, store, subject, include_disbanded)

    monkeypatch.setattr(controls, '_profile_room_rows', counting_rows)

    results = []
    barrier = threading.Barrier(4)

    def worker():
        barrier.wait()
        results.append(_list_all(primary)['result'])

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all([(r['room_id'], r['profile']) for r in res['rooms']] == [('r9', 'bot-9'), ('r0', 'default')]
               for res in results)
    assert calls == 10

    assert len(_list_all(primary)['result']['rooms']) == 2
    assert calls == 10

    _room(last, 'r10', updated_at=300.0)
    controls._invalidate_groups_list_all_cache()
    assert [r['room_id'] for r in _list_all(primary)['result']['rooms']] == ['r10', 'r9', 'r0']
    assert calls == 20
