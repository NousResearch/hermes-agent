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
    called: list[bool] = []

    def unavailable(**kwargs):
        called.append(True)
        raise StoreUnavailable('store offline')

    sibling.persistence = SimpleNamespace(hosted_rooms=SimpleNamespace(list_profile_rooms_with_owners=unavailable))
    reply = _list_all(primary)
    assert called == [True]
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


def test_list_all_uses_one_read_per_profile_and_never_writes_idle_profiles(group_host, monkeypatch):
    """groups.list_all avoids per-room owner reads, DDL, and file creation on idle profiles (#171133)."""
    from pathlib import Path
    from tests.fixtures.storage_holder import raw_holder

    primary, sibling = group_host
    epoch = primary.persistence.runtime.begin_epoch(instance_id=primary.instance_id)
    subject = principal_subject({'user_id': 'reader'})
    for idx in range(15):
        _room(primary, f'mine-{idx:02d}', updated_at=1000.0 + idx,
              owner=HostedOwnerClaim(epoch=epoch, actor=subject, rule=None))
    _room(primary, 'foreign', updated_at=2000.0,
          owner=HostedOwnerClaim(epoch=epoch, actor='another-owner', rule=None))
    _room(primary, 'unclaimed', updated_at=2001.0)
    # Materialize core state.db on sibling without creating hosted_rooms tables, plus add a fresh unopened idle profile.
    raw_holder(sibling.persistence)
    unopened_path = Path(primary.profile_id) / 'profiles' / 'unopened'
    unopened_path.mkdir(parents=True)
    unopened = SimpleNamespace(profile_id=str(unopened_path), instance_id='unopened', events={}, sessions={},
                               runner=primary.runner, persistence=storage_handle(unopened_path),
                               hosted_room_service=SimpleNamespace(authorize_room=lambda *a, **k: pytest.fail('must not write')))
    primary.runner.session_authorities.add(unopened.profile_id, unopened, name='unopened')
    primary.hosted_room_service = SimpleNamespace(authorize_room=lambda *a, **k: pytest.fail('must not write'))
    sibling.hosted_room_service = SimpleNamespace(authorize_room=lambda *a, **k: pytest.fail('must not write'))

    counts = {'read_ctx': 0, 'exec_write': 0, 'owner': 0}
    for auth in (primary, sibling):
        holder = raw_holder(auth.persistence)
        orig_read = holder._read_ctx
        orig_write = holder._execute_write
        orig_owner = auth.persistence.hosted_rooms.owner

        def wrap_read(fn=orig_read):
            def inner(*args, **kwargs):
                counts['read_ctx'] += 1
                return fn(*args, **kwargs)
            return inner

        def wrap_write(fn=orig_write):
            def inner(*args, **kwargs):
                counts['exec_write'] += 1
                return fn(*args, **kwargs)
            return inner

        def wrap_owner(fn=orig_owner):
            def inner(*args, **kwargs):
                counts['owner'] += 1
                return fn(*args, **kwargs)
            return inner

        monkeypatch.setattr(holder, '_read_ctx', wrap_read())
        monkeypatch.setattr(holder, '_execute_write', wrap_write())
        monkeypatch.setattr(auth.persistence.hosted_rooms, 'owner', wrap_owner())

    reply = _list_all(primary, limit=5, offset=0)
    assert [room['room_id'] for room in reply['result']['rooms']] == [
        'mine-14', 'mine-13', 'mine-12', 'mine-11', 'mine-10',
    ]
    assert all('_room_owner' not in room for room in reply['result']['rooms'])
    assert counts == {'read_ctx': 2, 'exec_write': 0, 'owner': 0}
    assert not (unopened_path / 'state.db').exists()
    with raw_holder(sibling.persistence)._read_ctx() as conn:
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hosted_rooms'").fetchone() is None


@pytest.mark.parametrize('bad_value', ['false', '0', 1, None])
def test_include_disbanded_rejects_non_bool(group_host, bad_value):
    primary, sibling = group_host
    room = _room(sibling, 'ended')
    hosted_rooms.disband_room(sibling.persistence, placement='profile', room_id='ended',
                              expected_gateway_id='gw', expected_epoch=room['authority_epoch'], now=2000.0)
    reply = _list_all(primary, include_disbanded=bad_value)
    assert reply.get('error', {}).get('message') == 'invalid_params', reply
