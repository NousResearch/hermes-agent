"""Canonical group management is profile-bound and never starts inference."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def test_group_management_on_ordinary_authenticated_socket(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    (home / 'profiles' / 'helper').mkdir(parents=True)
    (home / 'profiles' / 'reviewer').mkdir(parents=True)
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'hosted_rooms': {'profiles': {name: str(home / 'profiles' / name) for name in ('helper', 'reviewer')}},
        'model': {'provider': 'custom', 'default': 'no-inference',
                  'base_url': 'http://127.0.0.1:1/v1'},
        'auxiliary': {'title_generation': {'enabled': False}},
    }))
    env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
                             PYTHONPATH=str(root), PYTHONUNBUFFERED='1')

    async def probe(desc):
        with pytest.raises(InvalidStatus):
            async with connect(desc['api_origin'].replace('http:', 'ws:') + '/api/ws'):
                pass
        async with websocket(home, desc) as ws:
            capabilities = await rpc(ws, 'groups.capabilities')
            assert 'result' in capabilities, capabilities
            assert 'groups.create' in capabilities['result']['methods']
            assert 'groups.workspace.set' in capabilities['result']['methods']
            members = [{'member_id': 'one', 'profile': 'default', 'handle': 'one'},
                       {'member_id': 'two', 'profile': 'helper', 'handle': 'two'}]
            created = await rpc(ws, 'groups.create', room_id='room-fixture', name='First', members=members)
            assert 'result' in created, created
            room = created['result']['room']
            retry = (await rpc(ws, 'groups.create', room_id='room-fixture', name='First', members=members))['result']['room']
            assert retry['room_id'] == room['room_id'] and retry['idempotent']
            # New room, no member session yet: the picker still has a durable target.
            folder = str(user.resolve())
            saved = await rpc(ws, 'groups.workspace.set', room_id=room['room_id'], event_id='pick', cwd=folder)
            assert saved['result']['workspace'] == folder
            assert (await rpc(ws, 'session.list'))['result']['sessions'] == []
            renamed = await rpc(ws, 'groups.rename', room_id='room-fixture', event_id='rename-fixture', name='Renamed')
            assert renamed['result']['room']['name'] == 'Renamed', renamed
            listed = await rpc(ws, 'groups.list')
            assert [r['name'] for r in listed['result']['rooms']] == ['Renamed'], listed
            state = await rpc(ws, 'groups.state', room_id='room-fixture')
            assert state['result']['workspace'] == folder
            log = await rpc(ws, 'groups.log', room_id='room-fixture')
            assert state['result']['room']['latest_seq'] == log['result']['cursor']
            prior_room = state['result']['room']
            proposed = [prior_room['members'][0],
                        {'member_id': 'reviewer', 'profile': 'reviewer', 'handle': 'reviewer'}]
            edit = dict(room_id=prior_room['room_id'], event_id='edit-fixture',
                        expected_revision=prior_room['revision'], members=proposed)
            updated = await rpc(ws, 'groups.members.update', **edit)
            assert 'result' in updated, updated
            updated_room = updated['result']['room']
            assert updated_room['room_id'] == prior_room['room_id']
            assert [member['member_id'] for member in updated_room['members']] == ['one', 'reviewer']
            replayed = await rpc(ws, 'groups.members.update', **edit)
            assert replayed['result']['room']['idempotent']
            stale = await rpc(ws, 'groups.members.update', **{**edit, 'event_id': 'stale-edit'})
            assert stale['error']['data']['reason'] == 'room_membership_conflict', stale
            unknown = await rpc(ws, 'groups.members.update', **{
                **edit, 'event_id': 'unknown-bot', 'expected_revision': updated_room['revision'],
                'members': [proposed[0], {'member_id': 'unknown', 'profile': 'unknown', 'handle': 'unknown'}]})
            assert unknown['error']['data']['reason'] == 'invalid_params', unknown
            current_edit = {**edit, 'expected_revision': updated_room['revision']}
            changed_identity = await rpc(ws, 'groups.members.update', **{
                **current_edit, 'event_id': 'change-identity',
                'members': [{**proposed[0], 'handle': 'renamed'}, proposed[1]]})
            assert changed_identity['error']['data']['reason'] == 'room_membership_identity', changed_identity
            assert changed_identity['error']['message'] == "Existing member identities must be kept unchanged."
            reused_handle = await rpc(ws, 'groups.members.update', **{
                **current_edit, 'event_id': 'reuse-handle',
                'members': [*proposed, {'member_id': 'new-seat', 'profile': 'helper', 'handle': 'TWO'}]})
            assert reused_handle['error']['data']['reason'] == 'room_membership_identity', reused_handle
            assert "former member's handle" in reused_handle['error']['message']
            peer_member = {'member_id': 'peer-seat', 'profile': 'remote', 'handle': 'remote', 'target': {
                'kind': 'peer', 'profile': 'remote', 'peer_id': 'peer', 'installation_id': 'peer',
                'capability_digest': 'a' * 64}}
            add_peer = await rpc(ws, 'groups.members.update', **{
                **current_edit, 'event_id': 'add-peer', 'members': [*proposed, peer_member]})
            assert add_peer['error']['data']['reason'] == 'room_membership_peer', add_peer
            assert 'another gateway' in add_peer['error']['message']
            next_log = (await rpc(ws, 'groups.log', room_id=prior_room['room_id']))['result']['events']
            assert next_log[:-1] == log['result']['events']
            assert next_log[-1]['kind'] == 'room.members_changed'
            assert next_log[-1]['actor'] == {'kind': 'system', 'id': 'room-control'}
            lead = await rpc(ws, 'groups.context', room_id=room['room_id'], event_id='assign-lead',
                             purpose='', notes='', routing='lead', lead_member_id='reviewer')
            assert 'result' in lead, lead
            without_lead = await rpc(ws, 'groups.members.update', **{
                **edit, 'event_id': 'remove-lead', 'expected_revision': updated_room['revision'],
                'members': members})
            assert without_lead['error']['data']['reason'] == 'room_membership_lead', without_lead
            assert without_lead['error']['message'] == "Change the room's lead before removing it."
            denied = await rpc(ws, 'groups.rename', profile='foreign', room_id='room-fixture', event_id='forbidden', name='Wrong')
            assert denied['error']['message'] == 'profile_mismatch', denied
            profiles = await rpc(ws, 'profiles.list', include_sessions=False)
            assert [p['path'] for p in profiles['result']['profiles']] == [
                str(home), str(home / 'profiles' / 'helper'), str(home / 'profiles' / 'reviewer')], profiles
            disbanded = await rpc(ws, 'groups.disband', room_id='room-fixture')
            assert 'result' in disbanded, disbanded
            disbanded_state = await rpc(ws, 'groups.state', room_id='room-fixture')
            assert 'result' in disbanded_state, disbanded_state
            assert disbanded_state['result']['room']['disbanded_at'] is not None
            assert (await rpc(ws, 'groups.list'))['result']['rooms'] == []
            assert (await rpc(ws, 'session.list'))['result']['sessions'] == []
            print(json.dumps({'group_management': 'passed', 'profiles': profiles['result'], 'capabilities': capabilities['result']}))

    with daemon(root, home, env, barrier=False) as (_, desc):
        asyncio.run(probe(desc))


def test_profile_discovery_and_group_controls_enforce_actor_scope(tmp_path, monkeypatch):
    home = tmp_path / 'state'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path / 'user'))
    (home / 'config.yaml').write_text('model:\n  default: fixture-model\n  provider: custom\n')
    (home / 'profile.yaml').write_text('display_name: Fixture\nui_meta:\n  hermes-bots:\n    color: blue\n')
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, 'private', 'cli', user_id='another', title='Bot Chat')
        authority = SimpleNamespace(profile_id=str(home), instance_id='owner', db=db, events={}, sessions={},
                                    persistence=storage_handle(home))

        async def probe():
            async def call(method, params=None, **identity):
                connection = AuthorityConnection(authority, object(), {'user_id': 'reader', **identity})
                return await connection.dispatch({'id': 'request', 'method': method, 'params': params or {}})
            for method in ('profiles.list', 'groups.list', 'groups.create'):
                for identity in ({'user_id': ''}, {'capabilities': []}, {'profile_id': 'foreign'}):
                    result = await call(method, **identity)
                    assert result['error']['message'] in {'permission_denied', 'profile_mismatch'}, result
            denied = await call('groups.create', capabilities=['session:read'])
            assert denied['error']['message'] == 'permission_denied', denied
            denied = await call('groups.workspace.set', {'room_id': 'room', 'event_id': 'pick', 'cwd': str(home)},
                                capabilities=['session:read'])
            assert denied['error']['message'] == 'permission_denied', denied
            result = await call('profiles.list', capabilities=['session:read'])
            assert 'result' in result, result
            row, = result['result']['profiles']
            assert row['model'] == 'fixture-model'
            assert row['display_name'] == 'Fixture'
            assert row['ui_meta']['hermes-bots']['color'] == 'blue'
            assert row['canonical_session'] is None
            assert row['last_session'] is None
            assert db.sessions.get('private').title == 'Bot Chat'
            db.sessions.set_title('private', 'Other Bot Chat')
            from gateway.session_identity import authenticated_subject
            seed_session(db, 'mine', 'gui', user_id=authenticated_subject({'user_id': 'reader'}), chat_id='local-mine',
                         title='Bot Chat', hidden=True)
            seed_messages(db, 'mine', {'role': 'user', 'content': 'owned preview'})
            own = (await call('profiles.list', capabilities=['session:read']))['result']['profiles'][0]
            assert own['canonical_session']['id'] == 'mine'
            assert own['canonical_session']['preview'] == 'owned preview'
            for method in ('profiles.list', 'groups.list'):
                denied = await call(method, {'profile': 'foreign'})
                assert denied['error']['message'] == 'profile_mismatch', denied
            assert (await call('profiles.delete'))['error']['code'] == -32601  # unknown method, not a bad argument
        asyncio.run(probe())


def test_groups_list_pages_the_actor_visible_rooms(tmp_path):
    """keeltrace: pagination is applied to the rooms the actor may see, not to the room table
    before the authorization filter (which returned empty/short pages ahead of visible rooms)."""
    from gateway import hosted_rooms as rooms
    from gateway.session_group_controls import _group
    from persistence.core.errors import AuthorityRefusal
    db_path = tmp_path / 'state.db'
    with open_persistence(profile_scope(home=tmp_path)) as db:
        for index, name in enumerate(['f1', 'f2', 'm1', 'f3', 'm2', 'm3']):
            rooms.create_room(db, placement='profile', room_id=name, name=name, members=[], authority_gateway_id='gw',
                              now=1000.0 - index)  # list order = updated_at DESC = this order

        def authorize_room(subject, room_id):
            if not room_id.startswith('m'):
                raise AuthorityRefusal('permission_denied')
        service = SimpleNamespace(db_path=db_path, store=db, placement='profile', authorize_room=authorize_room,
                                  runtime=SimpleNamespace(status=lambda: {'running': True}))
        authority = SimpleNamespace(db=db, hosted_room_service=service, persistence=storage_handle(tmp_path))
        actor = SimpleNamespace(subject='me')
        pages, params = [], {'limit': 2}
        while True:
            page = _group(authority, actor, 'groups.list', params)
            pages.append([room['room_id'] for room in page['rooms']])
            if page['next_offset'] is None:
                break
            params = {'limit': 2, 'offset': page['next_offset']}
        assert pages == [['m1', 'm2'], ['m3']], pages


def test_profiles_list_names_every_profile_on_disk_and_its_install(tmp_path, monkeypatch):
    """RT-38 (#140417): with one gateway per profile (no multiplexing, no hosted_rooms entries) the
    authority's roster must still name every profile under this root, and carry ``install_id`` as
    the pre-authority ``profiles.list`` did. Desktop's roster merge drops every union agent the
    active source did not return, so a default-only answer showed one bot after ``hermes update``."""
    home = tmp_path / 'state'
    for name in ('helper', 'writer'):
        (home / 'profiles' / name).mkdir(parents=True)
        (home / 'profiles' / name / 'config.yaml').write_text('model:\n  default: m\n')
    (home / 'profiles' / 'writer' / 'profile.yaml').write_text('display_name: Writer Bot\n')
    (home / 'profiles' / 'ghost').mkdir()  # no identity marker: never listed
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path / 'user'))
    (home / 'config.yaml').write_text('model:\n  default: fixture-model\n')
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, 'theirs', 'cli', user_id='another')
        with open_persistence(profile_scope(home=home / 'profiles' / 'writer')) as writer_db:
            seed_session(writer_db, 'writer-chat', 'gui', user_id='another', title='Bot Chat')
        authority = SimpleNamespace(profile_id=str(home), instance_id='owner', db=db, events={}, sessions={},
                                    persistence=storage_handle(home))

        async def probe():
            connection = AuthorityConnection(authority, object(), {'user_id': 'reader'})
            return await connection.dispatch({'id': 'r', 'method': 'profiles.list', 'params': {}})
        result = asyncio.run(probe())['result']
    from hermes_cli.install_identity import get_install_id
    assert result['install_id'] and result['install_id'] == get_install_id()
    rows = {row['name']: row for row in result['profiles']}
    assert list(rows) == ['default', 'helper', 'writer'], rows
    assert rows['writer']['display_name'] == 'Writer Bot'
    # Discovery is metadata only: a profile this socket does not route to adds no session fields.
    assert 'canonical_session' not in rows['writer'] and 'last_session' not in rows['writer']


def test_profiles_list_discovered_rows_keep_the_profiles_own_metadata(tmp_path, monkeypatch):
    """#143215: a discovered row hardcoded ``description: ''``, sent the handle as
    ``display_name`` and carried neither ``has_avatar`` nor ``ui_meta_revisions``, so Desktop's
    Bots tab read every un-named profile as untouched art with a blank description and the Edit
    profile dialog seeded that blank over the stored one. The pre-authority handler sent the
    profile's own description and an empty override, so the regression is the row shape."""
    home = tmp_path / 'state'
    for name in ('helper', 'writer'):
        (home / 'profiles' / name).mkdir(parents=True)
        (home / 'profiles' / name / 'config.yaml').write_text('model:\n  default: m\n')
    writer = home / 'profiles' / 'writer'
    (writer / 'profile.yaml').write_text(
        'description: Writes the release notes\n'
        'display_name: Writer Bot\n'
        'ui_meta:\n  hermes-bots:\n    title: Writer\n'
        'previous_names:\n- scribe\n'
        '_ui_meta_revisions:\n  hermes-bots: 3\n')
    (writer / 'assets').mkdir()
    (writer / 'assets' / 'avatar.png').write_bytes(b'\x89PNG\r\n\x1a\n')
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path / 'user'))
    (home / 'config.yaml').write_text('model:\n  default: fixture-model\n')
    rows = {row['name']: row for row in _list_profiles(home)['result']['profiles']}
    assert rows['writer']['description'] == 'Writes the release notes'
    assert rows['writer']['display_name'] == 'Writer Bot'
    assert rows['writer']['has_avatar'] is True
    assert rows['writer']['ui_meta_revisions'] == {'hermes-bots': 3}
    # Desktop's classic-chat mirror reads an old name as proof that this gateway runs the member,
    # and would copy a private room here.
    assert not any('previous_names' in row for row in rows.values())
    # No ``display_name`` in profile.yaml means no override at all: Desktop title-cases the
    # handle itself only while the field is empty.
    assert rows['helper']['display_name'] == ''
    assert rows['helper']['description'] == ''
    assert rows['helper']['has_avatar'] is False
    assert rows['helper']['ui_meta_revisions'] == {}


def _roster_home(tmp_path, monkeypatch):
    home = tmp_path / 'state'
    for name in ('helper', 'writer'):
        (home / 'profiles' / name).mkdir(parents=True)
        (home / 'profiles' / name / 'config.yaml').write_text('model:\n  default: m\n')
    (home / 'profiles' / 'writer' / 'profile.yaml').write_text('display_name: Writer Bot\n')
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path / 'user'))
    (home / 'config.yaml').write_text('model:\n  default: fixture-model\n')
    return home


def _list_profiles(home):
    with open_persistence(profile_scope(home=home)) as db:
        authority = SimpleNamespace(profile_id=str(home), instance_id='owner', db=db, events={}, sessions={},
                                    persistence=storage_handle(home))

        async def probe():
            connection = AuthorityConnection(authority, object(), {'user_id': 'reader'})
            return await connection.dispatch({'id': 'r', 'method': 'profiles.list', 'params': {}})
        return asyncio.run(probe())


def test_profiles_list_carries_each_sibling_profiles_saved_description(tmp_path, monkeypatch):
    """Bot Mode reads every bot's Description from this roster (Edit profile, the avatar prompt,
    role search, Duplicate). A sibling's saved description was blanked, so it looked unsaved."""
    home = _roster_home(tmp_path, monkeypatch)
    (home / 'profile.yaml').write_text('description: Project Manager\n')
    (home / 'profiles' / 'writer' / 'profile.yaml').write_text(
        'display_name: Writer Bot\ndescription: Creative Director\n')
    rows = {row['name']: row for row in _list_profiles(home)['result']['profiles']}
    assert rows['default']['description'] == 'Project Manager'
    assert rows['writer']['description'] == 'Creative Director'
    assert rows['helper']['description'] == ''


def test_profiles_list_survives_an_undecodable_sibling_profile_yaml(tmp_path, monkeypatch, caplog):
    """@dokterdok on #140972: a sibling profile.yaml saved in a legacy Windows code page raised
    UnicodeDecodeError and failed the healthy default's whole roster. The roster still answers,
    that profile keeps a basic row, and the unreadable file is logged."""
    home = _roster_home(tmp_path, monkeypatch)
    (home / 'profiles' / 'helper' / 'profile.yaml').write_bytes('display_name: Andr\xe9\n'.encode('cp1252'))
    with caplog.at_level('WARNING', logger='gateway.session_group_controls'):
        reply = _list_profiles(home)
    assert 'result' in reply, reply
    rows = {row['name']: row for row in reply['result']['profiles']}
    assert list(rows) == ['default', 'helper', 'writer']
    # An unreadable profile.yaml carries no override at all — the row does not invent one from
    # the handle (#143215); Desktop title-cases the name when ``display_name`` is empty.
    assert rows['helper']['display_name'] == ''
    assert rows['writer']['display_name'] == 'Writer Bot'
    assert any('helper' in record.getMessage() and 'profile.yaml' in record.getMessage()
               for record in caplog.records)


def test_profiles_list_reuses_its_disk_scan_until_a_profile_changes(tmp_path, monkeypatch):
    """@kshitijk4poor on #140972: the Bots pane polls profiles.list every 5 s, and each call
    re-enumerated profiles/ and re-parsed every profile.yaml. An unchanged tree is served from
    cache; a new profile or an edited profile.yaml is picked up on the next call."""
    import os

    from hermes_cli import profiles
    import hermes_yaml
    home = _roster_home(tmp_path, monkeypatch)
    scans, parses = [], []
    real_iter, real_load = profiles._iter_named_profile_dirs, hermes_yaml.safe_load
    monkeypatch.setattr(profiles, '_iter_named_profile_dirs',
                        lambda *a, **k: scans.append(1) or real_iter(*a, **k))
    monkeypatch.setattr(hermes_yaml, 'safe_load', lambda text: parses.append(text) or real_load(text))

    def sibling_parses():
        return sum('Writer' in str(text) for text in parses)

    _list_profiles(home)
    first_scans, first_parses = len(scans), sibling_parses()
    assert first_scans and first_parses
    _list_profiles(home)
    assert (len(scans), sibling_parses()) == (first_scans, first_parses)

    meta = home / 'profiles' / 'writer' / 'profile.yaml'
    meta.write_text('display_name: Renamed Writer\n')
    stat = meta.stat()
    os.utime(meta, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    (home / 'profiles' / 'scout').mkdir()
    (home / 'profiles' / 'scout' / 'config.yaml').write_text('model:\n  default: m\n')
    rows = {row['name']: row for row in _list_profiles(home)['result']['profiles']}
    assert rows['writer']['display_name'] == 'Renamed Writer'
    assert 'scout' in rows


def test_profiles_list_cache_sees_changes_inside_one_mtime_tick(tmp_path, monkeypatch):
    """Independent review on #140972, then CI: the stat caches missed a change made inside one
    kernel timestamp tick. Linux stamps mtime AND ctime from the coarse clock, and a dir's size and
    inode survive a file appearing and vanishing in it, so every stat field can be unchanged. The
    test forces that case on every run by making every stat key identical (one frozen tick)."""
    from gateway import session_group_controls as g
    home = _roster_home(tmp_path, monkeypatch)
    root = home / 'profiles'
    monkeypatch.setattr(g, '_stat_key', lambda stat: ('one-tick',))

    lone = root / 'lone'
    lone.mkdir()
    (lone / 'profile.yaml').write_text('display_name: Lone\n')
    assert 'lone' in [p.name for p in g._named_profile_dirs()]
    # Deleting the profile's only identity file, inside the same tick, drops it from the roster.
    (lone / 'profile.yaml').unlink()
    assert 'lone' not in [p.name for p in g._named_profile_dirs()]
    # Recreating a different marker inside the same tick lists it again.
    (lone / 'SOUL.md').write_text('hi\n')
    assert 'lone' in [p.name for p in g._named_profile_dirs()]

    # An edit that keeps every stat field serves the new content.
    meta = root / 'writer' / 'profile.yaml'
    meta.write_text('display_name: AAAA\n')
    assert g._discovered_profile_meta('writer', meta) == {'display_name': 'AAAA'}
    meta.write_text('display_name: BBBB\n')
    assert g._discovered_profile_meta('writer', meta) == {'display_name': 'BBBB'}
    meta.unlink()
    assert g._discovered_profile_meta('writer', meta) == {}
