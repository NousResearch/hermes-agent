"""Canonical group management is profile-bound and never starts inference."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _ordinary_authenticated_home(tmp_path):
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
    return root, home, env


def test_group_management_on_ordinary_authenticated_socket(tmp_path):
    """Independent cold scenario: the first request the daemon serves is the ticketed native
    session socket. No HTTP route is called and the lazy dashboard mount is never warmed first."""
    root, home, env = _ordinary_authenticated_home(tmp_path)

    async def probe(desc):
        # ``open_timeout`` is a hang detector, not a speed bound: the first attach loads
        # ``tui_gateway.ws`` cold (a supervised daemon does not preload it).
        async with websocket(home, desc, open_timeout=60) as ws:
            capabilities = await rpc(ws, 'groups.capabilities')
            assert 'result' in capabilities, capabilities
            assert 'groups.create' in capabilities['result']['methods']
            members = [{'member_id': 'one', 'profile': 'default', 'handle': 'one'},
                       {'member_id': 'two', 'profile': 'helper', 'handle': 'two'}]
            created = await rpc(ws, 'groups.create', room_id='room-fixture', name='First', members=members)
            assert 'result' in created, created
            room = created['result']['room']
            retry = (await rpc(ws, 'groups.create', room_id='room-fixture', name='First', members=members))['result']['room']
            assert retry['room_id'] == room['room_id'] and retry['idempotent']
            renamed = await rpc(ws, 'groups.rename', room_id='room-fixture', event_id='rename-fixture', name='Renamed')
            assert renamed['result']['room']['name'] == 'Renamed', renamed
            listed = await rpc(ws, 'groups.list')
            assert [r['name'] for r in listed['result']['rooms']] == ['Renamed'], listed
            state = await rpc(ws, 'groups.state', room_id='room-fixture')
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
            assert (await rpc(ws, 'groups.list'))['result']['rooms'] == []
            assert (await rpc(ws, 'session.list'))['result']['sessions'] == []
            print(json.dumps({'group_management': 'passed', 'profiles': profiles['result'], 'capabilities': capabilities['result']}))

    with daemon(root, home, env, barrier=False) as (_, desc):
        asyncio.run(probe(desc))


def test_unticketed_dashboard_socket_refused_cold(tmp_path):
    """Cold refusal: the first request the daemon serves is an unticketed /api/ws dial. No HTTP
    route is called first, so the lazy dashboard mount is never warmed; the handshake is refused
    while the ticketed native socket still attaches afterwards."""
    root, home, env = _ordinary_authenticated_home(tmp_path)

    async def probe(desc):
        with pytest.raises(InvalidStatus) as refused:
            async with connect(desc['api_origin'].replace('http:', 'ws:') + '/api/ws',
                               open_timeout=60):
                pass
        assert refused.value.response.status_code == 403
        async with websocket(home, desc, open_timeout=60) as ws:
            capabilities = await rpc(ws, 'groups.capabilities')
            assert 'result' in capabilities, capabilities

    with daemon(root, home, env, barrier=False) as (_, desc):
        asyncio.run(probe(desc))


def test_unticketed_dashboard_socket_refused_after_http_mount(tmp_path):
    """Separate warmed scenario: READY precedes the lazy dashboard mount, so the first HTTP
    request mounts it; afterwards an unticketed /api/ws dial is refused at the handshake while
    the ticketed native socket still attaches. Kept apart from the cold attach above so the
    cold handshake cannot pass only because an earlier request warmed the dashboard."""
    root, home, env = _ordinary_authenticated_home(tmp_path)

    async def probe(desc):
        with pytest.raises(InvalidStatus) as refused:
            async with connect(desc['api_origin'].replace('http:', 'ws:') + '/api/ws',
                               open_timeout=60):
                pass
        assert refused.value.response.status_code == 403
        async with websocket(home, desc, open_timeout=60) as ws:
            capabilities = await rpc(ws, 'groups.capabilities')
            assert 'result' in capabilities, capabilities

    with daemon(root, home, env, barrier=False) as (_, desc):
        mounted = httpx.get(desc['api_origin'] + '/api/config', trust_env=False, timeout=180)
        assert mounted.status_code == 401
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


def test_polled_profiles_list_skips_detail_probes_on_owner(tmp_path, monkeypatch):
    """The owner row needs profile metadata, not a synchronous inventory of local services."""
    from hermes_cli import profiles

    home = _roster_home(tmp_path, monkeypatch)
    (home / 'profile.yaml').write_text(
        'description:  Team lead\ndisplay_name:  Pilot\nui_meta: {app: {v: 2}}\n_ui_meta_revisions: {app: 3}\n')
    seen = []

    def forbidden(*_args, **_kwargs):
        pytest.fail('polled roster ran a synchronous skill or service probe')

    monkeypatch.setattr(profiles, '_cached_skill_count', lambda path: seen.append(path) or 23)
    for name in ('_check_gateway_running', '_read_distribution_meta', '_count_skills'):
        monkeypatch.setattr(profiles, name, forbidden)
    for _ in range(2):
        rows = _list_profiles(home)['result']['profiles']
        row = next(r for r in rows if r['name'] == 'default')
        assert (row['description'], row['display_name'], row['model']) == ('Team lead', 'Pilot', 'fixture-model')
        assert row['skill_count'] == 23
        assert (row['ui_meta'], row['ui_meta_revisions']) == ({'app': {'v': 2}}, {'app': 3})
        row['ui_meta']['app']['v'] = 99  # a caller cannot mutate the next response
    assert seen == [home, home]
    (home / 'profile.yaml').write_bytes(b'\xff')
    rows = _list_profiles(home)['result']['profiles']
    row = next(r for r in rows if r['name'] == 'default')
    assert row['display_name'] == '' and 'ui_meta' not in row
    assert any(r['name'] == 'writer' for r in rows)


def test_polled_profiles_list_refreshes_owner_skill_count_off_request(tmp_path, monkeypatch):
    """The polled roster's owner row reads the real skill-count cache: a cold poll returns
    immediately with the temporary 0 while the scan runs on the ``hermes-skill-count`` thread,
    and after the scan completes the next poll reports the exact count. Discovered rows stay
    metadata-only: their skills trees are never walked."""
    import threading

    from hermes_cli import profiles
    from tests.waiting import wait_until

    home = _roster_home(tmp_path, monkeypatch)
    for target in (home, home / 'profiles' / 'writer'):
        for index in range(3):
            skill = target / 'skills' / 'cat' / f's{index}'
            skill.mkdir(parents=True)
            (skill / 'SKILL.md').write_text('# s\n', encoding='utf-8')
    monkeypatch.setattr(profiles, '_SKILL_COUNT_CACHE', {})
    monkeypatch.setattr(profiles, '_SKILL_COUNT_NEXT_CHECK', {})
    monkeypatch.setattr(profiles, '_SKILL_COUNT_SCAN_LOCKS', {})

    started, release = threading.Event(), threading.Event()
    walks = []
    real_walk = profiles._walk_skill_count

    def delayed_walk(skills_dir):
        walks.append(str(skills_dir))
        started.set()
        assert release.wait(10), 'the test never released the skill scan'
        return real_walk(skills_dir)

    monkeypatch.setattr(profiles, '_walk_skill_count', delayed_walk)

    def rows_by_name():
        return {row['name']: row for row in _list_profiles(home)['result']['profiles']}

    try:
        first = rows_by_name()
        assert started.wait(10), 'the roster did not schedule the background skill scan'
        assert walks == [str(home / 'skills')]
        assert first['default']['skill_count'] == 0  # temporary zero, never a blocking walk
        assert first['writer']['skill_count'] == 0
        # Polls inside the recheck window neither walk nor schedule another scan.
        for _ in range(3):
            rows = rows_by_name()
            assert rows['default']['skill_count'] == 0
        assert walks == [str(home / 'skills')]
    finally:
        release.set()

    rows = wait_until(lambda: current if (current := rows_by_name())['default']['skill_count'] == 3 else None,
                      timeout=10, what='owner skill count refresh')
    assert rows['default']['skill_count'] == 3
    assert rows['writer']['skill_count'] == 0  # discovered profile: metadata-only, no walk
    assert walks == [str(home / 'skills')]
