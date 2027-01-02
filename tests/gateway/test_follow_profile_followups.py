"""follow_profile_config follow-ups (andrexibiza C14-C18, C03): one profile read per turn, explicit
create-time choices over followed defaults, a held pick still follows the rotated key, followed secrets
are never recovered from the frozen receipt, and the profile's toolsets are followed. Real SessionStore /
SessionAuthority and a real config.yaml; ``_load_gateway_config`` is only wrapped, never replaced."""
import json
from types import SimpleNamespace

import pytest

from tests.gateway.test_session_follow_profile_config import _create, _owner, _route
from tests.fixtures.storage_read import session_row

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')  # symbolic profile_id: a relative home


async def _create_bot_chat(owner, authority, home, request_id, **extra):
    """Desktop's Bot Chat create: no toolsets param (the surface's own selection)."""
    response = await owner.dispatch({'id': request_id, 'method': 'session.create', 'params': dict(
        request_id=request_id, source='gui', cwd=str(home), follow_profile_config=True, **extra)})
    assert 'result' in response, response
    return authority.sessions[response['result']['session_id']]


def _profile(home, model, port, key, **extra):
    (home / 'config.yaml').write_text(json.dumps({'model': {
        'provider': 'custom', 'base_url': f'http://127.0.0.1:{port}/v1', 'default': model, 'api_key': key}, **extra}))


@pytest.fixture
def home(monkeypatch):
    from gateway import run
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run, '_hermes_home', home)
    return home


@pytest.mark.asyncio
async def test_rotated_key_reaches_follow_and_held_pick_on_a_fresh_owner_and_routes_are_never_mixed(home, monkeypatch):
    from gateway import run
    from gateway.session_policy import policy_for_source, policy_scope
    _profile(home, 'old', 1, 'k-old')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    try:
        follow = await _create(owner, authority, home, 'follow')
        pick = await _create(owner, authority, home, 'pick', model='picked')
        _profile(home, 'old', 1, 'k-new')  # rotate only the key
        assert _route(runner, follow) == ('old', 'http://127.0.0.1:1/v1', 'k-new')
        # C15: the pick keeps its model and follows the rotated key, like the no-pick control.
        assert _route(runner, pick) == ('picked', 'http://127.0.0.1:1/v1', 'k-new')
        # C14: a fresh owner (no in-memory config secrets) enters both sessions' scopes and resolves.
        authority._local_config_secrets = {}
        for live in (follow, pick):
            with policy_scope(policy_for_source(runner, live.source), authority=authority):
                assert _route(runner, live)[2] == 'k-new'
        # C18: the profile moves A -> B between two reads of one resolution (the file the credential pool
        # reads stays A): the route is whole A or whole B, never B's model on A's endpoint and key.
        _profile(home, 'a', 3, 'key-a')
        real, reads = run._load_gateway_config, []
        def moved_after_first_read(path=None):
            reads.append(path)
            if len(reads) == 1:
                return real(path)
            return {'model': {'provider': 'custom', 'base_url': 'http://127.0.0.1:4/v1', 'default': 'b', 'api_key': 'key-b'}}
        monkeypatch.setattr(run, '_load_gateway_config', moved_after_first_read)
        assert _route(runner, follow) in {('a', 'http://127.0.0.1:3/v1', 'key-a'), ('b', 'http://127.0.0.1:4/v1', 'key-b')}
        monkeypatch.setattr(run, '_load_gateway_config', real)
        # Inside a turn every resolution uses the turn's one read, whatever the file says meanwhile.
        _profile(home, 'a', 5, 'key-a')
        with policy_scope(policy_for_source(runner, follow.source), authority=authority):
            _profile(home, 'b', 6, 'key-b')
            assert _route(runner, follow) == ('a', 'http://127.0.0.1:5/v1', 'key-a')
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_explicit_create_choices_win_and_session_info_reports_the_next_turn(home):
    from gateway.session_local import local_session_info
    from gateway.session_policy import policy_for_source
    _profile(home, 'old', 1, 'k', agent={'reasoning_effort': 'low'})
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    try:
        plain = await _create(owner, authority, home, 'plain')
        explicit = await _create(owner, authority, home, 'explicit', reasoning='high', service_tier='priority')
        _profile(home, 'old', 1, 'k', agent={'reasoning_effort': 'minimal', 'service_tier': 'normal'})
        # C16: explicit create-time reasoning/tier are applied after the followed defaults.
        policy = policy_for_source(runner, explicit.source)
        assert policy.current_reasoning_config(runner)['effort'] == 'high'
        assert policy.current_service_tier(runner, None) == 'priority'
        # C17: lazy session.info reports what the next turn resolves, for both sessions.
        for live, effort, tier in ((explicit, 'high', 'priority'), (plain, 'minimal', '')):
            policy = policy_for_source(runner, live.source)
            info = local_session_info(authority, _ref(authority, live))
            assert (info['reasoning_effort'], info['service_tier']) == (effort, tier)
            assert policy.current_reasoning_config(runner)['effort'] == effort
            assert (policy.current_service_tier(runner, None) or '') == tier
    finally:
        await owner.close()
        store.close_all_db_handles()


def _ref(authority, live):
    sid = next(sid for sid, entry in authority.sessions.items() if entry is live)
    return SimpleNamespace(session_id=sid)


async def _pick_reasoning(owner, authority, live, effort):
    """Desktop's reasoning selector, Ink's and the classic CLI's ``/reasoning <level>``: the owner's verb."""
    sid = _ref(authority, live).session_id
    row = session_row(authority.persistence, sid)
    reply = await owner.dispatch({'id': 'r', 'method': 'session.mutate', 'params': {
        'session_id': sid, 'request_id': 'reasoning-' + effort, 'operation': 'reasoning', 'payload': {'effort': effort},
        'expected_revision': row['runtime_revision'], 'expected_generation': row['runtime_generation']}})
    assert reply['result']['effort'] == effort, reply
    return sid


@pytest.mark.asyncio
async def test_a_session_reasoning_pick_wins_over_the_followed_default_after_a_restart(home):
    """Desktop's reasoning picker and ``/reasoning <level>`` on a Bot Chat (created without ``reasoning``):
    the acknowledged level is the next turn's, through a profile edit and a fresh owner; an unpicked
    following chat still runs the profile's current level."""
    from gateway.session_local import local_session_info
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_policy import policy_for_source
    _profile(home, 'm', 1, 'k', agent={'reasoning_effort': 'low'})
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    runner._set_session_reasoning_override = lambda key, value: None
    try:
        picked = await _create_bot_chat(owner, authority, home, 'picked')
        plain = await _create_bot_chat(owner, authority, home, 'plain')
        sid = await _pick_reasoning(owner, authority, picked, 'high')
        _profile(home, 'm', 1, 'k', agent={'reasoning_effort': 'minimal'})
        for live, effort in ((picked, 'high'), (plain, 'minimal')):
            info = local_session_info(authority, _ref(authority, live))
            assert (policy_for_source(runner, live.source).current_reasoning_config(runner)['effort'],
                    info['reasoning_effort']) == (effort, effort)
    finally:
        await owner.close()
        store.close_all_db_handles()
    store, runner, authority, owner = _owner(home)  # a fresh owner: only the durable receipt carries the pick
    runner._peek_session_state = lambda key: None
    try:
        restore_local_session(authority, sid)
        assert policy_for_source(runner, authority.sessions[sid].source).current_reasoning_config(runner)['effort'] == 'high'
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('method,params,expected', [
    ('config.set', {'key': 'reasoning', 'value': 'minimal', 'scope': 'global'}, 'minimal'),
    ('slash.exec', {'command': '/reasoning minimal'}, 'minimal'),
    ('config.set', {'key': 'reasoning', 'value': 'reset'}, 'medium'),
    ('slash.exec', {'command': '/reasoning reset'}, 'medium'),
], ids=['config.set-global', 'slash.exec-level', 'config.set-reset', 'slash.exec-reset'])
async def test_a_later_reasoning_command_replaces_the_pick_after_a_restart(home, tmp_path, monkeypatch, method, params,
                                                                          expected):
    """After a pick, ``/reasoning <level> [--global]`` or ``/reasoning reset`` from Desktop, Ink or
    ``slash.exec`` is the session's level from then on: a fresh owner and a resume keep the command's level,
    and a reset follows the profile (here moved to ``medium``), on a Bot Chat and on a frozen session."""
    from gateway.session_contract import SessionRef
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_policy import policy_for_source
    from gateway.session_policy_refresh import commit_refresh

    from gateway import session_local

    async def reply(event):  # the messaging handler: its reply and --global's config.yaml write
        return 'ok'
    monkeypatch.setattr(session_local, 'authorize_local_source', lambda runner, source: True)
    monkeypatch.chdir(tmp_path)  # the commands' profile scope is ``_owner``'s relative profile id
    _profile(home, 'm', 1, 'k', agent={'reasoning_effort': 'low'})
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    runner._set_session_reasoning_override = lambda key, value: None
    runner._apply_reasoning_selection = lambda *args, **kwargs: 'ok'
    runner._command_handler_table = lambda names: {'reasoning': reply}
    try:
        follow = await _create_bot_chat(owner, authority, home, 'follow')
        created = await owner.dispatch({'id': 'c', 'method': 'session.create', 'params': {
            'request_id': 'frozen', 'source': 'gui', 'cwd': str(home)}})
        sids = [await _pick_reasoning(owner, authority, live, 'high')
                for live in (follow, authority.sessions[created['result']['session_id']])]
        for sid in sids:
            answer = await owner.dispatch({'id': 'x', 'method': method, 'params': {'session_id': sid, **params}})
            assert 'result' in answer, answer
    finally:
        await owner.close()
        store.close_all_db_handles()
    _profile(home, 'm', 1, 'k', agent={'reasoning_effort': 'medium'})
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    runner._set_session_reasoning_override = lambda key, value: None
    try:
        for sid in sids:
            restore_local_session(authority, sid)
            await commit_refresh(authority, SessionRef(authority.profile_id, sid))  # the resume's re-read
        assert [policy_for_source(runner, authority.sessions[sid].source).current_reasoning_config(runner)['effort']
                for sid in sids] == [expected, expected]
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_follow_session_runs_the_profiles_current_toolsets_and_a_frozen_one_does_not(home):
    """C03 (main #124211): ``hermes tools disable`` reaches a following Bot Chat's next turn."""
    from gateway.session_policy import active_policy, policy_for_source, policy_scope
    _profile(home, 'old', 1, 'k')
    store, runner, authority, owner = _owner(home)
    try:
        follow = await _create_bot_chat(owner, authority, home, 'follow-tools')
        pinned = await _create_bot_chat(owner, authority, home, 'pinned-tools', toolsets=['web'])
        before = {}
        for name, live in (('follow', follow), ('pinned', pinned)):
            with policy_scope(policy_for_source(runner, live.source), authority=authority):
                before[name] = set(active_policy().toolsets)
        assert 'web' in before['follow']
        _profile(home, 'old', 1, 'k', agent={'disabled_toolsets': ['web']})
        policy = policy_for_source(runner, follow.source)
        with policy_scope(policy, authority=authority):
            assert set(active_policy().toolsets) == before['follow'] - {'web'}
        # The toolsets the turn's agent is built with (``_run_agent_display_settings``).
        assert set(policy.current_toolsets(policy.config(authority))) == before['follow'] - {'web'}
        with policy_scope(policy_for_source(runner, pinned.source), authority=authority):
            assert set(active_policy().toolsets) == before['pinned'] == {'web'}
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_follow_session_runs_an_mcp_server_the_profile_added_after_creation(home):
    """Issue #166394: a following Bot Chat re-reads live ``mcp_servers`` (including private values)
    each turn; pinned-toolset and editor-MCP sessions keep their frozen servers."""
    from dataclasses import replace
    from gateway.session_policy import active_policy, policy_for_source, policy_scope
    old_srv = {'url': 'http://127.0.0.1:8/mcp', 'headers': {'Authorization': 'Bearer old-tok'}}
    new_srv = {'url': 'http://127.0.0.1:9/mcp', 'headers': {'Authorization': 'Bearer new-tok'}}
    _profile(home, 'old', 1, 'k', mcp_servers={'old_srv': old_srv})
    store, runner, authority, owner = _owner(home)
    try:
        follow = await _create_bot_chat(owner, authority, home, 'follow-mcp')
        pinned = await _create_bot_chat(owner, authority, home, 'pinned-mcp', toolsets=['web'])
        _profile(home, 'old', 1, 'k', mcp_servers={'old_srv': old_srv, 'new_srv': new_srv})
        follow_policy = policy_for_source(runner, follow.source)
        with policy_scope(follow_policy, authority=authority):
            assert {'old_srv', 'new_srv'} <= set(active_policy().toolsets)
            cfg = follow_policy.config(authority)
            assert cfg['mcp_servers']['new_srv']['headers'] == {'Authorization': 'Bearer new-tok'}
            assert {'old_srv', 'new_srv'} <= set(follow_policy.current_toolsets(cfg))
        pinned_policy = policy_for_source(runner, pinned.source)
        with policy_scope(pinned_policy, authority=authority):
            assert set(active_policy().toolsets) == {'web'}
            pinned_cfg = pinned_policy.config(authority)
            assert set(pinned_cfg.get('mcp_servers', {})) == {'old_srv'}
            assert pinned_cfg['mcp_servers']['old_srv']['headers'] == {'Authorization': 'Bearer old-tok'}
        editor_policy = replace(follow_policy, editor_mcp_json='{"scope":"s","fingerprint":"f","schemas":{}}')
        assert set(editor_policy.config(authority, secrets=False).get('mcp_servers', {})) == {'old_srv'}
        # Rotated private values reach the following chat on a fresh owner (no in-memory frozen secrets).
        authority._local_config_secrets = {}
        rotated = {'url': 'http://127.0.0.1:8/mcp', 'headers': {'Authorization': 'Bearer rotated-tok'}}
        _profile(home, 'old', 1, 'k', mcp_servers={'old_srv': rotated, 'new_srv': new_srv})
        with policy_scope(follow_policy, authority=authority):
            cfg = follow_policy.config(authority)
            assert cfg['mcp_servers']['old_srv']['headers'] == {'Authorization': 'Bearer rotated-tok'}
            assert cfg['mcp_servers']['new_srv']['headers'] == {'Authorization': 'Bearer new-tok'}
        # Removing mcp_servers from the profile removes them from the following chat too.
        _profile(home, 'old', 1, 'k')
        with policy_scope(follow_policy, authority=authority):
            assert 'mcp_servers' not in follow_policy.config(authority)
            assert not ({'old_srv', 'new_srv'} & set(active_policy().toolsets))
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_managed_worker_bootstrap_hydrates_current_toolsets_for_follow_session(home, monkeypatch):
    """A managed-worker follow session receives newly added MCP servers in its worker toolsets and
    discovery allowlist; a pinned-toolset session keeps its creation-time toolsets."""
    import os
    from agent.managed_worker import discover_profile_mcp
    from gateway import session_managed_worker as smw
    from gateway.session_policy import policy_for_source, restore_policy

    old_srv = {'url': 'http://127.0.0.1:8/mcp', 'headers': {'Authorization': 'Bearer old-tok'}}
    new_srv = {'url': 'http://127.0.0.1:9/mcp', 'headers': {'Authorization': 'Bearer new-tok'}}
    _profile(home, 'm', 1, 'k', gateway={'managed_workers': True}, mcp_servers={'old_srv': old_srv})
    store, runner, authority, owner = _owner(home)
    try:
        base = {'source': 'cli', 'cwd': str(home), 'provider': 'custom',
                'base_url': 'http://127.0.0.1:1/v1', 'follow_profile_config': True}
        r_follow = await owner.dispatch({'id': 'f', 'method': 'session.create', 'params': {'request_id': 'mw-f', **base}})
        r_pinned = await owner.dispatch({'id': 'p', 'method': 'session.create', 'params': {
            'request_id': 'mw-p', **base, 'toolsets': ['old_srv']}})
        assert 'result' in r_follow and 'result' in r_pinned
        f_sid, p_sid = r_follow['result']['session_id'], r_pinned['result']['session_id']
        f_policy = policy_for_source(runner, authority.sessions[f_sid].source)
        p_policy = policy_for_source(runner, authority.sessions[p_sid].source)
        assert smw.policy_if_managed(f_policy) is f_policy

        rotated = {'url': 'http://127.0.0.1:8/mcp', 'headers': {'Authorization': 'Bearer rot-tok'}}
        _profile(home, 'm', 1, 'k', gateway={'managed_workers': True}, mcp_servers={'old_srv': rotated, 'new_srv': new_srv})
        scope = {'profile_id': str(home), 'session_id': f_sid, 'execution_id': 'e1', 'generation': 1,
                 'pid': os.getpid(), 'birth': 0, 'secret': 's', 'epoch': 1}
        f_frame = smw._bootstrap(authority, SimpleNamespace(session_id=f_sid), {'payload': {'text': 'hi'}}, f_policy, scope)
        p_frame = smw._bootstrap(authority, SimpleNamespace(session_id=p_sid), {'payload': {'text': 'hi'}}, p_policy,
                                 {**scope, 'session_id': p_sid})

        restored_f = restore_policy(f_frame['policy'])
        restored_p = restore_policy(p_frame['policy'])
        assert {'old_srv', 'new_srv'} <= set(restored_f.toolsets)
        f_mcp = json.loads(restored_f.config_json)['mcp_servers']
        assert f_mcp['old_srv']['headers'] == {'Authorization': 'Bearer rot-tok'}
        assert f_mcp['new_srv']['headers'] == {'Authorization': 'Bearer new-tok'}
        assert set(restored_p.toolsets) == {'old_srv'}
        assert set(json.loads(restored_p.config_json).get('mcp_servers', {})) == {'old_srv'}

        allowed = []
        monkeypatch.setattr('tools.mcp.manager.discover_mcp_tools',
                            lambda *, allowed_mcp_names=None, **kw: allowed.extend(allowed_mcp_names or []))
        discover_profile_mcp(restored_f)
        assert 'new_srv' in allowed
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_follow_session_drops_removed_mcp_servers_and_cached_secrets_on_empty_profile(home):
    """Removing ``mcp_servers`` when it is the profile's last section leaves ``{}``; the next turn
    must drop the server and never recover its cached private value, while unreadable/missing configs
    still degrade gracefully."""
    from gateway.session_policy import active_policy, policy_for_source, policy_scope
    from hermes_cli import config_effective

    only_srv = {'url': 'http://127.0.0.1:8/mcp', 'headers': {'Authorization': 'Bearer retired-secret'}}
    (home / 'config.yaml').write_text(json.dumps({'mcp_servers': {'only_srv': only_srv}}))
    store, runner, authority, owner = _owner(home)
    try:
        follow = await _create_bot_chat(owner, authority, home, 'empty-profile-mcp')
        policy = policy_for_source(runner, follow.source)
        assert policy.config_secret_ref is not None
        assert 'only_srv' in policy.toolsets

        # Remove mcp_servers leaving a valid empty {} config file; cached secrets remain in memory.
        (home / 'config.yaml').write_text('{}\n')
        with policy_scope(policy, authority=authority):
            assert 'only_srv' not in active_policy().toolsets
            cfg = policy.config(authority)
            assert 'mcp_servers' not in cfg
            assert 'retired-secret' not in json.dumps(cfg)
            assert 'only_srv' not in policy.current_toolsets(cfg)
        assert 'mcp_servers' not in policy.config(authority)

        # Missing or corrupt config.yaml with no last-good cache/backup degrades gracefully.
        (home / 'config.yaml').unlink()
        assert policy.read_profile(authority) is None
        import shutil
        shutil.rmtree(home / 'backups', ignore_errors=True)
        (home / 'config.yaml').write_text('mcp_servers: [unclosed\n')
        config_effective._LAST_GOOD_USER_RAW.pop(str(home / 'config.yaml'), None)
        config_effective._EFFECTIVE_CACHE.pop(str(home / 'config.yaml'), None)
        assert policy.read_profile(authority) is None
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_follow_session_keeps_cached_mcp_secrets_when_the_profile_is_missing_or_unreadable(home):
    """A missing or unreadable ``config.yaml`` falls back to the frozen ``mcp_servers`` with their cached
    private values (in-process and managed-worker config); a valid empty ``{}`` profile drops both."""
    import shutil
    from gateway.session_managed_worker import _worker_config
    from gateway.session_policy import policy_for_source, policy_scope
    from hermes_cli import config_effective

    srv = {'url': 'http://127.0.0.1:8/mcp', 'headers': {'Authorization': 'Bearer cached-tok'}}
    _profile(home, 'm', 1, 'k', mcp_servers={'srv': srv})
    store, runner, authority, owner = _owner(home)
    try:
        policy = policy_for_source(runner, (await _create_bot_chat(owner, authority, home, 'cached-mcp')).source)
        path = home / 'config.yaml'
        shutil.rmtree(home / 'backups', ignore_errors=True)

        def unreadable():
            path.write_text('mcp_servers: [unclosed\n')
            config_effective._LAST_GOOD_USER_RAW.pop(str(path), None)
            config_effective._EFFECTIVE_CACHE.pop(str(path), None)
        for broken in (path.unlink, unreadable):
            broken()
            assert policy.read_profile(authority) is None
            with policy_scope(policy, authority=authority):
                for cfg in (policy.config(authority), _worker_config(authority, policy)):
                    assert cfg['mcp_servers']['srv']['headers'] == {'Authorization': 'Bearer cached-tok'}
        path.write_text('{}\n')
        with policy_scope(policy, authority=authority):
            assert 'cached-tok' not in json.dumps(policy.config(authority))
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_managed_worker_bootstrap_carries_one_profile_route_even_when_the_profile_moves_mid_read(home, monkeypatch):
    """The worker's model, endpoint and key are the profile's current ones for a following session, all from
    one read; a pick that still holds and a session that does not follow keep their own model."""
    import os
    from gateway import run, session_managed_worker as smw
    from gateway.session_policy import policy_for_source, restore_policy

    managed = {'gateway': {'managed_workers': True}}
    _profile(home, 'old', 1, 'k-old', **managed)
    store, runner, authority, owner = _owner(home)
    try:
        policies = {}
        for name, extra in (('follow', {'follow_profile_config': True}),
                            ('safe', {'follow_profile_config': True, 'safe_mode': True, 'model': 'explicit'}),
                            ('ignore', {'follow_profile_config': True, 'ignore_user_config': True, 'model': 'explicit'}),
                            ('pick', {'follow_profile_config': True, 'model': 'picked'}), ('frozen', {'model': 'fixed'})):
            created = await owner.dispatch({'id': name, 'method': 'session.create', 'params': {
                'request_id': name, 'source': 'cli', 'cwd': str(home), 'toolsets': [], 'provider': 'custom',
                'base_url': 'http://127.0.0.1:1/v1', **extra}})
            assert 'result' in created, created
            sid = created['result']['session_id']
            policies[name] = sid, policy_for_source(runner, authority.sessions[sid].source)

        def route(name):
            sid, policy = policies[name]
            scope = {'profile_id': str(home), 'session_id': sid, 'execution_id': 'e1', 'generation': 1,
                     'pid': os.getpid(), 'birth': 0, 'secret': 's', 'epoch': 1}
            frame = smw._bootstrap(authority, SimpleNamespace(session_id=sid), {'payload': {'text': 'hi'}}, policy, scope)
            child = restore_policy(frame['policy'])
            return child.model, child.base_url, frame['api_key'] or child.config()['model'].get('api_key')

        _profile(home, 'old', 1, 'k-rotated', **managed)
        assert route('pick') == ('picked', 'http://127.0.0.1:1/v1', 'k-rotated')
        _profile(home, 'a', 2, 'k-a', **managed)
        assert route('follow') == route('pick') == ('a', 'http://127.0.0.1:2/v1', 'k-a')
        assert route('frozen') == ('fixed', 'http://127.0.0.1:1/v1', 'k-old')
        for name in ('safe', 'ignore'):
            assert route(name)[:2] == ('explicit', 'http://127.0.0.1:1/v1')

        real, reads = run._load_gateway_config, []
        def moves_after_first_read(path=None):
            config = real(path)
            if not reads:
                _profile(home, 'b', 3, 'k-b', **managed)
            reads.append(path)
            return config
        monkeypatch.setattr(run, '_load_gateway_config', moves_after_first_read)
        assert route('follow') == ('a', 'http://127.0.0.1:2/v1', 'k-a')
        assert route('follow') == ('b', 'http://127.0.0.1:3/v1', 'k-b')
        assert reads
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_managed_worker_fallbacks_come_from_the_same_profile_read_as_its_route(home, monkeypatch):
    """A profile edit right after the chain is resolved never pairs one profile's fallback model with the
    other's ``providers`` endpoint and key; the next turn moves whole. A bypass session carries neither."""
    import os
    from gateway import session_managed_worker as smw, session_worker_construct as swc
    from gateway.run_config_loaders import GatewayConfigLoadersMixin as Loaders
    from gateway.session_policy import policy_for_source, restore_policy

    def profile(name, port):
        _profile(home, name, port, f'k-{name}', gateway={'managed_workers': True},
                 providers={'spare': {'base_url': f'http://127.0.0.1:{port}/spare', 'api_key': f'spare-{name}'}},
                 fallback_providers=[{'provider': 'custom:spare', 'model': f'backup-{name}'}])
    profile('a', 1)
    store, runner, authority, owner = _owner(home)
    runner._refresh_fallback_model = lambda: Loaders._refresh_fallback_model(runner)
    try:
        policies = {}
        for name, extra in (('follow', {}), ('bypass', {'ignore_user_config': True, 'model': 'explicit',
                                                       'provider': 'custom', 'base_url': 'http://127.0.0.1:1/v1'})):
            live = await _create(owner, authority, home, name, **extra)
            policies[name] = policy_for_source(runner, live.source), live.source.chat_id

        def route(name):
            policy, sid = policies[name]
            scope = {'profile_id': str(home), 'session_id': sid, 'execution_id': 'e1', 'generation': 1,
                     'pid': os.getpid(), 'birth': 0, 'secret': 's', 'epoch': 1}
            frame = smw._bootstrap(authority, SimpleNamespace(session_id=sid), {'payload': {'text': 'hi'}}, policy, scope)
            child = restore_policy(frame['policy'])
            chain = swc.construct_kwargs(frame)['fallback_model'] or []
            spare = (child.config().get('providers') or {}).get('spare') or {}
            return child.model, [e['model'] for e in chain], spare.get('api_key')

        real = swc._fallback_chain
        def moved_after(*args):
            chain = real(*args)
            profile('b', 2)
            return chain
        monkeypatch.setattr(swc, '_fallback_chain', moved_after)
        assert route('follow') == ('a', ['backup-a'], 'spare-a')
        assert route('follow') == ('b', ['backup-b'], 'spare-b')
        assert route('bypass')[:2] == ('explicit', [])
    finally:
        await owner.close()
        store.close_all_db_handles()
