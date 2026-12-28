"""Desktop create parity on the shared owner: speed tier and cwd provenance (B09 / C-hx-1).

Main's session.create honoured an explicit ``service_tier`` (Fast pins priority, Normal pins normal over
a profile tier, an unknown word is refused) and ``cwd_explicit`` (an inherited client cwd yields to a
NAMED profile's own ``terminal.cwd``). The owner freezes both into the LocalSessionPolicy the turn runs.
"""
import json
from types import SimpleNamespace

import pytest
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')


def _owner(home, monkeypatch, config):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import AuthorityConnection
    home.mkdir(parents=True, exist_ok=True)
    (home / 'config.yaml').write_text(json.dumps(config))
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(run, '_hermes_home', home)
    store = SessionStore(home / 'sessions', GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _handle_message=None, _peek_session_state=lambda key: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    # The absolute home, as production's _build_profile_authority passes: an on_session_open delivery
    # thread can outlive the test, and a symbolic id would resolve against the checkout cwd by then.
    authority = SessionAuthority(runner, profile_id=str(home), instance_id='owner', persistence=storage_handle(home),
                                 epoch=db.runtime.begin_epoch(instance_id='owner'))
    runner.session_authority = authority
    return store, runner, authority, AuthorityConnection(authority, object(), {'user_id': 'human'})


async def _create(owner, authority, request_id, cwd, **extra):
    from gateway.session_policy import policy_for_source
    response = await owner.dispatch({'id': request_id, 'method': 'session.create', 'params': dict(
        request_id=request_id, source='gui', cwd=str(cwd), toolsets=[], model='m', **extra)})
    if 'error' in response:
        return response['error']['data']['reason']
    live = authority.sessions[response['result']['session_id']]
    return live, policy_for_source(authority.runner, live.source)


@pytest.mark.asyncio
async def test_create_speed_tier_is_the_turns_tier_and_normal_pins_over_the_profile(tmp_path, monkeypatch):
    store, runner, authority, owner = _owner(tmp_path / 'home', monkeypatch, {
        'model': {'default': 'm'}, 'agent': {'service_tier': 'fast'}})
    try:
        _, fast = await _create(owner, authority, 'fast', tmp_path, service_tier='fast')
        _, ultra = await _create(owner, authority, 'ultra', tmp_path, service_tier='ultrafast')
        live, normal = await _create(owner, authority, 'normal', tmp_path, service_tier='normal')
        _, inherited = await _create(owner, authority, 'inherit', tmp_path)
        assert fast.current_service_tier(runner, None) == 'priority'
        assert ultra.current_service_tier(runner, None) == 'ultrafast'
        assert normal.current_service_tier(runner, None) is None
        assert inherited.current_service_tier(runner, None) == 'priority'
        # A typed session /fast on this chat still beats the frozen pick.
        runner._peek_session_state = lambda key: SimpleNamespace(conversation=SimpleNamespace(
            service_tier_override='priority')) if key == live.route else None
        assert normal.current_service_tier(runner, live.route) == 'priority'
        assert await _create(owner, authority, 'bad', tmp_path, service_tier='warp') == 'invalid_params'
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_inherited_cwd_yields_to_a_named_profiles_workspace_and_a_pick_does_not(tmp_path, monkeypatch):
    workspace, client = tmp_path / 'profile-workspace', tmp_path / 'client'
    workspace.mkdir()
    client.mkdir()
    store, _runner, authority, owner = _owner(tmp_path / 'root' / 'profiles' / 'work', monkeypatch, {
        'model': {'default': 'm'}, 'terminal': {'cwd': str(workspace)}})
    try:
        _, inherited = await _create(owner, authority, 'inherited', client, cwd_explicit=False)
        _, picked = await _create(owner, authority, 'picked', client, cwd_explicit=True)
        assert inherited.cwd == str(workspace)
        assert json.loads(inherited.terminal_json)['TERMINAL_CWD'] == str(workspace)
        assert picked.cwd == str(client)
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_an_unsent_chat_lists_the_folder_its_create_will_work_in(tmp_path, monkeypatch):
    """A picked ``@file:`` name is read from the created chat's folder, so it must be listed from there."""
    workspace, client = tmp_path / 'profile-workspace', tmp_path / 'client'
    for folder in (workspace, client):
        folder.mkdir()
        for name in ('notes.md', f'only-{folder.name}.md'):
            (folder / name).write_text(folder.name, encoding='utf-8')
    store, _runner, authority, owner = _owner(tmp_path / 'root' / 'profiles' / 'work', monkeypatch, {
        'model': {'default': 'm'}, 'terminal': {'cwd': str(workspace)}})
    try:
        for explicit, folder in ((False, workspace), (True, client)):
            reply = await owner.dispatch({'id': 1, 'method': 'complete.path', 'params': {
                'word': '@file:', 'draft': True, 'cwd': str(client), 'cwd_explicit': explicit}})
            _, created = await _create(owner, authority, f'send-{explicit}', client, cwd_explicit=explicit)
            assert created.cwd == str(folder)
            assert {item['text'] for item in reply['result']['items']} == {
                '@file:notes.md', f'@file:only-{folder.name}.md'}
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_missing_inherited_cwd_falls_back_while_explicit_or_relative_stays_strict(tmp_path, monkeypatch):
    """Regression for #166419: Desktop-over-SSH sends its local inherited cwd with cwd_explicit=False."""
    from agent.runtime_cwd import resolve_agent_cwd
    from gateway.session_policy import build_policy
    from persistence.core.errors import AuthorityRefusal

    workspace, missing = tmp_path / 'profile-workspace', tmp_path / 'remote-client-only'
    workspace.mkdir()
    win_missing = r'C:\__hermes_remote_client__\workspace'

    store, _runner, authority, owner = _owner(tmp_path / 'root' / 'profiles' / 'work', monkeypatch, {
        'model': {'default': 'm'}, 'terminal': {'cwd': str(workspace)}})
    try:
        _, from_posix = await _create(owner, authority, 'miss-posix', missing, cwd_explicit=False)
        _, from_win = await _create(owner, authority, 'miss-win', win_missing, cwd_explicit=False)
        assert from_posix.cwd == str(workspace)
        assert json.loads(from_posix.terminal_json)['TERMINAL_CWD'] == str(workspace)
        assert from_win.cwd == str(workspace)
        # Explicit picks, omitted cwd_explicit, and relative/non-string paths still refuse on cwd.
        for bad_id, bad_cwd, extra in (
            ('explicit', missing, {'cwd_explicit': True}),
            ('omitted', missing, {}),
            ('relative', 'relative/place', {'cwd_explicit': False}),
        ):
            assert await _create(owner, authority, bad_id, bad_cwd, **extra) == 'invalid_params'
        with pytest.raises(AuthorityRefusal) as caught:
            build_policy({'source': 'gui', 'cwd': str(missing), 'cwd_explicit': True}, {})
        assert (caught.value.reason, caught.value.field) == ('invalid_params', 'cwd')
        with pytest.raises(AuthorityRefusal) as caught:
            build_policy({'source': 'gui', 'cwd': 123, 'cwd_explicit': False}, {})
        assert (caught.value.reason, caught.value.field) == ('invalid_params', 'cwd')
    finally:
        await owner.close()
        store.close_all_db_handles()

    # Default profile (no _profile_workspace_cwd) falls back to resolve_agent_cwd() without coding posture.
    store2, _runner2, authority2, owner2 = _owner(tmp_path / 'default-home', monkeypatch, {'model': {'default': 'm'}})
    try:
        _, fallback = await _create(owner2, authority2, 'default-miss', missing, cwd_explicit=False)
        assert fallback.cwd == str(resolve_agent_cwd())
        assert not fallback.coding_posture
        assert await _create(owner2, authority2, 'default-explicit', missing, cwd_explicit=True) == 'invalid_params'
    finally:
        await owner2.close()
        store2.close_all_db_handles()
