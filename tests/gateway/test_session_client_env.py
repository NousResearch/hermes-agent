"""LC-8: a shell-launched client's allowlisted ``HERMES_*`` behaviour values ride ``session.create``
(``client_env``) and apply to that session only; an auto-started gateway stops inheriting them from
whichever client started it."""
import json
import sqlite3
import time
from types import SimpleNamespace

import pytest
from persistence_assembly import close_stores_under, store_location

from tests.fixtures.storage_holder import policy_key

_CONFIG = 'platform_toolsets: {cli: []}\nmodel: {provider: custom, default: m, base_url: http://x.invalid/v1}\n'


async def _owner(home, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    monkeypatch.setattr(run, '_hermes_home', home)
    monkeypatch.setenv('HERMES_HOME', str(home))
    store = SessionStore(home / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None, _adapter_for_source=lambda source: None,
                             _evict_cached_agent=lambda route: None)
    owner = await initialize_session_authority(runner, profile_id=str(home), instance_id='fixture')
    return owner, AuthorityConnection(owner, object(), {'user_id': 'owner'})


def _home(tmp_path, config=_CONFIG):
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'config.yaml').write_text(config)
    return home


def _create(owner, actor, home, request_id, **extra):
    from gateway.session_local import create_local_session
    from gateway.session_policy import restore_policy
    # A shell client attached through the gateway's own ticket (the gateway's proof it is on this host).
    ref = create_local_session(owner, actor, {'request_id': request_id, 'source': 'cli', 'cwd': str(home),
                                              'toolsets': [], **extra}, client_local=True)
    return ref, restore_policy(owner.persistence.bindings.receipt(ref.session_id).policy)


def _turn_prompt(owner, policy):
    """The gateway ephemeral prompt an in-process turn of *policy* resolves (inside its policy scope)."""
    from gateway.run_config_loaders import GatewayConfigLoadersMixin
    from gateway.session_policy import policy_scope
    with policy_scope(policy, authority=owner):
        return GatewayConfigLoadersMixin._load_ephemeral_system_prompt()


@pytest.mark.asyncio
async def test_each_session_runs_its_own_clients_ephemeral_prompt(tmp_path, monkeypatch):
    home = _home(tmp_path)
    # The first client started the daemon, so its export is the daemon's environment.
    monkeypatch.setenv('HERMES_EPHEMERAL_SYSTEM_PROMPT', 'FIRST')
    owner, connection = await _owner(home, monkeypatch)
    try:
        _, first = _create(owner, connection.actor, home, 'a', client_env={'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'FIRST'})
        _, second = _create(owner, connection.actor, home, 'b', client_env={'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'SECOND'})
        _, bare = _create(owner, connection.actor, home, 'c', client_env={})  # a shell that exported nothing
        assert _turn_prompt(owner, first) == 'FIRST'
        assert _turn_prompt(owner, second) == 'SECOND'
        assert _turn_prompt(owner, bare) == ''
        # The managed worker's owner-side inputs read the same per-session value.
        from gateway.run_config_loaders import GatewayConfigLoadersMixin
        from gateway.session_worker_construct import _ephemeral_prompt
        owner.runner._get_system_prompt_for_channel = (
            lambda platform, chat_id, **_k: GatewayConfigLoadersMixin._load_ephemeral_system_prompt())
        assert _ephemeral_prompt(owner, second, 'chat') == 'SECOND'
        assert _ephemeral_prompt(owner, bare, 'chat') is None
        # Messaging/cron (no local policy) and a session whose client sent nothing (Desktop, or one
        # created before this change) keep the gateway's own environment.
        assert GatewayConfigLoadersMixin._load_ephemeral_system_prompt() == 'FIRST'
        _, desktop = _create(owner, connection.actor, home, 'd')
        assert _turn_prompt(owner, desktop) == 'FIRST'
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_append_system_prompt_rides_its_session_and_comes_last(tmp_path, monkeypatch):
    """``--append-system-prompt``: only the session whose client sent it gets it, after the profile
    overlay and the ``-s`` skills, and a bypass session (which reads no profile) keeps it too."""
    from dataclasses import replace
    from gateway.session_worker_construct import _ephemeral_prompt
    home = _home(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    try:
        owner.runner._get_system_prompt_for_channel = lambda platform, chat_id, **_k: 'PROFILE'
        _, appended = _create(owner, connection.actor, home, 'ap',
                              client_env={'HERMES_APPEND_SYSTEM_PROMPT': 'Reply in French.'})
        _, plain = _create(owner, connection.actor, home, 'pl', client_env={})
        skilled = replace(appended, skills_prompt='SKILLS')
        assert _ephemeral_prompt(owner, skilled, 'chat') == 'PROFILE\n\nSKILLS\n\nReply in French.'
        assert _ephemeral_prompt(owner, plain, 'chat') == 'PROFILE'
        bypass = replace(appended, ignore_user_config=True)
        assert _ephemeral_prompt(owner, bypass, 'chat') == 'Reply in French.'
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_each_session_reads_its_own_clients_prefill_file(tmp_path, monkeypatch):
    from gateway.session_worker_construct import session_prefill
    home = _home(tmp_path)
    (home / 'one.json').write_text(json.dumps([{'role': 'user', 'content': 'ONE'}]))
    (home / 'two.json').write_text(json.dumps([{'role': 'user', 'content': 'TWO'}]))
    monkeypatch.setenv('HERMES_PREFILL_MESSAGES_FILE', str(home / 'one.json'))
    owner, connection = await _owner(home, monkeypatch)
    try:
        ref, policy = _create(owner, connection.actor, home, 'p2',
                              client_env={'HERMES_PREFILL_MESSAGES_FILE': str(home / 'two.json')})
        assert session_prefill(owner, policy, ref.session_id) == [{'role': 'user', 'content': 'TWO'}]
        ref, policy = _create(owner, connection.actor, home, 'p0', client_env={})
        assert session_prefill(owner, policy, ref.session_id) is None
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_each_session_resolves_its_own_clients_provider_request(tmp_path, monkeypatch):
    from gateway.session_policy import policy_scope
    from hermes_cli.runtime_provider import resolve_requested_provider
    home = _home(tmp_path, 'platform_toolsets: {cli: []}\nmodel: {default: m}\n')
    monkeypatch.setenv('HERMES_INFERENCE_PROVIDER', 'nous')
    owner, connection = await _owner(home, monkeypatch)
    try:
        _, mine = _create(owner, connection.actor, home, 'r1', client_env={'HERMES_INFERENCE_PROVIDER': 'openrouter'})
        _, bare = _create(owner, connection.actor, home, 'r2', client_env={})
        with policy_scope(mine, authority=owner):
            assert resolve_requested_provider() == 'openrouter'
        with policy_scope(bare, authority=owner):
            assert resolve_requested_provider() == 'auto'
        assert resolve_requested_provider() == 'nous'  # the gateway's own (messaging/cron)
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_client_env_is_filtered_validated_and_never_echoed(tmp_path, monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    home = _home(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    try:
        _, policy = _create(owner, connection.actor, home, 'f1', client_env={
            'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'P', 'OPENAI_API_KEY': 'sk-leak', 'HERMES_YOLO_MODE': '1',
            'NODE_CREDS': 'c', 'CONDA_DSN': 'postgres://u:p@h/db', 'NVM_DIR': '/client/.nvm'})
        assert policy.client_env() == {'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'P', 'NVM_DIR': '/client/.nvm'}
        assert 'client_env' not in json.loads(policy.request_json)  # launch_request stays value-free
        for bad in ('PATH=/x', {'PATH': 1}, {1: 'x'}):
            with pytest.raises(AuthorityRefusal) as exc:
                _create(owner, connection.actor, home, f'bad-{bad!r}', client_env=bad)
            assert exc.value.reason == 'invalid_params'
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


def _strip_new_policy_fields(db_path, session_id):
    """Rewrite a receipt into the exact shape a gateway before this change committed."""
    conn = sqlite3.connect(db_path)
    try:
        key = policy_key(session_id)
        receipt = json.loads(conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()[0])
        assert receipt['policy'].pop('client_env_json') is None
        conn.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(receipt), key))
        conn.commit()
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_exact_retry_of_a_session_created_before_client_env(tmp_path, monkeypatch):
    from gateway.session_local import create_local_session
    from persistence.core.errors import AuthorityRefusal
    home = _home(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    params = {'request_id': 'old', 'source': 'cli', 'cwd': str(home), 'toolsets': []}
    try:
        ref = create_local_session(owner, connection.actor, dict(params))
        _strip_new_policy_fields(store_location(owner.persistence.scope), ref.session_id)
        saved = owner.persistence.bindings.receipt(ref.session_id).policy
        assert create_local_session(owner, connection.actor, dict(params)) == ref
        assert owner.persistence.bindings.receipt(ref.session_id).policy == saved
        # A retry is the same request: a client environment it never carried is a different one.
        with pytest.raises(AuthorityRefusal):
            create_local_session(owner, connection.actor, {**params, 'client_env': {}})
        new = {**params, 'request_id': 'new', 'client_env': {'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'A'}}
        ref = create_local_session(owner, connection.actor, dict(new))
        assert create_local_session(owner, connection.actor, dict(new)) == ref
        with pytest.raises(AuthorityRefusal):
            create_local_session(owner, connection.actor, {**new, 'client_env': {'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'B'}})
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_exact_retry_is_judged_by_the_committed_map_not_the_current_allowlist(tmp_path, monkeypatch):
    from gateway.session_local import create_local_session
    from persistence.core.errors import AuthorityRefusal
    home = _home(tmp_path, _CONFIG + 'terminal: {client_env_passthrough: [GEM_HOME]}\n')
    owner, connection = await _owner(home, monkeypatch)
    env = {'GEM_HOME': '/gems', 'BUNDLE_PATH': '/bundle', 'PATH': '/client/bin'}
    params = {'request_id': 'g', 'source': 'cli', 'cwd': str(home), 'toolsets': [], 'client_env': env}
    try:
        ref = create_local_session(owner, connection.actor, dict(params), client_local=True)
        saved = owner.persistence.bindings.receipt(ref.session_id).policy
        assert json.loads(saved['client_env_json']) == {'GEM_HOME': '/gems', 'PATH': '/client/bin'}
        # The profile stops listing GEM_HOME and starts listing BUNDLE_PATH: both directions of the
        # change leave the exact retry resolving to its committed session, unchanged.
        (home / 'config.yaml').write_text(_CONFIG + 'terminal: {client_env_passthrough: [BUNDLE_PATH]}\n')
        assert create_local_session(owner, connection.actor, dict(params)) == ref
        assert owner.persistence.bindings.receipt(ref.session_id).policy == saved
        # A committed value changed or missing is a different request.
        for changed in ({**env, 'GEM_HOME': '/other'}, {'PATH': '/client/bin'}):
            with pytest.raises(AuthorityRefusal):
                create_local_session(owner, connection.actor, {**params, 'client_env': changed})
        # A fresh create takes the current rules.
        _, fresh = _create(owner, connection.actor, home, 'g2', client_env=env)
        assert fresh.client_env() == {'BUNDLE_PATH': '/bundle', 'PATH': '/client/bin'}
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_exact_retry_compares_the_complete_map_under_its_committed_rules(tmp_path, monkeypatch):
    """The retry, normalised by the rules committed with its session (allowlist, secret filter, locality),
    must equal the committed map: a name those rules keep added, a stored one dropped or a value changed
    is a different request; a name they would have dropped is ignored, whatever the rules are now."""
    from gateway.session_local import create_local_session
    from persistence.core.errors import AuthorityRefusal
    home = _home(tmp_path, _CONFIG + 'terminal: {client_env_passthrough: [GEM_HOME]}\n')
    owner, connection = await _owner(home, monkeypatch)
    base = {'source': 'cli', 'cwd': str(home), 'toolsets': []}

    def create(request_id, env, local=True):
        return create_local_session(owner, connection.actor, {**base, 'request_id': request_id, 'client_env': env},
                                    client_local=local)
    env = {'GEM_HOME': '/gems', 'PATH': '/client/bin'}
    try:
        ref, empty = create('x', env), create('e', {})
        remote = create('r', {'PATH': '/a', 'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'P'}, local=False)
        (home / 'config.yaml').write_text(_CONFIG + 'terminal: {client_env_passthrough: [BUNDLE_PATH]}\n')
        assert create('x', {**env, 'BUNDLE_PATH': '/b', 'NODE_AUTH_TOKEN': 't', 'HERMES_YOLO_MODE': '1'}) == ref
        for added in ({'VIRTUAL_ENV': '/venv'}, {'NVM_DIR': '/nvm'}, {'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'P'}):
            with pytest.raises(AuthorityRefusal):
                create('x', {**env, **added})
        assert create('e', {'BUNDLE_PATH': '/b'}) == empty  # not allowlisted when 'e' committed
        for sent in ({'PATH': '/client/bin'}, {'GEM_HOME': '/g'}, 'PATH=/x'):
            with pytest.raises(AuthorityRefusal):
                create('e', sent)
        # Committed without the gateway's proof of locality: host values were dropped then, so they are now.
        assert create('r', {'PATH': '/b', 'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'P'}) == remote
        with pytest.raises(AuthorityRefusal):
            create('r', {'PATH': '/a', 'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'Q'})
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_overlapping_retries_across_an_allowlist_change_agree_with_sequential_ones(tmp_path, monkeypatch):
    """Two creates of one request_id staged on either side of an allowlist edit: the transactional commit
    judges the loser by the winner's committed rules, exactly as a sequential retry would be."""
    from gateway.session_local import commit_local_session, stage_local_session
    from persistence.core.errors import AuthorityRefusal
    home = _home(tmp_path, _CONFIG + 'terminal: {client_env_passthrough: [GEM_HOME]}\n')
    owner, connection = await _owner(home, monkeypatch)
    env = {'GEM_HOME': '/gems', 'BUNDLE_PATH': '/bundle', 'PATH': '/client/bin'}

    def stage(sent):
        return stage_local_session(owner, connection.actor, {'request_id': 'o', 'source': 'cli', 'cwd': str(home),
                                                             'toolsets': [], 'client_env': sent}, client_local=True)
    try:
        first = stage(env)
        (home / 'config.yaml').write_text(_CONFIG + 'terminal: {client_env_passthrough: [BUNDLE_PATH]}\n')
        same, added = stage(env), stage({**env, 'VIRTUAL_ENV': '/venv'})
        assert all(isinstance(receipt, dict) for receipt in (first, same, added))  # all staged before the row
        commit_local_session(owner.persistence, epoch=owner.epoch, receipt=first)
        saved = owner.persistence.bindings.receipt(first['session_id'])
        commit_local_session(owner.persistence, epoch=owner.epoch, receipt=same)
        assert owner.persistence.bindings.receipt(first['session_id']).policy == saved.policy
        with pytest.raises(AuthorityRefusal):
            commit_local_session(owner.persistence, epoch=owner.epoch, receipt=added)
        assert owner.persistence.bindings.receipt(first['session_id']) == saved
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_copied_staged_receipt_is_never_judged_by_its_own_filtered_map(tmp_path, monkeypatch):
    """An overlapping create's own ``client_env`` is owner memory on its staged receipt. A plain copy has lost
    it, and its filtered map (an allowlist edit dropped GEM_HOME) equals the winner's: the commit refuses it."""
    from gateway.session_local import commit_local_session, stage_local_session
    from persistence.core.errors import AuthorityRefusal
    home = _home(tmp_path, _CONFIG + 'terminal: {client_env_passthrough: [GEM_HOME]}\n')
    owner, connection = await _owner(home, monkeypatch)

    def stage(sent):
        return stage_local_session(owner, connection.actor, {'request_id': 'c', 'source': 'cli', 'cwd': str(home),
                                                             'toolsets': [], 'client_env': sent}, client_local=True)
    try:
        first = stage({'PATH': '/client/bin'})
        (home / 'config.yaml').write_text(_CONFIG)
        added = stage({'PATH': '/client/bin', 'GEM_HOME': '/gems'})
        commit_local_session(owner.persistence, epoch=owner.epoch, receipt=first)
        with pytest.raises(AuthorityRefusal):
            commit_local_session(owner.persistence, epoch=owner.epoch, receipt=added)
        with pytest.raises(AuthorityRefusal):
            commit_local_session(owner.persistence, epoch=owner.epoch, receipt=dict(added))
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_configured_toolchain_names_a_local_client_omitted_never_leak_from_the_daemon(tmp_path, monkeypatch):
    """Client A exported a configured extra (``terminal.client_env_passthrough``) and auto-started the
    gateway, seeding the daemon's environment; client B's session, which did not export it, runs its tools
    without it. PATH is the documented exception (a client that sent none keeps the gateway's)."""
    import sys
    from gateway.session_policy import policy_scope
    from tools.code_execution_env import _build_child_env
    from terminal_backends.local import _make_run_env
    from terminal_backends.process_registry import ProcessRegistry
    home = _home(tmp_path, _CONFIG + 'terminal: {client_env_passthrough: [GEM_HOME]}\n')
    monkeypatch.setenv('GEM_HOME', '/alpha')
    monkeypatch.setenv('PATH', '/daemon/bin:/usr/bin:/bin')
    owner, connection = await _owner(home, monkeypatch)

    def seen(policy):
        with policy_scope(policy, authority=owner):
            envs = (_make_run_env({}), ProcessRegistry._spawn_env({}), _build_child_env(
                rpc_endpoint='s', rpc_token='t', tmpdir=str(tmp_path), child_python=sys.executable))
            backend = _make_run_env({'GEM_HOME': '/configured'})['GEM_HOME']  # terminal.env still wins
        return [env.get('GEM_HOME') for env in envs], envs[0]['PATH'].split(':')[0], backend
    try:
        _, mine = _create(owner, connection.actor, home, 'a', client_env={'GEM_HOME': '/a', 'PATH': '/client/bin'})
        _, other = _create(owner, connection.actor, home, 'b', client_env={'PATH': '/client/bin'})
        _, bare = _create(owner, connection.actor, home, 'c', client_env={})
        assert seen(mine) == (['/a'] * 3, '/client/bin', '/configured')
        assert seen(other) == ([None] * 3, '/client/bin', '/configured')
        assert seen(bare) == ([None] * 3, '/daemon/bin', '/configured')
        assert _make_run_env({})['GEM_HOME'] == '/alpha'  # messaging/cron/Desktop: the gateway's own
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_host_values_apply_only_over_a_gateway_proven_local_attach(tmp_path, monkeypatch):
    """Toolchain and path-valued values are the client's only when the gateway itself proves the attach is
    on its host: the connection redeemed a ticket minted over the gateway's private control socket
    (``run_api``: ``native_bootstrap``). Any other attach keeps the gateway's values and is told so;
    non-path behaviour values apply for any authenticated client. A client-sent flag never counts."""
    from gateway import session_policy
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import local_session_info
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_policy import policy_scope, restore_policy
    from gateway.session_worker_construct import session_prefill
    from hermes_cli.runtime_provider import resolve_requested_provider
    from persistence.core.errors import AuthorityRefusal
    from terminal_backends.local import _make_run_env
    home = _home(tmp_path, 'platform_toolsets: {cli: []}\nmodel: {default: m}\n')  # no configured provider
    repo = tmp_path / 'repo'
    (repo / '.hermes' / 'plugins' / 'mine').mkdir(parents=True)
    for name in ('gateway', 'client'):
        (home / f'{name}.json').write_text(json.dumps([{'role': 'user', 'content': name}]))
    monkeypatch.setenv('HERMES_PREFILL_MESSAGES_FILE', str(home / 'gateway.json'))
    monkeypatch.setenv('PATH', '/daemon/bin:/usr/bin:/bin')
    monkeypatch.delenv('NVM_DIR', raising=False)
    owner, remote = await _owner(home, monkeypatch)  # an attach without the gateway's own ticket
    local = AuthorityConnection(owner, object(), {'user_id': 'owner', 'native_bootstrap': True})
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, source: restore_policy(
        owner.persistence.bindings.receipt(source.chat_id).policy))
    sent = {'PATH': '/client/bin:/usr/bin', 'NVM_DIR': '/client/nvm', 'HERMES_ENABLE_PROJECT_PLUGINS': '1',
            'HERMES_PREFILL_MESSAGES_FILE': str(home / 'client.json'),
            'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'P', 'HERMES_INFERENCE_PROVIDER': 'openrouter'}

    async def create(connection, request_id):
        snapshot = await connection.create(None, {'request_id': request_id, 'source': 'cli', 'cwd': str(repo),
                                                  'toolsets': [], 'client_env': dict(sent)})
        ref = restore_local_session(owner, snapshot['session_id'])
        policy = restore_policy(owner.persistence.bindings.receipt(ref.session_id).policy)
        with policy_scope(policy, authority=owner):
            run = _make_run_env({})
            seen = (run['PATH'].split(':')[0], run.get('NVM_DIR'), _turn_prompt(owner, policy),
                    resolve_requested_provider())
        return policy, seen, session_prefill(owner, policy, ref.session_id), local_session_info(owner, ref)
    try:
        policy, seen, prefill, info = await create(local, 'here')
        assert policy.client_env() == sent
        assert seen == ('/client/bin', '/client/nvm', 'P', 'openrouter')
        assert prefill == [{'role': 'user', 'content': 'client'}]
        assert 'project plugins' in info['config_warning']
        policy, seen, prefill, info = await create(remote, 'there')
        assert policy.client_env() == {'HERMES_EPHEMERAL_SYSTEM_PROMPT': 'P', 'HERMES_INFERENCE_PROVIDER': 'openrouter'}
        assert seen == ('/daemon/bin', None, 'P', 'openrouter')
        assert prefill == [{'role': 'user', 'content': 'gateway'}]
        assert 'not attached to this gateway locally' in info['config_warning']
        assert 'project plugins' not in info['config_warning']
        with pytest.raises(AuthorityRefusal):  # a client cannot claim locality for itself
            await remote.create(None, {'request_id': 'claim', 'source': 'cli', 'cwd': str(repo), 'toolsets': [],
                                       'client_env': dict(sent), 'client_local': True})
    finally:
        await local.close()
        await remote.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_native_session_defers_one_idle_import_pass(tmp_path, monkeypatch):
    import asyncio
    import threading
    from agent.runtime_scope import bind_state
    from agent.skill_utils import can_read_skills
    from gateway import session_controls as controls
    from tests.tools.test_sandbox_scope_conformance import A

    home = _home(tmp_path)
    owner, remote = await _owner(home, monkeypatch)
    owner.runner._active_work_count = lambda: 0
    local = controls.AuthorityConnection(owner, object(), {'user_id': 'owner', 'native_bootstrap': True})
    loop = asyncio.get_running_loop()
    schedule = loop.call_later
    pending = []
    warmed = loop.create_future()

    def capture(delay, callback, *args, **kwargs):
        if callback is controls._warm_if_idle:
            pending.append(args)
            return
        return schedule(delay, callback, *args, **kwargs)

    def warm(stopping, skills):
        assert not skills
        loop.call_soon_threadsafe(warmed.set_result, (threading.get_ident(), can_read_skills()))

    monkeypatch.setattr(loop, 'call_later', capture)
    monkeypatch.setattr(controls, '_warm_turn_modules', warm)
    try:
        params = {'source': 'cli', 'cwd': str(home), 'toolsets': []}
        await remote.create(None, dict(params, request_id='remote'))
        for index, extra in enumerate(({'hidden': True}, {'title': 'named'}, {'source': 'acp'},
                                       {'safe_mode': True, 'model': 'test-model'},
                                       {'ignore_user_config': True, 'model': 'test-model'})):
            await local.create(None, dict(params, request_id=f'skipped-{index}', **extra))
        assert not pending
        first = await local.create(None, dict(params, request_id='first', source='tui'))
        await local.create(None, dict(params, request_id='second'))
        assert pending == [(owner, first['session_id'])]
        assert not warmed.done()
        assert can_read_skills()
        with bind_state(A):
            controls._warm_if_idle(*pending[0])
        worker, allowed = await asyncio.wait_for(warmed, 5)
        assert worker != threading.get_ident()
        assert not allowed
    finally:
        await local.close()
        await remote.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.fixture
def idle_owner(monkeypatch):
    from gateway import session_policy
    from gateway.run_shutdown import GatewayShutdownMixin

    class Runner(GatewayShutdownMixin):
        config = SimpleNamespace(multiplex_profiles=False)

        def _running_agent_count(self):
            return 0

    runner = Runner()
    monkeypatch.setattr(runner, '_active_cron_job_count', lambda: 0)
    monkeypatch.setattr(runner, '_active_api_run_count', lambda: 0)
    monkeypatch.setattr('gateway.run_shutdown._active_async_delegation_count', lambda: 0)
    live = SimpleNamespace(subscribers={'viewer': object()}, task=None, source=object())
    owner = SimpleNamespace(sessions={'s': live}, runner=runner)
    policy = SimpleNamespace(safe_mode=False, ignore_user_config=False, toolsets=('skills',))
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda *_: policy)
    return owner, policy


@pytest.mark.asyncio
@pytest.mark.parametrize('entry', ['native', 'automation', 'machine', 'drain', 'http'])
async def test_input_stops_warmup_before_preflight(entry, monkeypatch):
    from gateway import session_api_turn, session_automation, session_retirement
    from gateway.session_authority import SessionAuthority
    from gateway.session_contract import SessionActor, SessionRef, Submission
    from gateway.session_controls import _stopping

    runner = SimpleNamespace(_running=True)
    authority = SessionAuthority(runner, profile_id='test', instance_id='test', epoch=1, persistence=None)
    runner.session_authority = authority
    ref = SessionRef('test', 's')

    class ReachedPreflight(Exception):
        pass

    def preflight(*args, **kwargs):
        assert _stopping(runner)
        raise ReachedPreflight

    actor = SessionActor('owner', 'test', frozenset({'session:submit'}), 'transport')
    request = Submission('id', ref, {'text': 'hello'}, 'queue')
    adapter = SimpleNamespace(gateway_runner=runner)
    target, hook, invoke = {
        'native': (authority, '_route_turn', lambda: authority.admit_native(None)),
        'automation': (session_automation, 'admit_automation', lambda: authority.admit_automation(None, None, 'event')),
        'machine': (authority, 'authorize', lambda: authority.submit(actor, request)),
        'drain': (session_retirement, 'restore_retired', lambda: authority._schedule(ref)),
        'http': (session_api_turn, 'run_steps_off_loop', lambda: session_api_turn.admit_api_turn_async(adapter)),
    }[entry]
    monkeypatch.setattr(target, hook, preflight)
    assert not _stopping(runner)
    with pytest.raises(ReachedPreflight):
        if entry == 'drain':
            invoke()
        else:
            await invoke()


@pytest.mark.asyncio
async def test_idle_submit_dispatch_before_cold_adoption(tmp_path, monkeypatch):
    import asyncio
    from gateway import session_local_adoption
    from gateway.session_controls import _stopping

    owner, connection = await _owner(_home(tmp_path), monkeypatch)

    async def adopt(authority, session_id):
        assert session_id == 'cold'
        assert _stopping(authority.runner)
        raise asyncio.CancelledError

    try:
        monkeypatch.setattr(session_local_adoption, 'adopt_before_restore', adopt)
        assert not _stopping(owner.runner)
        with pytest.raises(asyncio.CancelledError):
            await connection.dispatch({'id': 1, 'method': 'prompt.submit', 'params': {
                'session_id': 'cold', 'input_id': 'one', 'text': 'hello'}})
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_idle_http_reservation_before_request_body():
    from gateway.platforms.api_server import _admit_api_agent_request
    from gateway.session_controls import _stopping

    runner = SimpleNamespace(_running=True)
    adapter = SimpleNamespace(gateway_runner=runner, _pending_agent_requests=0,
                              _check_auth=lambda _: 'denied', _draining_response=lambda: None)
    request = SimpleNamespace(path='/v1/responses')

    @_admit_api_agent_request
    async def handler(self, request):
        assert _stopping(runner)
        assert self._pending_agent_requests == 1

    assert await handler(adapter, request) == 'denied'
    assert not _stopping(runner)
    adapter._check_auth = lambda _: None
    await handler(adapter, request)
    assert adapter._pending_agent_requests == 0


@pytest.mark.asyncio
async def test_idle_disconnect_after_dispatch(monkeypatch, idle_owner):
    import asyncio
    import importlib
    from gateway.session_controls import _warm_if_idle

    owner, _ = idle_owner
    queued = []
    imports = []
    with monkeypatch.context() as patch:
        patch.setattr(asyncio.get_running_loop(), 'run_in_executor', lambda *args: queued.append(args))
        _warm_if_idle(owner, 's')
        _, run, *args = queued.pop()
        owner.sessions['s'].subscribers.clear()
        patch.setattr(importlib, 'import_module', imports.append)
        run(*args)
    assert not imports


@pytest.mark.asyncio
async def test_idle_imports_yield_between_commit_and_drain(monkeypatch, idle_owner):
    import asyncio
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import _warm_if_idle
    from gateway.session_runtime_workers import tracked_write

    owner, _ = idle_owner
    other = SessionAuthority(owner.runner, profile_id='other', instance_id='test', epoch=1, persistence=None)
    owner.runner.session_authorities = [owner, other]
    calls = []
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, 'run_in_executor', lambda *args: calls.append('warm'))

    async def commit(write):
        return write()

    def admitted(row):
        # Run the timer after the tracked task completes, before shield wakes its caller.
        loop.call_soon(_warm_if_idle, owner, 's')
        return row

    await tracked_write(other, lambda: {'status': 'queued'}, then=admitted, ordered=True,
                        after=lambda _: calls.append('drain'), runner=commit)
    assert calls == ['drain']


@pytest.mark.asyncio
async def test_submit_cancels_queued_warmup_before_inbox_read(tmp_path, monkeypatch):
    import asyncio
    import importlib
    from gateway import session_controls, session_inbox

    home = _home(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    owner.runner._active_work_count = lambda: 0
    queued = []
    imports = []

    async def preflight(*_):
        session_controls._warm_if_idle(owner, ref.session_id)
        assert len(queued) == 1  # No new dispatch while the inbox read is pending.
        _, run, *args = queued.pop()
        with monkeypatch.context() as patch:
            patch.setattr(importlib, 'import_module', imports.append)
            run(*args)  # Executor finally starts the pass dispatched before submission.
        assert not imports
        raise asyncio.CancelledError

    try:
        ref, _ = _create(owner, connection.actor, home, 'new')
        await connection.resume(ref, {})
        monkeypatch.setattr(session_inbox, 'continue_if_inbox', preflight)
        with monkeypatch.context() as patch:
            patch.setattr(asyncio.get_running_loop(), 'run_in_executor', lambda *args: queued.append(args))
            session_controls._warm_if_idle(owner, ref.session_id)
            assert len(queued) == 1
            with pytest.raises(asyncio.CancelledError):
                await connection.submit(ref, {'submission_id': 'submit', 'text': 'hello'})
            assert not queued
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_idle_imports_yield_to_pending_admission(monkeypatch, idle_owner):
    import asyncio
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import _warm_if_idle

    owner, _ = idle_owner
    reading = asyncio.Event()

    async def blocked_read(*, session_id):
        reading.set()
        await asyncio.Future()

    pending = LiveSession(source=object(), route='other')
    store = SimpleNamespace(aio=SimpleNamespace(admissions=SimpleNamespace(list=blocked_read)))
    other = SessionAuthority(owner.runner, profile_id='other', instance_id='test', epoch=1, persistence=store)
    other.sessions['other'] = pending
    owner.runner.session_authorities = [owner, other]
    ref = SimpleNamespace(session_id='other')
    calls = []
    monkeypatch.setattr(asyncio.get_running_loop(), 'run_in_executor', lambda *args: calls.append(args[-1]))
    pending.task = asyncio.create_task(other._claim_next(ref, pending))
    try:
        await asyncio.wait_for(reading.wait(), timeout=5)
        assert owner.runner._active_work_count() == 0  # No claim yet.
        _warm_if_idle(owner, 's')
        assert not calls
    finally:
        pending.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending.task
    _warm_if_idle(owner, 's')
    assert calls == [True]


@pytest.mark.asyncio
async def test_idle_headers_require_local_skill_policy(monkeypatch, idle_owner):
    import asyncio
    from gateway import session_controls

    owner, policy = idle_owner
    runner = owner.runner
    calls = []
    with monkeypatch.context() as patch:
        patch.setattr(asyncio.get_running_loop(), 'run_in_executor', lambda *args: calls.append(args[-1]))
        # A managed turn on another authority is absent from the legacy agent map.
        closed = asyncio.Event()
        other = SimpleNamespace(sessions={}, _managed_workers={'other': SimpleNamespace(closed=closed)})
        runner.session_authorities = [owner, other]
        session_controls._warm_if_idle(owner, 's')
        assert not calls
        closed.set()
        session_controls._warm_if_idle(owner, 's')
        for target, key, value in ((runner.config, 'multiplex_profiles', True), (policy, 'safe_mode', True),
                                   (policy, 'ignore_user_config', True), (policy, 'toolsets', ())):
            with monkeypatch.context() as scope:
                scope.setattr(target, key, value)
                session_controls._warm_if_idle(owner, 's')
    assert calls == [True, False, False, False, False]


def test_idle_imports_continue_after_error_but_stop_on_shutdown(monkeypatch):
    import importlib
    from gateway.session_controls import _stopping, _warm_turn_modules

    runner = SimpleNamespace(_running=True)
    seen = []

    def load(name):
        seen.append(name)
        if len(seen) == 1:
            raise ImportError(name)
        runner._running = False

    with monkeypatch.context() as patch:
        patch.setattr(importlib, 'import_module', load)
        _warm_turn_modules(lambda: _stopping(runner), False)
    assert len(seen) == 2


@pytest.mark.asyncio
async def test_idle_imports_yield_to_submission_disconnect_and_drain(monkeypatch):
    import asyncio
    from gateway.session_controls import _warm_if_idle

    runner = SimpleNamespace(_draining=False, _active_work_count=lambda: 0)
    live = SimpleNamespace(subscribers={'viewer': object()}, task=asyncio.current_task(), source=object())
    owner = SimpleNamespace(sessions={'s': live}, runner=runner)
    with monkeypatch.context() as patch:
        patch.setattr(asyncio.get_running_loop(), 'run_in_executor', lambda *_: pytest.fail('unexpected import'))
        _warm_if_idle(owner, 's')
        live.task = None
        runner._active_work_count = lambda: 1
        _warm_if_idle(owner, 's')
        runner._active_work_count = lambda: 0
        runner._draining = True
        _warm_if_idle(owner, 's')
        runner._draining = False
        runner._running = False
        _warm_if_idle(owner, 's')
        runner._running = True
        live.subscribers.clear()
        _warm_if_idle(owner, 's')
        _warm_if_idle(owner, 'gone')


@pytest.mark.asyncio
async def test_runtime_describe_lists_client_env(tmp_path, monkeypatch):
    home = _home(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    try:
        described = await connection.describe(None, {})
        assert 'client_env' in described['session_create']['parameters']
        assert 'append-system-prompt-v1' in described['capabilities']
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)


def test_auto_started_gateway_does_not_inherit_client_behaviour_env(tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime_start
    home = tmp_path / 'home'
    home.mkdir()
    captured = {}

    def popen(command, **kwargs):
        captured.update(kwargs['env'])
        return SimpleNamespace(pid=1, wait=lambda: 0)
    monkeypatch.setattr(gateway_runtime_start.subprocess, 'Popen', popen)
    for name in ('HERMES_EPHEMERAL_SYSTEM_PROMPT', 'HERMES_PREFILL_MESSAGES_FILE', 'HERMES_INFERENCE_PROVIDER',
                 'HERMES_ENABLE_PROJECT_PLUGINS', 'HERMES_TUI_CLIENT_ENV'):
        monkeypatch.setenv(name, 'from-the-first-client')
    monkeypatch.setenv('PATH', '/client/bin:/usr/bin')
    gateway_runtime_start.spawn_unmanaged_gateway(home, deadline=time.monotonic() + 30)
    leaked = sorted(name for name, value in captured.items() if value == 'from-the-first-client')
    assert leaked == []
    assert captured['PATH']  # the daemon still needs a PATH of its own


def test_building_a_client_env_stays_off_the_tool_stack():
    """A chat client builds ``client_env`` before ``session.create``: importing the tool stack for the
    credential-name policy cost every launch ~0.3-0.8 s."""
    import subprocess
    import sys
    from pathlib import Path
    probe = ("import sys, agent.session_client_env as e; e.collect_client_env({'PATH': '/bin', 'X_TOKEN': 'v'}); "
             "print(sorted(m for m in sys.modules if m.startswith(('tools.', 'terminal_backends'))))")
    out = subprocess.run([sys.executable, "-c", probe], cwd=Path(__file__).resolve().parents[2], stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    assert out.stdout.strip() == "[]"
