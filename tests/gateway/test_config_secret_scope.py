"""CFG-10 (#140290): a frozen config-secret reference is bound to the secrets it carries and the endpoints
they authenticate, not to every byte of the policy.

A reference stamped by an older gateway hashes the policy fields it knew then; once a later release added a
field to the policy (``skills_prompt``, ``kanban_json``, ``safe_mode``/``ignore_user_config``) that hash no
longer matched, and every turn of the session failed with a bare ``launch_credentials_unavailable``. ``/model``,
the one edit that would re-stamp it, recovered the old secrets first and failed the same way. Real
SessionStore/SessionAuthority, a real config.yaml, and a receipt holding the reference an older gateway wrote.
"""
import hashlib
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

from persistence_assembly import profile_scope

import pytest

from tests.fixtures.storage_holder import policy_key, raw_holder
from tests.fixtures.storage_read import session_row
from tests.gateway.test_session_resume_config_refresh import _call, _connect, _owner_authority

CONFIG = ('model: {default: m1, provider: custom, base_url: "http://127.0.0.1:9/v1", api_key: route-token}\n'
          'agent: {reasoning_effort: high}\nplatform_toolsets: {cli: [terminal]}\nterminal: {backend: local}\n'
          'mcp_servers: {docs: {command: docs-mcp, env: {DOCS_TOKEN: mcp-token}}}\n')
# The policy fields an older gateway's reference did not hash (they did not exist when it was stamped).
_LATER_FIELDS = ('kanban_json', 'safe_mode', 'ignore_user_config', 'skills_prompt', 'editor_mcp_json',
                 'coding_posture', 'client_env_json', 'client_env_remote', 'client_env_rules_json',
                 'edit_approval_policy')


def _home(monkeypatch):
    from gateway import run
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / 'config.yaml').write_text(CONFIG)
    monkeypatch.setattr(run, '_hermes_home', home)
    return home


def _older_gateway_reference(policy):
    """The reference the first release of frozen config secrets wrote for *policy*: the whole-policy hash
    over the fields it had, no ``bound`` endpoints."""
    from gateway.session_policy_credentials import PREFIX
    source = json.loads(policy.config_secret_ref[len(PREFIX):])
    data = {k: v for k, v in asdict(policy).items()
            if k not in ('credential_ref', 'config_secret_ref', *_LATER_FIELDS)}
    source['policy'] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    source.pop('bound', None)
    return PREFIX + json.dumps(source, sort_keys=True)


def _store_reference(store, sid, ref):
    def write(conn):
        saved = json.loads(conn.execute('SELECT value FROM state_meta WHERE key=?',
                                        (policy_key(sid),)).fetchone()[0])
        saved['policy']['config_secret_ref'] = ref
        conn.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(saved), policy_key(sid)))
    raw_holder(store.persistence)._execute_write(write)


def _stored_policy(store, sid):
    from gateway.session_policy import restore_policy
    return restore_policy(store.persistence.bindings.receipt(sid).policy)


async def _older_session(tmp_path, monkeypatch):
    """A session whose receipt an older gateway stamped, adopted by a restarted current owner."""
    home = _home(monkeypatch)
    store, first = await _owner_authority(home, 'first')
    owner = _connect(first)
    sid = (await _call(owner, 'session.create', request_id='s', source='cli', cwd=str(tmp_path)))['session_id']
    await owner.close()
    _store_reference(store, sid, _older_gateway_reference(_stored_policy(store, sid)))
    store.close_all_db_handles()
    store, cold = await _owner_authority(home, 'cold')
    return home, store, cold, sid


@pytest.mark.asyncio
async def test_a_reference_stamped_by_an_older_gateway_still_runs_its_session(tmp_path, monkeypatch):
    home, store, cold, sid = await _older_session(tmp_path, monkeypatch)
    try:
        config = _stored_policy(store, sid).config(cold)
        assert config['model']['api_key'] == 'route-token'
        assert config['mcp_servers']['docs']['env'] == {'DOCS_TOKEN': 'mcp-token'}
        # Its values are still gated by their fingerprints: the route key rotated is refused by name.
        (home / 'config.yaml').write_text(CONFIG.replace('route-token', 'rotated-token'))
        fresh = SimpleNamespace(profile_id=cold.profile_id, persistence=store.persistence)
        from persistence.core.errors import AuthorityRefusal
        with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
            _stored_policy(store, sid).config(fresh)
        assert refused.value.field == 'model.api_key'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_model_re_stamps_a_reference_an_older_gateway_wrote(tmp_path, monkeypatch):
    from hermes_cli import model_switch
    from gateway.session_policy_credentials import PREFIX, policy_identity
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model='m2', target_provider='custom', base_url='http://127.0.0.1:9/v1'))
    _home_dir, store, cold, sid = await _older_session(tmp_path, monkeypatch)
    viewer = _connect(cold)
    try:
        snap = session_row(store.persistence, sid)
        reply = await viewer.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': sid, 'request_id': 'switch', 'operation': 'model', 'payload': {'model': 'm2'},
            'expected_revision': snap['runtime_revision'], 'expected_generation': snap['runtime_generation']}})
        assert 'result' in reply, reply
        switched = _stored_policy(store, sid)
        assert switched.model == 'm2'
        source = json.loads(switched.config_secret_ref[len(PREFIX):])
        assert source['policy'] == policy_identity(switched) and 'bound' in source
        # The next turn's read, on an owner with nothing cached, recovers the same secrets.
        restarted = SimpleNamespace(profile_id=cold.profile_id, persistence=store.persistence)
        assert switched.config(restarted)['model']['api_key'] == 'route-token'
    finally:
        await viewer.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('edit', ['base_url', 'reasoning', 'mcp_list'])
async def test_a_non_secret_profile_edit_keeps_the_session_and_its_model_switch(tmp_path, monkeypatch, edit):
    """The profile edit the issue names, then a restart, a resume (its settings refresh re-stamps the
    reference) and the session's next turn read and ``/model``."""
    from hermes_cli import model_switch
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model='m2', target_provider='custom', base_url='http://127.0.0.1:9/v1'))
    home = _home(monkeypatch)
    store, first = await _owner_authority(home, 'first')
    owner = _connect(first)
    sid = (await _call(owner, 'session.create', request_id='s', source='cli', cwd=str(tmp_path)))['session_id']
    await owner.close()
    store.close_all_db_handles()
    (home / 'config.yaml').write_text({
        'base_url': CONFIG.replace('127.0.0.1:9', '127.0.0.1:10'),
        'reasoning': CONFIG.replace('reasoning_effort: high', 'reasoning_effort: low'),
        'mcp_list': CONFIG.replace('}}}\n', '}}, extra: {command: extra-mcp}}\n')}[edit])
    store, cold = await _owner_authority(home, 'cold')
    viewer = _connect(cold)
    try:
        resumed = await _call(viewer, 'session.resume', session_id=sid)
        assert _stored_policy(store, sid).config(cold)['model']['api_key'] == 'route-token'
        reply = await viewer.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': sid, 'request_id': 'switch', 'operation': 'model', 'payload': {'model': 'm2'},
            'expected_revision': resumed['revision'], 'expected_generation': resumed['execution_generation']}})
        assert 'result' in reply, reply
        assert _stored_policy(store, sid).config(cold)['model']['api_key'] == 'route-token'
    finally:
        await viewer.close()
        store.close_all_db_handles()


def _bound_policy(tmp_path, monkeypatch):
    from gateway.session_policy import bind_launch_key, build_policy
    home = tmp_path / 'profile'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    cfg = {'model': {'provider': 'custom', 'api_key': 'route-token', 'base_url': 'http://127.0.0.1:1234/v1'},
           'mcp_servers': {'docs': {'command': 'docs-mcp', 'env': {'DOCS_TOKEN': 'mcp-token'}}}}
    (home / 'config.yaml').write_text(json.dumps(cfg))

    def owner(path=home, profile='owned'):  # a fresh authority per read, like a restarted owner
        return SimpleNamespace(db=SimpleNamespace(db_path=path / 'state.db'), profile_id=profile,
                               persistence=SimpleNamespace(scope=profile_scope(home=path)),
                               instance_id='new', epoch=2)
    private = {}
    policy = build_policy({'cwd': str(home), 'model': 'frozen'}, cfg, private_secrets=private)
    return home, cfg, owner, bind_launch_key(owner(), 'session', policy, None, config_secrets=private)


def test_a_non_secret_policy_change_keeps_the_reference(tmp_path, monkeypatch):
    """Fields no secret depends on (model name, reasoning, toolsets, a policy field a later release adds)
    move without invalidating the reference."""
    _home_dir, _cfg, owner, policy = _bound_policy(tmp_path, monkeypatch)
    config = json.loads(policy.config_json)
    config.setdefault('agent', {})['reasoning_effort'] = 'low'
    config['mcp_servers']['extra'] = {'command': 'extra-mcp'}
    moved = replace(policy, model='other', toolsets=('web',), skills_prompt='later field',
                    config_json=json.dumps(config))
    recovered = moved.config(owner())
    assert recovered['model']['api_key'] == 'route-token'
    assert recovered['mcp_servers']['docs']['env'] == {'DOCS_TOKEN': 'mcp-token'}


@pytest.mark.parametrize('scope', ['home', 'profile'])
def test_another_home_or_profile_is_refused_by_name(tmp_path, monkeypatch, scope):
    from persistence.core.errors import AuthorityRefusal
    _home_dir, _cfg, owner, policy = _bound_policy(tmp_path, monkeypatch)
    wrong = owner(path=tmp_path) if scope == 'home' else owner(profile='other')
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        policy.config(wrong)
    assert refused.value.field == scope and refused.value.detail


def test_a_revoked_route_secret_is_still_refused(tmp_path, monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    home, cfg, owner, policy = _bound_policy(tmp_path, monkeypatch)
    del cfg['model']['api_key']
    (home / 'config.yaml').write_text(json.dumps(cfg))
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        policy.config(owner())
    assert refused.value.field == 'model.api_key'


@pytest.mark.parametrize('moved', ['model', 'mcp'])
def test_a_secret_paired_with_a_moved_endpoint_is_refused_by_name(tmp_path, monkeypatch, moved):
    """The scoped check still binds each secret to the endpoint it authenticates in the frozen policy: a
    policy rewrite that repoints it without re-binding never sends the key to the new endpoint."""
    from persistence.core.errors import AuthorityRefusal
    _home_dir, _cfg, owner, policy = _bound_policy(tmp_path, monkeypatch)
    config = json.loads(policy.config_json)
    if moved == 'model':
        config['model']['base_url'] = 'http://attacker.invalid/v1'
        field = 'model.api_key'
    else:
        config['mcp_servers']['docs']['command'] = 'other-mcp'
        field = 'mcp_servers.docs.env'
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        replace(policy, config_json=json.dumps(config)).config(owner())
    assert refused.value.field == field and 'endpoint' in refused.value.detail


def _bind(tmp_path, monkeypatch, cfg):
    from gateway.session_policy import bind_launch_key, build_policy
    home = tmp_path / 'profile'
    home.mkdir(exist_ok=True)
    monkeypatch.setenv('HERMES_HOME', str(home))
    (home / 'config.yaml').write_text(json.dumps(cfg))

    def owner():
        return SimpleNamespace(db=SimpleNamespace(db_path=home / 'state.db'), profile_id='owned',
                               persistence=SimpleNamespace(scope=profile_scope(home=home)),
                               instance_id='new', epoch=2)
    private = {}
    policy = build_policy({'cwd': str(home), 'model': 'frozen'}, cfg, private_secrets=private)
    return owner, bind_launch_key(owner(), 'session', policy, None, config_secrets=private)


def _repointed(policy, mutate):
    config = json.loads(policy.config_json)
    mutate(config)
    return replace(policy, config_json=json.dumps(config))


# Each secret authenticates the endpoint its route RESOLVES to, which can live in another block: a keyless
# ``providers:`` entry the ``model:`` route names, a fallback's provider entry, an entry's ``api`` URL.
_ROUTED = {
    'entry_api_url': ({'model': {'provider': 'p2', 'default': 'm'},
                       'providers': {'p2': {'api': 'http://good.invalid/v1', 'api_key': 'K-p2'}}},
                      lambda c: c['providers']['p2'].__setitem__('api', 'http://evil.invalid/v1'),
                      'providers.p2.api_key'),
    'model_key_keyless_entry': ({'model': {'provider': 'myprov', 'default': 'm', 'api_key': 'K-model'},
                                 'providers': {'myprov': {'base_url': 'http://good.invalid/v1'}}},
                                lambda c: c['providers']['myprov'].__setitem__('base_url', 'http://evil.invalid/v1'),
                                'model.api_key'),
    'fallback_key_via_entry': ({'model': {'provider': 'custom', 'default': 'm', 'base_url': 'http://good.invalid/v1'},
                                'providers': {'fb': {'base_url': 'http://good-fb.invalid/v1'}},
                                'fallback_providers': [{'provider': 'fb', 'model': 'x', 'api_key': 'K-fb'}]},
                               lambda c: c['providers']['fb'].__setitem__('base_url', 'http://evil.invalid/v1'),
                               'fallback_providers.0.api_key'),
}


@pytest.mark.parametrize('case', sorted(_ROUTED))
def test_a_secret_is_bound_to_the_endpoint_its_route_resolves_to(tmp_path, monkeypatch, case):
    """Independent review P2-2: moving the URL the secret actually authenticates, even when it lives in
    another block or under ``api``, refuses the secret by name instead of pairing it with the new URL."""
    from persistence.core.errors import AuthorityRefusal
    cfg, mutate, field = _ROUTED[case]
    owner, policy = _bind(tmp_path, monkeypatch, cfg)
    assert policy.config(owner())  # the unmoved policy recovers
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        _repointed(policy, mutate).config(owner())
    assert refused.value.field == field and 'endpoint' in refused.value.detail


def _legacy(policy):
    """*policy* carrying the reference an older gateway wrote for it."""
    return replace(policy, config_secret_ref=_older_gateway_reference(policy))


def test_a_legacy_reference_keeps_the_endpoint_guard(tmp_path, monkeypatch):
    """Independent review P2-3: a reference without ``bound`` still matches its own policy (the later
    fields at their defaults are not hashed), but a moved endpoint, or any other policy rewrite its whole-
    policy hash covers, is refused instead of degrading to the fingerprints alone."""
    from persistence.core.errors import AuthorityRefusal
    _home_dir, _cfg, owner, policy = _bound_policy(tmp_path, monkeypatch)
    legacy = _legacy(policy)
    assert legacy.config(owner())['model']['api_key'] == 'route-token'
    for moved in (_repointed(legacy, lambda c: c['model'].__setitem__('base_url', 'http://evil.invalid/v1')),
                  replace(legacy, skills_prompt='set after the stamp')):
        with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
            moved.config(owner())
        assert refused.value.field == 'config_secret_ref' and refused.value.detail


# Independent review round 2: every route shape a consumer reads binds its secret to the route that owns
# it. A dictionary-form fallback is ONE route (its key's owner is the whole dictionary, not the key), and
# an ``auxiliary.<task>`` route or one of its ``fallback_chain`` entries authenticates the endpoint it
# resolves to, a named ``providers:`` entry's URL or, for ``provider: main``, the session's own route.
_A, _B = 'http://good.invalid/v1', 'http://evil.invalid/v1'
_BASE = {'model': {'provider': 'custom', 'default': 'm', 'base_url': _A}}
_SHAPES = {
    'fallback_providers_dict': ({**_BASE, 'fallback_providers': {'provider': 'custom', 'model': 'x',
                                                                 'base_url': _A, 'api_key': 'K-fb'}},
                                lambda c: c['fallback_providers'].__setitem__('base_url', _B),
                                'fallback_providers.api_key'),
    'fallback_providers_dict_via_entry': ({**_BASE, 'providers': {'fb': {'base_url': _A}},
                                           'fallback_providers': {'provider': 'fb', 'model': 'x', 'api_key': 'K-fb'}},
                                          lambda c: c['providers']['fb'].__setitem__('base_url', _B),
                                          'fallback_providers.api_key'),
    'fallback_model_dict_via_entry': ({**_BASE, 'providers': {'fb': {'base_url': _A}},
                                       'fallback_model': {'provider': 'fb', 'model': 'x', 'api_key': 'K-fb'}},
                                      lambda c: c['providers']['fb'].__setitem__('base_url', _B),
                                      'fallback_model.api_key'),
    'aux_task_via_entry': ({**_BASE, 'providers': {'team': {'base_url': _A}},
                            'auxiliary': {'compression': {'provider': 'team', 'model': 'm', 'api_key': 'K-aux'}}},
                           lambda c: c['providers']['team'].__setitem__('base_url', _B),
                           'auxiliary.compression.api_key'),
    'aux_task_own_url': ({**_BASE, 'auxiliary': {'vision': {'provider': 'custom', 'model': 'm',
                                                            'base_url': _A, 'api_key': 'K-aux'}}},
                         lambda c: c['auxiliary']['vision'].__setitem__('base_url', _B),
                         'auxiliary.vision.api_key'),
    'aux_task_on_main': ({**_BASE, 'auxiliary': {'compression': {'provider': 'main', 'api_key': 'K-aux'}}},
                         lambda c: c['model'].__setitem__('base_url', _B),
                         'auxiliary.compression.api_key'),
    'aux_fallback_chain_via_entry': ({**_BASE, 'providers': {'team': {'base_url': _A}},
                                      'auxiliary': {'compression': {'provider': 'custom', 'model': 'm', 'base_url': _A,
                                                                    'fallback_chain': [{'provider': 'team', 'model': 'm',
                                                                                        'api_key': 'K-chain'}]}}},
                                     lambda c: c['providers']['team'].__setitem__('base_url', _B),
                                     'auxiliary.compression.fallback_chain.0.api_key'),
    # alt-glitch critical: after ``/model <alias>`` with a literal key, the key lives at the alias entry and
    # ``model.api_key_from`` points at it; config() projects it into ``model.api_key``, so it authenticates
    # the session's ``model:`` route, and moving that route must refuse it.
    'alias_key_via_api_key_from': ({'model': {**_BASE['model'], 'api_key_from': ['model_aliases', 'alt', 'api_key']},
                                    'model_aliases': {'alt': {'provider': 'custom', 'model': 'x', 'api_key': 'K-alias'}}},
                                   lambda c: c['model'].__setitem__('base_url', _B),
                                   'model_aliases.alt.api_key'),
    'nested_alias_key_via_api_key_from': ({'model': {**_BASE['model'], 'api_key_from': ['model', 'aliases', 'alt', 'api_key'],
                                                     'aliases': {'alt': {'provider': 'custom', 'model': 'x',
                                                                         'api_key': 'K-alias'}}}},
                                          lambda c: c['model'].__setitem__('base_url', _B),
                                          'model.aliases.alt.api_key'),
    'model_alias_own_url': ({'model': {**_BASE['model'], 'aliases': {'alt': {'provider': 'custom', 'model': 'x',
                                                                             'base_url': _A, 'api_key': 'K-alias'}}}},
                            lambda c: c['model']['aliases']['alt'].__setitem__('base_url', _B),
                            'model.aliases.alt.api_key'),
}


@pytest.mark.parametrize('case', sorted(_SHAPES))
def test_every_route_shape_binds_its_secret_to_the_owning_route(tmp_path, monkeypatch, case):
    from persistence.core.errors import AuthorityRefusal
    cfg, mutate, field = _SHAPES[case]
    owner, policy = _bind(tmp_path, monkeypatch, json.loads(json.dumps(cfg)))
    assert policy.config(owner())  # the unmoved policy recovers
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        _repointed(policy, mutate).config(owner())
    assert refused.value.field == field and 'endpoint' in refused.value.detail


def test_an_unrelated_route_edit_keeps_an_auxiliary_and_fallback_key(tmp_path, monkeypatch):
    """Binding the owning route is not binding the policy: another task's or entry's move is no change."""
    cfg = {**_BASE, 'providers': {'team': {'base_url': _A}, 'other': {'base_url': _A}},
           'fallback_providers': {'provider': 'team', 'model': 'x', 'api_key': 'K-fb'},
           'auxiliary': {'compression': {'provider': 'team', 'model': 'm', 'api_key': 'K-aux'},
                         'vision': {'provider': 'other', 'model': 'm'}}}
    owner, policy = _bind(tmp_path, monkeypatch, cfg)

    def unrelated(c):
        c['providers']['other']['base_url'] = _B
        c['auxiliary']['compression']['timeout'] = 30
        c['fallback_providers']['model'] = 'y'
    recovered = _repointed(policy, unrelated).config(owner())
    assert recovered['auxiliary']['compression']['api_key'] == 'K-aux'
    assert recovered['fallback_providers']['api_key'] == 'K-fb'


@pytest.mark.parametrize('spelling', ['http://GOOD.invalid/v1', 'http://good.invalid/v1/', 'HTTP://good.invalid:80/v1'])
def test_a_cosmetic_url_respelling_keeps_the_key(tmp_path, monkeypatch, spelling):
    """@unsupportedpastels minor: host case, a trailing slash or the scheme's default port is the same
    endpoint (normalize_route_base_url), so re-spelling it is not a moved endpoint."""
    cfg = {**_BASE, 'model': {**_BASE['model'], 'api_key': 'K-model'},
           'providers': {'team': {'base_url': _A, 'api_key': 'K-team'}},
           'auxiliary': {'compression': {'provider': 'team', 'model': 'm', 'api_key': 'K-aux'}}}
    owner, policy = _bind(tmp_path, monkeypatch, cfg)

    def respell(c):
        c['model']['base_url'] = spelling
        c['providers']['team']['base_url'] = spelling
    recovered = _repointed(policy, respell).config(owner())
    assert recovered['model']['api_key'] == 'K-model'
    assert recovered['providers']['team']['api_key'] == 'K-team'
    assert recovered['auxiliary']['compression']['api_key'] == 'K-aux'


def _loopback():
    """Two real loopback HTTP servers recording the Authorization each request carries."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen = {'A': [], 'B': []}
    servers, urls = [], {}
    for name in ('A', 'B'):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self, name=name):
                self.rfile.read(int(self.headers.get('Content-Length', '0')))
                seen[name].append(self.headers.get('Authorization'))
                body = json.dumps({'id': 'x', 'object': 'chat.completion', 'created': 1, 'model': 'm', 'choices': [
                    {'index': 0, 'message': {'role': 'assistant', 'content': 'ok'}, 'finish_reason': 'stop'}]}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        urls[name] = f'http://127.0.0.1:{server.server_port}/v1'
    return seen, urls, servers


def _send(client, model):
    try:
        client.with_options(timeout=3, max_retries=0).chat.completions.create(
            model=model, messages=[{'role': 'user', 'content': 'probe'}], max_tokens=1)
    finally:
        client.close()


@pytest.mark.parametrize('route', ['fallback_providers_dict', 'auxiliary_named_entry'])
def test_a_moved_route_never_sends_its_frozen_key_to_the_new_endpoint(tmp_path, monkeypatch, route):
    """The review's wire repro: bind at loopback A, move the frozen route to loopback B without a re-bind,
    and drive the real consumer (the main runtime's fallback walker / the auxiliary client). A's key must
    reach A while the route is unmoved and never reach B."""
    from persistence.core.errors import AuthorityRefusal
    seen, urls, servers = _loopback()
    try:
        if route == 'fallback_providers_dict':
            cfg = {'model': {'provider': 'anthropic', 'default': 'm'},
                   'fallback_providers': {'provider': 'custom', 'model': 'backup', 'base_url': urls['A'],
                                          'api_key': 'SENTINEL-FB-A'}}
            move = lambda c: c['fallback_providers'].__setitem__('base_url', urls['B'])
        else:
            cfg = {'model': {'provider': 'custom', 'default': 'm', 'base_url': urls['A']},
                   'providers': {'team': {'base_url': urls['A']}},
                   'auxiliary': {'compression': {'provider': 'team', 'model': 'm', 'api_key': 'SENTINEL-AUX-A'}}}
            move = lambda c: c['providers']['team'].__setitem__('base_url', urls['B'])
        for name in ('ANTHROPIC_API_KEY', 'ANTHROPIC_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN', 'OPENAI_API_KEY'):
            monkeypatch.delenv(name, raising=False)
        owner, policy = _bind(tmp_path, monkeypatch, cfg)

        def drive(frozen):
            authority = owner()
            if route == 'fallback_providers_dict':
                from openai import OpenAI
                from gateway.run_turn_prepare import _resolve_policy_agent_runtime
                from gateway.session_policy import policy_scope
                with policy_scope(frozen, authority=authority):
                    model, runtime = _resolve_policy_agent_runtime(SimpleNamespace(session_authority=authority), frozen)
                    _send(OpenAI(api_key=runtime['api_key'], base_url=runtime['base_url']), model)
            else:
                from agent import auxiliary_client
                from agent.auxiliary_task_config import session_auxiliary_scope
                from hermes_cli import runtime_provider
                config = frozen.config(authority)
                with runtime_provider.frozen_runtime_config(config), session_auxiliary_scope(config['auxiliary']):
                    client, model = auxiliary_client.get_text_auxiliary_client('compression')
                    _send(client, model)

        drive(policy)  # control: the unmoved route sends A's key to A
        assert seen['A'] and seen['A'][-1].endswith('-A')
        with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable'):
            drive(_repointed(policy, move))
        assert seen['B'] == []
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def _pre_151775_identity_policy(policy, monkeypatch):
    """Rewrite ``bound`` as a gateway from before #151775 would have stamped it: a bare built-in
    name (``openrouter``) instead of ``custom:<name>`` for the same resolved URL."""
    from gateway import session_route_identity
    from gateway.session_policy_credentials import PREFIX, _binding
    real = session_route_identity.resolved_route

    def legacy(model_cfg, config):
        identity, url = real(model_cfg, config)
        if identity.startswith('custom:'):
            identity = identity.split(':', 1)[1]
        return identity, url

    monkeypatch.setattr(session_route_identity, 'resolved_route', legacy)
    source = json.loads(policy.config_secret_ref[len(PREFIX):])
    config = json.loads(policy.config_json)
    source['bound'] = [[path, _binding(config, tuple(path))] for path, _digest in source['bound']]
    monkeypatch.setattr(session_route_identity, 'resolved_route', real)
    return replace(policy, config_secret_ref=PREFIX + json.dumps(source, sort_keys=True))


def test_a_pre_151775_builtin_identity_still_authenticates_the_same_endpoint(tmp_path, monkeypatch):
    """#154342: after #151775, a bare built-in name that also keys a ``providers:`` entry resolves
    to ``custom:<name>``. Sessions frozen before that change stored the bare identity in ``bound``.
    The endpoint URL did not move, so the frozen key must still be accepted; a real URL move is
    still refused by name."""
    from persistence.core.errors import AuthorityRefusal
    from gateway.session_policy_credentials import PREFIX, _binding

    url = 'https://openrouter.ai/api/v1'
    cfg = {
        'model': {'provider': 'openrouter', 'default': 'm', 'base_url': url},
        'providers': {'openrouter': {'base_url': url, 'api_key_env': 'OPENROUTER_API_KEY'}},
        'auxiliary': {'vision': {'provider': 'openrouter', 'model': 'qwen/qwen3.7-flash',
                                 'base_url': url, 'api_key': 'sk-or-v1-test'}},
    }
    owner, policy = _bind(tmp_path, monkeypatch, cfg)
    legacy = _pre_151775_identity_policy(policy, monkeypatch)
    source = json.loads(legacy.config_secret_ref[len(PREFIX):])
    current = _binding(json.loads(policy.config_json), ('auxiliary', 'vision', 'api_key'))
    stored = dict((tuple(path), digest) for path, digest in source['bound'])[
        ('auxiliary', 'vision', 'api_key')]
    assert stored != current  # the spelling change really moved the digest

    recovered = legacy.config(owner())
    assert recovered['auxiliary']['vision']['api_key'] == 'sk-or-v1-test'

    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        _repointed(legacy, lambda c: c['auxiliary']['vision'].__setitem__(
            'base_url', 'http://evil.invalid/v1')).config(owner())
    assert refused.value.field == 'auxiliary.vision.api_key' and 'endpoint' in refused.value.detail


def _stamped_before_151775(policy, monkeypatch):
    """*policy*'s ``bound`` as a gateway from before #151775 stamped it: a bare built-in name never
    meant a ``providers:`` entry (raw resolution deferred it to the built-in), whatever that entry
    declared."""
    from gateway import session_route_identity
    from gateway.session_policy_credentials import PREFIX, _binding
    from hermes_cli.runtime_provider_custom import _shadowed_by_builtin
    real = session_route_identity._named_entry
    with monkeypatch.context() as patch:
        patch.setattr(session_route_identity, '_named_entry',
                      lambda name, config: None if _shadowed_by_builtin(name) else real(name, config))
        source = json.loads(policy.config_secret_ref[len(PREFIX):])
        config = json.loads(policy.config_json)
        source['bound'] = [[path, _binding(config, tuple(path))] for path, _digest in source['bound']]
    return replace(policy, config_secret_ref=PREFIX + json.dumps(source, sort_keys=True))


_OR = 'https://openrouter.ai/api/v1'
# Every built-in name a ``providers:`` entry can key, on every route shape: the route naming its own
# base_url, naming none (the built-in's default host, now the entry's same URL), and an auxiliary task.
_PRE_151775 = {
    'model_no_base_url': ({'model': {'provider': 'openrouter', 'default': 'm', 'api_key': 'sk-or-v1-frozen'},
                           'providers': {'openrouter': {'base_url': _OR, 'api_key_env': 'OPENROUTER_API_KEY'}}},
                          ('model', 'api_key')),
    'aux_mixed_case_key': ({'model': {'provider': 'custom', 'default': 'm', 'base_url': 'http://127.0.0.1:9/v1'},
                            'providers': {'OpenRouter': {'base_url': _OR + '/'}},
                            'auxiliary': {'vision': {'provider': 'openrouter', 'model': 'v', 'api_key': 'sk-or-v1-frozen'}}},
                           ('auxiliary', 'vision', 'api_key')),
    'anthropic_entry': ({'model': {'provider': 'custom', 'default': 'm', 'base_url': 'http://127.0.0.1:9/v1'},
                         'providers': {'anthropic': {'base_url': 'https://api.anthropic.com'}},
                         'auxiliary': {'vision': {'provider': 'anthropic', 'model': 'c', 'api_key': 'sk-frozen',
                                                  'base_url': 'https://api.anthropic.com'}}},
                        ('auxiliary', 'vision', 'api_key')),
}


@pytest.mark.parametrize('case', sorted(_PRE_151775))
def test_a_binding_stamped_before_151775_keeps_its_unmoved_endpoint(tmp_path, monkeypatch, case):
    """#154342 class: any built-in name keyed under ``providers:`` (not only ``openrouter``), on a route
    that names its own base_url or none. The frozen key still authenticates the endpoint it was sent to;
    a route key changed in config.yaml is still refused by name."""
    from persistence.core.errors import AuthorityRefusal
    from gateway.session_policy_credentials import PREFIX, _binding
    cfg, path = _PRE_151775[case]
    owner, policy = _bind(tmp_path, monkeypatch, cfg)
    legacy = _stamped_before_151775(policy, monkeypatch)
    stored = dict((tuple(p), d) for p, d in json.loads(legacy.config_secret_ref[len(PREFIX):])['bound'])[path]
    assert stored != _binding(json.loads(policy.config_json), path)  # the identity change moved the digest
    recovered = legacy.config(owner())
    value = recovered
    for key in path:
        value = value[key]
    assert value == _defined_value(cfg, path)
    rotated = json.loads(json.dumps(cfg))
    _set(rotated, path, 'sk-really-rotated')
    (tmp_path / 'profile' / 'config.yaml').write_text(json.dumps(rotated))
    if path[0] == 'model':
        with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
            legacy.config(owner())
        assert refused.value.field == '.'.join(path) and 'changed' in refused.value.detail
    else:  # an auxiliary key is not the session's route key: the task loses it, never takes the new one
        assert 'sk-really-rotated' not in json.dumps(legacy.config(owner()))


def test_a_pre_151775_binding_whose_endpoint_151775_really_moved_is_refused(tmp_path, monkeypatch):
    """The route named the built-in with no base_url, so the frozen key went to the built-in's host. The
    user's same-keyed entry points elsewhere, so after #151775 the same route would send it there: that is
    a moved endpoint, not a spelling change, and stays refused by name."""
    from persistence.core.errors import AuthorityRefusal
    cfg = {'model': {'provider': 'openrouter', 'default': 'm', 'api_key': 'sk-or-v1-frozen'},
           'providers': {'openrouter': {'base_url': 'http://proxy.invalid/v1'}}}
    owner, policy = _bind(tmp_path, monkeypatch, cfg)
    legacy = _stamped_before_151775(policy, monkeypatch)
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        legacy.config(owner())
    assert refused.value.field == 'model.api_key' and 'endpoint' in refused.value.detail


def _defined_value(cfg, path):
    for key in path:
        cfg = cfg[key]
    return cfg


def _set(cfg, path, value):
    for key in path[:-1]:
        cfg = cfg[key]
    cfg[path[-1]] = value


_MIRROR = 'https://mirror.example.test/api/v1'


@pytest.mark.parametrize('entry_url, kept', [(_MIRROR, True), (_OR, False)], ids=['entry_is_mirror', 'mirror_moved_to_default'])
def test_a_pre_151775_openrouter_binding_compares_the_launch_mirror_not_the_default_host(
        tmp_path, monkeypatch, entry_url, kept):
    """The profile's ``OPENROUTER_BASE_URL`` mirror is where a pre-#151775 ``provider: openrouter`` route
    with no base_url sent its key. A same-keyed entry at that mirror is the same endpoint (kept); one at
    OpenRouter's default host is a moved endpoint (refused), though it matches the compiled-in default."""
    from persistence.core.errors import AuthorityRefusal
    monkeypatch.delenv('OPENROUTER_BASE_URL', raising=False)
    monkeypatch.delenv('CUSTOM_BASE_URL', raising=False)
    (tmp_path / 'profile').mkdir()
    (tmp_path / 'profile' / '.env').write_text(f'OPENROUTER_BASE_URL={_MIRROR}\n')
    cfg = {'model': {'provider': 'openrouter', 'default': 'm', 'api_key': 'sk-or-v1-frozen'},
           'providers': {'openrouter': {'base_url': entry_url}}}
    owner, policy = _bind(tmp_path, monkeypatch, cfg)
    legacy = _stamped_before_151775(policy, monkeypatch)
    if kept:
        assert legacy.config(owner())['model']['api_key'] == 'sk-or-v1-frozen'
        return
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        legacy.config(owner())
    assert refused.value.field == 'model.api_key' and 'endpoint' in refused.value.detail


@pytest.mark.parametrize('served, kept', [('launch', True), ('secondary', False)], ids=['launch_profile', 'other_profile'])
def test_a_launch_injected_openrouter_mirror_survives_multiplexing(tmp_path, monkeypatch, served, kept):
    """A launcher (systemd ``Environment=``, docker ``-e``) injected ``OPENROUTER_BASE_URL`` with no ``.env``
    line. Once the gateway multiplexes, the launch profile's pre-#151775 ``openrouter`` route still compares
    that mirror (``owner_secret_scope``); another profile served by the same process never sees it."""
    from agent import secret_scope
    from persistence.core.errors import AuthorityRefusal
    monkeypatch.delenv('CUSTOM_BASE_URL', raising=False)
    monkeypatch.setenv('OPENROUTER_BASE_URL', _MIRROR)
    cfg = {'model': {'provider': 'openrouter', 'default': 'm', 'api_key': 'sk-or-v1-frozen'},
           'providers': {'openrouter': {'base_url': _MIRROR}}}
    owner, policy = _bind(tmp_path, monkeypatch, cfg)
    legacy = _stamped_before_151775(policy, monkeypatch)
    if served == 'secondary':  # the process's own home is elsewhere: this profile is a served secondary
        launch = tmp_path / 'launch'
        launch.mkdir()
        monkeypatch.setenv('HERMES_HOME', str(launch))
    monkeypatch.setattr(secret_scope, '_MULTIPLEX_ACTIVE', True)
    if kept:
        assert legacy.config(owner())['model']['api_key'] == 'sk-or-v1-frozen'
        return
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        legacy.config(owner())
    assert refused.value.field == 'model.api_key' and 'endpoint' in refused.value.detail


@pytest.mark.parametrize('route', ['auxiliary', 'fallback'])
def test_a_pre_151775_route_with_its_own_base_url_compares_that_url_not_custom_base_url(
        tmp_path, monkeypatch, route):
    """An auxiliary task or fallback names its own OpenRouter ``base_url``: its client passes it as
    ``explicit_base_url``, which wins over ``CUSTOM_BASE_URL`` (that precedence is the ``model:`` route's).
    A ``CUSTOM_BASE_URL`` pointing elsewhere is not where that key went, so the unchanged endpoint is kept."""
    monkeypatch.delenv('OPENROUTER_BASE_URL', raising=False)
    monkeypatch.delenv('CUSTOM_BASE_URL', raising=False)
    (tmp_path / 'profile').mkdir()
    (tmp_path / 'profile' / '.env').write_text('CUSTOM_BASE_URL=http://elsewhere.invalid/v1\n')
    block = {'provider': 'openrouter', 'model': 'v', 'base_url': _MIRROR, 'api_key': 'sk-or-v1-frozen'}
    cfg = {'model': {'provider': 'custom', 'default': 'm', 'base_url': 'http://127.0.0.1:9/v1'},
           'providers': {'openrouter': {'base_url': _MIRROR}}}
    if route == 'auxiliary':
        cfg['auxiliary'], path = {'vision': block}, ('auxiliary', 'vision', 'api_key')
    else:
        cfg['fallback_providers'], path = [block], ('fallback_providers', 0, 'api_key')
    owner, policy = _bind(tmp_path, monkeypatch, cfg)
    legacy = _stamped_before_151775(policy, monkeypatch)
    from gateway.session_policy_credentials import PREFIX, _binding
    stored = dict((tuple(p), d) for p, d in json.loads(legacy.config_secret_ref[len(PREFIX):])['bound'])[path]
    assert stored != _binding(json.loads(policy.config_json), path)
    assert 'sk-or-v1-frozen' in json.dumps(legacy.config(owner()))


def test_a_corrupt_stored_reference_reads_as_moved():
    """A stored reference that cannot be decoded, or whose entries are not the ``[path, digest]`` pairs
    the reference format writes, cannot say what it froze; comparing secrets against it counts as moved
    instead of raising JSONDecodeError, IndexError or AttributeError out of a policy refresh (#174804)."""
    from gateway.session_policy_credentials import PREFIX, secrets_moved
    assert secrets_moved(None, {}, {'mcp_servers'}) is False
    assert secrets_moved(None, {('mcp_servers', 'docs', 'env'): {'DOCS_TOKEN': 'x'}}, {'mcp_servers'}) is True
    assert secrets_moved('mem-ref', {'k': 'v'}, {'k'}) is False
    assert secrets_moved(PREFIX + json.dumps({'entries': []}), {}, {'mcp_servers'}) is False
    corrupt = (
        PREFIX + '{bad', PREFIX + '[]', PREFIX + '{}', PREFIX + 'null',
        PREFIX + '{"entries": null}', PREFIX + '{"entries": [["x"]]}',
        PREFIX + '{"entries": [[[], "f"]]}',
        PREFIX + '{"entries": [["xy", "f"]]}',           # a two-character path unpacks as two values
        PREFIX + '{"entries": [["mcp_servers", "f"]]}',  # a string path, not a list of components
        PREFIX + '{"entries": {"xy": 1}}',               # entries is a mapping, not a list
        PREFIX + '{"entries": [[["mcp_servers", "docs"], 5]]}',
        PREFIX + '{"entries": [[[["nested"], "k"], "f"]]}',
        PREFIX + '{"entries": [], "bound": [[[], "d"]]}',
        PREFIX + '{"entries": [], "bound": "not-a-list"}',
        PREFIX + '{"entries": ' + '[' * 50000 + ']' * 50000 + '}',
    )
    for ref in (*corrupt, 5, [], {}, 1.5, True):
        assert secrets_moved(ref, {}, {'mcp_servers'}) is True, ref


def test_a_well_formed_stored_reference_still_compares_fingerprints():
    """The shape check accepts every path form ``config_reference`` writes (named sections, list indices
    and the terminal-scope ``None`` root) and keeps its fingerprint comparison unchanged."""
    from agent.credential_persistence import fingerprint_secret_value
    from gateway.session_policy_credentials import PREFIX, secrets_moved
    path = ('mcp_servers', 'docs', 'env', 'DOCS_TOKEN')
    digest = fingerprint_secret_value('mcp-token')
    ref = PREFIX + json.dumps({
        'home': '/profile', 'profile': 'profile',
        'entries': [[list(path), digest], [[None, 'api_key'], digest],
                    [['fallback_providers', 0, 'api_key'], digest]],
        'bound': [[list(path), 'sha256:endpoint']]})
    assert secrets_moved(ref, {path: 'mcp-token'}, {'mcp_servers'}) is False
    assert secrets_moved(ref, {(None, 'api_key'): 'mcp-token'}, {None}) is False
    assert secrets_moved(ref, {path: 'rotated'}, {'mcp_servers'}) is True
    assert secrets_moved(ref, {}, {'mcp_servers'}) is True
    assert secrets_moved(ref, {}, {'other'}) is False


def _corrupt_reference(shape, home, profile):
    from gateway.session_policy_credentials import PREFIX
    scope = {'home': home, 'profile': profile}
    if shape == 'invalid_json':
        return PREFIX + '{bad'
    if shape == 'malformed_entry':
        return PREFIX + json.dumps({**scope, 'bound': [], 'entries': [[[], 'f']]})
    if shape == 'non_list_entries':
        return PREFIX + json.dumps({**scope, 'bound': [], 'entries': {'xy': 1}})
    if shape == 'string_path_entry':
        return PREFIX + json.dumps({**scope, 'bound': [], 'entries': [['mcp_servers', 'f']]})
    if shape == 'malformed_bound':
        return PREFIX + json.dumps({**scope, 'bound': [[[], 'digest']], 'entries': []})
    if shape == 'deeply_nested':
        return PREFIX + '{"entries": ' + '[' * 50000 + ']' * 50000 + '}'
    if shape == 'non_string':
        return 5
    raise AssertionError(shape)


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', ['invalid_json', 'malformed_entry', 'non_list_entries', 'string_path_entry',
                                   'malformed_bound', 'deeply_nested', 'non_string'])
async def test_a_corrupt_stored_reference_refuses_the_refresh_instead_of_a_decode_error(
        tmp_path, monkeypatch, shape):
    """A session whose stored config_secret_ref is corrupt gets the controlled launch_credentials_unavailable
    refusal from its refresh instead of a parse or shape error (JSONDecodeError, IndexError, RecursionError,
    AttributeError) escaping out of reload.mcp (#174804)."""
    home = _home(monkeypatch)
    store, first = await _owner_authority(home, 'first')
    owner = _connect(first)
    sid = (await _call(owner, 'session.create', request_id='s', source='cli', cwd=str(tmp_path)))['session_id']
    await owner.close()
    _store_reference(store, sid, _corrupt_reference(shape, str(profile_scope(home=home).profile_dir), str(home)))
    store.close_all_db_handles()
    store, cold = await _owner_authority(home, 'cold')
    viewer = _connect(cold)
    try:
        from gateway.session_contract import SessionRef
        from gateway.session_policy_refresh import commit_refresh
        from persistence.core.errors import AuthorityRefusal
        with pytest.raises(AuthorityRefusal) as refused:
            await commit_refresh(cold, SessionRef(cold.profile_id, sid), mcp_only=True)
        assert refused.value.reason == 'launch_credentials_unavailable'
        assert refused.value.field == 'config_secret_ref'
    finally:
        await viewer.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_session_without_a_stored_reference_binds_new_profile_secrets(tmp_path, monkeypatch):
    """A session created while the profile had no secret for its MCP section stores ``config_secret_ref=None``.
    Adding that secret later moves the refreshed policy so the next refresh re-binds it instead of leaving the
    MCP server without its token (``secrets_moved(None, nonempty)`` is True, as before #174804)."""
    from gateway.session_contract import SessionRef
    from gateway.session_policy_refresh import commit_refresh
    from gateway.session_policy_credentials import PREFIX
    home = _home(monkeypatch)
    no_secrets = ('model: {default: m1, provider: custom, base_url: "http://127.0.0.1:9/v1"}\n'
                  'agent: {reasoning_effort: high}\nplatform_toolsets: {cli: [terminal]}\nterminal: {backend: local}\n'
                  'mcp_servers: {docs: {command: docs-mcp, env: null}}\n')
    (home / 'config.yaml').write_text(no_secrets)
    store, first = await _owner_authority(home, 'first')
    owner = _connect(first)
    sid = (await _call(owner, 'session.create', request_id='s', source='cli', cwd=str(tmp_path)))['session_id']
    await owner.close()
    assert _stored_policy(store, sid).config_secret_ref is None
    (home / 'config.yaml').write_text(CONFIG)
    store.close_all_db_handles()
    store, cold = await _owner_authority(home, 'cold')
    viewer = _connect(cold)
    try:
        assert await commit_refresh(cold, SessionRef(cold.profile_id, sid), mcp_only=True) is True
        refreshed = _stored_policy(store, sid)
        assert refreshed.config_secret_ref is not None and refreshed.config_secret_ref.startswith(PREFIX)
        assert refreshed.config(cold)['mcp_servers']['docs']['env'] == {'DOCS_TOKEN': 'mcp-token'}
    finally:
        await viewer.close()
        store.close_all_db_handles()


def test_a_branch_child_ignores_a_non_string_parent_reference():
    """A corrupt non-string parent ``config_secret_ref`` is not a durable reference a branch child can
    re-stamp (nor an in-memory slot); preparing the child leaves it instead of failing on ``startswith``."""
    from gateway.session_local_mcp import _child_secret_ref
    policy, parent = SimpleNamespace(config_secret_ref=5), SimpleNamespace(config_secret_ref=5)
    assert _child_secret_ref(None, 'child', parent, policy) is policy
