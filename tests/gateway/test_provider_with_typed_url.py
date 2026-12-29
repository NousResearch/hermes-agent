"""``--provider X --base-url URL``: X's own key goes to URL, whatever the ``*_BASE_URL`` variables name."""
import json
import time
from types import SimpleNamespace

import pytest
import pytest_asyncio
from persistence_assembly import close_stores_under

TYPED, ROW_B, MIRROR = 'https://typed.invalid/v1', 'https://rowb.invalid/v1', 'https://mirror.invalid/v1'
CN, BACKUP, OR_KEY, OR_ROW_B = 'https://api.minimaxi.com/anthropic', 'https://backup.invalid/v1', 'sk-or-v1-saved', 'sk-or-v1-row-b'
MIRRORS = ('OPENROUTER_BASE_URL', 'OPENAI_BASE_URL', 'CUSTOM_BASE_URL')


def _row(key, url, priority=0, **state):
    return {'id': key, 'label': 'l', 'auth_type': 'api_key', 'priority': priority, 'source': 'manual',
            'access_token': key, 'base_url': url, **state}


POOLS = {'openrouter': [_row(OR_KEY, 'https://openrouter.ai/api/v1'), _row(OR_ROW_B, ROW_B, 1)],
         'gmi': [_row('free-a', MIRROR), _row('spent-b', ROW_B, 1, last_status='exhausted', last_status_at='NOW',
                                              last_error_code=429)]}
SIGN_INS = {'minimax-oauth': {'region': 'cn', 'inference_base_url': CN, 'access_token': 'cn-token', 'refresh_token': 'r',
                              'expires_at': '2099-01-01T00:00:00+00:00'}}


@pytest_asyncio.fixture
async def launch(tmp_path, monkeypatch):
    """``launch(model block, env, params)``: the runtime of the first turn, through the real create and resolve."""
    from gateway.session_local import create_local_session
    from gateway.session_policy import policy_scope, restore_policy, route_launch_key
    from gateway.session_worker_construct import route_runtime
    from tests.gateway.test_local_create_env_refs import _owner
    home = tmp_path / 'home'
    home.mkdir()
    for name in ('OPENROUTER_API_KEY', *MIRRORS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'env-key')
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-proj-openai')
    authority, connection = await _owner(home, monkeypatch)

    def run(model, env, params, *, pools=POOLS, config=None):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        stores = json.dumps({'version': 1, 'credential_pool': pools, 'providers': SIGN_INS})
        (home / 'auth.json').write_text(stores.replace('"NOW"', str(time.time())), encoding='utf-8')
        (home / 'config.yaml').write_text(json.dumps({
            'platform_toolsets': {'cli': []}, 'model': {'default': 'm', **model}, **(config or {})}), encoding='utf-8')
        ref = create_local_session(authority, connection.actor, {
            'request_id': 'r', 'source': 'cli', 'cwd': str(home), 'toolsets': [], 'model': 'm', **params})
        run.sid = ref.session_id
        return first_turn()

    def first_turn(look=lambda runtime: None):
        policy = restore_policy(authority.persistence.bindings.receipt(run.sid).policy)
        with policy_scope(policy, authority=authority):
            frozen, name = policy.effective(authority)
            runtime, _ = route_runtime(policy, frozen, name, route_launch_key(authority, policy, frozen))
            run.seen = look(runtime)
        return runtime
    run.authority, run.connection, run.first_turn = authority, connection, first_turn
    try:
        yield run
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('provider, env, url, typed_key, pools, sent', [
    *[('openrouter', env, TYPED, None, POOLS, (OR_KEY, TYPED)) for env in ({}, *({name: MIRROR} for name in MIRRORS))],
    ('openrouter', {}, ROW_B, None, POOLS, (OR_ROW_B, ROW_B)),  # the key stored for that very address
    ('gmi', {}, ROW_B, None, POOLS, ('fb-key', BACKUP)),  # rate limited there: never the other address's key
    # No key of its own: the fallback, never another vendor's key from the environment.
    *[('openrouter', env, TYPED, None, {}, ('fb-key', BACKUP)) for env in ({}, *({name: MIRROR} for name in MIRRORS))],
    ('minimax-oauth', {}, TYPED, None, {}, ('cn-token', TYPED)), ('minimax-oauth', {}, TYPED, 'typed', {}, ('typed', TYPED)),
    ('deepseek', {'DEEPSEEK_BASE_URL': MIRROR}, TYPED, None, {}, ('env-key', TYPED)),
])
async def test_the_named_providers_own_key_goes_to_the_typed_url(launch, provider, env, url, typed_key, pools, sent):
    runtime = launch({'provider': 'deepseek'}, env, {'provider': provider, 'base_url': url, **({'api_key': typed_key} if typed_key else {})},
                     pools=pools, config={'providers': {'backup': {'base_url': BACKUP, 'api_key': 'fb-key'}},
                                          'fallback_providers': [{'provider': 'backup', 'model': 'm-fb'}]})
    key = runtime['api_key']
    assert (key() if callable(key) else key, runtime['base_url']) == sent


@pytest.mark.asyncio
@pytest.mark.parametrize('named, adopted', [({'provider': 'deepseek'}, False), ({}, True)])
async def test_an_address_in_env_does_not_replace_the_typed_one_at_the_next_turn(launch, named, adopted):
    """The official address typed with ``--provider`` while ``.env`` names another. Without it, as before."""
    from agent.client_lifecycle import ClientLifecycleMixin
    official = 'https://api.deepseek.com/v1'
    launch({'provider': 'deepseek'}, {'DEEPSEEK_BASE_URL': MIRROR}, {**named, 'base_url': official})
    launch.first_turn(lambda runtime: ClientLifecycleMixin._should_adopt_env_credentials(
        SimpleNamespace(api_key='env-key', base_url=official), 'env-key', MIRROR, official))
    assert launch.seen is adopted
