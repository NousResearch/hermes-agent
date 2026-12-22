"""``session.create`` with a ``--provider <entry>`` pick and no ``-m`` (``hermes -z``, stream-json): the
session runs the entry's own default model, and an exact retry (launch key included, or after the entry's
default changed) returns it (#86978)."""
import pytest
import pytest_asyncio
from persistence_assembly import close_stores_under

CONFIG = ('platform_toolsets: {cli: []}\n'
          'model: {provider: custom, default: model-main, base_url: http://default.invalid/v1}\n'
          'providers:\n'
          '  named-host: {api: http://named.invalid/v1, default_model: model-named}\n'
          '  guest-proxy: {api: http://guest.invalid/v1, default_model: nous/welcome}\n')


@pytest_asyncio.fixture
async def owner(tmp_path, monkeypatch):
    from tests.gateway.test_local_create_env_refs import _owner
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'config.yaml').write_text(CONFIG, encoding='utf-8')
    authority, connection = await _owner(home, monkeypatch)
    try:
        yield home, authority, connection
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_provider_only_create_runs_the_entry_default_and_its_exact_retry_returns_it(owner):
    from gateway.session_local import create_local_session
    from gateway.session_policy import restore_policy
    home, authority, connection = owner

    def create(request_id, **pick):
        params = {'request_id': request_id, 'source': 'cli', 'cwd': str(home), 'toolsets': [], **pick}
        return create_local_session(authority, connection.actor, params)

    def model(ref):
        return restore_policy(authority.persistence.bindings.receipt(ref.session_id).policy).model

    keyed = create('keyed', provider='named-host', api_key='sk-launch')
    assert model(keyed) == 'model-named'
    assert create('keyed', provider='named-host', api_key='sk-launch') == keyed
    # The default is the owner's fill, not the client's request: a retry after the entry's default
    # changed is still the same request, and returns the session as created.
    (home / 'config.yaml').write_text(CONFIG.replace('model-named', 'model-renamed'), encoding='utf-8')
    assert create('keyed', provider='named-host', api_key='sk-launch') == keyed
    assert model(keyed) == 'model-named'
    assert model(create('plain', provider='named-host')) == 'model-renamed'
    assert model(create('unpicked')) == 'model-main'


@pytest.mark.asyncio
async def test_entry_default_named_like_the_trial_model_is_not_an_adopted_trial(owner):
    """An entry whose default is the welcome trial's model id runs that entry: only the profile fallback to
    the trial follows the profile, or the first turn would leave the picked entry for the profile route."""
    from gateway.session_local import create_local_session
    from gateway.session_policy import restore_policy
    home, authority, connection = owner
    ref = create_local_session(authority, connection.actor, {'request_id': 'guest', 'source': 'cli',
                                                             'cwd': str(home), 'toolsets': [], 'provider': 'guest-proxy'})
    policy = restore_policy(authority.persistence.bindings.receipt(ref.session_id).policy)
    assert (policy.model, policy.follows_profile) == ('nous/welcome', False)


@pytest.mark.asyncio
async def test_local_create_nous_stores_canonical_claude_model_and_replays_request(owner):
    from gateway.session_local import create_local_session
    from gateway.session_policy import restore_policy

    home, authority, connection = owner
    params = {
        'request_id': 'nous-pick', 'source': 'gui', 'cwd': str(home), 'toolsets': [],
        'provider': 'nous', 'model': 'anthropic/claude-opus-5-5',
    }
    ref = create_local_session(authority, connection.actor, params)
    policy = restore_policy(authority.persistence.bindings.receipt(ref.session_id).policy)

    assert (policy.model, policy.provider) == ('anthropic/claude-opus-5.5', 'nous')
    assert create_local_session(authority, connection.actor, params) == ref
