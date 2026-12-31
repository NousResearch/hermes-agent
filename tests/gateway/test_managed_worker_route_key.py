"""A managed worker without a launch key (every Kanban run) resolves its route's credential the
way the in-process runner does (``_resolve_policy_agent_runtime``), so an ``anthropic_messages``
provider other than Anthropic gets its own key instead of ``Bearer `` (#139155). The key comes from
the worker's own profile home, never the default one, and a bound launch key still wins."""
import json
import secrets
import threading
from types import SimpleNamespace

import pytest

from tests.gateway.test_managed_turn_contract import assignment

BASE_URL = 'https://api.minimax.io/anthropic'
KEY_ENV = 'KB5_MINIMAX_TEST_KEY'


def _minimax_frame(tmp_path, monkeypatch, api_key=None):
    frame, _ = assignment(tmp_path, monkeypatch)
    config = json.loads(frame['policy']['config_json'])
    config['model'] = {'default': 'MiniMax-M2.7', 'provider': 'custom:minimax', 'base_url': BASE_URL,
                       'api_mode': 'anthropic_messages'}
    config['custom_providers'] = [{'name': 'minimax', 'base_url': BASE_URL, 'key_env': KEY_ENV,
                                   'api_mode': 'anthropic_messages'}]
    request = {k: v for k, v in json.loads(frame['policy']['request_json']).items() if k not in ('provider', 'base_url')}
    policy = {**frame['policy'], 'model': 'MiniMax-M2.7', 'config_json': json.dumps(config),
              'request_json': json.dumps(request)}
    return {**frame, 'policy': policy, 'api_key': api_key}


def _execute(frame, monkeypatch, base=object, built=None, result=None, sent=None):
    from agent import managed_worker as worker
    built = {} if built is None else built

    class Agent(base):
        def __init__(self, **kwargs):
            built.update(kwargs)
            if base is not object:
                super().__init__(**kwargs)
            self.session_prompt_tokens = self.session_completion_tokens = 0
        def run_conversation(self, text, **kwargs):
            return dict(result or {'final_response': 'ok', 'completed': True})

    class Store:
        def __init__(self, *args): pass
        def get_messages_as_conversation(self, sid, **_kwargs): return []
        def flush_token_counts(self): pass
        def finish(self): pass
        def close(self): pass

    class Controls:
        def __init__(self, *args):
            self.stopped, self.finish = threading.Event(), threading.Event()
            self.finish.set()
        def approval(self, data): pass
        def clarify(self, questions): pass

    monkeypatch.setattr(worker, 'bind_worker_policy', lambda frame: None)
    monkeypatch.setattr(worker, 'discover_profile_mcp', lambda policy: None)
    monkeypatch.setattr(worker, 'retire_agent', lambda agent: None)
    monkeypatch.setattr(worker, 'WorkerControls', Controls)
    monkeypatch.setattr('agent.runtime_session_store.WorkerRPC', lambda home: lambda *a, **k: {'owner_epoch': 1})
    monkeypatch.setattr('agent.runtime_session_store.RuntimeSessionStore', Store)
    monkeypatch.setattr('terminal_backends.process_registry.process_registry.recover_from_checkpoint', lambda: None)
    monkeypatch.setattr('run_agent.AIAgent', Agent)
    monkeypatch.setattr('agent.title_generator.wait_for_title_upgrades', lambda: None)
    sent = [] if sent is None else sent
    worker.execute(frame, SimpleNamespace(send=lambda kind, **payload: sent.append((kind, payload))))
    return built


def test_keyless_worker_resolves_its_custom_provider_key(tmp_path, monkeypatch):
    key = 'fake-' + secrets.token_hex(8)
    monkeypatch.setenv(KEY_ENV, key)
    built = _execute(_minimax_frame(tmp_path, monkeypatch), monkeypatch)
    assert built['provider'] == 'custom:minimax' and built['base_url'] == BASE_URL
    assert built['api_key'] == key


def test_keyless_worker_reads_its_own_profile_home_not_the_default(tmp_path, monkeypatch):
    """The owner launches a secondary profile's worker with that profile's env (``_worker_env``);
    the worker's resolution then sees its own key, never the launch (default) profile's."""
    import os
    from gateway.session_managed_worker import _worker_env
    default = tmp_path / '.hermes'
    profile = default / 'profiles' / 'kb5'
    profile.mkdir(parents=True)
    own, other = 'fake-own-' + secrets.token_hex(8), 'fake-default-' + secrets.token_hex(8)
    (default / '.env').write_text(f'{KEY_ENV}={other}\n')
    (profile / '.env').write_text(f'{KEY_ENV}={own}\n')
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(default))
    monkeypatch.setenv(KEY_ENV, other)
    env = _worker_env(SimpleNamespace(profile_id=str(profile)))
    assert env is not None and env['HERMES_HOME'] == str(profile)
    for name in list(os.environ):
        monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    built = _execute(_minimax_frame(tmp_path, monkeypatch), monkeypatch)
    assert built['api_key'] == own


def _anthropic_pool_frame(tmp_path, monkeypatch, rows):
    """A key-less worker frame whose route is native Anthropic on a credential pool of *rows*."""
    from hermes_constants import get_hermes_home
    for name in ('ANTHROPIC_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN', 'ANTHROPIC_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    (get_hermes_home() / 'auth.json').write_text(json.dumps(
        {'version': 1, 'providers': {}, 'credential_pool': {'anthropic': rows}}))
    frame, _ = assignment(tmp_path, monkeypatch)
    config = json.loads(frame['policy']['config_json'])
    config['model'] = {'default': 'claude-haiku-4-5', 'provider': 'anthropic'}
    request = {k: v for k, v in json.loads(frame['policy']['request_json']).items() if k not in ('provider', 'base_url')}
    policy = {**frame['policy'], 'model': 'claude-haiku-4-5', 'config_json': json.dumps(config),
              'request_json': json.dumps(request)}
    return {**frame, 'policy': policy, 'api_key': None}


def test_keyless_worker_rotates_past_a_dead_account_on_a_401(tmp_path, monkeypatch):
    """A 401 whose refresh fails (revoked grant) moves the worker's agent to the route's next pool
    entry, as an in-process turn does. Without the pool nothing can rotate, and the unbound refresh
    of the dead account fails too, so the run ends on the 401."""
    import time
    from agent.error_classifier import FailoverReason
    tokens = ['sk-ant-oat01-fake-' + secrets.token_hex(16) for _ in range(2)]
    frame = _anthropic_pool_frame(tmp_path, monkeypatch, [
        {'id': f'oauth{n}', 'label': f'anthropic-oauth-{n}', 'auth_type': 'oauth', 'priority': n,
         'source': 'manual:hermes_pkce', 'access_token': token, 'refresh_token': 'fake-rt-' + secrets.token_hex(8),
         'expires_at_ms': int(time.time() * 1000) + 30 * 60_000, 'base_url': 'https://api.anthropic.com'}
        for n, token in enumerate(tokens)])
    agent = _constructed_agent(frame, monkeypatch)
    assert agent._anthropic_api_key == tokens[0]

    def revoked(refresh_token, **kw):
        raise RuntimeError('invalid_grant: refresh token revoked')
    monkeypatch.setattr('agent.anthropic_credentials.refresh_anthropic_oauth_pure', revoked)
    recovered = agent._recover_with_credential_pool(status_code=401, has_retried_429=False,
                                                    classified_reason=FailoverReason.auth, error_context={})
    assert recovered == (True, False)
    assert agent._anthropic_api_key == tokens[1]


def test_keyless_worker_rotates_its_routes_pool_on_a_429(tmp_path, monkeypatch):
    """A quota wall on the first account moves the worker's agent to the route's next pool entry,
    as an in-process turn does, instead of re-sending the exhausted key until the run exits
    rate_limited."""
    from agent.error_classifier import FailoverReason
    keys = ['sk-ant-api03-fake-' + secrets.token_hex(16) for _ in range(2)]
    frame = _anthropic_pool_frame(tmp_path, monkeypatch, [
        {'id': f'k{n}', 'label': f'anthropic-key-{n}', 'auth_type': 'api_key', 'priority': n,
         'source': 'manual', 'access_token': key, 'base_url': 'https://api.anthropic.com'}
        for n, key in enumerate(keys)])
    agent = _constructed_agent(frame, monkeypatch)
    assert agent._anthropic_api_key == keys[0]
    first = agent._recover_with_credential_pool(status_code=429, has_retried_429=False,
                                                classified_reason=FailoverReason.rate_limit, error_context={})
    second = agent._recover_with_credential_pool(status_code=429, has_retried_429=first[1],
                                                 classified_reason=FailoverReason.rate_limit, error_context={})
    assert (first, second) == ((False, True), (True, False))
    assert agent._anthropic_api_key == keys[1]


def test_bound_launch_key_wins_over_the_route_key(tmp_path, monkeypatch):
    launch = 'fake-launch-' + secrets.token_hex(8)
    monkeypatch.setenv(KEY_ENV, 'fake-route-' + secrets.token_hex(8))
    built = _execute(_minimax_frame(tmp_path, monkeypatch, api_key=launch), monkeypatch)
    assert built['api_key'] == launch


@pytest.mark.parametrize('model, block, env, expected', [
    # opencode-go serves this model only on its Responses API (#141861).
    ('muse-spark-1.3-contributor', {'provider': 'opencode-go', 'base_url': 'https://opencode.ai/zen/go/v1'},
     {'OPENCODE_GO_API_KEY': 'fake-opencode-go-key'},
     {'api_mode': 'codex_responses', 'base_url': 'https://opencode.ai/zen/go/v1'}),
    # Bedrock stores no base_url: the runtime builds the regional endpoint (#143073).
    ('eu.amazon.nova-pro-v1:0', {'provider': 'bedrock'}, {'AWS_REGION': 'eu-west-1'},
     {'api_mode': 'bedrock_converse', 'base_url': 'https://bedrock-runtime.eu-west-1.amazonaws.com'}),
])
@pytest.mark.parametrize('api_key', [None, 'fake-launch-key'])
def test_worker_builds_on_the_routes_resolved_api_mode_and_endpoint(tmp_path, monkeypatch, model, block, env, expected,
                                                                    api_key):
    """KB-11: the worker's agent gets the api_mode and endpoint the in-process turn's resolution
    gives it, not the frozen ``model.base_url`` with no api_mode (chat_completions, us-east-1), with
    or without a bound launch key."""
    frame, _ = assignment(tmp_path, monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    config = {**json.loads(frame['policy']['config_json']), 'model': {'default': model, **block}}
    request = {k: v for k, v in json.loads(frame['policy']['request_json']).items() if k not in ('provider', 'base_url')}
    policy = {**frame['policy'], 'model': model, 'config_json': json.dumps(config), 'request_json': json.dumps(request)}
    built = _execute({**frame, 'policy': policy, 'api_key': api_key}, monkeypatch)
    assert {key: built.get(key) for key in expected} == expected


def _routed_frame(tmp_path, monkeypatch, model, block, launch_url=None, api_key=None):
    frame, _ = assignment(tmp_path, monkeypatch)
    config = {**json.loads(frame['policy']['config_json']), 'model': {'default': model, **block}}
    request = {k: v for k, v in json.loads(frame['policy']['request_json']).items() if k not in ('provider', 'base_url')}
    if launch_url:
        request['base_url'] = launch_url
    policy = {**frame['policy'], 'model': model, 'config_json': json.dumps(config), 'request_json': json.dumps(request)}
    return {**frame, 'policy': policy, 'api_key': api_key}


def test_bound_launch_key_builds_without_the_providers_login(tmp_path, monkeypatch):
    """A supplied Qwen OAuth token is the credential: no Qwen CLI login file is needed."""
    monkeypatch.setenv('HOME', str(tmp_path))
    url, launch = 'https://portal.qwen.ai/v1', 'fake-qwen-' + secrets.token_hex(8)
    frame = _routed_frame(tmp_path, monkeypatch, 'qwen3-coder-plus', {'provider': 'qwen-oauth', 'base_url': url},
                          launch_url=url, api_key=launch)
    built = _execute(frame, monkeypatch)
    assert built['api_key'] == launch


def _constructed_agent(frame, monkeypatch):
    from run_agent import AIAgent
    prewarmed = threading.Event()
    prewarmed.set()
    monkeypatch.setattr('agent.agent_init._openrouter_prewarm_done', prewarmed)
    made = []

    class Recorded(AIAgent):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            made.append(self)
    _execute(frame, monkeypatch, base=Recorded)
    assert made
    return made[0]


def test_worker_without_a_configured_mode_keeps_the_agents_gpt5_responses_upgrade(tmp_path, monkeypatch):
    """The resolver's chat_completions is a default, not a choice: the agent still moves GPT-5 on
    OpenRouter to Responses."""
    monkeypatch.setenv('OPENROUTER_API_KEY', 'fake-or-' + secrets.token_hex(8))
    frame = _routed_frame(tmp_path, monkeypatch, 'openai/gpt-5.5', {'provider': 'openrouter'})
    assert _constructed_agent(frame, monkeypatch).api_mode == 'codex_responses'


RELAY_URL = 'https://relay.example.test/v1'


@pytest.mark.parametrize('section', [
    {'providers': {'relay': {'base_url': RELAY_URL, 'key_env': KEY_ENV, 'transport': 'chat_completions'}}},
    {'custom_providers': [{'name': 'relay', 'base_url': RELAY_URL, 'key_env': KEY_ENV, 'api_mode': 'chat_completions'}]},
])
def test_named_custom_gpt5_relay_keeps_its_configured_chat_completions(tmp_path, monkeypatch, section):
    """A provider-level mode is explicit too: a GPT-5 relay configured for Chat Completions is never
    upgraded to a Responses endpoint it may not serve."""
    monkeypatch.setenv(KEY_ENV, 'fake-relay-' + secrets.token_hex(8))
    frame = _routed_frame(tmp_path, monkeypatch, 'gpt-5.5', {'provider': 'custom:relay', 'base_url': RELAY_URL})
    config = {**json.loads(frame['policy']['config_json']), **section}
    frame = {**frame, 'policy': {**frame['policy'], 'config_json': json.dumps(config)}}
    assert _constructed_agent(frame, monkeypatch).api_mode == 'chat_completions'


def test_primary_auth_failure_never_borrows_a_fallback_providers_key(tmp_path, monkeypatch):
    """A fallback entry's credential belongs to another provider; the worker's primary route never
    carries it (the agent's own fallback chain switches provider, model and key together)."""
    calls = []

    def resolve(config, **kwargs):
        calls.append(kwargs)
        return {'provider': 'openrouter', 'api_key': 'fake-other-provider'}, {'provider': 'openrouter', 'model': 'x'}
    monkeypatch.setattr('hermes_cli.runtime_provider.resolve_runtime_with_fallback', resolve)
    monkeypatch.setattr('hermes_cli.runtime_provider_custom._resolve_named_custom_runtime', lambda **kw: None)
    built = _execute(_minimax_frame(tmp_path, monkeypatch), monkeypatch)
    assert calls and built['api_key'] is None


def _kanban_failures():
    from hermes_cli import kanban_db as kb
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_constants import CODEX_RATE_LIMITED_CODE
    return [(AuthError('quota', provider='openai-codex', code=CODEX_RATE_LIMITED_CODE), kb.KANBAN_RATE_LIMIT_EXIT_CODE),
            (AuthError('relogin', provider='nous', relogin_required=True), kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE)]


@pytest.mark.parametrize('error, expected', _kanban_failures())
def test_keyless_worker_credential_failure_keeps_the_kanban_start_exit(tmp_path, monkeypatch, error, expected):
    """An AuthError from the key-less worker's own route resolution goes through the worker's real
    start-failure path (``execute`` -> ``_construct_agent`` -> ``record_start_failure``): a quota wall
    books 75, a re-login 78, and the agent is never built."""
    from gateway import session_kanban
    from tests.gateway.test_kanban_result_exit import _bound_claim
    path, context = _bound_claim(tmp_path / 'kanban', monkeypatch)
    frame = _minimax_frame(tmp_path, monkeypatch)
    frame = {**frame, 'policy': {**frame['policy'], 'kanban_json': json.dumps(context)}}

    def resolve(**kwargs):
        raise error
    monkeypatch.setattr('hermes_cli.runtime_provider_custom._resolve_named_custom_runtime', resolve)
    # Only the HERMES_KANBAN_* environment binding is skipped (it writes os.environ directly).
    monkeypatch.setattr(session_kanban, 'bind_worker_context', lambda frame: None)
    built = {}
    with pytest.raises(type(error)):
        _execute(frame, monkeypatch, built=built)
    assert built == {}
    assert session_kanban.worker_exit_code(path, context) == expected


FALLBACK = {'provider': 'openrouter', 'model': 'fallback-model'}


def _with_turn_chain(frame, chain):
    """The owner's per-turn ``construct_v1``: an ordinary session's refreshed profile chain, which the
    frozen snapshot (no fallbacks here) does not carry."""
    request = json.loads(frame['policy']['request_json'])
    request['construct_v1'] = {'fallback_model': chain, 'ephemeral_system_prompt': None, 'prefill_messages': None}
    return {**frame, 'policy': {**frame['policy'], 'request_json': json.dumps(request)}}


def _primary_auth_failure(monkeypatch, fallback_ok):
    from hermes_cli.auth import AuthError
    calls = []

    def resolve(requested=None, **kwargs):
        calls.append(requested)
        if requested == FALLBACK['provider'] and fallback_ok:
            return {'provider': 'openrouter', 'api_key': 'fake-fallback', 'base_url': 'https://openrouter.ai/api/v1'}
        raise AuthError('relogin', provider='nous', relogin_required=True)
    monkeypatch.setattr('hermes_cli.runtime_provider_custom._resolve_named_custom_runtime', lambda **kw: None)
    monkeypatch.setattr('hermes_cli.runtime_provider.resolve_runtime_provider', resolve)
    return calls


def test_primary_auth_failure_reaches_the_turns_refreshed_fallback_chain(tmp_path, monkeypatch):
    """An expired primary with a fallback the user added after session creation: the worker resolves
    against the chain supplied for this turn, so the agent is built (key-less, its own chain switches
    provider, model and key together) instead of a start failure."""
    calls = _primary_auth_failure(monkeypatch, fallback_ok=True)
    built = _execute(_with_turn_chain(_minimax_frame(tmp_path, monkeypatch), [FALLBACK]), monkeypatch)
    assert FALLBACK['provider'] in calls
    assert built['fallback_model'] == [FALLBACK] and built['api_key'] is None


def test_primary_auth_failure_with_an_unusable_turn_chain_keeps_the_kanban_start_exit(tmp_path, monkeypatch):
    from gateway import session_kanban
    from hermes_cli import kanban_db as kb
    from hermes_cli.auth import AuthError
    from tests.gateway.test_kanban_result_exit import _bound_claim
    path, context = _bound_claim(tmp_path / 'kanban', monkeypatch)
    frame = _with_turn_chain(_minimax_frame(tmp_path, monkeypatch), [FALLBACK])
    frame = {**frame, 'policy': {**frame['policy'], 'kanban_json': json.dumps(context)}}
    _primary_auth_failure(monkeypatch, fallback_ok=False)
    monkeypatch.setattr(session_kanban, 'bind_worker_context', lambda frame: None)
    built = {}
    with pytest.raises(AuthError):
        _execute(frame, monkeypatch, built=built)
    assert built == {}
    assert session_kanban.worker_exit_code(path, context) == kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE


def test_keyless_worker_on_a_fallback_never_sends_its_key_to_the_primary_endpoint(tmp_path, monkeypatch):
    """Resolution landing on a configured fallback: the real agent's primary (MiniMax, Anthropic
    protocol) client is built without the fallback provider's key. Asserted where the HTTP client
    is constructed; this does not drive a turn through the fallback."""
    fallback_key = 'fake-fallback-' + secrets.token_hex(8)
    monkeypatch.delenv(KEY_ENV, raising=False)
    monkeypatch.setattr('hermes_cli.runtime_provider_custom._resolve_named_custom_runtime', lambda **kw: None)
    monkeypatch.setattr('hermes_cli.runtime_provider.resolve_runtime_with_fallback', lambda config, **kw: (
        {'provider': 'openrouter', 'api_key': fallback_key, 'base_url': 'https://openrouter.ai/api/v1'},
        {'provider': 'openrouter', 'model': 'fallback-model'}))
    clients = []

    def build_anthropic_client(api_key, base_url=None, timeout=None, **kwargs):
        clients.append((api_key, base_url))
        return SimpleNamespace()
    monkeypatch.setattr('agent.anthropic_adapter.build_anthropic_client', build_anthropic_client)
    from run_agent import AIAgent
    built = _execute(_minimax_frame(tmp_path, monkeypatch), monkeypatch, base=AIAgent)
    primary = [key for key, base_url in clients if base_url == BASE_URL]
    assert primary and fallback_key not in primary
    assert all(fallback_key != key for key, _ in clients)
    assert built['api_key'] is None
