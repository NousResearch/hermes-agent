"""A turn that fails on the session authority completes with the same ``error_surface`` the TUI
path sends, so the Desktop renders the failure's own card (free tier at capacity, rate limit)
instead of the generic one."""
import io
from types import SimpleNamespace

import pytest

from gateway.config import Platform

_FREE_TIER_FULL = {'free_tier': {'kind': 'at_capacity', 'message': 'The free tier is full right now.'},
                   'failure_reason': 'rate_limit', 'failure_retryable': True, 'error': 'HTTP 429'}
_RATE_LIMITED = {'failure_reason': 'rate_limit', 'failure_retryable': True, 'failure_resets_at': 1900000000.0,
                 'error': 'HTTP 429: slow down'}


def _authority_turn(platform, failure, identity=None):
    """Run one failed turn through the authority's in-process TurnRunner: ``(response, captured)``.
    ``identity`` replaces the result's provider/model with the agent's own attributes."""
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.session_results import execution_result
    from gateway.turn_context import TurnContext
    from tests.gateway.test_local_viewer_events_submit import _gateway_runner, _RecordingAgent

    class _FailingAgent(_RecordingAgent):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            vars(self).update(identity or {})

        def run_conversation(self, message, **kwargs):
            return {'final_response': '', 'messages': [], 'failed': True, 'completed': False,
                    **({} if identity else {'provider': 'nous', 'model': 'free-model'}), **failure}

    ctx = TurnContext(
        source=SessionSource(platform=platform, chat_id='sid', user_id='u'),
        message='hi', history=[], session_id='sid', session_key='key', user_config={},
        AIAgent=_FailingAgent, resolve_display_setting=lambda *_a: False,
        _run_still_current=lambda: True, _hooks_ref=SimpleNamespace(loaded_hooks=False))
    captured = {}
    token = execution_result.set(captured)
    try:
        turn = TurnRunner(_gateway_runner(), ctx)
        turn._approval_owner = (SimpleNamespace(sessions={'sid': SimpleNamespace(tool_progress_mode=None)},
                                                profile_id='p', adopt_agent=lambda *a: None), 'sid', 1)
        delivered = turn.run_sync()
    finally:
        execution_result.reset(token)
    return delivered['final_response'], captured


def _complete(response, captured):
    from gateway.session_results import prepare_result
    from gateway.session_settlement_recovery import completion_payload
    row = {'admission_id': 'a1', 'request_id': 'r1', 'payload': {'text': 'hi'}}
    outcome, _stored = prepare_result(row, response, 'completed', captured)
    return completion_payload(row, {'outcome': outcome}, response, captured)


def test_free_tier_at_capacity_turn_completes_with_its_own_surface():
    complete = _complete(*_authority_turn(Platform.LOCAL, _FREE_TIER_FULL))
    assert complete['status'] == 'error'
    assert complete['error_surface']['code'] == 'free_tier_at_capacity'
    assert complete['error_surface']['message'] == 'The free tier is full right now.'


def test_rate_limited_turn_completes_with_rate_limit_and_reset_time():
    from tui_gateway.contracts.registry import EVENTS

    complete = _complete(*_authority_turn(Platform.LOCAL, _RATE_LIMITED))
    surface = complete['error_surface']
    assert (surface['code'], surface['retryable'], surface['resets_at']) == ('rate_limit', True, 1900000000.0)
    EVENTS['message.complete'].payload.model_validate(
        {k: v for k, v in complete.items() if k not in ('content', 'admission_id', 'outcome')})


def test_free_plan_limit_keeps_the_same_org_and_reset_on_both_worker_paths():
    from agent.managed_worker import accept_result, result_frame

    plan = {'org_id': 'org1', 'billing_url': 'https://portal.nousresearch.com/manage-subscription?org_id=org1'}
    refusal = {**_RATE_LIMITED, 'free_plan_limit': plan}
    managed, _ = accept_result(result_frame({'final_response': '', 'failed': True, **refusal}))
    for complete in (_complete(*_authority_turn(Platform.LOCAL, refusal)), _complete('', {'result': managed})):
        surface = complete['error_surface']
        assert surface['code'] == 'free_plan_limit' and surface['resets_at'] == _RATE_LIMITED['failure_resets_at']
        assert surface['billing_url'] == plan['billing_url'] and surface['org_id'] == 'org1'


def test_usage_window_refusal_completes_with_the_window_card():
    limit = {'limit': 'weekly', 'suggestions': [{'model': 'nous/free-model', 'label': 'Free model'}]}
    refusal = {'failure_reason': 'billing', 'failure_retryable': False, 'error': 'HTTP 402',
               'usage_window_message': "You've hit your weekly limit.", 'failure_resets_at': 1900000000.0,
               'usage_limit': limit}
    surface = _complete(*_authority_turn(Platform.LOCAL, refusal))['error_surface']
    assert (surface['code'], surface['message'], surface['resets_at']) == (
        'usage_window', "You've hit your weekly limit.", 1900000000.0)
    assert surface['usage_limit'] == limit


def test_a_managed_worker_turn_carries_the_free_tier_failure_to_the_owner():
    from agent.managed_worker import accept_result, encode_frame, read_frame, result_frame

    raw = {'final_response': '', 'failed': True, 'completed': False, 'provider': 'nous', 'model': 'free-model',
           'messages': [], **_FREE_TIER_FULL}
    wire = read_frame(io.BytesIO(encode_frame({'type': 'result', 'result': result_frame(raw)})))
    accepted, usage = accept_result(wire['result'])
    # The owner's projection of a finished worker turn (``session_managed_worker``).
    complete = _complete('', {'result': {**accepted, 'local_viewer': True}, 'usage': usage})
    assert complete['error_surface']['code'] == 'free_tier_at_capacity'


_AUTH_FAILED = {'failure_reason': 'auth', 'failure_retryable': False, 'error': 'HTTP 401: invalid api key'}
_OPENROUTER = {'provider': 'openrouter', 'model': 'anthropic/claude-sonnet-4'}


def _assert_update_key_card(complete):
    surface = complete['error_surface']
    assert (surface['layer'], surface['auth_kind'], surface['api_key_env']) == ('auth', 'api_key', 'OPENROUTER_API_KEY')
    assert (surface['provider'], surface['model']) == (_OPENROUTER['provider'], _OPENROUTER['model'])


def test_an_auth_failure_offers_the_agents_key_action_when_the_result_names_no_provider():
    """Real failed results (``agent/turn_recovery._failed_turn_result``) carry no provider or model;
    the card's sign-in / update-key action comes from the agent that ran, as on the TUI path."""
    _assert_update_key_card(_complete(*_authority_turn(Platform.LOCAL, _AUTH_FAILED, identity=_OPENROUTER)))


def test_a_managed_worker_auth_failure_offers_the_agents_key_action(tmp_path, monkeypatch):
    from agent.managed_worker import accept_result
    from tests.gateway.test_managed_worker_route_key import _execute, _minimax_frame

    class Identity:
        def __init__(self, **kwargs):
            vars(self).update(_OPENROUTER)

    sent = []
    _execute(_minimax_frame(tmp_path, monkeypatch), monkeypatch, base=Identity, sent=sent,
             result={'final_response': '', 'failed': True, 'completed': False, **_AUTH_FAILED})
    frame = next(payload['result'] for kind, payload in sent if kind == 'result')
    accepted, usage = accept_result(frame)
    _assert_update_key_card(_complete('', {'result': {**accepted, 'local_viewer': True}, 'usage': usage}))


def test_a_successful_turn_completes_without_a_surface():
    complete = _complete('done', {'result': {'final_response': 'done', 'messages': []}, 'usage': {}})
    assert complete['status'] == 'complete' and 'error_surface' not in complete


_FALLBACK_SIGNED_OUT = {'failure_reason': 'auth', 'failure_retryable': False, 'error': 'HTTP 401: Not logged in',
                        'primary_auth_failure': {'provider': 'nous', 'error': 'No access token found for Nous Portal login.',
                                                 'relogin': 'hermes portal'}}
_DIRECTSDK = {'provider': 'claude-subscription-directsdk-experimental', 'model': 'claude-opus-5-5'}


@pytest.mark.parametrize('reason', ['auth', 'auth_permanent'])
def test_a_turn_whose_primary_login_lapsed_offers_the_primary_sign_in(reason):
    """The primary fell back at route time and the fallback failed too: the card's Sign in action is the primary's."""
    failure = {**_FALLBACK_SIGNED_OUT, 'failure_reason': reason}
    surface = _complete(*_authority_turn(Platform.LOCAL, failure, identity=_DIRECTSDK))['error_surface']
    assert (surface['layer'], surface['auth_kind'], surface['provider']) == ('auth', 'oauth', 'nous')
    assert surface['provider_label'] == 'Nous Portal'


def test_a_messaging_turn_whose_primary_login_lapsed_also_names_the_primary():
    surface = _complete(*_authority_turn(Platform.TELEGRAM, _FALLBACK_SIGNED_OUT, identity=_DIRECTSDK))['error_surface']
    assert (surface['provider'], surface['auth_kind']) == ('nous', 'oauth')


def test_a_turn_without_a_lapsed_primary_keeps_its_own_provider_on_the_card():
    failure = {k: v for k, v in _FALLBACK_SIGNED_OUT.items() if k != 'primary_auth_failure'}
    surface = _complete(*_authority_turn(Platform.LOCAL, failure, identity=_DIRECTSDK))['error_surface']
    assert surface['provider'] == _DIRECTSDK['provider']


@pytest.mark.parametrize('reason', ['rate_limit', 'context_overflow', 'billing'])
def test_a_fallback_failing_for_its_own_reason_keeps_its_card(reason):
    """A rate limit, an oversized request or an empty account on the fallback is not fixed by signing the primary
    in: the fallback keeps its own card."""
    failure = {**_FALLBACK_SIGNED_OUT, 'failure_reason': reason, 'failure_retryable': reason == 'rate_limit',
               'failure_resets_at': 1900000000.0, 'error': 'HTTP 429'}
    surface = _complete(*_authority_turn(Platform.LOCAL, failure, identity=_DIRECTSDK))['error_surface']
    assert surface['provider'] == _DIRECTSDK['provider']
    assert surface['code'] == reason
    if reason == 'rate_limit':
        assert (surface['retryable'], surface['resets_at']) == (True, 1900000000.0)


def _resolution_failed_turn(platform, resolve_fn, *, monkeypatch=None, policy=None):
    """Run one turn whose pre-agent runtime resolution raises, returning ``(response, captured)``."""
    from gateway import session_policy
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.session_results import execution_result
    from gateway.turn_context import TurnContext
    from tests.gateway.test_local_viewer_events_submit import _gateway_runner, _RecordingAgent

    runner = _gateway_runner()
    runner._resolve_session_agent_runtime = resolve_fn
    if policy is not None and monkeypatch is not None:
        import contextlib
        monkeypatch.setattr(session_policy, 'policy_for_source', lambda _runner, _source: policy)
        monkeypatch.setattr(session_policy, 'policy_scope', lambda *_a, **_kw: contextlib.nullcontext())
    ctx = TurnContext(
        source=SessionSource(platform=platform, chat_id='sid', user_id='u'),
        message='hi', history=[], session_id='sid', session_key='key', user_config={},
        AIAgent=_RecordingAgent, resolve_display_setting=lambda *_a: False,
        _run_still_current=lambda: True, _hooks_ref=SimpleNamespace(loaded_hooks=False))
    captured = {}
    token = execution_result.set(captured)
    try:
        turn = TurnRunner(runner, ctx)
        turn._approval_owner = (SimpleNamespace(sessions={'sid': SimpleNamespace(tool_progress_mode=None)},
                                                profile_id='p', adopt_agent=lambda *a: None), 'sid', 1)
        delivered = turn.run_sync()
    finally:
        execution_result.reset(token)
    return delivered['final_response'], captured


def _stub_policy(provider: str, model: str):
    return SimpleNamespace(
        yolo=False, platform='cli', skills_prompt='', ignore_user_config=True,
        max_turns=10, model=model, terminal_json='{}',
        effective=lambda _auth=None: ({'model': {'provider': provider, 'default': model}}, model),
    )


@pytest.mark.parametrize('provider,model', [
    ('nous', 'google/gemini-4-neon'),
    ('openai-codex', 'gpt-5.3-codex'),
    ('xai-oauth', 'grok-4'),
    ('minimax-oauth', 'MiniMax-M2.7'),
])
def test_signed_out_oauth_resolution_failure_marks_oauth_sign_in_surface(
    tmp_path, monkeypatch, provider, model
):
    """When a user picks an OAuth provider while signed out, resolution fails before any agent
    exists; the turn must still emit provider + auth_kind='oauth' so Desktop opens sign-in
    instead of API keys."""
    from pathlib import Path

    from hermes_cli.models import provider_label
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = tmp_path / 'hermes_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(home))
    for var in ('NOUS_API_KEY', 'OPENAI_API_KEY', 'XAI_API_KEY', 'MINIMAX_API_KEY'):
        monkeypatch.delenv(var, raising=False)
    policy = _stub_policy(provider, model)

    def _real_resolve(**_kwargs):
        return model, resolve_runtime_provider(requested=provider, target_model=model)

    complete = _complete(*_resolution_failed_turn(Platform.LOCAL, _real_resolve, monkeypatch=monkeypatch, policy=policy))
    surface = complete['error_surface']
    assert complete['status'] == 'error'
    assert (surface['layer'], surface['code'], surface['retryable']) == ('auth', 'auth_permanent', False)
    assert surface['provider'] == provider
    assert surface['model'] == model
    assert surface['auth_kind'] == 'oauth'
    assert surface['provider_label'] == provider_label(provider)
    assert 'api_key_env' not in surface


@pytest.mark.allow_macos_keychain
def test_oversized_claude_code_login_offers_renewal_then_retry(tmp_path, monkeypatch):
    """Local refusal before a POST is not an API key rejection. Retry reads the owner's renewal."""
    import time
    from agent import anthropic_credentials as ac
    from hermes_cli.auth import AuthError, format_auth_error
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = tmp_path / 'hermes'
    home.mkdir()
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path / 'claude'))
    (home / 'config.yaml').write_text('model:\n  provider: anthropic\n  default: claude-sonnet-4-6\n')
    for var in ('ANTHROPIC_API_KEY', 'ANTHROPIC_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN'):
        monkeypatch.delenv(var, raising=False)
    oauth = {'accessToken': 'expired', 'refreshToken': 'original', 'expiresAt': 1}
    item = {'claudeAiOauth': oauth, 'mcpOAuth': {'example': {'padding': 'x' * 4096}}}
    monkeypatch.setattr(ac, '_find_claude_code_keychain_item', lambda: ('example', item))
    monkeypatch.setattr(ac, '_read_claude_code_credentials_from_keychain',
                        lambda: ac._claude_oauth_record(item, 'macos_keychain'))
    monkeypatch.setattr(ac, '_post_oauth_token', lambda *a, **k: pytest.fail('must not spend this grant'))
    monkeypatch.setattr(ac, '_write_claude_code_credentials', lambda *a, **k: pytest.fail('unexpected write'))
    policy = _stub_policy('anthropic', 'claude-sonnet-4-6')

    def resolve(**_kwargs):
        return policy.model, resolve_runtime_provider(requested='anthropic', target_model=policy.model)

    complete = _complete(*_resolution_failed_turn(Platform.LOCAL, resolve, monkeypatch=monkeypatch, policy=policy))
    surface = complete['error_surface']
    assert (surface['layer'], surface['auth_kind'], surface['provider']) == ('auth', 'oauth', 'anthropic')
    assert surface['code'] == 'claude_code_refresh_blocked' and surface['retryable'] is False
    assert 'api_key_env' not in surface
    assert 'Claude Code' in surface['message'] and 'Keychain' in surface['message']
    with pytest.raises(AuthError) as refusal:
        resolve()
    assert format_auth_error(refusal.value) == surface['message']
    oauth.update(accessToken='renewed', refreshToken='replacement', expiresAt=int(time.time() * 1000) + 3600000)
    assert resolve()[1]['api_key'] == 'renewed'


def test_missing_api_key_resolution_failure_keeps_api_key_action_and_env(tmp_path, monkeypatch):
    """Control: an API-key provider failing resolution still directs Desktop to that provider's API key."""
    from pathlib import Path

    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = tmp_path / 'hermes_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(home))
    for var in ('ANTHROPIC_API_KEY', 'ANTHROPIC_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN'):
        monkeypatch.delenv(var, raising=False)
    policy = _stub_policy('anthropic', 'claude-sonnet-4-6')

    def _real_resolve(**_kwargs):
        return 'claude-sonnet-4-6', resolve_runtime_provider(requested='anthropic', target_model='claude-sonnet-4-6')

    complete = _complete(*_resolution_failed_turn(Platform.LOCAL, _real_resolve, monkeypatch=monkeypatch, policy=policy))
    surface = complete['error_surface']
    assert (surface['layer'], surface['auth_kind'], surface['provider']) == ('auth', 'api_key', 'anthropic')
    assert surface['api_key_env'] == 'ANTHROPIC_API_KEY'
    assert surface['model'] == 'claude-sonnet-4-6'


def test_unconfigured_profile_resolution_failure_invents_no_provider():
    """An unconfigured profile (no_provider_configured) must not stamp a bogus provider or auth_kind."""
    from hermes_cli.auth import AuthError

    def _raise_unconfigured(**_kwargs):
        raise AuthError("No LLM provider configured", code="no_provider_configured")

    complete = _complete(*_resolution_failed_turn(Platform.LOCAL, _raise_unconfigured))
    surface = complete['error_surface']
    assert (surface['layer'], surface['code']) == ('auth', 'auth_permanent')
    assert 'provider' not in surface and 'auth_kind' not in surface
    assert surface['provider_missing'] is True


def test_oauth_auth_kind_override_survives_authority_and_managed_worker():
    """An API-key-tab provider running an OAuth login (e.g. Anthropic sign-in 401, #158828) keeps
    auth_kind='oauth' through both in-process TurnRunner and managed worker result frames."""
    from agent.managed_worker import accept_result, result_frame

    anthropic_oauth_401 = {**_AUTH_FAILED, 'auth_kind': 'oauth'}
    anthropic_identity = {'provider': 'anthropic', 'model': 'claude-sonnet-4-6'}

    in_process = _complete(*_authority_turn(Platform.LOCAL, anthropic_oauth_401, identity=anthropic_identity))
    assert in_process['error_surface']['auth_kind'] == 'oauth'
    assert 'api_key_env' not in in_process['error_surface']

    managed_raw = {'final_response': '', 'failed': True, 'completed': False, **anthropic_identity, **anthropic_oauth_401}
    accepted, usage = accept_result(result_frame(managed_raw))
    managed = _complete('', {'result': {**accepted, 'local_viewer': True}, 'usage': usage})
    assert managed['error_surface']['auth_kind'] == 'oauth'
    assert 'api_key_env' not in managed['error_surface']


def test_rate_limited_auth_error_resolution_failure_stays_retryable_rate_limit(monkeypatch):
    """Cooling credentials after 429 are still valid; resolution must surface rate_limit, not auth_permanent."""
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_constants import MODEL_RATE_LIMITED_CODE

    policy = _stub_policy('anthropic', 'claude-sonnet-4-6')

    def _raise_cooling(**_kwargs):
        try:
            raise AuthError(
                'All Anthropic credentials are cooling down after 429.',
                provider='anthropic',
                code=MODEL_RATE_LIMITED_CODE,
            )
        except AuthError as exc:
            raise RuntimeError(str(exc)) from exc

    complete = _complete(*_resolution_failed_turn(Platform.LOCAL, _raise_cooling, monkeypatch=monkeypatch, policy=policy))
    surface = complete['error_surface']
    assert (surface['layer'], surface['code'], surface['retryable']) == ('provider', 'rate_limit', True)
    assert surface['provider'] == 'anthropic'
    assert 'auth_kind' not in surface and 'api_key_env' not in surface


@pytest.mark.parametrize('code,expected_code', [
    ('temporarily_unavailable', 'overloaded'),
    ('upstream_blocked', 'overloaded'),
])
def test_transient_nous_refresh_auth_error_stays_retryable_provider_surface(monkeypatch, code, expected_code):
    """Nous 503 outage / edge challenge during token refresh keeps credentials valid and never
    tells Desktop to sign in again; non-local messaging platforms get the user-safe provider reply."""
    from hermes_cli.auth import AuthError

    policy = _stub_policy('nous', 'google/gemini-4-neon')

    def _raise_transient(**_kwargs):
        try:
            raise AuthError(
                f'Nous Portal edge challenge ({code}, x-vercel-mitigated=challenge).',
                provider='nous', code=code, retryable=True,
            )
        except AuthError as exc:
            raise RuntimeError(str(exc)) from exc

    complete = _complete(*_resolution_failed_turn(Platform.LOCAL, _raise_transient, monkeypatch=monkeypatch, policy=policy))
    surface = complete['error_surface']
    assert (surface['layer'], surface['code'], surface['retryable']) == ('provider', expected_code, True)
    assert surface['provider'] == 'nous'
    assert 'auth_kind' not in surface and 'api_key_env' not in surface

    # Non-local messaging platform: keep the retryable code, sanitize diagnostics from the chat reply.
    reply_text, slack_reason, slack_retryable = _resolution_failure_reply_for(
        Platform.SLACK, _raise_transient
    )
    assert (slack_reason, slack_retryable) == (expected_code, True)
    assert 'x-vercel-mitigated' not in reply_text


def _resolution_failure_reply_for(platform, resolve_fn):
    from gateway.run_turn_runner import _resolution_failure_reply

    try:
        resolve_fn()
    except Exception as exc:
        return _resolution_failure_reply(exc, platform)
    raise AssertionError('expected resolve_fn to raise')


def test_no_policy_resolution_failure_does_not_misattribute_to_stored_override():
    """Without a session policy, a provider-less failure on the default route must not be blamed
    on a retained /model override, while an AuthError carrying provider still identifies itself."""
    from gateway.run_turn_runner import _resolution_failure_identity
    from hermes_cli.auth import AuthError

    runner = SimpleNamespace(_session_model_override=lambda _key: {'provider': 'nous', 'model': 'google/gemini-4-neon'})
    assert _resolution_failure_identity(AuthError('Missing Azure API key'), None, runner) == {}
    assert _resolution_failure_identity(AuthError('Not logged in', provider='nous'), None, runner) == {
        'provider': 'nous',
    }


def test_turn_refused_before_an_agent_exists_ends_for_plugins(monkeypatch):
    """A message sent while the only login is benched never reaches an agent, so ``finalize_turn`` does
    not run: the refusal itself must tell plugins that the turn failed, and why."""
    from hermes_cli import lifecycle
    from hermes_cli.auth import MODEL_RATE_LIMITED_CODE, AuthError

    events = []
    monkeypatch.setattr(lifecycle, 'invoke_hook', lambda name, **kwargs: events.append((name, kwargs)) or [])

    def _benched(**_kwargs):
        raise AuthError('cooling down', provider='anthropic', code=MODEL_RATE_LIMITED_CODE)

    _resolution_failed_turn(Platform.LOCAL, _benched)
    [ended] = [kwargs for name, kwargs in events if name == 'on_session_end']
    assert (ended['session_id'], ended['completed'], ended['failed']) == ('sid', False, True)
    assert (ended['failure_class'], ended['failure_retryable']) == ('rate_limit', True)
