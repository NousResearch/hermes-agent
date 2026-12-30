"""``api_server`` sessions expose their resolved model/provider in ``session.info`` and resume."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.session import SessionSource
from gateway.session_contract import CANONICAL_GATEWAY_PROTOCOL, SessionRef
from gateway.session_controls import AuthorityConnection
from gateway.session_local import local_session_info, service_tier_fast
from gateway.session_local_inventory import publish_settled_info
from tui_gateway.contracts.canonical_sessions import CanonicalSnapshotInfo


@pytest.fixture(autouse=True)
def _isolated_hermes_home(tmp_path, monkeypatch):
    """Ensure tests never read a developer's real or custom HERMES_HOME config."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_INFERENCE_PROVIDER', raising=False)


def _make_row(model: str | None, model_config: dict | str | None = None):
    return SimpleNamespace(
        source='api_server',
        model=model,
        model_config=json.dumps(model_config) if isinstance(model_config, dict) else model_config,
        title='API session',
        started_at=1.0,
        last_activity_at=2.0,
        archived=False,
    )


def _make_api_env(
    *,
    sid: str = 'api-s1',
    row_model: str | None = None,
    row_model_config: dict | None = None,
    rows: dict[str, object] | None = None,
    lineage_tip: str | None = None,
    api_settings: dict | None = None,
    override: dict | None = None,
    config: dict | None = None,
    reasoning_override: dict | None = None,
    adapter: object | None = None,
    monkeypatch,
):
    from gateway import run as gateway_run
    from gateway import session_api_turn
    from gateway.session_state import SERVICE_TIER_UNSET

    cfg = config or {'model': {'default': 'default-model', 'provider': 'openrouter'}}
    monkeypatch.setattr(gateway_run, '_load_gateway_config', lambda *a, **k: cfg)
    monkeypatch.setattr(
        gateway_run,
        '_resolve_gateway_model',
        lambda c: (
            c.get('model') if isinstance(c.get('model'), str)
            else (c.get('model') or {}).get('default') or ''
        ),
    )
    monkeypatch.setattr(
        session_api_turn,
        'api_settings',
        lambda authority, ref: dict(api_settings or {}),
    )
    row_map = dict(rows or {})
    if row_model is not None or row_model_config is not None:
        row_map.setdefault(sid, _make_row(row_model, row_model_config))
    persistence = SimpleNamespace(
        sessions=SimpleNamespace(get=lambda target_id: row_map.get(target_id)),
        lineage=SimpleNamespace(tip=lambda target_id: lineage_tip or target_id),
        bindings=SimpleNamespace(receipt=lambda target_id: (_ for _ in ()).throw(KeyError(target_id))),
        state_meta=SimpleNamespace(get=lambda _k: None),
    )
    state = (
        SimpleNamespace(
            conversation=SimpleNamespace(
                reasoning_override=reasoning_override,
                service_tier_override=SERVICE_TIER_UNSET,
            )
        )
        if reasoning_override is not None
        else None
    )
    runner = SimpleNamespace(
        _session_model_override=lambda route: override,
        _resolve_session_reasoning_config=lambda **k: None,
        _resolve_session_service_tier=lambda **k: None,
        _peek_session_state=lambda route: state,
        _channel_override_for=lambda source: None,
        _adapter_for_source=lambda source: adapter,
        session_store=SimpleNamespace(get_model_override=lambda route: None),
    )
    source = SessionSource(platform=Platform.API_SERVER, chat_id=sid, user_id='api', chat_type='dm')
    live = SimpleNamespace(source=source, route=f'agent:main:api_server:dm:{sid}')
    authority = SimpleNamespace(
        profile_id='p',
        _pending_rows=lambda _ref: (),
        sessions={sid: live},
        runner=runner,
        persistence=persistence,
        agent=lambda ref: None,
    )
    return authority, SessionRef('p', sid), live


def test_api_session_info_persisted_row_uses_default_provider_and_keeps_explicit_api_mode(monkeypatch):
    from gateway import session_local

    seen: list[tuple] = []
    real_effort = session_local.effort_fields

    def _capture(reasoning, tier, model, provider, base_url, api_mode=None):
        seen.append((model, provider, base_url, api_mode))
        return real_effort(reasoning, tier, model, provider, base_url, api_mode)

    monkeypatch.setattr(session_local, 'effort_fields', _capture)
    authority, ref, _live = _make_api_env(
        sid='api-s1',
        config={'model': {'default': 'default-model', 'provider': 'openrouter', 'api_mode': 'chat_completions'}},
        row_model='acme/model-fast',
        row_model_config={
            'model': 'stale-top-level',
            'provider': 'provider-old',
            'gateway_runtime': {
                'model': 'acme/model-fast',
                'provider': 'custom:endpoint-a',
                'base_url': 'http://127.0.0.1:9000/v1',
                'api_mode': 'responses',
            },
            '_context_route': {
                'model': 'acme/model-fast',
                'provider': 'provider-ctx',
            },
        },
        api_settings={'session_model': 'acme/model-fast'},
        monkeypatch=monkeypatch,
    )
    info = local_session_info(authority, ref)
    assert info['source'] == 'api_server'
    assert info['model'] == 'acme/model-fast'
    assert info['provider'] == 'openrouter'
    assert seen[-1] == ('acme/model-fast', 'openrouter', None, 'chat_completions')


def test_api_session_info_persisted_row_ignores_stale_settings_virtual_alias_and_resolves_route_alias(monkeypatch):
    # Persisted raw row model matching the prior requested_model still uses the profile default provider.
    authority, ref, _live = _make_api_env(
        sid='api-same-name',
        config={'model': {'default': 'default-model', 'provider': 'openrouter'}},
        api_settings={'requested_model': 'acme/model-ctx', 'requested_provider': 'provider-one'},
        row_model='acme/model-ctx',
        row_model_config={
            'gateway_runtime': {'model': 'acme/model-ctx', 'provider': 'custom:endpoint-a'},
            '_context_route': {'model': 'acme/model-ctx', 'provider': 'provider-ctx'},
        },
        monkeypatch=monkeypatch,
    )
    info = local_session_info(authority, ref)
    assert info['model'] == 'acme/model-ctx'
    assert info['provider'] == 'openrouter'

    # Persisted row switched model: must not pair it with api_settings' old provider.
    authority2, ref2, _live2 = _make_api_env(
        sid='api-mismatch',
        config={'model': {'default': 'default-model', 'provider': 'openrouter'}},
        api_settings={'requested_model': 'model-one', 'requested_provider': 'provider-one'},
        row_model='model-two',
        row_model_config={'gateway_runtime': {'model': 'model-one', 'provider': 'provider-one'}},
        monkeypatch=monkeypatch,
    )
    info2 = local_session_info(authority2, ref2)
    assert info2['model'] == 'model-two'
    assert info2['provider'] == 'openrouter'

    # Virtual alias stored on the session row is ignored (mirrors APIServerAdapter._stored_session_model).
    authority3, ref3, _live3 = _make_api_env(
        sid='api-virtual',
        config={'model': {'default': 'default-model', 'provider': 'openrouter'}},
        row_model='hermes-agent',
        api_settings={'requested_model': 'gpt-4o', 'requested_provider': 'openai'},
        monkeypatch=monkeypatch,
    )
    info3 = local_session_info(authority3, ref3)
    assert info3['model'] == 'gpt-4o'
    assert info3['provider'] == 'openai'

    # Persisted row holding a configured model_routes alias resolves via adapter._resolve_route.
    adapter = SimpleNamespace(
        _model_name='hermes-agent',
        _resolve_route=lambda alias: (
            {'model': 'acme/real-fast', 'provider': 'provider-a', 'base_url': 'http://127.0.0.1:9001/v1'}
            if alias == 'fast-alias' else None
        ),
    )
    authority4, ref4, _live4 = _make_api_env(
        sid='api-row-alias',
        config={'model': {'default': 'default-model', 'provider': 'openrouter'}},
        row_model='fast-alias',
        adapter=adapter,
        monkeypatch=monkeypatch,
    )
    info4 = local_session_info(authority4, ref4)
    assert info4['model'] == 'acme/real-fast'
    assert info4['provider'] == 'provider-a'


def test_api_session_info_reads_latest_lineage_tip_after_compression(monkeypatch):
    authority, ref, _live = _make_api_env(
        sid='api-root',
        lineage_tip='api-seg-2',
        rows={
            'api-root': _make_row('old-root-model', {'gateway_runtime': {'model': 'old-root-model', 'provider': 'p1'}}),
            'api-seg-2': _make_row('new-tip-model', {'gateway_runtime': {'model': 'new-tip-model', 'provider': 'p2'}}),
        },
        monkeypatch=monkeypatch,
    )
    info = local_session_info(authority, ref)
    assert info['model'] == 'new-tip-model'
    assert info['provider'] == 'openrouter'


def test_api_session_info_api_settings_route_alias_session_model_and_confirmed_lock(monkeypatch):
    # Route alias present: requested_model is the alias, route.model is the real model id.
    authority, ref, _live = _make_api_env(
        sid='api-alias',
        row_model=None,
        api_settings={
            'requested_model': 'fast-alias',
            'route': {'model': 'acme/real-fast', 'provider': 'provider-a', 'base_url': 'http://127.0.0.1:9001/v1'},
        },
        monkeypatch=monkeypatch,
    )
    info = local_session_info(authority, ref)
    assert info['model'] == 'acme/real-fast'
    assert info['provider'] == 'provider-a'

    # session_model in api_settings without lock resolves against default provider, ignoring requested_provider.
    authority_sm, ref_sm, _ = _make_api_env(
        sid='api-settings-session-model',
        row_model=None,
        api_settings={
            'session_model': 'acme/persisted-model',
            'requested_model': 'other-model',
            'requested_provider': 'custom:endpoint-a',
        },
        monkeypatch=monkeypatch,
    )
    info_sm = local_session_info(authority_sm, ref_sm)
    assert info_sm['model'] == 'acme/persisted-model'
    assert info_sm['provider'] == 'openrouter'

    # Confirmed runtime lock beats session_model, persisted row, and /model override.
    authority2, ref2, _live2 = _make_api_env(
        sid='api-locked',
        row_model='row-model',
        override={'model': 'override-model', 'provider': 'openai'},
        api_settings={
            'confirmed_runtime_lock': True,
            'session_model': 'stale-session-model',
            'requested_runtime': {'model': 'locked-model', 'provider': 'provider-lock'},
        },
        monkeypatch=monkeypatch,
    )
    info2 = local_session_info(authority2, ref2)
    assert info2['model'] == 'locked-model'
    assert info2['provider'] == 'provider-lock'


def test_api_session_info_override_clears_previous_provider_base_url_and_api_mode(monkeypatch):
    from gateway import session_local

    seen: list[tuple] = []
    real_effort = session_local.effort_fields

    def _capture(reasoning, tier, model, provider, base_url, api_mode=None):
        seen.append((model, provider, base_url, api_mode))
        return real_effort(reasoning, tier, model, provider, base_url, api_mode)

    monkeypatch.setattr(session_local, 'effort_fields', _capture)
    authority, ref, _live = _make_api_env(
        sid='api-override',
        row_model='old-model',
        row_model_config={
            'gateway_runtime': {
                'model': 'old-model',
                'provider': 'custom:endpoint-a',
                'base_url': 'http://127.0.0.1:9000/v1',
                'api_mode': 'chat_completions',
            },
        },
        api_settings={'session_model': 'settings-model'},
        override={'model': 'gpt-5', 'provider': 'openai'},
        monkeypatch=monkeypatch,
    )
    info = local_session_info(authority, ref)
    assert info['model'] == 'gpt-5'
    assert info['provider'] == 'openai'
    assert seen[-1] == ('gpt-5', 'openai', None, None)

    # Same-provider /model override must not inherit a stale base_url/api_mode from the prior row.
    authority2, ref2, _live2 = _make_api_env(
        sid='api-override-same-provider',
        row_model='old-openai',
        row_model_config={
            'gateway_runtime': {
                'model': 'old-openai',
                'provider': 'openai',
                'base_url': 'http://127.0.0.1:9000/v1',
                'api_mode': 'chat_completions',
            },
        },
        override={'model': 'gpt-5', 'provider': 'openai'},
        monkeypatch=monkeypatch,
    )
    info2 = local_session_info(authority2, ref2)
    assert info2['model'] == 'gpt-5'
    assert info2['provider'] == 'openai'
    assert seen[-1] == ('gpt-5', 'openai', None, None)

    # Provider-less /model override falls back to config.yaml's default provider, not the prior row.
    authority3, ref3, _live3 = _make_api_env(
        sid='api-override-default-provider',
        row_model='old-custom',
        row_model_config={
            'gateway_runtime': {
                'model': 'old-custom',
                'provider': 'custom:endpoint-a',
                'base_url': 'http://127.0.0.1:9000/v1',
                'api_mode': 'chat_completions',
            },
        },
        override={'model': 'gpt-5'},
        monkeypatch=monkeypatch,
    )
    info3 = local_session_info(authority3, ref3)
    assert info3['model'] == 'gpt-5'
    assert info3['provider'] == 'openrouter'
    assert seen[-1] == ('gpt-5', 'openrouter', None, None)


def test_api_session_service_tier_fast_and_reasoning_override_on_cold_session(monkeypatch):
    from hermes_cli import models as cli_models

    captured_tiers: list[tuple] = []
    monkeypatch.setattr(
        cli_models,
        'resolve_fast_mode_overrides',
        lambda model, provider=None, base_url=None, tier=None: (
            captured_tiers.append((model, provider, tier)) or ({'service_tier': tier} if tier == 'priority' else None)
        ),
    )
    authority, ref, _live = _make_api_env(
        sid='api-fast',
        config={'model': {'default': 'default-model', 'provider': 'openai'}},
        row_model='acme/model-fast',
        row_model_config={'gateway_runtime': {'model': 'acme/model-fast', 'provider': 'custom:endpoint-a'}},
        reasoning_override={'effort': 'high'},
        monkeypatch=monkeypatch,
    )
    assert service_tier_fast(authority, ref, 'priority') is True
    assert captured_tiers[-1] == ('acme/model-fast', 'openai', 'priority')

    info = local_session_info(authority, ref)
    assert info['reasoning_effort'] == 'high'


def test_api_session_resume_local_info_matches_canonical_contract(monkeypatch):
    authority, ref, live = _make_api_env(
        sid='api-resume',
        row_model='acme/model-b',
        row_model_config={'gateway_runtime': {'model': 'acme/model-b', 'provider': 'custom:endpoint-b'}},
        monkeypatch=monkeypatch,
    )
    conn = object.__new__(AuthorityConnection)
    conn.authority = authority
    info = asyncio.run(conn._resume_local_info(ref, live, None, live_reconnect=False, inventory_may_follow=False))
    validated = CanonicalSnapshotInfo.model_validate(info)
    assert validated.desktop_protocol == CANONICAL_GATEWAY_PROTOCOL
    assert validated.model == 'acme/model-b'
    assert validated.provider == 'openrouter'

    # Read-only history mounts keep their minimal resume payload.
    history_live = SimpleNamespace(source=None, route='agent:main:api_server:dm:api-resume')
    history_info = asyncio.run(
        conn._resume_local_info(ref, history_live, None, live_reconnect=False, inventory_may_follow=False),
    )
    assert history_info == {'desktop_protocol': CANONICAL_GATEWAY_PROTOCOL}

    # Non-API messaging sessions stay on messaging_route_info (config default, not API persisted row).
    msg_live = SimpleNamespace(
        source=SessionSource(platform=Platform.TELEGRAM, chat_id='100', user_id='u1', chat_type='dm'),
        route='agent:main:telegram:dm:100',
    )
    authority.sessions['api-resume'] = msg_live
    msg_info = asyncio.run(
        conn._resume_local_info(ref, msg_live, None, live_reconnect=False, inventory_may_follow=False),
    )
    msg_validated = CanonicalSnapshotInfo.model_validate(msg_info)
    assert msg_validated.model == 'default-model'
    assert msg_validated.provider == 'openrouter'


def test_api_session_publish_settled_info_prefers_running_agent_over_stale_db(monkeypatch):
    from agent.compaction.context_compressor import ContextCompressor

    authority, ref, _live = _make_api_env(
        sid='api-settled',
        row_model='stale-db-model',
        row_model_config={'gateway_runtime': {'model': 'stale-db-model', 'provider': 'stale-provider'}},
        monkeypatch=monkeypatch,
    )
    # Simulate an API turn whose agent is not present in authority.agent(ref) yet/anymore.
    authority.agent = lambda _ref: None
    settled_agent = SimpleNamespace(
        model='fresh-runtime-model',
        provider='openai',
        requested_provider=None,
        base_url=None,
        api_mode='responses',
        reasoning_config={'effort': 'medium'},
        service_tier='',
        tools=[],
        _cached_system_prompt='sys',
        context_compressor=ContextCompressor(
            model='fresh-runtime-model', config_context_length=128_000, quiet_mode=True,
        ),
    )
    published: list[tuple[str, dict]] = []
    turn = SimpleNamespace(
        _approval_owner=(authority, ref.session_id, 1),
        _ctx=SimpleNamespace(inbound_message_id=None),
        _runner=authority.runner,
        _publish_execution=lambda event_type, payload: published.append((event_type, payload)),
    )
    publish_settled_info(turn, settled_agent)
    assert len(published) == 1
    event_type, payload = published[0]
    assert event_type == 'session.info'
    assert payload['model'] == 'fresh-runtime-model'
    assert payload['provider'] == 'openai'
    assert payload['lazy'] is False
    assert payload['context_length'] == 128000


def test_api_session_model_reset_uses_api_route_info(monkeypatch):
    from gateway import session_messaging_picks

    authority, ref, live = _make_api_env(
        sid='api-reset',
        row_model='acme/persisted-model',
        row_model_config={'gateway_runtime': {'model': 'acme/persisted-model', 'provider': 'provider-a'}},
        override=None,
        monkeypatch=monkeypatch,
    )

    async def _reset(_event, _ctx):
        return 'Model reset.'

    authority.runner._handle_model_reset = _reset
    row = SimpleNamespace(revision=1)
    fields = asyncio.run(session_messaging_picks._pick_model(authority, ref, live, {'model': 'reset'}, row))
    assert fields['model'] == 'acme/persisted-model'
    assert fields['note'] == 'Model reset.'


def test_api_session_info_default_config_auto_provider_and_direct_request(monkeypatch):
    # Cold session with neither persisted row nor api_settings falls back to config.yaml defaults.
    authority, ref, _live = _make_api_env(
        sid='api-default',
        config={'model': {'default': 'anthropic/claude-sonnet-4', 'provider': 'openrouter'}},
        monkeypatch=monkeypatch,
    )
    info = local_session_info(authority, ref)
    assert info['model'] == 'anthropic/claude-sonnet-4'
    assert info['provider'] == 'openrouter'

    # ``provider: auto`` (and legacy string ``model: ...`` configs) must omit ``provider`` rather than emit ``''``.
    authority_auto, ref_auto, _ = _make_api_env(
        sid='api-auto',
        config={'model': {'default': 'auto-default-model', 'provider': 'auto'}},
        monkeypatch=monkeypatch,
    )
    info_auto = local_session_info(authority_auto, ref_auto)
    assert info_auto['model'] == 'auto-default-model'
    assert 'provider' not in info_auto

    authority_str, ref_str, _ = _make_api_env(
        sid='api-legacy-str-cfg',
        config={'model': 'anthropic/claude-sonnet-4'},
        monkeypatch=monkeypatch,
    )
    info_str = local_session_info(authority_str, ref_str)
    assert info_str['model'] == 'anthropic/claude-sonnet-4'
    assert 'provider' not in info_str

    # Direct OpenAI-compatible client request (no model_routes alias, no persisted row yet).
    authority_req, ref_req, _ = _make_api_env(
        sid='api-direct-req',
        api_settings={'requested_model': 'gpt-4o', 'requested_provider': 'openai'},
        monkeypatch=monkeypatch,
    )
    info_req = local_session_info(authority_req, ref_req)
    assert info_req['model'] == 'gpt-4o'
    assert info_req['provider'] == 'openai'

    # Unhonored bare model recorded with route_source='global' must fall back to config defaults.
    authority_ignored, ref_ignored, _ = _make_api_env(
        sid='api-ignored-bare',
        config={'model': {'default': 'default-model', 'provider': 'openrouter'}},
        api_settings={
            'requested_runtime': {'model': 'gpt-4o', 'provider': ''},
            'route_source': 'global',
        },
        monkeypatch=monkeypatch,
    )
    info_ignored = local_session_info(authority_ignored, ref_ignored)
    assert info_ignored['model'] == 'default-model'
    assert info_ignored['provider'] == 'openrouter'


def test_turn_runner_finalize_turn_view_publishes_usage_and_api_settled_info(monkeypatch):
    from gateway import session_local_inventory, session_usage
    from gateway.run_turn_runner import TurnRunner

    usage_calls: list[tuple[object, bool]] = []
    settled_calls: list[object] = []
    monkeypatch.setattr(session_usage, 'publish_usage', lambda _t, a, *, record=False: usage_calls.append((a, record)))
    monkeypatch.setattr(session_local_inventory, 'publish_settled_info', lambda _t, a: settled_calls.append(a))

    initial_agent = SimpleNamespace(name='initial')
    final_agent = SimpleNamespace(name='settled')

    api_turn = object.__new__(TurnRunner)
    api_turn._ctx = SimpleNamespace(
        source=SessionSource(platform=Platform.API_SERVER, chat_id='api-1', user_id='api', chat_type='dm'),
        agent_holder=[final_agent],
    )
    api_turn._approval_owner = (SimpleNamespace(), 'api-1', 1)
    api_turn._finalize_turn_view(initial_agent, local_sinks=None)
    assert usage_calls == [(initial_agent, True)]
    assert settled_calls == [final_agent]

    usage_calls.clear()
    settled_calls.clear()
    msg_turn = object.__new__(TurnRunner)
    msg_turn._ctx = SimpleNamespace(
        source=SessionSource(platform=Platform.TELEGRAM, chat_id='100', user_id='u1', chat_type='dm'),
        agent_holder=[final_agent],
    )
    msg_turn._approval_owner = (SimpleNamespace(), 'tg-1', 1)
    msg_turn._finalize_turn_view(initial_agent, local_sinks=None)
    assert usage_calls == [(initial_agent, True)]
    assert settled_calls == []


def test_api_session_info_bare_custom_provider_and_legacy_model_config(tmp_path, monkeypatch):
    # Bare ``provider: custom`` with a base_url resolves to the matching named ``providers:`` entry.
    (tmp_path / 'config.yaml').write_text(
        'providers:\n  local-ollama:\n    base_url: http://127.0.0.1:11434/v1\n',
        encoding='utf-8',
    )
    authority, ref, _ = _make_api_env(
        sid='api-bare-custom-named',
        config={
            'model': {
                'default': 'default-local',
                'provider': 'custom',
                'base_url': 'http://127.0.0.1:11434/v1',
            },
        },
        row_model='llama3.3',
        monkeypatch=monkeypatch,
    )
    info = local_session_info(authority, ref)
    assert info['model'] == 'llama3.3'
    assert info['provider'] == 'custom:local-ollama'

    # An unnamed custom endpoint via model_routes keeps bare ``custom``.
    authority_anon, ref_anon, _ = _make_api_env(
        sid='api-bare-custom-anon',
        api_settings={
            'route': {
                'model': 'local-vllm-model',
                'provider': 'custom',
                'base_url': 'http://127.0.0.1:18080/v1',
            },
        },
        monkeypatch=monkeypatch,
    )
    info_anon = local_session_info(authority_anon, ref_anon)
    assert info_anon['model'] == 'local-vllm-model'
    assert info_anon['provider'] == 'custom'

    # Legacy rows with missing or malformed ``model_config`` still resolve without raising.
    authority_legacy, ref_legacy, _ = _make_api_env(
        sid='api-legacy-bad-json',
        rows={'api-legacy-bad-json': _make_row('legacy-model', '{not valid json')},
        monkeypatch=monkeypatch,
    )
    info_legacy = local_session_info(authority_legacy, ref_legacy)
    assert info_legacy['model'] == 'legacy-model'
    assert info_legacy['provider'] == 'openrouter'


@pytest.mark.parametrize(
    ('name', 'row_model', 'row_model_config', 'api_settings', 'override', 'expected'),
    [
        (
            'persisted_raw_row_ignores_gateway_runtime_provider',
            'acme/model-fast',
            {'gateway_runtime': {'model': 'acme/model-fast', 'provider': 'custom:endpoint-a'}},
            {},
            None,
            ('acme/model-fast', 'openrouter'),
        ),
        (
            'persisted_raw_row_beats_old_requested_provider',
            'acme/model-fast',
            {'gateway_runtime': {'model': 'acme/model-fast', 'provider': 'custom:endpoint-a'}},
            {'requested_model': 'acme/model-fast', 'requested_provider': 'custom:endpoint-a'},
            None,
            ('acme/model-fast', 'openrouter'),
        ),
        (
            'persisted_route_alias_uses_route_provider',
            'fast-alias',
            None,
            {},
            None,
            ('acme/real-fast', 'provider-a'),
        ),
        (
            'confirmed_lock_beats_row_and_override',
            'acme/model-fast',
            {'gateway_runtime': {'model': 'acme/model-fast', 'provider': 'custom:endpoint-a'}},
            {
                'confirmed_runtime_lock': True,
                'requested_model': 'locked-model',
                'requested_provider': 'provider-lock',
                'requested_runtime': {'model': 'locked-model', 'provider': 'provider-lock'},
            },
            {'model': 'override-model', 'provider': 'openai'},
            ('locked-model', 'provider-lock'),
        ),
        (
            'session_override_beats_persisted_row',
            'acme/model-fast',
            {'gateway_runtime': {'model': 'acme/model-fast', 'provider': 'custom:endpoint-a'}},
            {},
            {'model': 'gpt-5', 'provider': 'openai'},
            ('gpt-5', 'openai'),
        ),
        (
            'ignored_bare_model_uses_global_default',
            None,
            None,
            {
                'requested_runtime': {'model': 'gpt-4o', 'provider': ''},
                'route_source': 'global',
            },
            None,
            ('default-model', 'openrouter'),
        ),
    ],
)
def test_api_route_info_matches_select_agent_runtime_parity(
    name, row_model, row_model_config, api_settings, override, expected, monkeypatch,
):
    """Cold ``api_route_info`` reports the exact ``(model, provider)`` ``_select_agent_runtime`` executes."""
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.session_api_turn import api_route_info

    adapter = object.__new__(APIServerAdapter)
    adapter._model_name = 'hermes-agent'
    adapter._model_routes = {
        'fast-alias': {
            'model': 'acme/real-fast',
            'provider': 'provider-a',
            'base_url': 'http://127.0.0.1:9001/v1',
        },
    }
    adapter._last_resolved_model = {}
    monkeypatch.setattr(adapter, '_session_model_override_for', lambda _key: override)

    def _fake_apply_provider_runtime(runtime_kwargs, provider, *, target_model, required=False):
        if provider:
            runtime_kwargs['provider'] = provider
            return True
        return False

    monkeypatch.setattr(adapter, '_apply_provider_runtime', _fake_apply_provider_runtime)

    session_dict = {'model': row_model, 'model_config': row_model_config}
    locked = bool(api_settings.get('confirmed_runtime_lock'))
    if locked:
        route = api_settings.get('route')
        session_model = None
        requested_model = api_settings.get('requested_model')
        requested_provider = api_settings.get('requested_provider')
    else:
        stored_model = adapter._stored_session_model(session_dict)
        stored_route = adapter._resolve_route(stored_model)
        route = stored_route or api_settings.get('route')
        session_model = stored_model if (stored_model and stored_route is None) else None
        requested_model = api_settings.get('requested_model')
        requested_provider = api_settings.get('requested_provider')

    runtime_kwargs = {'provider': 'openrouter'}
    exec_model, _, _, _ = adapter._select_agent_runtime(
        runtime_kwargs,
        'default-model',
        requested_model=requested_model,
        requested_provider=requested_provider,
        route=route,
        session_model=session_model,
        confirmed_runtime_lock=locked,
        gateway_session_key='agent:main:api_server:dm:api-parity',
        session_id='api-parity',
    )
    exec_pair = (exec_model, runtime_kwargs.get('provider'))

    authority, ref, live = _make_api_env(
        sid=f'api-parity-{name}',
        config={'model': {'default': 'default-model', 'provider': 'openrouter'}},
        row_model=row_model,
        row_model_config=row_model_config,
        api_settings=api_settings,
        override=override,
        adapter=adapter,
        monkeypatch=monkeypatch,
    )
    reported = api_route_info(authority, ref, live)
    reported_pair = (reported['model'], reported['provider'])

    assert exec_pair == expected
    assert reported_pair == exec_pair
