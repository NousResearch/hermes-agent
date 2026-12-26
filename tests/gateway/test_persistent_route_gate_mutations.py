"""Canonical session mutations refuse GPT-6.3 Astra's ``persistent`` reasoning off an Astra route,
before anything is pinned: ``reasoning`` (prepare_reasoning), ``model --reasoning`` (prepare_model,
which deferred typed picks also commit through), ``config.set reasoning`` and launch overrides."""
import asyncio
import contextlib
import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from gateway import session_mutation_model as smm
from gateway import session_mutation_policy as smp
from persistence.core.errors import AuthorityRefusal

ASTRA = ('openai-codex', 'gpt-6.3-astra', 'https://chatgpt.com/backend-api/codex', 'codex_responses')
GPT62 = ('openai-codex', 'gpt-6.2', 'https://chatgpt.com/backend-api/codex', 'codex_responses')


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv('HOME', str(tmp_path))  # fake HOME: no real profile is read or written
    import agent.codex_service_tiers as tiers
    monkeypatch.setattr(tiers, 'codex_account_offers_persistent', lambda *a, **k: None)


class _Policy(SimpleNamespace):
    def config(self, authority=None, **_):
        return {'model': {}}


def _route(provider, model, base_url, api_mode):
    return smm._Route(provider, model, base_url, '', api_mode)


def _prepare_reasoning(monkeypatch, route, effort):
    import gateway.session_policy as sp
    pinned = []
    monkeypatch.setattr(sp, 'restore_policy', lambda data: _Policy(ignore_user_config=True))
    monkeypatch.setattr(sp, 'pin_reasoning_effort', lambda cfg, e, session=False: pinned.append(e))
    monkeypatch.setattr(smm, '_current_route', lambda a, l, o: ({}, _route(*route)))
    monkeypatch.setattr(smp, '_rebind', lambda *a, **k: {'ok': True})
    monkeypatch.setattr(smp, 'replace', lambda old, **k: old)
    prepared = {'snapshot': {'receipt': {'policy': {}, 'session_id': 's'}}}
    return asyncio.run(smp.prepare_reasoning(None, None, {'effort': effort}, prepared)), pinned


def test_reasoning_mutation_refuses_persistent_off_astra(monkeypatch):
    with pytest.raises(AuthorityRefusal) as exc:
        _prepare_reasoning(monkeypatch, GPT62, 'persistent')
    assert exc.value.reason == 'invalid_params' and exc.value.field == 'payload.effort'
    assert 'GPT-6.3 Astra' in exc.value.detail


def test_reasoning_mutation_pins_persistent_on_astra_and_other_levels_anywhere(monkeypatch):
    assert _prepare_reasoning(monkeypatch, ASTRA, 'persistent')[1] == ['persistent']
    assert _prepare_reasoning(monkeypatch, GPT62, 'max')[1] == ['max']


def _prepare_model(monkeypatch, target, reasoning):
    import gateway.session_policy as sp
    import hermes_cli.model_switch as ms
    provider, model, base_url, api_mode = target
    monkeypatch.setattr(sp, 'restore_policy', lambda data: _Policy(follows_profile=False,
                                                                     ignore_user_config=True))
    monkeypatch.setattr(smm, '_current_route', lambda a, l, o: ({}, _route(*ASTRA)))
    monkeypatch.setattr(smm, '_provider_resolution_config', lambda *a: {})
    result = SimpleNamespace(success=True, target_provider=provider, new_model=model,
                             base_url=base_url, api_mode=api_mode)
    monkeypatch.setattr(ms, 'switch_model', lambda **kw: result)
    monkeypatch.setattr(smm, '_alias_credential', lambda a, r: (None, None, None))

    async def no_guard(*a):
        return {'status': 'stop-here'}  # past the gate: nothing is built further in this unit test
    monkeypatch.setattr(smm, '_selection_guard_refusal', no_guard)
    prepared = {'snapshot': {'receipt': {'policy': {}, 'session_id': 's'}}}
    return asyncio.run(smm.prepare_model(None, None, {'model': model, 'reasoning': reasoning}, prepared))


def test_model_mutation_refuses_persistent_on_a_non_astra_target(monkeypatch):
    # The probe: Astra now, a pick of GPT-6.2 with Persistent was pinned and clamped to Max.
    with pytest.raises(AuthorityRefusal) as exc:
        _prepare_model(monkeypatch, GPT62, 'persistent')
    assert exc.value.field == 'payload.reasoning'


def test_model_mutation_accepts_persistent_onto_astra(monkeypatch):
    assert _prepare_model(monkeypatch, ASTRA, 'persistent') == {'status': 'stop-here'}
    assert _prepare_model(monkeypatch, GPT62, 'high') == {'status': 'stop-here'}


def test_tui_config_set_refuses_before_committing(monkeypatch):
    import gateway.session_setting_commands as ssc
    from gateway import session_tui_config as stc
    committed = []

    async def commit(*a):
        committed.append(a)
    monkeypatch.setattr(ssc, 'commit_reasoning_command', commit)
    monkeypatch.setattr(stc, '_authorize_write', lambda *a: None)
    # gateway.run's import-time recovery is not under test; only its profile scope is used here.
    monkeypatch.setitem(sys.modules, 'gateway.run',
                        SimpleNamespace(_profile_runtime_scope=lambda p: contextlib.nullcontext()))
    runner = SimpleNamespace(_reasoning_route=lambda key: (GPT62[0], GPT62[1], GPT62[3], GPT62[2]),
                             _apply_reasoning_selection=lambda *a, **k: 'applied')
    authority = SimpleNamespace(profile_id='/nonexistent-profile', runner=runner,
                                sessions={'s': SimpleNamespace(route='r')},
                                authorize=lambda *a: None)
    connection = SimpleNamespace(authority=authority, actor=None)
    ref = SimpleNamespace(session_id='s')
    with pytest.raises(AuthorityRefusal) as exc:
        asyncio.run(stc._set_command_setting(connection, ref, {'session_id': 's', 'key': 'reasoning',
                                                                'value': 'persistent'}))
    assert exc.value.reason == 'invalid_params' and not committed


@pytest.mark.parametrize('model,ok', [('gpt-6.3-astra', True), ('gpt-6.2', False)])
def test_launch_override_persistent_is_route_gated(model, ok):
    from gateway.session_policy import _apply_launch_overrides
    other = 'gpt-6.2-astra' if ok else 'gpt-6.3-astra'
    config = {'model': {'provider': 'openai-codex', 'default': other}}
    if ok:
        _apply_launch_overrides({'model': model, 'reasoning': 'persistent'}, config)
        assert config['agent']['reasoning_effort'] == 'persistent'
    else:
        from gateway.session_controls import _refusal_data

        for overrides, expected in [({}, None), ({model: 'low'}, 'low'), ({model: False}, 'none'),
                                    ({model: 'persistent'}, None)]:
            config['agent'] = {'reasoning_effort': 'persistent', 'reasoning_overrides': overrides}
            with pytest.raises(AuthorityRefusal) as exc:
                _apply_launch_overrides({'model': model, 'reasoning': 'persistent'}, config)
            assert _refusal_data(exc.value).get('model_reasoning_effort') == expected


def test_launch_override_accepts_codex_astra_persistent_on_claude_default_profile():
    from gateway.session_policy import _apply_launch_overrides
    config = {
        'model': {
            'provider': 'magpie',
            'default': 'claude/claude-opus-5-5',
            'base_url': 'http://127.0.0.1:3425/v1',
            'api_mode': 'chat_completions',
        }
    }
    _apply_launch_overrides(
        {'provider': 'openai-codex', 'model': 'gpt-6.3-astra', 'reasoning': 'persistent'},
        config,
    )
    assert config['model']['provider'] == 'openai-codex'
    assert config['agent']['reasoning_effort'] == 'persistent'


def test_model_mutation_unpins_persistent_without_erasing_profile_default(monkeypatch):
    import gateway.session_policy as sp
    import hermes_cli.model_switch as ms

    class _PersistentPolicy(SimpleNamespace):
        def config(self, authority=None, **_):
            return {
                'model': {'provider': ASTRA[0], 'default': ASTRA[1], 'base_url': ASTRA[2], 'api_mode': ASTRA[3]},
                'agent': {'reasoning_effort': 'persistent'},
            }

    captured = {}
    monkeypatch.setattr(sp, 'restore_policy', lambda data: _PersistentPolicy(
        follows_profile=False, ignore_user_config=False, config_secret_ref=None))
    monkeypatch.setattr(sp, 'profile_config', lambda authority: {'agent': {'reasoning_effort': 'persistent'}})
    monkeypatch.setattr(smm, '_current_route', lambda a, l, o: ({}, _route(*ASTRA)))
    monkeypatch.setattr(smm, '_provider_resolution_config', lambda *a: {})
    monkeypatch.setattr(ms, 'switch_model', lambda **kw: SimpleNamespace(
        success=True, target_provider=GPT62[0], new_model=GPT62[1], base_url=GPT62[2], api_mode=GPT62[3],
        api_key='', context_length=None,
    ))
    monkeypatch.setattr(ms, 'apply_model_selection', lambda model_cfg, res: {
        'provider': res.target_provider, 'default': res.new_model, 'base_url': res.base_url, 'api_mode': res.api_mode,
    })
    monkeypatch.setattr(smm, '_alias_credential', lambda a, r: (None, None, None))
    monkeypatch.setattr(smm, '_freeze_selected_provider', lambda *a: ({}, (), {}))
    monkeypatch.setattr(smm, 'bind_launch_key', None, raising=False)
    monkeypatch.setattr(sp, 'route_launch_key', lambda *a: None)
    monkeypatch.setattr(sp, 'bind_launch_key', lambda a, sid, pol, key, config_secrets=None: pol)

    async def no_guard(*a):
        return None
    monkeypatch.setattr(smm, '_selection_guard_refusal', no_guard)
    monkeypatch.setattr(smm, 'replace', lambda old, **kw: captured.update(kw) or old)
    monkeypatch.setattr(smm, 'asdict', lambda obj: {})

    prepared = {'snapshot': {'receipt': {'policy': {}, 'session_id': 's'}}}
    asyncio.run(smm.prepare_model(None, None, {'model': GPT62[1]}, prepared))
    config = json.loads(captured['config_json'])
    assert config['session_pins']['reasoning'] is False
    assert config['agent']['reasoning_effort'] == 'persistent'



@pytest.mark.parametrize(("follows_profile", "effort", "pin_persistent", "fallback"), [
    (True, "persistent", False, "medium"),
    (False, "persistent", False, "medium"),
    (True, "high", False, "high"),
    (True, "high", True, "high"),
])
def test_profile_reasoning_across_model_switch_and_resume(
    monkeypatch, tmp_path, follows_profile, effort, pin_persistent, fallback,
):
    from agent.transports.codex import _resolve_reasoning
    from gateway.session_policy import LocalSessionPolicy, pin_reasoning_effort, restore_policy
    from gateway.session_policy_refresh import refreshed_policy

    config = {
        "model": {"provider": ASTRA[0], "default": ASTRA[1], "base_url": ASTRA[2], "api_mode": ASTRA[3]},
        "agent": {"reasoning_effort": effort},
    }
    profile_file = tmp_path / "config.yaml"
    profile_file.write_text(json.dumps(config), encoding="utf-8")
    runner = SimpleNamespace()
    authority = SimpleNamespace(
        runner=runner, persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path)),
    )
    runner.session_authority = authority
    frozen_config = json.loads(json.dumps(config))
    if pin_persistent:
        pin_reasoning_effort(frozen_config, "persistent", session=True)
    policy = LocalSessionPolicy(
        source="gui", platform="desktop", cwd=str(tmp_path), model=ASTRA[1], toolsets=(),
        config_json=json.dumps(frozen_config), request_json=json.dumps({"follow_profile_config": follows_profile}),
        terminal_json=json.dumps({"TERMINAL_CWD": str(tmp_path)}),
    )

    def resolve_pick(**kwargs):
        return SimpleNamespace(
            success=True, target_provider=ASTRA[0], new_model=kwargs["raw_input"],
            base_url=ASTRA[2], api_mode=ASTRA[3], api_key="", context_length=None, resolved_via_alias="",
        )

    async def no_guard(*args):
        return None  # Don't probe a provider or ask a user to confirm a test model switch.

    monkeypatch.setattr(smm, "resolve_model_pick", resolve_pick)
    monkeypatch.setattr(smm, "_selection_guard_refusal", no_guard)

    def switch(current, target):
        def current_runtime(**kwargs):
            settings, model = current.effective(authority, secrets=False)
            return model, settings["model"]

        runner._resolve_session_agent_runtime = current_runtime
        prepared = {"snapshot": {"receipt": {"policy": asdict(current), "session_id": "s"}}}
        result = asyncio.run(smm.prepare_model(
            authority, SimpleNamespace(source=None, route="s"), {"model": target}, prepared,
        ))
        return restore_policy(result["policy"])

    def wire_effort(current):
        settings, model = current.effective(authority, secrets=False)
        return _resolve_reasoning(model, {
            **settings["model"], "is_codex_backend": True,
            "reasoning_config": current.current_reasoning_config(runner),
        })[0]

    switched = switch(policy, GPT62[1])
    assert switched.current_model(authority) == GPT62[1]
    assert wire_effort(switched) == fallback
    if follows_profile and effort == "persistent":
        # A later profile edit still takes effect without a new /reasoning command.
        profile_file.write_text(json.dumps({**config, "agent": {"reasoning_effort": "low"}}), encoding="utf-8")
        assert wire_effort(switched) == "low"
        profile_file.write_text(json.dumps(config), encoding="utf-8")
    resumed, _, _ = refreshed_policy(switched, config, {})
    assert resumed.current_model(authority) == GPT62[1]
    assert wire_effort(resumed) == fallback

    restored = switch(resumed, ASTRA[1])
    assert restored.current_reasoning_config(runner)["effort"] == effort
    assert json.loads(profile_file.read_text(encoding="utf-8")) == config
