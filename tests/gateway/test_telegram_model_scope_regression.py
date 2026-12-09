"""Delayed Telegram model callbacks must re-enter their owning profile's scope."""
import types
from unittest.mock import AsyncMock

import hermes_yaml as yaml
import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from plugins.platforms.telegram.adapter import TelegramAdapter


class PickerCapture:
    def __init__(self):
        self.callback = None

    async def send_model_picker(self, *, on_model_selected, **kwargs):
        self.callback = on_model_selected
        return types.SimpleNamespace(success=True)


def runner_for(adapter, multiplex, home):
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.config = types.SimpleNamespace(multiplex_profiles=multiplex)
    runner._voice_mode = {}
    runner._session_model_overrides = {}
    runner._running_agents = {}
    if multiplex:
        runner._resolve_profile_home_for_source = lambda source: home
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize('profile', ['alpha', 'beta'])
@pytest.mark.parametrize('button', ['mm:0', 'mc:0'])
@pytest.mark.parametrize('activated_late', [False, True])
@pytest.mark.parametrize('foreign_ambient', [False, True])
@pytest.mark.parametrize('missing', [False, True])
@pytest.mark.parametrize('routed', [False, True])
async def test_telegram_model_switch_profile_scope(tmp_path, monkeypatch, profile, button, activated_late, foreign_ambient, missing, routed):
    import gateway.run as gateway_run
    import hermes_constants
    import hermes_cli.model_switch as switch
    import tui_gateway.launch_profile_policy as policy
    from agent.secret_scope import set_multiplex_active

    home = tmp_path / profile
    home.mkdir()
    launch_home = tmp_path / 'launch' if routed else home
    if routed:
        launch_home.mkdir()
        if not missing:
            (home / '.env').write_text('GOOGLE_API_KEY=synthetic-' + profile + '\n')
    (home / 'config.yaml').write_text(yaml.safe_dump({'model': {'default': 'old-model', 'provider': 'openrouter'}}))
    # Launch credential is injected by the service, not present in a .env file.
    monkeypatch.setenv('GOOGLE_API_KEY', 'synthetic-other-profile')
    plugin = home / 'plugins' / 'google'
    plugin.mkdir(parents=True)
    (plugin / 'plugin.yaml').write_text('name: google\nkind: model-provider\n')
    (plugin / '__init__.py').write_text(
        "from providers import register_provider\n"
        "from providers.base import ProviderProfile\n"
        "register_provider(ProviderProfile(name='gemini', display_name='Google', "
        "env_vars=('GOOGLE_API_KEY', 'GEMINI_API_KEY'), auth_type='api_key', "
        "api_mode='chat_completions', base_url='https://generativelanguage.googleapis.com/v1beta'))\n"
    )
    monkeypatch.setattr(gateway_run, '_hermes_home', launch_home)
    monkeypatch.setattr(hermes_constants, 'get_process_hermes_home', lambda: launch_home)
    monkeypatch.setattr(policy, '_snapshot', {'GOOGLE_API_KEY': 'synthetic-launch'} if routed else ({} if missing else {'GOOGLE_API_KEY': 'synthetic-' + profile}))
    monkeypatch.setattr('hermes_cli.model_switch_providers.list_picker_providers', lambda **kw: [{'slug': 'gemini', 'name': 'Google', 'models': ['gemini-2.5-flash']}])
    monkeypatch.setattr('agent.models_dev.fetch_models_dev', dict)
    # No network: keep real routing and credential resolution, stub validation and metadata.
    from hermes_cli import runtime_provider
    actual_resolve = runtime_provider.resolve_runtime_provider
    seen_scopes = []
    def observe_runtime(**kwargs):
        from agent.secret_scope import current_secret_scope
        seen_scopes.append(current_secret_scope() is not None)
        return actual_resolve(**kwargs)
    monkeypatch.setattr(runtime_provider, 'resolve_runtime_provider', observe_runtime)
    monkeypatch.setattr(switch, '_validate_switch', lambda st: None)
    monkeypatch.setattr(switch, '_build_switch_result', lambda st: switch.ModelSwitchResult(success=True, new_model=st.new_model, target_provider=st.target_provider, api_key=st.api_key, base_url=st.base_url, api_mode=st.api_mode, provider_label='Google'))
    monkeypatch.setattr('hermes_cli.model_selection_guards.combined_selection_warning', lambda *a, **k: None)
    monkeypatch.setattr('hermes_cli.context_switch_guard.enrich_model_switch_warnings_for_gateway', lambda *a, **k: None)

    capture = PickerCapture()
    runner = runner_for(capture, routed, home)
    runner._delivery_adapter_for = lambda source: capture
    runner._commit_model_switch = AsyncMock(return_value='synthetic switch committed')
    runner._commit_model_switch_locked = AsyncMock(return_value='synthetic switch committed')
    runner._model_selection_guard_reply = AsyncMock(return_value=(False, None))
    event = MessageEvent(text='/model', message_type=MessageType.TEXT, source=SessionSource(platform=Platform.TELEGRAM, chat_id='12345', chat_type='dm'))
    set_multiplex_active(not activated_late)
    try:
        # Drive the real idle slash dispatch, then tap in a later Telegram update.
        handled, reply = await runner._hm_dispatch_canonical_command(event, event.source, 'k', 'model')
        assert handled and reply is None
        if activated_late:
            set_multiplex_active(True)
        adapter = TelegramAdapter(PlatformConfig(enabled=True, token='test-token'))
        adapter._bot = AsyncMock()
        adapter._edit_result_text = AsyncMock()
        adapter._model_picker_state['12345'] = {'model_list': ['gemini-2.5-flash'], 'selected_provider': 'gemini', 'on_model_selected': capture.callback}
        query = types.SimpleNamespace(answer=AsyncMock())
        from agent.secret_scope import current_secret_scope, set_secret_scope, reset_secret_scope
        token = set_secret_scope({'GOOGLE_API_KEY': 'synthetic-foreign'}) if foreign_ambient else None
        try:
            await adapter._handle_model_picker_callback(query, button, '12345')
            assert current_secret_scope() == ({'GOOGLE_API_KEY': 'synthetic-foreign'} if foreign_ambient else None)
        finally:
            if token is not None:
                reset_secret_scope(token)
        reply = adapter._edit_result_text.await_args.args[1]
        assert seen_scopes == [True]
        if missing:
            assert 'not connected' in reply
            runner._commit_model_switch.assert_not_awaited()
        else:
            assert reply == 'synthetic switch committed'
            runner._commit_model_switch.assert_awaited_once()
            assert runner._commit_model_switch.await_args.args[0].api_key == 'synthetic-' + profile
            assert runner._commit_model_switch.await_args.args[0].base_url == 'https://generativelanguage.googleapis.com/v1beta'
        # The typed route goes through the same dispatcher but not the delayed callback.
        event.text = '/model gemini-2.5-flash --provider gemini'
        token = set_secret_scope({'GOOGLE_API_KEY': 'synthetic-foreign'}) if foreign_ambient else None
        try:
            handled, typed_reply = await runner._hm_dispatch_canonical_command(event, event.source, 'k', 'model')
        finally:
            if token is not None:
                reset_secret_scope(token)
        assert handled
        assert seen_scopes == [True, True]
        if missing:
            assert 'not connected' in typed_reply
            runner._commit_model_switch_locked.assert_not_awaited()
        else:
            assert typed_reply == 'synthetic switch committed'
            assert runner._commit_model_switch_locked.await_args.args[0].api_key == 'synthetic-' + profile
    finally:
        set_multiplex_active(False)
