"""Desktop/TUI model and reasoning picks on a messaging chat (#141152).

``session.mutate`` ``model`` / ``reasoning`` on a Telegram chat a viewer opened was refused with
``runtime_coordination_required`` (only LOCAL sessions have a frozen policy), and the reasoning pill
never got a level. The pick is the chat's own ``/model`` / ``/reasoning`` override, so the chat's next
turn runs it and every viewer reads it back, also when the chat was compressed and the viewer named
the compression segment. Real GatewayRunner, SessionAuthority and SQLite store.
"""
import pytest

from gateway.run import GatewayRunner
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))


async def _compressed_chat(tmp_path):
    """A Telegram chat compressed once; the viewer resumes it by its segment id, as history pickers do."""
    import json
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='4242', user_id='u-4242', chat_type='dm')
    root = authority.register(source).session_id
    route = runner.session_store._generate_session_key(source)
    db = authority.persistence
    seed_messages(db, root, {'role': 'user', 'content': 'first'})
    db.lineage.publish_compression_child(root, CompressionChild(session_id='seg-1', source='telegram'),
                                         [NewMessage.from_live({'role': 'user', 'content': 'summary'})],
                                         require_compression_lease=False)
    assert runner.session_store.advance_compression_session(route, root, 'seg-1') is not None
    db.routing.record_session_peer('seg-1', source='telegram', user_id=source.user_id, session_key=route,
                                   chat_id=source.chat_id, chat_type='dm', origin_json=json.dumps(source.to_dict()))
    # The segment's own fences moved on (its turns ran there); the viewer holds the mount's.
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET runtime_revision=7, runtime_generation=3 WHERE id='seg-1'"))
    viewer = AuthorityConnection(authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'default', 'instance_id': 'owner',
        'capabilities': ['session:read', 'session:control']})
    resumed = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 'seg-1'}})
    assert resumed.get('result', {}).get('session_id') == root, resumed
    return runner, source, route, viewer, root, resumed['result']


def _mutate(sid, fences, operation, payload, request_id):
    return {'id': request_id, 'method': 'session.mutate', 'params': {
        'session_id': sid, 'request_id': request_id, 'operation': operation, 'payload': payload,
        'expected_revision': fences['revision'], 'expected_generation': fences['execution_generation']}}


@pytest.mark.asyncio
async def test_a_messaging_chat_opens_with_its_model_and_effort(tmp_path, monkeypatch):
    """Desktop paints the composer's model and effort pills from the resume reply's ``info``; a messaging
    chat builds no agent on open, so no later ``session.info`` fills them in (the pills stayed dots)."""
    import gateway.run as gateway_run
    monkeypatch.setattr(gateway_run, '_hermes_home', tmp_path)
    (tmp_path / 'config.yaml').write_text(
        'model:\n  default: cfg-model\n  provider: custom\n  base_url: http://127.0.0.1:9/v1\n'
        'agent:\n  reasoning_effort: high\n', encoding='utf-8')
    runner, _source, _route, viewer, _root, resumed = await _compressed_chat(tmp_path)
    try:
        info = resumed['info']
        assert (info.get('model'), info.get('reasoning_effort')) == ('cfg-model', 'high'), info
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_channel_codex_does_not_inherit_global_openai_endpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace
    runner, _, _, viewer, root, fences = await _compressed_chat(tmp_path)
    try:
        monkeypatch.setattr('gateway.run._load_gateway_config', lambda: {'model': {
            'default': 'gpt-6.3-astra', 'provider': 'openai-api', 'base_url': 'https://api.openai.com/v1'}})
        monkeypatch.setattr(runner, '_channel_override_for', lambda source: SimpleNamespace(
            model=None, provider='openai-codex'))
        picked = await viewer.dispatch(_mutate(root, fences, 'reasoning', {'effort': 'persistent'}, 'channel'))
        assert picked.get('result', {}).get('effort') == 'persistent', picked
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_reasoning_pick_on_a_compressed_messaging_chat_is_the_chats_next_turn_level(tmp_path):
    runner, source, route, viewer, root, fences = await _compressed_chat(tmp_path)
    try:
        before = await viewer.dispatch({'id': 2, 'method': 'session.info', 'params': {'session_id': root}})
        assert isinstance(before.get('result', {}).get('reasoning_effort'), str), before  # the pill resolves

        refused = await viewer.dispatch(_mutate('seg-1', fences, 'reasoning', {'effort': 'persistent'}, 'bad-effort'))
        assert refused.get('error', {}).get('data', {}).get('reason') == 'invalid_params', refused
        picked = await viewer.dispatch(_mutate('seg-1', fences, 'reasoning', {'effort': 'high'}, 'pick-high'))

        assert picked.get('result', {}).get('effort') == 'high', picked
        level = runner._resolve_session_reasoning_config(source=source, session_key=route, model='')
        assert level and level.get('effort') == 'high', level
        info = await viewer.dispatch({'id': 3, 'method': 'session.info', 'params': {'session_id': root}})
        assert info['result']['reasoning_effort'] == 'high', info
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_model_pick_on_a_messaging_chat_is_the_chats_next_turn_model(tmp_path, monkeypatch):
    from hermes_cli import model_selection_guards, model_switch
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model=k['raw_input'], target_provider='custom', base_url='http://127.0.0.1:9/v1'))
    monkeypatch.setattr(model_selection_guards, 'selection_warnings', lambda *a, **k: [])
    runner, source, route, viewer, root, fences = await _compressed_chat(tmp_path)
    try:
        refused = await viewer.dispatch(_mutate(root, fences, 'model',
                                                {'model': 'picked', 'reasoning': 'persistent'}, 'bad-combined'))
        assert refused.get('error', {}).get('data', {}).get('reason') == 'invalid_params', refused
        assert not runner.session_store.get_model_override(route)
        picked = await viewer.dispatch(_mutate(root, fences, 'model', {'model': 'picked', 'reasoning': 'low'}, 'pick'))

        assert picked.get('result', {}).get('model') == 'picked', picked
        assert runner._session_model_override(route)['model'] == 'picked'
        assert runner.session_store.get_model_override(route)['model'] == 'picked'  # survives a restart
        level = runner._resolve_session_reasoning_config(source=source, session_key=route, model='picked')
        assert level and level.get('effort') == 'low', level
        info = await viewer.dispatch({'id': 3, 'method': 'session.info', 'params': {'session_id': root}})
        assert (info['result']['model'], info['result']['reasoning_effort']) == ('picked', 'low'), info
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_messaging_pick_keeps_the_resolved_provider_on_failure(tmp_path, monkeypatch):
    import json
    from hermes_cli import model_switch
    runner, _, route, viewer, root, fences = await _compressed_chat(tmp_path)
    try:
        slug = 'google-ai-ultra'
        (tmp_path / 'auth.json').write_text(json.dumps({'credential_pool': {slug: [
            {'id': 'a', 'auth_type': 'oauth', 'last_status': 'dead', 'label': 'not an email'}]}}))
        monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
            success=False, target_provider=slug, provider_label='Google AI Ultra', error_message='No login'))
        reply = await viewer.dispatch(_mutate(root, fences, 'model', {'model': 'alias'}, 'pick'))
        assert reply['error']['data'] == {'reason': 'provider_reauth_required', 'field': slug,
                                         'detail': 'Google AI Ultra session expired. Sign in again.'}
        assert not runner.session_store.get_model_override(route)
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_messaging_pick_is_fenced_by_its_receipt_and_revision(tmp_path):
    """An exact retry of an older pick answers its stored receipt (the chat keeps the newer level); a
    reused request id with another payload and a retry on stale fences are refused, as on LOCAL."""
    runner, source, route, viewer, root, fences = await _compressed_chat(tmp_path)
    try:
        first = await viewer.dispatch(_mutate(root, fences, 'reasoning', {'effort': 'high'}, 'pick-a'))
        assert first['result']['revision'] == fences['revision'] + 1, first
        second = await viewer.dispatch(_mutate(root, first['result'], 'reasoning', {'effort': 'low'}, 'pick-b'))
        assert second['result']['revision'] == fences['revision'] + 2, second

        retried = await viewer.dispatch(_mutate(root, fences, 'reasoning', {'effort': 'high'}, 'pick-a'))

        assert retried.get('result') == first['result'], retried
        level = runner._resolve_session_reasoning_config(source=source, session_key=route, model='')
        assert level and level.get('effort') == 'low', level
        reused = await viewer.dispatch(_mutate(root, fences, 'reasoning', {'effort': 'medium'}, 'pick-a'))
        assert reused.get('error', {}).get('data', {}).get('reason') == 'admission_conflict', reused
        stale = await viewer.dispatch(_mutate(root, fences, 'reasoning', {'effort': 'medium'}, 'pick-c'))
        assert stale.get('error', {}).get('data', {}).get('reason') == 'revision_conflict', stale
        level = runner._resolve_session_reasoning_config(source=source, session_key=route, model='')
        assert level.get('effort') == 'low', level
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_cold_model_pick_resolves_against_the_chats_saved_provider(tmp_path, monkeypatch):
    """After a restart the chat's /model override lives only in the session store: a bare model pick
    resolves against that saved provider and base URL and keeps them, not config.yaml's provider."""
    from hermes_cli import model_selection_guards, model_switch
    seen = {}

    def switch(**k):
        seen.update(k)
        return model_switch.ModelSwitchResult(success=True, new_model=k['raw_input'],
                                              target_provider=k['current_provider'], base_url=k['current_base_url'])
    monkeypatch.setattr(model_switch, 'switch_model', switch)
    monkeypatch.setattr(model_selection_guards, 'selection_warnings', lambda *a, **k: [])
    runner, _source, route, viewer, root, fences = await _compressed_chat(tmp_path)
    saved = {'model': 'saved-model', 'provider': 'custom', 'base_url': 'http://127.0.0.1:9/v1'}
    runner.session_store.set_model_override(route, saved)
    assert runner._session_model_override(route) is None  # on disk only, as after a restart
    try:
        picked = await viewer.dispatch(_mutate(root, fences, 'model', {'model': 'picked'}, 'cold-pick'))

        assert picked.get('result', {}).get('model') == 'picked', picked
        assert (seen['current_provider'], seen['current_base_url']) == ('custom', 'http://127.0.0.1:9/v1'), seen
        stored = runner.session_store.get_model_override(route)
        assert (stored['model'], stored['provider'], stored['base_url']) == ('picked', 'custom', 'http://127.0.0.1:9/v1')
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_messaging_chats_effort_wire_is_clamped_for_its_api_mode(tmp_path, monkeypatch):
    """A chat on the Codex app-server route displays ``ultra`` on the wire, as that route sends it;
    clamping without the route's api_mode showed ``max``."""
    import gateway.run as gateway_run
    monkeypatch.setattr(gateway_run, '_hermes_home', tmp_path)
    (tmp_path / 'config.yaml').write_text(
        'model:\n  default: gpt-5.6\n  provider: openai-codex\n  api_mode: codex_app_server\n')
    runner, _source, _route, viewer, root, fences = await _compressed_chat(tmp_path)
    try:
        picked = await viewer.dispatch(_mutate(root, fences, 'reasoning', {'effort': 'ultra'}, 'pick-ultra'))
        assert picked.get('result', {}).get('effort') == 'ultra', picked

        info = await viewer.dispatch({'id': 3, 'method': 'session.info', 'params': {'session_id': root}})

        assert (info['result']['model'], info['result']['reasoning_effort_wire']) == ('gpt-5.6', 'ultra'), info
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()
