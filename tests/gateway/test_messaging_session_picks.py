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
async def test_a_reasoning_pick_on_a_compressed_messaging_chat_is_the_chats_next_turn_level(tmp_path):
    runner, source, route, viewer, root, fences = await _compressed_chat(tmp_path)
    try:
        before = await viewer.dispatch({'id': 2, 'method': 'session.info', 'params': {'session_id': root}})
        assert isinstance(before.get('result', {}).get('reasoning_effort'), str), before  # the pill resolves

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
@pytest.mark.parametrize('scope', ['global', 'session'])
async def test_explicit_messaging_model_scope_controls_profile_persistence(tmp_path, monkeypatch, scope):
    from hermes_cli import model_selection_guards, model_switch
    from hermes_cli.config import read_user_config_raw
    path = tmp_path / 'config.yaml'
    path.write_text('model: {default: original, provider: custom}\n')
    before = path.read_bytes()
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model=k['raw_input'], target_provider='custom', base_url='http://127.0.0.1:9/v1'))
    monkeypatch.setattr(model_selection_guards, 'selection_warnings', lambda *a, **k: [])
    runner, _source, route, viewer, root, fences = await _compressed_chat(tmp_path)
    try:
        picked = await viewer.dispatch(_mutate(root, fences, 'model', {'model': 'picked', 'scope': scope}, 'pick'))
        assert picked.get('result', {}).get('model') == 'picked', picked
        if scope == 'global':
            config = read_user_config_raw(path)
            assert config['model']['default'] == 'picked'
            from hermes_cli.config import atomic_config_replace
            config['model']['default'] = 'newer'
            atomic_config_replace(path, config)
            newer = path.read_bytes()
            retried = await viewer.dispatch(_mutate(root, fences, 'model', {'model': 'picked', 'scope': scope}, 'pick'))
            assert retried['result'] == picked['result'], retried
            assert path.read_bytes() == newer
        else:
            assert runner._session_model_override(route)['model'] == 'picked'
            assert path.read_bytes() == before
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_refused_messaging_receipt_does_not_persist_global_default(tmp_path, monkeypatch):
    from hermes_cli import model_selection_guards, model_switch
    from persistence.core.errors import AuthorityRefusal
    path = tmp_path / 'config.yaml'
    path.write_text('model: {default: original, provider: custom}\n')
    before = path.read_bytes()
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model=k['raw_input'], target_provider='custom', base_url='http://127.0.0.1:9/v1'))
    monkeypatch.setattr(model_selection_guards, 'selection_warnings', lambda *a, **k: [])
    runner, _source, _route, viewer, root, fences = await _compressed_chat(tmp_path)

    def refuse(*args, **kwargs):
        raise AuthorityRefusal('revision_conflict')

    monkeypatch.setattr(type(viewer.authority.persistence.runtime), 'commit_chat_pick', refuse)
    try:
        picked = await viewer.dispatch(_mutate(root, fences, 'model', {'model': 'picked', 'scope': 'global'}, 'pick'))
        assert picked['error']['data']['reason'] == 'revision_conflict', picked
        assert path.read_bytes() == before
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
