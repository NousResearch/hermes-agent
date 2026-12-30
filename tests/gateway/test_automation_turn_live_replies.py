"""What a bot writes in a running automation turn is in the chat before the turn ends.

End to end through the session authority: a background notice wakes the bot, which works on, alone or with a
person who writes into that turn. The window that is open gets each reply as it is written, and a window
opened meanwhile reads it from history.
"""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, StreamingConfig
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_busy_controls import correct
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from gateway.session_local_recovery import local_history, prepare_history
from hermes_cli import plugins
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.gateway.test_plugin_local_silence import CAPABILITIES, PLUGIN, SILENT, WAKE
from tests.waiting import async_wait_until

BEFORE = 'Checking the finished job.'
ANSWER = 'Fair point, rewriting those lines.'
DONE = 'The new lines are in.'


@pytest.mark.asyncio
@pytest.mark.parametrize('final', [DONE, SILENT])
@pytest.mark.parametrize('verb', ['alone', 'steer', 'redirect'])
async def test_replies_reach_open_and_new_windows_while_the_turn_runs(verb, final, tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-fake-e2e')
    plugins._reset_plugin_managers_for_tests()
    loop = asyncio.get_running_loop()
    frames, midway, steps = [], {}, []

    def on_loop(coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, loop).result(timeout=10)

    def live_text():
        return ''.join(f['payload'].get('text') or '' for f in frames if f['type'] in ('message.delta', 'message.interim'))

    async def stored_replies():
        rows = local_history(authority, ref, await prepare_history(authority, ref))
        return [row['content'] for row in rows
                if row['role'] == 'assistant' and row['content'] and row.get('display_kind') != 'hidden']

    def person_writes():
        params = {'session_id': ref.session_id, 'text': 'Those lines are lazy.',
                  'execution_generation': authority.executing[ref.session_id]}
        person = SimpleNamespace(authority=authority, actor=actor)
        return on_loop(correct(person, ref, params, verb=verb))['status']

    def respond(_request):
        steps.append(1)
        # A steer waits for the running tool batch; a redirect cancels the model request it lands in.
        if len(steps) == 1:
            assert verb != 'steer' or person_writes() == 'queued'
            return ToolCall('todo_list', {}, text=BEFORE)
        if len(steps) == 2 and verb == 'redirect':
            midway['redirect'] = person_writes()
            return Text('A reply the redirect cancelled.', delay_per_chunk=0.2)
        if not midway.get('answered'):
            midway['answered'] = True
            return ToolCall('todo_list', {}, text=ANSWER)
        midway.update(live=live_text(), stored=on_loop(stored_replies()),
                      ended=any(f['type'] == 'message.complete' for f in frames))
        return Text(final, chunk_chars=3)

    with FakeLLMServer(respond) as model:
        write_hermes_home(tmp_path, model.base_url, extra_config=(
            'platform_toolsets: {tui: [todo]}\ntools: {tool_search: {enabled: "off"}}\n'
            f'plugins: {{entries: {{{PLUGIN}: {{allow_gateway_injection: true}}}}}}\n'))
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', streaming=StreamingConfig()))
        runner._running = True
        runner._gateway_loop = loop
        authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='fixture')
        try:
            actor = SessionActor('fixture', authority.profile_id, CAPABILITIES | {'session:control'}, 'fixture')
            ref = create_local_session(authority, actor, {
                'request_id': 'create', 'source': 'tui', 'cwd': str(tmp_path), 'model': MODEL_ID, 'toolsets': ['todo'],
            })
            live = authority.sessions[ref.session_id]
            live.event_stream.observers.add(lambda frame: frames.append(frame['params']))
            runner._install_plugin_message_injector()
            plugins.discover_plugins()
            ctx = plugins.PluginContext(plugins.PluginManifest(name=PLUGIN, key=PLUGIN, source='user'),
                                        plugins.get_plugin_manager())
            assert ctx.inject_message(WAKE, session_key=live.route)
            await async_wait_until(lambda: any(f['type'] == 'message.complete' for f in frames), timeout=30)
            await asyncio.wait_for(asyncio.shield(live.task), timeout=10)

            assert midway['ended'] is False
            assert BEFORE in midway['live'] and ANSWER in midway['live'], midway
            assert midway['stored'] == [BEFORE, ANSWER], midway

            complete = next(f['payload'] for f in frames if f['type'] == 'message.complete')
            assert complete['text'] == ('' if final == SILENT else final)
            assert SILENT not in live_text()
            assert await stored_replies() == [BEFORE, ANSWER, *([] if final == SILENT else [DONE])]
        finally:
            runner._clear_plugin_message_injector()
            runner.session_store.close_all_db_handles()
            plugins._reset_plugin_managers_for_tests()
