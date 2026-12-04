"""LOCAL silence owns only its rows, including recovery and post-tool text."""
import pytest

from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_read import conversation


def _agent(server, store):
    from run_agent import AIAgent
    return AIAgent(base_url=server.base_url, api_key='sk-fake-e2e', provider='custom', model='fake-model',
                   quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=['todo'],
                   session_id='owned', persistence=store)


@pytest.mark.parametrize('case', ['blank-repair', 'legacy-blank-repair', 'redactor', 'late-redactor', 'persist-override', 'post-tool'])
def test_owned_reply_paths(case, tmp_path, monkeypatch):
    from agent.reply_delivery import export_pending_reply
    from agent.turn_finalizer import _close_transcript_tail
    from gateway.reply_delivery import settle_local_reply
    from tests.agent.test_hold_stream_agent import _text_after_tool_call
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    script = _text_after_tool_call() if case == 'post-tool' else [Text('Normal answer.')]
    with FakeLLMServer(script) as server:
        write_hermes_home(tmp_path, server.base_url)
        with open_persistence(profile_scope(home=tmp_path)) as store:
            agent = _agent(server, store)
            if case in ('blank-repair', 'legacy-blank-repair', 'redactor', 'late-redactor'):
                store.sessions.create(NewSession(session_id='owned', source='cli'))
                agent._hold_silence_reply = True
                agent._current_turn_id = 'fixture-turn'
                row = {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'id': 'call', 'type': 'function', 'function': {'name': 'todo_list', 'arguments': '{}'}}]}
                if case == 'redactor':
                    row.update(content='Redactor withheld answer.', display_kind='hidden')
                messages = [{'role': 'user', 'content': 'wake'}, row]
                if case == 'legacy-blank-repair':
                    agent._hold_silence_reply = False
                agent._flush_messages_to_session_db(messages)
                agent._hold_silence_reply = True
                if case in ('blank-repair', 'legacy-blank-repair', 'late-redactor'):
                    _close_transcript_tail(agent, messages, '[SILENT]', False, False)
                    if case == 'late-redactor':
                        from agent.stream_delivery import withhold_held_row
                        agent._hold_stream = True
                        withhold_held_row(agent, row)
                    agent._flush_messages_to_session_db(messages)
                result = {'session_id': 'owned', 'messages': messages, 'current_turn_user_idx': 0}
                export_pending_reply(agent, result)
                settle_local_reply(store, result, case in ('blank-repair', 'legacy-blank-repair'))
                saved = conversation(store, 'owned')[-1]
                assert saved.get('display_kind') == 'hidden', saved
                assert 'pending_silence_turn' not in (saved.get('display_metadata') or {})
                if case in ('redactor', 'late-redactor'):
                    assert 'settled_silence_turn' not in (saved.get('display_metadata') or {})
            else:
                shown = []
                agent.stream_delta_callback = shown.append
                result = agent.run_conversation('API guidance\nClean wake', hold_silence_reply=True,
                                                persist_user_message='Clean wake',
                                                persist_user_display_kind='internal_notification')
                assert not [text for text in shown if text], shown
                # The typed user boundary can be absent after applying the persist override.
                result.pop('current_turn_user_idx', None)
                result.pop('silence_row_id', None)
                export_pending_reply(agent, result)
                settle_local_reply(store, result, False)
                rows = conversation(store, 'owned')
                assert all(row.get('display_kind') != 'hidden' for row in rows if row['role'] == 'assistant'), rows
                assert any(row['content'] == 'Clean wake' for row in rows if row['role'] == 'user')


def test_codex_commentary_rows_share_the_completed_turn_verdict(tmp_path, monkeypatch):
    from agent.transports.codex_app_server_session import CodexAppServerSession, TurnResult
    from gateway.reply_delivery import settle_local_reply
    from tests.agent.test_codex_app_server_integration import _make_codex_agent
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(CodexAppServerSession, 'ensure_started', lambda self: 'fixture-thread')
    def run_turn(self, user_input, **kwargs):
        return TurnResult(final_text='Final answer.', projected_messages=[
            {'role': 'assistant', 'content': 'Codex commentary.'},
            {'role': 'assistant', 'content': 'Final answer.'}],
            thread_id='fixture-thread', turn_id='fixture-provider-turn')
    monkeypatch.setattr(CodexAppServerSession, 'run_turn', run_turn)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        agent = _make_codex_agent(enabled_toolsets=['todo'], session_id='owned', persistence=store)
        result = agent.run_conversation('wake', persist_user_display_kind='internal_notification', hold_silence_reply=True)
        settle_local_reply(store, result, False, session_id='owned')
        assistants = [row for row in conversation(store, 'owned') if row['role'] == 'assistant']
        assert [row['content'] for row in assistants] == ['Codex commentary.', 'Final answer.']
        assert all(row.get('display_kind') != 'hidden' for row in assistants)
        assert all('pending_silence_turn' not in row.get('display_metadata', {}) for row in assistants)
