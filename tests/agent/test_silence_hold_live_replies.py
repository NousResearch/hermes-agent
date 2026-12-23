"""An automation turn shows what the bot writes while it works; only a turn with nothing to say stays quiet.

The LOCAL silence hold kept every word of a turn that a finished job or another bot started until the turn's
verdict. Those turns can be real work: the page stayed blank for minutes or hours, and a person who wrote into
one got no visible answer until it ended, while the Bots sidebar already previewed that answer.
"""
import pytest

from gateway.reply_delivery import settle_local_reply
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tests.agent.test_silence_reply_ownership import _agent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.fixtures.storage_read import conversation

UPDATE = 'Checking the finished job.'
ANSWER = 'Fair point, rewriting those lines.'
DONE = 'The new lines are in.'
SILENT = '[SILENT]'
PERSON = 'Those lines are lazy.'


def _watch(agent):
    """Every piece of reply text the agent hands a viewer, streamed or as an interim message."""
    shown = []
    agent.stream_delta_callback = lambda text: shown.append(text or '')
    agent.interim_assistant_callback = lambda text, *, already_streamed=False: shown.append('' if already_streamed else text)
    return shown


def _words(shown):
    return ' '.join(''.join(shown).split())


def _replies(store):
    """Each stored assistant row's text ('' for a bare tool call) and display kind, in order."""
    return [(row['content'] or '', row.get('display_kind')) for row in conversation(store, 'owned') if row['role'] == 'assistant']


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    return tmp_path


@pytest.mark.parametrize('final', [DONE, SILENT])
def test_progress_shows_while_the_turn_works_and_the_rest_waits(final, home):
    steps, midway = [], {}

    def respond(_request):
        steps.append(1)
        if len(steps) == 1:
            return ToolCall('todo_list', {})
        if len(steps) == 2:
            return ToolCall('todo_list', {}, text=UPDATE)
        midway.update(shown=_words(shown), rows=_replies(store))
        return Text(final, chunk_chars=3)

    with FakeLLMServer(respond) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            result = agent.run_conversation('wake', hold_silence_reply=True, persist_user_display_kind='process_complete')
            assert midway == {'shown': UPDATE, 'rows': [('', 'hidden'), (UPDATE, None)]}
            assert _words(shown) == UPDATE  # the closing message still waits for the verdict
            settle_local_reply(store, result, final == SILENT)
            rest = 'hidden' if final == SILENT else None
            assert _replies(store) == [('', rest), (UPDATE, None), (final, rest)]


def test_a_turn_with_nothing_to_say_leaves_no_trace(home):
    with FakeLLMServer([ToolCall('todo_list', {}), Text(SILENT, chunk_chars=3)]) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            result = agent.run_conversation('wake', hold_silence_reply=True, persist_user_display_kind='process_complete')
            settle_local_reply(store, result, True)
            assert not ''.join(shown), shown
            assert _replies(store) == [('', 'hidden'), (SILENT, 'hidden')]


@pytest.mark.parametrize('words', [UPDATE, SILENT, ''])
def test_codex_progress_counts_as_words(words, home):
    """A Codex row keeps its progress in ``codex_message_items`` beside a blank ``content``."""
    items = [{'type': 'message', 'phase': 'commentary', 'content': [{'type': 'output_text', 'text': words}]}] if words else []
    row = {'role': 'assistant', 'content': '', 'codex_message_items': items, 'tool_calls': [
        {'id': 'call', 'type': 'function', 'function': {'name': 'todo_list', 'arguments': '{}'}}]}
    with FakeLLMServer([]) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            store.sessions.create(NewSession(session_id='owned', source='cli'))
            agent = _agent(server, store)
            shown = _watch(agent)
            agent._hold_silence_reply, agent._current_turn_id = True, 'fixture-turn'
            agent._fire_streamed_codex_commentary(words)
            agent._flush_messages_to_session_db([{'role': 'user', 'content': 'wake'}, row])
            assert _words(shown) == (UPDATE if words == UPDATE else '')
            assert _replies(store) == [('', None if words == UPDATE else 'hidden')]


@pytest.mark.parametrize('final', [DONE, SILENT])
@pytest.mark.parametrize('verb', ['steer', 'redirect'])
def test_a_turn_a_person_joined_streams_like_any_other(verb, final, home):
    steps, midway = [], {}

    def respond(_request):
        steps.append(1)
        # A steer waits for the running tool batch; a redirect cancels the model request it lands in.
        if len(steps) == 1:
            if verb == 'steer':
                assert agent.steer(PERSON)
            return ToolCall('todo_list', {})
        if len(steps) == 2 and verb == 'redirect':
            assert agent.redirect(PERSON)
            return Text('A reply the redirect cancelled.', delay_per_chunk=0.2)
        if not midway.get('answered'):
            midway['answered'] = True
            return ToolCall('todo_list', {}, text=ANSWER)
        if len(midway) == 1:
            midway.update(shown=_words(shown), rows=_replies(store))
            return ToolCall('todo_list', {})
        return Text(final, chunk_chars=3)

    with FakeLLMServer(respond) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            result = agent.run_conversation('wake', hold_silence_reply=True, persist_user_display_kind='process_complete')
            assert midway['shown'] == ANSWER
            cancelled = [('', 'hidden')] if verb == 'redirect' else []  # the reply a redirect cut off is never shown
            assert midway['rows'] == [('', 'hidden'), *cancelled, (ANSWER, None)]
            assert _words(shown) == (ANSWER if final == SILENT else f'{ANSWER} {DONE}')
            settle_local_reply(store, result, final == SILENT)
            # What came before the person's message stays with the verdict, and so does the marker itself.
            rest = 'hidden' if final == SILENT else None
            assert _replies(store) == [('', rest), *cancelled, (ANSWER, None), ('', None), (final, rest)]
            assert all('pending_silence_turn' not in (row.get('display_metadata') or {}) for row in conversation(store, 'owned'))


def test_joining_one_turn_does_not_open_the_next(home):
    steps = []

    def respond(_request):
        steps.append(1)
        if len(steps) == 1:
            assert agent.steer(PERSON)
            return ToolCall('todo_list', {})
        return Text(DONE if len(steps) == 2 else 'The second job passed.', chunk_chars=3)

    with FakeLLMServer(respond) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            first = agent.run_conversation('wake', hold_silence_reply=True, persist_user_display_kind='process_complete')
            settle_local_reply(store, first, False)
            assert _words(shown) == DONE
            shown.clear()
            agent.run_conversation('wake again', hold_silence_reply=True, conversation_history=first['messages'],
                                   persist_user_display_kind='process_complete')
            assert not ''.join(shown), shown
            assert _replies(store)[-1] == ('The second job passed.', 'hidden')
