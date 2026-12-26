"""A resumed canonical session renders through main's display projection (TUI parity, PR #106742).

Main's TUI sidecar answered ``session.resume`` with ``tui_gateway.session_history._history_to_messages``:
compaction handoffs stripped, ``/steer`` rows unwrapped to the user's words, tool rows labelled from the
paired assistant ``tool_calls``. The canonical snapshot carries raw stored rows (the controls need their
``content``/``row_id``), so a client that renders asks for ``display_projection`` and receives the same
projection main produced, alongside the raw rows.
"""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from persistence.conversation.messages import ConversationRequest
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import async_wait_until


async def _native(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    native = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': 'native',
        'profile_id': str(tmp_path), 'instance_id': 'owner'})
    return store.persistence, native


def _seed(db):
    from agent.context_compressor import SUMMARY_PREFIX
    from agent.prompt_builder import steer_user_row
    seed_session(db, 'old-tui', 'tui', model='fake-model')
    seed_messages(db, 'old-tui', {'role': 'user', 'content': SUMMARY_PREFIX
                                  + '\nUser Messages (verbatim, newest first)\nEND OF CONTEXT SUMMARY'})
    seed_messages(db, 'old-tui', {'role': 'user', 'content': 'run the tool'})
    seed_messages(db, 'old-tui', {'role': 'assistant', 'content': '', 'tool_calls': [{
        'id': 'call_1', 'type': 'function',
        'function': {'name': 'read_file', 'arguments': json.dumps({'path': 'notes.txt'})}}]})
    seed_messages(db, 'old-tui', {'role': 'tool', 'content': 'file body', 'tool_name': 'read_file',
                                  'tool_call_id': 'call_1'})
    steer = steer_user_row('focus on the numbers')
    seed_messages(db, 'old-tui', {'role': 'user', 'content': steer['content'], 'display_kind': steer['display_kind']})
    seed_messages(db, 'old-tui', {'role': 'assistant', 'content': 'done'})
    db.sessions.end('old-tui', 'tui_shutdown')


@pytest.mark.asyncio
async def test_resume_display_projection_matches_main(tmp_path, monkeypatch):
    db, native = await _native(tmp_path, monkeypatch)
    _seed(db)
    reply = await native.dispatch({'id': 1, 'method': 'session.resume',
                                   'params': {'session_id': 'old-tui', 'display_projection': True}})
    assert 'result' in reply, reply
    result = reply['result']
    shown = result['display_messages']
    # Main's projection, byte-for-byte, over the same stored rows.
    from tui_gateway import server
    raw = conversation(db, 'old-tui', ConversationRequest(include_row_ids=True))
    assert shown == server._history_to_messages(raw, profile_home=str(tmp_path))
    texts = json.dumps(shown)
    assert 'CONTEXT COMPACTION' not in texts and 'END OF CONTEXT SUMMARY' not in texts
    assert 'OUT-OF-BAND' not in texts
    steer = [m for m in shown if m.get('display_kind') == 'steer']
    assert [m['text'].strip() for m in steer] == ['focus on the numbers']
    tool = next(m for m in shown if m['role'] == 'tool')
    assert (tool['name'], tool['context']) == ('read_file', 'notes.txt')
    # The raw rows stay for rewind targeting (content + row_id).
    assert all('row_id' in m for m in result['messages'])
    assert result['message_count'] == len(result['messages'])


@pytest.mark.asyncio
async def test_resume_without_projection_is_unchanged(tmp_path, monkeypatch):
    db, native = await _native(tmp_path, monkeypatch)
    _seed(db)
    reply = await native.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 'old-tui'}})
    assert 'result' in reply, reply
    assert 'display_messages' not in reply['result']


@pytest.mark.asyncio
async def test_the_loop_runs_while_a_resume_projects_its_transcript(tmp_path, monkeypatch):
    """The projection of a long chat must not hold every other client of this gateway: it only
    finishes here once an unrelated coroutine has run, and its rows still reach the reply unchanged."""
    from gateway import session_controls
    db, native = await _native(tmp_path, monkeypatch)
    _seed(db)
    project, started, ticked = session_controls.display_projection, threading.Event(), threading.Event()
    progressed = []

    def held(rows, profile_home):
        started.set()
        progressed.append(ticked.wait(5))
        return project(rows, profile_home)

    async def unrelated():
        await async_wait_until(started.is_set)
        ticked.set()

    monkeypatch.setattr(session_controls, 'display_projection', held)
    ticker = asyncio.create_task(unrelated())
    reply = await native.dispatch({'id': 1, 'method': 'session.resume',
                                   'params': {'session_id': 'old-tui', 'display_projection': True}})
    await ticker
    assert progressed == [True]
    raw = conversation(db, 'old-tui', ConversationRequest(include_row_ids=True))
    assert reply['result']['display_messages'] == project(raw, str(tmp_path))


@pytest.mark.asyncio
async def test_a_chat_deleted_while_its_resume_projects_answers_not_found(tmp_path, monkeypatch):
    from gateway import session_controls
    db, native = await _native(tmp_path, monkeypatch)
    _seed(db)
    other = session_controls.AuthorityConnection(native.authority, object(), {
        'provider': 'local', 'user_id': 'native', 'profile_id': str(tmp_path), 'instance_id': 'owner'})
    read = (await other.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 'old-tui'}}))['result']
    project, started, deleted = session_controls.display_projection, threading.Event(), threading.Event()

    def held(rows, profile_home):
        started.set()
        assert deleted.wait(10)
        return project(rows, profile_home)

    monkeypatch.setattr(session_controls, 'display_projection', held)
    resume = asyncio.create_task(native.dispatch({'id': 2, 'method': 'session.resume', 'params': {
        'session_id': 'old-tui', 'display_projection': True}}))
    await async_wait_until(started.is_set)
    gone = await other.dispatch({'id': 3, 'method': 'session.mutate', 'params': {
        'session_id': 'old-tui', 'request_id': 'delete', 'expected_revision': read['revision'],
        'expected_generation': read['execution_generation'], 'operation': 'delete', 'payload': {}}})
    deleted.set()
    assert 'result' in gone, gone
    assert (await resume)['error']['data']['reason'] == 'not_found'
