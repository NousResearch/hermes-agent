"""A chat started on Desktop that a messaging app continues stays filed where it was started (#173114).

Its row's ``source`` must name the app: replies, recovery and permissions follow it. Filing reads
``created_source``. A command the person types on Desktop is not held to the app's admin list, and one
written in the app still is.
"""
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.gateway.test_slash_exec_messaging_owned_session import _RecordingAdapter

PHONE = '+15550001'


@pytest_asyncio.fixture
async def agents(tmp_path, monkeypatch):
    """Two agents, each with its own home and gateway state; Signal lets only somebody else run commands."""
    from gateway import run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    made = {}
    for name in ('ada', 'bob'):
        home, folder = tmp_path / name, tmp_path / f'{name}-work'
        home.mkdir()
        folder.mkdir()
        (home / 'config.yaml').write_text(
            'model: {default: fake-model, provider: custom, base_url: "http://127.0.0.1:9/v1"}\n'
            'gateway: {multiplex_profiles: false}\n'
            f'quick_commands: {{end: {{type: exec, command: "echo {name} in $PWD"}}}}\n')
        monkeypatch.setenv('HERMES_HOME', str(home))
        monkeypatch.setattr(run, '_hermes_home', home)
        monkeypatch.setenv('SIGNAL_ALLOWED_USERS', PHONE)
        runner = run.GatewayRunner(GatewayConfig(
            sessions_dir=tmp_path / f'{name}-sessions', multiplex_profiles=False,
            quick_commands={'end': {'type': 'exec', 'command': f'echo {name} in $PWD'}},
            platforms={Platform.SIGNAL: PlatformConfig(enabled=True, extra={'allow_admin_from': ['+19998887777']})}))
        runner.adapters[Platform.SIGNAL] = _RecordingAdapter()
        authority = await initialize_session_authority(runner, profile_id=str(home), instance_id=name)
        connection = AuthorityConnection(authority, object(), {'user_id': 'human'})

        async def dispatch(method, _connection=connection, **params):
            return await _connection.dispatch({'id': 1, 'method': method, 'params': params})
        made[name] = SimpleNamespace(name=name, home=home, folder=folder, runner=runner, authority=authority,
                                     dispatch=dispatch, connection=connection)
    yield made
    for agent in made.values():
        await agent.connection.close()


def _activate(agent, monkeypatch):
    from gateway import run
    monkeypatch.setenv('HERMES_HOME', str(agent.home))
    monkeypatch.setattr(run, '_hermes_home', agent.home)


async def _chat(agent):
    from persistence.conversation.messages import NewMessage
    reply = await agent.dispatch('session.create', request_id='chat', source='gui', cwd=str(agent.folder), toolsets=[])
    sid = reply['result']['session_id']
    agent.authority.persistence.messages.append(sid, NewMessage.from_live({'role': 'user', 'content': 'plan the trip'}))
    return sid


def _signal():
    from gateway.config import Platform
    from gateway.session import SessionSource
    return SessionSource(platform=Platform.SIGNAL, chat_id=PHONE, chat_type='dm', user_id=PHONE)


def _continue_on_signal(agent, sid):
    store, source = agent.runner.session_store, _signal()
    store.get_or_create_session(source)
    store.switch_session(store._generate_session_key(source), sid, preserve_prompt_pin=False)


def _project_chats(agent):
    from tui_gateway import server
    return {row['id']: row for row in server._project_tree_inputs(
        agent.authority.persistence, None, include_discovered=False)[0]}


@pytest.mark.asyncio
async def test_a_handed_off_chat_stays_in_its_project_and_a_signal_chat_does_not_enter(agents, monkeypatch):
    from persistence.conversation.messages import NewMessage
    for agent in agents.values():
        _activate(agent, monkeypatch)
        sid = await _chat(agent)
        assert set(_project_chats(agent)) == {sid}
        if agent.name == 'ada':
            _continue_on_signal(agent, sid)
            row = agent.authority.persistence.sessions.get(sid)
            assert (row.source, row.created_source) == ('signal', 'desktop')
        born_on_signal = agent.runner.session_store.get_or_create_session(
            _signal().__class__(**{**_signal().__dict__, 'chat_id': '+15550002', 'user_id': '+15550002'})).session_id
        agent.authority.persistence.messages.append(
            born_on_signal, NewMessage.from_live({'role': 'user', 'content': 'from the phone'}))
        listed = _project_chats(agent)
        assert set(listed) == {sid}
        assert listed[sid]['created_source'] == 'desktop'


@pytest.mark.asyncio
async def test_a_command_follows_where_it_was_typed(agents, monkeypatch):
    from gateway.platforms.base import MessageEvent
    for agent in agents.values():
        _activate(agent, monkeypatch)
        sid = await _chat(agent)
        _continue_on_signal(agent, sid)
        typed = await agent.dispatch('slash.exec', session_id=sid, command='end')
        assert typed.get('result', {}).get('output') == f'{agent.name} in {agent.folder}', typed

        # The same person writing in Signal keeps Signal's limits, and the chat's own commands stay with it.
        denied = await agent.runner._handle_message(MessageEvent(text='/end', source=_signal()))
        assert 'admin-only' in denied and agent.name not in denied
        title = await agent.dispatch('slash.exec', session_id=sid, command='title mine')
        assert title['error']['data']['field'] == 'session_source', json.dumps(title)
        # A chat that began on Signal is not one of this machine's.
        other = agent.authority.register(_signal().__class__(
            **{**_signal().__dict__, 'chat_id': '+15550003', 'user_id': '+15550003'}))
        refused = await agent.dispatch('slash.exec', session_id=other.session_id, command='end')
        assert refused['error']['data']['field'] == 'session_source', json.dumps(refused)


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['oneshot', 'kanban', 'tool'])
async def test_a_run_a_messaging_app_continues_is_filed_under_that_app(agents, monkeypatch, source):
    """It has no place among the chats started here to keep: lists show it as the app's chat, no project holds it."""
    from hermes_cli.session_listing import hide_internal_sources
    from hermes_cli.web_server_sessions import _listing_filters
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession, SessionCountQuery, SessionQuery
    agent = agents['ada']
    _activate(agent, monkeypatch)
    chat = await _chat(agent)
    _continue_on_signal(agent, chat)
    store = agent.authority.persistence
    if source == 'kanban':  # the dispatcher creates these rows itself
        run = 'local-card'
        store.sessions.create(NewSession(session_id=run, source=source, cwd=str(agent.folder)))
    else:
        reply = await agent.dispatch('session.create', request_id='run', source=source, cwd=str(agent.folder), toolsets=[])
        run = reply['result']['session_id']
    store.messages.append(run, NewMessage.from_live({'role': 'user', 'content': 'sum this up'}))

    def listed():
        scope = _listing_filters(exclude_sources=hide_internal_sources(None, chosen=False), exclude_oneshot_runs=True)
        ids = {entry.session.session_id for entry in store.sessions.list_sessions(SessionQuery(**scope))}
        assert store.sessions.count_sessions(SessionCountQuery(**scope)) == len(ids)
        return ids & {chat, run}

    assert (store.sessions.get(run).source, store.sessions.get(run).created_source) == (source, source)
    hidden = {run} if source != 'oneshot' else set()  # no turn was admitted: only its own row may hide a one-shot
    assert listed() == {chat, run} - hidden
    _continue_on_signal(agent, run)
    assert store.sessions.get(run).source == 'signal'
    assert listed() == {chat, run}
    assert set(_project_chats(agent)) == {chat}
    refused = await agent.dispatch('slash.exec', session_id=run, command='end')
    assert refused['error']['data']['field'] == 'session_source', json.dumps(refused)
