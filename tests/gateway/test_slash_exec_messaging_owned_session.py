"""A local viewer attached to a messaging-owned session can run reviewed reads; writes name the owning chat.

Regression for NousResearch/hermes-agent#153927: ``slash.exec`` folded every non-True
``authorize_local_source`` answer into a bare ``permission_denied``, so ``/status``, ``/context``
and bare ``/usage`` failed on Telegram/Matrix/WeChat/Feishu sessions opened from the CLI, Desktop
or iOS. Reads now run for a viewer with ``session:read`` and return only to that viewer. Writes
and Desktop card actions stay in the owning chat, with a structured refusal instead of the raw code.
A LOCAL source for a profile this runtime does not serve still fails closed.
"""
from types import SimpleNamespace

import pytest
import pytest_asyncio


class _RecordingAdapter:
    """Records outbound sends so a viewer read cannot hide a post to the owning chat."""

    def __init__(self):
        self.sent = []

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append((chat_id, content))
        return SimpleNamespace(success=True, message_id='fixture')


@pytest_asyncio.fixture
async def owner(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig, Platform
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    home = tmp_path / 'home'
    home.mkdir()
    (home / 'config.yaml').write_text(
        'model: {default: fake-model, provider: custom, base_url: "http://127.0.0.1:9/v1"}\n'
        'gateway: {multiplex_profiles: false}\n')
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(run, '_hermes_home', home)
    runner = run.GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', multiplex_profiles=False))
    adapter = _RecordingAdapter()
    runner.adapters[Platform.TELEGRAM] = adapter
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id='slash-nonlocal')
    connection = AuthorityConnection(authority, object(), {'user_id': 'human'})

    async def dispatch(method, **params):
        return await connection.dispatch({'id': 1, 'method': method, 'params': params})

    yield SimpleNamespace(dispatch=dispatch, authority=authority, adapter=adapter,
                          runner=runner, home=home, connection=connection, workdir=tmp_path)
    await connection.close()


def _telegram(owner, chat_id='owned-chat'):
    from gateway.config import Platform
    from gateway.session import SessionSource
    return owner.authority.register(SessionSource(
        platform=Platform.TELEGRAM, chat_id=chat_id, chat_type='dm', user_id='human'))


async def _local(owner, request_id='local'):
    reply = await owner.dispatch('session.create', request_id=request_id, source='cli',
                                 cwd=str(owner.workdir), toolsets=[])
    assert 'result' in reply, reply
    return reply['result']['session_id']


def _route(owner, session_id):
    live = owner.authority.sessions[session_id]
    return live.source.platform, live.source.chat_id, live.route


@pytest.mark.asyncio
@pytest.mark.parametrize('command', ['status', 'context', 'usage', 'toolsets'])
async def test_reviewed_reads_run_on_a_messaging_owned_session_without_posting(owner, command):
    ref = _telegram(owner)
    before = _route(owner, ref.session_id)
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command=command)
    assert 'result' in reply, reply
    assert reply['result'].get('output'), reply
    assert _route(owner, ref.session_id) == before
    assert owner.adapter.sent == []


@pytest.mark.asyncio
async def test_reviewed_reads_run_after_a_local_session_is_handed_to_messaging(owner):
    from gateway.config import Platform
    from gateway.session import SessionSource

    sid = await _local(owner, 'handoff')
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='handed-off', chat_type='dm', user_id='human')
    handed = owner.authority.register(source)
    live = owner.authority.sessions[sid]
    live.source, live.route = owner.authority.sessions[handed.session_id].source, owner.authority.sessions[handed.session_id].route
    before = _route(owner, sid)
    reply = await owner.dispatch('slash.exec', session_id=sid, command='status')
    assert 'result' in reply, reply
    assert reply['result'].get('output'), reply
    assert _route(owner, sid) == before
    assert owner.adapter.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize('command,shown', [
    ('usage reset', '/usage reset'),
    ('goal pause', '/goal'),
    ('title stolen', '/title'),
    ('kanban --board foo create x', '/kanban'),
    ('approve abc once', '/approve'),
])
async def test_mutating_commands_on_a_messaging_session_name_the_owning_chat(owner, command, shown):
    ref = _telegram(owner, chat_id='write-chat')
    before = _route(owner, ref.session_id)
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command=command)
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    assert (error.get('data') or {}).get('field') == 'session_source', reply
    detail = (error.get('data') or {}).get('detail') or ''
    assert detail == f'{shown} runs in the telegram chat that owns this session, not from this viewer', reply
    assert _route(owner, ref.session_id) == before
    assert owner.adapter.sent == []


@pytest.mark.asyncio
async def test_a_long_write_argument_does_not_truncate_the_owning_chat_hint(owner):
    ref = _telegram(owner, chat_id='long-arg')
    reply = await owner.dispatch(
        'slash.exec', session_id=ref.session_id, command='usage reset ' + ('x' * 200))
    error = reply.get('error') or {}
    detail = (error.get('data') or {}).get('detail') or ''
    assert error.get('message') == 'unsupported_command', reply
    assert (error.get('data') or {}).get('field') == 'session_source', reply
    assert detail == '/usage reset runs in the telegram chat that owns this session, not from this viewer', reply
    assert detail.endswith('runs in the telegram chat that owns this session, not from this viewer')
    long = await owner.dispatch(
        'slash.exec', session_id=ref.session_id, command='usage ' + ('y' * 120))
    long_detail = ((long.get('error') or {}).get('data') or {}).get('detail') or ''
    assert long_detail.endswith('runs in the telegram chat that owns this session, not from this viewer'), long
    assert 'y' * 120 not in long_detail


@pytest.mark.asyncio
@pytest.mark.parametrize('command', ['restart', 'not-a-real-command', 'backup'])
async def test_unknown_and_globally_refused_commands_keep_their_own_hints(owner, command):
    ref = _telegram(owner, chat_id='refused-chat')
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command=command)
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    detail = (error.get('data') or {}).get('detail') or ''
    assert 'runs in the telegram chat' not in detail, reply
    if command == 'not-a-real-command':
        assert not detail, reply


@pytest.mark.asyncio
@pytest.mark.parametrize('command', ['probe-skill do the thing', 'probe-skill /probe-skill-b stacked'])
async def test_interactive_skills_on_a_messaging_session_are_refused_not_admitted(owner, command):
    skill = owner.home / 'skills' / 'probe-skill'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text(
        '---\nname: probe-skill\ndescription: Disposable slash fixture\n---\n# Probe\nDo the fixture task.\n')
    other = owner.home / 'skills' / 'probe-skill-b'
    other.mkdir(parents=True)
    (other / 'SKILL.md').write_text(
        '---\nname: probe-skill-b\ndescription: Second disposable slash fixture\n---\n# Probe B\n')
    ref = _telegram(owner, chat_id='skill-chat')
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command=command)
    assert 'result' not in reply, reply
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    assert (error.get('data') or {}).get('field') == 'session_source', reply
    detail = (error.get('data') or {}).get('detail') or ''
    assert detail == '/probe-skill runs in the telegram chat that owns this session, not from this viewer', reply
    assert owner.adapter.sent == []


@pytest.mark.asyncio
async def test_a_trusted_project_skill_on_a_handed_off_session_names_the_owning_chat(owner, monkeypatch):
    """The chat resolves skills in its own workspace (terminal.cwd), not the launch cwd the local
    receipt recorded: a trusted project skill in the chat's workspace names the chat."""
    from gateway.config import Platform
    from gateway.session import SessionSource

    repo = owner.workdir / 'trusted-repo'
    (repo / '.git').mkdir(parents=True)
    skill = repo / '.hermes' / 'skills' / 'repo-skill'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text(
        '---\nname: repo-skill\ndescription: Trusted project fixture\n---\n# Repo\n')
    (owner.home / 'config.yaml').write_text(
        'model: {default: fake-model, provider: custom, base_url: "http://127.0.0.1:9/v1"}\n'
        'gateway: {multiplex_profiles: false}\n'
        f"skills: {{trusted_project_dirs: ['{repo}']}}\n"
        f"terminal: {{cwd: '{repo}'}}\n")
    elsewhere = owner.workdir / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    created = await owner.dispatch('session.create', request_id='project-skill', source='cli',
                                   cwd=str(elsewhere), toolsets=[])
    assert 'result' in created, created
    sid = created['result']['session_id']
    handed = owner.authority.register(SessionSource(
        platform=Platform.TELEGRAM, chat_id='project-handoff', chat_type='dm', user_id='human'))
    live = owner.authority.sessions[sid]
    live.source = owner.authority.sessions[handed.session_id].source
    live.route = owner.authority.sessions[handed.session_id].route
    reply = await owner.dispatch('slash.exec', session_id=sid, command='repo-skill go')
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    assert (error.get('data') or {}).get('field') == 'session_source', reply
    detail = (error.get('data') or {}).get('detail') or ''
    assert detail == '/repo-skill runs in the telegram chat that owns this session, not from this viewer', reply


@pytest.mark.asyncio
async def test_a_wrong_profile_local_source_still_fails_closed(owner):
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession

    source = SessionSource(platform=Platform.LOCAL, chat_id='local-forged', user_id='human', profile='foreign')
    owner.authority.sessions['forged'] = LiveSession(source, 'local-forged')
    reply = await owner.dispatch('slash.exec', session_id='forged', command='status')
    assert reply.get('error', {}).get('message') == 'permission_denied', reply
    assert not (reply.get('error', {}).get('data') or {}).get('detail')


@pytest.mark.asyncio
@pytest.mark.parametrize('action,shown', [
    ('heartbeat.clear', 'Clearing the heartbeat'),
    ('subgoal.clear', 'Clearing subgoals'),
    ('goal.pause', '/goal'),
])
async def test_session_control_writes_on_a_messaging_session_name_the_owning_chat(owner, action, shown):
    ref = _telegram(owner, chat_id='card-chat')
    reply = await owner.dispatch('session.control', session_id=ref.session_id, action=action)
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    detail = (error.get('data') or {}).get('detail') or ''
    assert detail == f'{shown} runs in the telegram chat that owns this session, not from this viewer', reply
    assert '/heartbeat.clear' not in detail and '/subgoal.clear' not in detail
    # What a client words in the user's language: the app's name only, nothing about the chat (#173492).
    assert set(error['data']) == {'reason', 'field', 'detail', 'platform'}
    assert error['data']['platform'] == 'telegram' and 'card-chat' not in str(error)


@pytest.mark.asyncio
async def test_matrix_and_api_sessions_use_chat_or_session_wording(owner):
    from gateway.config import Platform
    from gateway.session import SessionSource

    matrix = owner.authority.register(SessionSource(
        platform=Platform.MATRIX, chat_id='!room:example', chat_type='dm', user_id='human'))
    reply = await owner.dispatch('slash.exec', session_id=matrix.session_id, command='goal pause')
    detail = ((reply.get('error') or {}).get('data') or {}).get('detail') or ''
    assert detail == '/goal runs in the matrix chat that owns this session, not from this viewer', reply

    api = owner.authority.register(SessionSource(
        platform=Platform.API_SERVER, chat_id='api-chat', chat_type='dm', user_id='human'))
    reply = await owner.dispatch('slash.exec', session_id=api.session_id, command='goal pause')
    detail = ((reply.get('error') or {}).get('data') or {}).get('detail') or ''
    assert detail == '/goal runs in the api session, not from this viewer', reply
    assert 'chat' not in detail
    assert 'platform' not in reply['error']['data']

    webhook = owner.authority.register(SessionSource(
        platform=Platform.WEBHOOK, chat_id='hook-chat', chat_type='dm', user_id='human'))
    reply = await owner.dispatch('slash.exec', session_id=webhook.session_id, command='goal pause')
    detail = ((reply.get('error') or {}).get('data') or {}).get('detail') or ''
    assert detail == '/goal runs in the webhook session, not from this viewer', reply
    assert 'chat' not in detail


@pytest.mark.asyncio
async def test_missing_source_and_local_without_authorities_fail_closed_for_reads(owner):
    from types import SimpleNamespace as NS
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_local import refuse_unless_local_command
    from persistence.core.errors import AuthorityRefusal

    owner.authority.sessions['sourceless'] = LiveSession(None, 'sourceless-route')
    reply = await owner.dispatch('slash.exec', session_id='sourceless', command='status')
    assert reply.get('error', {}).get('message') == 'permission_denied', reply

    runner = NS(_adapters_for_profile=lambda _profile: {})
    source = SessionSource(platform=Platform.LOCAL, chat_id='local-orphan', user_id='human')
    try:
        refuse_unless_local_command(runner, source, command='status')
    except AuthorityRefusal as exc:
        assert exc.reason == 'permission_denied' and not exc.detail
    else:
        raise AssertionError('LOCAL source with no authorities must fail closed')


@pytest.mark.asyncio
async def test_a_local_session_still_runs_status_and_refuses_nothing_as_nonlocal(owner):
    sid = await _local(owner, 'still-local')
    reply = await owner.dispatch('slash.exec', session_id=sid, command='status')
    assert 'result' in reply, reply
    assert reply['result'].get('output'), reply


def _hand_off(owner, sid, chat_id):
    """Move local session *sid* onto a Telegram lane, as ``follow_hand_off`` repoints a held mount."""
    from gateway.config import Platform
    from gateway.session import SessionSource
    handed = owner.authority.register(SessionSource(
        platform=Platform.TELEGRAM, chat_id=chat_id, chat_type='dm', user_id='human'))
    live = owner.authority.sessions[sid]
    live.source = owner.authority.sessions[handed.session_id].source
    live.route = owner.authority.sessions[handed.session_id].route
    return live


@pytest.mark.asyncio
@pytest.mark.parametrize('command', ['diff', 'diff staged', 'diff --stat'])
async def test_diff_on_a_handed_off_session_names_the_chat_instead_of_reading_the_gateway_repo(
        owner, monkeypatch, command):
    repo_a = owner.workdir / 'repo-a'
    repo_b = owner.workdir / 'repo-b'
    for repo in (repo_a, repo_b):
        (repo / '.git').mkdir(parents=True)
    monkeypatch.setenv('TERMINAL_CWD', str(repo_b))
    created = await owner.dispatch('session.create', request_id='diff-handoff', source='cli',
                                   cwd=str(repo_a), toolsets=[])
    sid = created['result']['session_id']
    _hand_off(owner, sid, 'diff-chat')
    reply = await owner.dispatch('slash.exec', session_id=sid, command=command)
    assert 'result' not in reply, reply
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    assert (error.get('data') or {}).get('field') == 'session_source', reply
    detail = (error.get('data') or {}).get('detail') or ''
    assert detail.startswith('/diff') and detail.endswith(
        'runs in the telegram chat that owns this session, not from this viewer'), reply
    assert str(repo_b) not in detail and owner.adapter.sent == []


@pytest.mark.asyncio
async def test_toolsets_on_a_messaging_session_marks_what_its_chat_enables(owner):
    (owner.home / 'config.yaml').write_text(
        'model: {default: fake-model, provider: custom, base_url: "http://127.0.0.1:9/v1"}\n'
        'gateway: {multiplex_profiles: false}\n'
        'platform_toolsets: {telegram: [web]}\n')
    ref = _telegram(owner, chat_id='toolsets-chat')
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command='toolsets')
    output = reply['result']['output']
    marked = {line.split()[1] for line in output.splitlines() if line.strip().startswith('(*)')}
    assert 'web' in marked, output
    assert 'terminal' not in marked, output


_SESSION_COMMANDS = ['new', 'stop', 'compress', 'retry', 'undo', 'model', 'branch', 'queue hi', 'steer hi', 'resume',
                     'voice tts', 'rollback 1', 'bg hi', 'btw hi', 'discard', 'save x', 'agents']


@pytest.mark.asyncio
@pytest.mark.parametrize('command', _SESSION_COMMANDS)
async def test_refused_session_commands_on_a_messaging_session_name_the_owning_chat(owner, command):
    ref = _telegram(owner, chat_id='session-command-chat')
    before = _route(owner, ref.session_id)
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command=command)
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    assert (error.get('data') or {}).get('field') == 'session_source', reply
    shown = '/' + command.split()[0]
    assert (error.get('data') or {}).get('detail') == (
        f'{shown} runs in the telegram chat that owns this session, not from this viewer'), reply
    assert _route(owner, ref.session_id) == before and owner.adapter.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize('command', ['new', 'model'])
async def test_refused_session_commands_on_an_api_session_keep_the_plain_refusal(owner, command):
    from gateway.config import Platform
    from gateway.session import SessionSource
    api = owner.authority.register(SessionSource(
        platform=Platform.API_SERVER, chat_id='api-session-command', chat_type='dm', user_id='human'))
    reply = await owner.dispatch('slash.exec', session_id=api.session_id, command=command)
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    assert (error.get('data') or {}).get('field') != 'session_source', reply
    assert 'runs in the' not in ((error.get('data') or {}).get('detail') or ''), reply


@pytest.mark.asyncio
@pytest.mark.parametrize('command', ['status', 'context', 'usage'])
async def test_a_viewer_read_leaves_a_suspended_messaging_session_suspended_and_untouched(owner, command):
    from datetime import datetime, timedelta
    ref = _telegram(owner, chat_id='suspended-chat')
    route = owner.authority.sessions[ref.session_id].route
    store = owner.runner.session_store
    entry = store.lookup_by_session_key(route)
    stamp = datetime.now() - timedelta(days=3)
    entry.suspended, entry.updated_at = True, stamp
    session_id = entry.session_id
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command=command)
    assert reply['result'].get('output'), reply
    after = store.lookup_by_session_key(route)
    assert (after.session_id, after.suspended, after.updated_at) == (session_id, True, stamp)
    assert owner.adapter.sent == []


@pytest.mark.asyncio
async def test_a_viewer_read_of_a_route_with_no_entry_is_refused_not_created(owner):
    ref = _telegram(owner, chat_id='vanished-chat')
    route = owner.authority.sessions[ref.session_id].route
    store = owner.runner.session_store
    with store._lock:
        store._entries.pop(route)
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command='status')
    assert reply.get('error', {}).get('message') == 'not_found', reply
    assert store.lookup_by_session_key(route) is None


@pytest.mark.asyncio
async def test_a_messaging_session_skill_lookup_runs_off_the_event_loop(owner, monkeypatch):
    import threading
    from gateway import session_commands
    loop_thread, seen = threading.current_thread(), []

    def lookup(name):
        seen.append(threading.current_thread())  # an unknown name: the refusal carries no skill
    monkeypatch.setattr(session_commands, '_interactive_skill', lookup)
    ref = _telegram(owner, chat_id='offload-chat')
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command='some-skill go')
    assert (reply.get('error') or {}).get('message') == 'unsupported_command', reply
    assert seen and all(thread is not loop_thread for thread in seen)


@pytest.mark.asyncio
@pytest.mark.parametrize('command,shown', [
    ('memory alice@example.com', '/memory'),
    ('kanban sk-live-0123456789abcdef', '/kanban'),
    ('usage hunter2', '/usage'),
    ('usage RESET', '/usage reset'),
])
async def test_a_refused_write_never_echoes_the_users_argument(owner, caplog, command, shown):
    ref = _telegram(owner, chat_id='private-arg-chat')
    with caplog.at_level('DEBUG'):
        reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command=command)
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    detail = (error.get('data') or {}).get('detail') or ''
    assert detail == f'{shown} runs in the telegram chat that owns this session, not from this viewer', reply
    secret = command.split(maxsplit=1)[1]
    if secret != 'RESET':
        assert secret not in repr(reply) and secret not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize('method,shown', [('prompt.btw', '/btw'), ('prompt.background', '/bg')])
async def test_a_side_question_on_a_messaging_session_names_the_owning_chat(owner, method, shown):
    """Desktop, Ink and the CLI send /btw and /bg on their own methods, not slash.exec."""
    ref = _telegram(owner, chat_id='side-chat')
    assert 'result' in await owner.dispatch('session.resume', session_id=ref.session_id)
    reply = await owner.dispatch(method, session_id=ref.session_id, text='hi')
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    assert error['data']['detail'] == (
        f'{shown} runs in the telegram chat that owns this session, not from this viewer'), reply
    assert owner.adapter.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize('command', ['context', 'usage'])
async def test_a_viewer_read_reports_the_attached_sessions_agent_after_a_grouping_change(owner, monkeypatch, command):
    ref = _telegram(owner, chat_id='regrouped-chat')
    route = owner.authority.sessions[ref.session_id].route
    asked = []
    monkeypatch.setattr(owner.runner, '_session_key_for_source', lambda _source: 'another-session')
    monkeypatch.setattr(owner.runner, '_resident_agent_for', asked.append)
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command=command)
    assert 'result' in reply, reply
    assert asked and set(asked) == {route}


@pytest.mark.asyncio
async def test_a_viewer_of_a_chat_a_bot_wrote_in_sees_the_whole_help(owner):
    """The bot's command limits (no list permits it here) are not the viewer's."""
    from gateway.config import Platform
    from gateway.session import SessionSource

    listed = {}
    for is_bot in (False, True):
        ref = owner.authority.register(SessionSource(
            platform=Platform.TELEGRAM, chat_id=f"c-{is_bot}", chat_type="group", user_id="b", is_bot=is_bot))
        listed[is_bot] = (await owner.dispatch("slash.exec", session_id=ref.session_id, command="help"))["result"]["output"]
    assert listed[True] == listed[False]


@pytest.mark.asyncio
async def test_a_terminal_archive_of_a_messaging_chat_names_the_owning_chat(owner):
    """``/archive`` in the CLI or TUI hid the chat while the app kept writing into it. The app's own
    ``/archive`` moves the app along. The Desktop and mobile lists write ``sidebar``, which still archives."""
    from tests.fixtures.storage_read import session_row
    from tests.fixtures.storage_seed import seed_session

    ref = _telegram(owner, chat_id='archived-chat')
    store = owner.authority.persistence
    if session_row(store, ref.session_id) is None:
        seed_session(store, ref.session_id, 'telegram')

    async def archive(operation):
        return await owner.dispatch(
            'session.mutate', session_id=ref.session_id, request_id=operation, operation=operation,
            expected_revision=session_row(store, ref.session_id)['runtime_revision'], payload={'archived': True})

    reply = await archive('archive')
    assert ((reply.get('error') or {}).get('data') or {}).get('detail') == (
        '/archive runs in the telegram chat that owns this session, not from this viewer'), reply
    assert not session_row(store, ref.session_id)['archived']

    assert 'result' in await archive('sidebar')
    assert session_row(store, ref.session_id)['archived']
