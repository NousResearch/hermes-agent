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
@pytest.mark.parametrize('command', ['usage reset', 'goal pause', 'title stolen'])
async def test_mutating_commands_on_a_messaging_session_name_the_owning_chat(owner, command):
    ref = _telegram(owner, chat_id='write-chat')
    before = _route(owner, ref.session_id)
    reply = await owner.dispatch('slash.exec', session_id=ref.session_id, command=command)
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    detail = (error.get('data') or {}).get('detail') or ''
    assert 'telegram' in detail and 'owns this session' in detail, reply
    assert command.split()[0] in detail, reply
    assert _route(owner, ref.session_id) == before
    assert owner.adapter.sent == []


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
@pytest.mark.parametrize('action,args', [
    ('heartbeat.clear', None),
    ('subgoal.clear', None),
    ('goal.pause', None),
])
async def test_session_control_writes_on_a_messaging_session_name_the_owning_chat(owner, action, args):
    ref = _telegram(owner, chat_id='card-chat')
    params = {'session_id': ref.session_id, 'action': action}
    if args is not None:
        params['args'] = args
    reply = await owner.dispatch('session.control', **params)
    error = reply.get('error') or {}
    assert error.get('message') == 'unsupported_command', reply
    detail = (error.get('data') or {}).get('detail') or ''
    assert 'telegram' in detail and 'owns this session' in detail, reply


@pytest.mark.asyncio
async def test_a_local_session_still_runs_status_and_refuses_nothing_as_nonlocal(owner):
    sid = await _local(owner, 'still-local')
    reply = await owner.dispatch('slash.exec', session_id=sid, command='status')
    assert 'result' in reply, reply
    assert reply['result'].get('output'), reply
