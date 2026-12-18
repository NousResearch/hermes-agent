"""A ``message_agent`` peer DM whose answer outlives the call still reaches the sender.

A peer DM is one ``POST /api/sessions/{id}/chat``. When the peer's Bot Chat answers after the call
stopped waiting (the peer's live Bot Chat wait ends in a 202 ``queued``, or the sender's own client
timeout fires after the peer took the message), the answer lands in that Bot Chat. For
``message_agent`` the delivery runner's stdout is the only way the asking agent hears the answer, so
the runner's ``hermes peer dm`` reads it back from the peer's transcript, bounded like a local live
DM. A person's bare ``hermes peer dm`` keeps reporting where the message is and returns at once.

The peer here is a real API server over aiohttp with a real session authority; only the agent turn
is faked: it writes its rows into the Bot Chat and keeps the receipt open past the call.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import shlex
import sys
import time
from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from bots import dm_delivery
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.session_contract import SessionActor
from hermes_cli.subcommands import peer as peer_mod
from persistence.conversation.messages import NewMessage
from tools.message_agent_tool import message_agent_tool

ANSWER = "The disk is 41% full; nothing to do."
STALE = "An answer to an older copy of the same question."


@pytest_asyncio.fixture
async def peer(tmp_path, monkeypatch, api_store):
    """A peer gateway whose canonical Bot Chat answers only after the call has stopped waiting."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_local import create_local_session
    from gateway.session_local_title import title_new_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, persistence=api_store(store.persistence))
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fixture')
    owner = SessionActor('uid:1000', 'default', frozenset({'session:create', 'session:read', 'session:submit'}), 'native')
    chat = create_local_session(authority, owner, {'request_id': 'bot', 'source': 'gui', 'cwd': str(tmp_path),
                                                    'model': 'fixture', 'toolsets': []})
    title_new_session(authority, chat, 'Bot Chat')
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    adapter._home_stores[str(tmp_path)] = authority.persistence
    from gateway.config import Platform
    runner.adapters[Platform.API_SERVER] = adapter
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    release = asyncio.Event()

    async def execute(authority, ref, row):
        text = row['payload']['text']
        messages = authority.persistence.messages
        # An earlier copy of the same question, answered long before this send: not this turn.
        messages.append(ref.session_id, NewMessage(role='user', content=text, timestamp=time.time() - 3600))
        messages.append(ref.session_id, NewMessage(role='assistant', content=STALE, timestamp=time.time() - 3599))
        messages.append(ref.session_id, NewMessage(role='user', content=text))
        messages.append(ref.session_id, NewMessage(role='assistant', content='', tool_calls=(
            {'id': 'call_1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{"command": "df -h"}'}},)))
        messages.append(ref.session_id, NewMessage(role='tool', content='/dev/sda1 41%', tool_call_id='call_1',
                                                   tool_name='terminal'))
        messages.append(ref.session_id, NewMessage(role='assistant', content=ANSWER))
        await release.wait()  # the receipt settles only after the call gave up on it
        return ANSWER

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    app = web.Application()
    app.router.add_get("/api/sessions", adapter._handle_list_sessions)
    app.router.add_post("/api/sessions/{session_id}/chat", adapter._handle_session_chat)
    app.router.add_get("/api/sessions/{session_id}/messages", adapter._handle_session_messages)
    try:
        async with TestClient(TestServer(app)) as cli:
            peer_mod._peer_add(SimpleNamespace(name='spark', url=str(cli.make_url('')), key='peer-key', note=''))
            yield SimpleNamespace(home=tmp_path, chat=chat.session_id)
            release.set()
    finally:
        adapter._response_store.close()
        adapter._run_idempotency_store.close()
        store.close_all_db_handles()


class _Sessions:
    def get_title(self, _sid):
        return 'Bot Chat'


def _message_agent_runner(home, monkeypatch, tmp_path) -> tuple[list[str], str]:
    """The ``hermes peer dm`` argv and stdin body the ``message_agent`` delivery runner runs."""
    spawned = []
    monkeypatch.setattr('tools.terminal_tool.terminal_tool', lambda command, **kw: (
        spawned.append(command), json.dumps({'output': 'started', 'session_id': 'proc_1'}))[1])
    monkeypatch.setattr(dm_delivery, '_dm_dir', lambda: tmp_path)
    teammate = home / 'profiles' / 'researcher'
    teammate.mkdir(parents=True)
    (teammate / 'profile.yaml').write_text('ui_meta:\n  hermes-bots:\n    shape: cloud\n', encoding='utf-8')
    agent = SimpleNamespace(persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=home), sessions=_Sessions()),
                            session_id='sess-1', _session_title_hint=None, _bot_mode_protocol=True, tools=[],
                            valid_tool_names=set())

    ack = json.loads(message_agent_tool(target='spark', message='How full is the disk?', agent=agent))

    assert ack['status'] == 'queued', ack
    parts = shlex.split(spawned[0])
    argv = parts[parts.index('peer'):]
    dm_file = parts[parts.index('stdin') + 1]
    with open(dm_file, encoding='utf-8') as fh:
        return argv, fh.read()


async def _hermes(argv: list[str], body: str, monkeypatch) -> int:
    parser = argparse.ArgumentParser(prog='hermes')
    peer_mod.build_peer_parser(parser.add_subparsers(dest='command'))
    args = parser.parse_args(argv)
    monkeypatch.setattr(sys, 'stdin', io.StringIO(body))
    return await asyncio.to_thread(args.func, args)


@pytest.mark.asyncio
@pytest.mark.parametrize('call_ends', ['peer-wait-ends-queued', 'client-timeout'])
async def test_a_message_agent_peer_dm_answered_after_the_call_gives_the_sender_the_answer(
        peer, monkeypatch, tmp_path, capsys, call_ends):
    if call_ends == 'peer-wait-ends-queued':
        monkeypatch.setattr('bots.dm_delivery._LIVE_WAIT_SECONDS', 1.0)
    else:
        monkeypatch.setattr('bots.dm_delivery._LIVE_WAIT_SECONDS', 60.0)
        monkeypatch.setattr(peer_mod, 'DM_TIMEOUT_S', 1.0)
    argv, body = _message_agent_runner(peer.home, monkeypatch, tmp_path)

    code = await _hermes(argv, body, monkeypatch)
    out, err = capsys.readouterr()

    assert (code, out.strip()) == (0, ANSWER), err
    assert 'cannot come back' not in out + err
    assert peer.chat in err and 'Do NOT resend' in err


@pytest.mark.asyncio
async def test_a_bare_peer_dm_still_reports_the_queued_message_and_returns(peer, monkeypatch, capsys):
    """A person's ``hermes peer dm`` does not wait past the peer's own live wait."""
    monkeypatch.setattr('bots.dm_delivery._LIVE_WAIT_SECONDS', 1.0)

    code = await _hermes(['peer', 'dm', 'spark'], 'How full is the disk?', monkeypatch)
    out = capsys.readouterr().out

    # The answer is already in the peer's Bot Chat: only a wait the caller asked for reads it.
    assert code == 0
    assert 'went into that chat' in out and 'Do NOT resend' in out and ANSWER not in out


@pytest.mark.parametrize('rows', [
    [('user', 'x' * 200 + ' on production?'), ('assistant', 'answer for production')],
    [('user', 'x' * 200 + ' on staging?'), ('user', 'also check inodes')],
], ids=['another-message-with-the-same-opening', 'another-user-row-before-the-answer'])
def test_a_late_read_never_reports_what_it_cannot_attribute_to_the_sent_message(rows):
    page = [{'id': i, 'role': role, 'content': content, 'timestamp': 100.0 + i}
            for i, (role, content) in enumerate(rows)]

    assert peer_mod._late_turn_reply(page, 'x' * 200 + ' on staging?', 0.0) is None
