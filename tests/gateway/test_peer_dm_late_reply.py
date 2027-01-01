"""A ``message_agent`` peer DM whose answer outlives the peer's live wait still reaches the sender,
and only the answer to that DM.

A person's ``hermes peer dm`` is one ``POST /api/sessions/{id}/chat``; when the peer's Bot Chat answers
after the peer stopped waiting (a 202 ``queued``), the answer lands in that Bot Chat and the call
reports where the message is. For ``message_agent`` the delivery runner's stdout is the only way the
asking agent hears the answer, so the runner's ``hermes peer dm --late-reply-wait`` starts the turn
through ``POST /v1/runs`` and polls ``GET /v1/runs/{run_id}``: the answer it prints is the one the peer
recorded under the run ID it issued for this send. Nothing is read from the shared transcript, so
another turn in the same Bot Chat (an identical resend, a message with the same opening, the owner
typing mid-turn) can never be reported as this DM's answer.

The peer here is a real API server over aiohttp with a real session authority; only the agent turn
is faked: it writes rows into the Bot Chat and settles after the peer's live wait has ended.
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
OTHER = "An answer to another turn in the same Bot Chat."


def _same_text_answered_just_before(text):
    """An identical copy of the question, sent and answered a minute before ours (a resend, or the
    owner asking the same thing): inside any clock-skew window a transcript scan could use."""
    return [('user', text, -60), ('assistant', OTHER, -59)]


def _same_opening(text):
    """Another DM that shares our opening and is answered while ours is still running."""
    return [('user', text[:40] + ' ... and on production?', 0), ('assistant', OTHER, 0)]


def _owner_types_mid_turn(_text):
    """The peer's owner types into the open Bot Chat before our answer is written."""
    return [('user', 'also check inodes', 0)]


@pytest_asyncio.fixture
async def peer(tmp_path, monkeypatch, api_store):
    """A peer gateway whose canonical Bot Chat answers only after the peer's live wait has ended.

    ``turn`` shapes the faked agent turn: ``before`` / ``between`` add other turns' rows before our
    user row / between it and our answer, ``settle_after_polls``: the receipt settles once the sender
    has read the still-running run that many times (None: not while the test runs), ``fail`` makes
    the turn fail instead of answering."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_local import create_local_session
    from gateway.session_local_title import title_new_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    # The peer's own live wait ends long before the turn does: the 202 ``queued`` shape on the chat route.
    monkeypatch.setattr('bots.dm_delivery._LIVE_WAIT_SECONDS', 0.5)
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
    turn = SimpleNamespace(before=None, between=None, settle_after_polls=2, fail=None, texts=[], polls=0,
                           settle=asyncio.Event())

    async def execute(authority, ref, row):
        text = row['payload']['text']
        turn.texts.append(text)
        messages = authority.persistence.messages

        def other(rows):
            for role, content, offset in rows(text) if rows else ():
                messages.append(ref.session_id, NewMessage(role=role, content=content, timestamp=time.time() + offset))

        other(turn.before)
        messages.append(ref.session_id, NewMessage(role='user', content=text))
        messages.append(ref.session_id, NewMessage(role='assistant', content='', tool_calls=(
            {'id': 'call_1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{"command": "df -h"}'}},)))
        messages.append(ref.session_id, NewMessage(role='tool', content='/dev/sda1 41%', tool_call_id='call_1',
                                                   tool_name='terminal'))
        other(turn.between)
        if turn.fail:
            messages.append(ref.session_id, NewMessage(role='assistant', content=turn.fail))
        else:
            messages.append(ref.session_id, NewMessage(role='assistant', content=ANSWER))
        await turn.settle.wait()  # the receipt settles only after the peer's live wait, once the sender polled
        if turn.fail:
            raise RuntimeError('provider unavailable')
        return ANSWER

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)

    async def get_run(request):
        turn.polls += 1
        if turn.settle_after_polls is not None and turn.polls >= turn.settle_after_polls:
            turn.settle.set()
        return await adapter._handle_get_run(request)

    app = web.Application()
    app.router.add_get("/api/sessions", adapter._handle_list_sessions)
    app.router.add_post("/api/sessions/{session_id}/chat", adapter._handle_session_chat)
    app.router.add_get("/api/sessions/{session_id}/messages", adapter._handle_session_messages)
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_get("/v1/runs/{run_id}", get_run)
    try:
        async with TestClient(TestServer(app)) as cli:
            peer_mod._peer_add(SimpleNamespace(name='spark', url=str(cli.make_url('')), key='peer-key', note=''))
            yield SimpleNamespace(home=tmp_path, chat=chat.session_id, turn=turn)
            turn.settle.set()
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
    # The runner's wait is _LIVE_WAIT_MAX_SECONDS (30 min); bounded here so a regression fails, not hangs.
    monkeypatch.setattr(dm_delivery, '_LIVE_WAIT_MAX_SECONDS', 20)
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
async def test_a_message_agent_peer_dm_answered_after_the_peer_stopped_waiting_gives_the_sender_the_answer(
        peer, monkeypatch, tmp_path, capsys):
    argv, body = _message_agent_runner(peer.home, monkeypatch, tmp_path)

    code = await _hermes(argv, body, monkeypatch)
    out, err = capsys.readouterr()

    assert (code, out.strip()) == (0, ANSWER), err
    assert 'cannot come back' not in out + err
    assert len(peer.turn.texts) == 1  # sent once


@pytest.mark.asyncio
@pytest.mark.parametrize('where, rows', [
    ('before', _same_text_answered_just_before),
    ('before', _same_opening),
    ('between', _owner_types_mid_turn),
], ids=['identical-text-answered-just-before', 'another-dm-with-the-same-opening', 'owner-types-mid-turn'])
async def test_the_answer_is_the_one_issued_for_this_dms_run_not_another_turn_in_the_bot_chat(
        peer, monkeypatch, tmp_path, capsys, where, rows):
    """The cases @whyyagswhy and @kvnloo reproduced against content matching: whatever else is in
    the shared Bot Chat, the sender gets the reply recorded under its own run ID."""
    setattr(peer.turn, where, rows)
    argv, body = _message_agent_runner(peer.home, monkeypatch, tmp_path)

    code = await _hermes(argv, body, monkeypatch)
    out, err = capsys.readouterr()

    assert (code, out.strip()) == (0, ANSWER), err
    assert OTHER not in out and '(no reply)' not in out


@pytest.mark.asyncio
async def test_a_peer_turn_that_fails_is_reported_as_failed_not_as_its_reply(peer, monkeypatch, tmp_path, capsys):
    peer.turn.fail = 'The turn stopped before it finished; partial work may be above.'
    argv, body = _message_agent_runner(peer.home, monkeypatch, tmp_path)

    code = await _hermes(argv, body, monkeypatch)
    out, err = capsys.readouterr()

    assert code == 1
    assert peer.turn.fail not in out
    assert 'failed' in err and 'run_' in err


@pytest.mark.asyncio
async def test_an_answer_that_does_not_arrive_in_time_is_not_guessed(peer, monkeypatch, capsys):
    """The wait ends: the sender is told where the message is and not to resend; no reply is printed,
    though the turn's rows are already in the peer's Bot Chat."""
    peer.turn.settle_after_polls = None

    code = await _hermes(['peer', 'dm', 'spark', '--late-reply-wait', '1'], 'How full is the disk?', monkeypatch)
    out, err = capsys.readouterr()

    assert code == 0, err
    assert ANSWER not in out
    assert 'run_' in out and peer.chat in out and 'Do NOT resend' in out


def test_a_status_for_another_run_id_is_never_taken_as_this_dms_answer(monkeypatch, capsys):
    """Only a status that names the run ID the peer issued for this send is accepted."""
    calls = []

    def fake_request(url, key, *, method='GET', body=None, timeout=0, headers=None):
        calls.append((method, url))
        if method == 'POST':
            return {'run_id': 'run_ours', 'status': 'started'}
        return {'object': 'hermes.run', 'run_id': 'run_someone_else', 'status': 'completed', 'output': OTHER}

    monkeypatch.setattr(peer_mod, '_request', fake_request)
    monkeypatch.setattr(peer_mod, '_ensure_bot_chat', lambda base, key: 'bot-chat')
    args = SimpleNamespace(json=False, late_reply_wait=0.05)

    code = peer_mod._peer_dm(args, 'How full is the disk?', 'spark', None, 'http://peer', 'k')
    out = capsys.readouterr().out

    assert code == 0
    assert OTHER not in out and 'run_ours' in out and 'Do NOT resend' in out
    assert any(m == 'GET' and u.endswith('/v1/runs/run_ours') for m, u in calls)


@pytest.mark.asyncio
async def test_a_bare_peer_dm_still_reports_the_queued_message_and_returns(peer, monkeypatch, capsys):
    """A person's ``hermes peer dm`` does not wait past the peer's own live wait."""

    code = await _hermes(['peer', 'dm', 'spark'], 'How full is the disk?', monkeypatch)
    out = capsys.readouterr().out

    # The answer is already in the peer's Bot Chat: only a wait the caller asked for reads it.
    assert code == 0
    assert 'went into that chat' in out and 'Do NOT resend' in out and ANSWER not in out
