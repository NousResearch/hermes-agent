"""The user row a canonical admission persists names the client's ``submission_id``.

A Desktop window that closes after the owner admitted a send but before the ack came back reads the
stored transcript on reopen to tell a send that landed from one that never did (its composer outbox).
"""
import asyncio
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.gateway.test_surface_admission import _admissions, _authority, _wait_for


ALICE = {'id': 'alice@example.com', 'name': 'Alice', 'is_bot': False}


@pytest.mark.asyncio
async def test_the_admitted_turns_user_row_names_its_submission_id(tmp_path, monkeypatch):
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin
    from gateway.session_controls import AuthorityConnection

    def stored_metadata(event):
        prepared = SimpleNamespace(persist_user_message=None, message_text=event.text, persist_user_timestamp=None,
                                   persist_user_display_kind=None, persistence_owner=None)
        return GatewayTurnPersistenceMixin._hmwa_user_transcript_entry(event, prepared, 0.0).get('display_metadata', {})

    seen = []
    async def answer(event):
        # A follow-up event on the same task (a /queue chain) is another input: it never inherits the id.
        stray = SimpleNamespace(message_id='other', internal=False, metadata={}, text='stray')
        seen.append((event.text, stored_metadata(event), stored_metadata(stray)))
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        for rid, extra in (('send-1', {}), ('send-2', {'title_preview': 'Notes'}), ('send-3', {'turn_author': ALICE}),
                           ('send-4', {})):
            reply = await connection.dispatch({'id': 2, 'method': 'prompt.submit', 'params': {
                'session_id': 's', 'submission_id': rid, 'text': rid, **extra}})
            assert reply.get('result', {}).get('status') == 'queued', reply
            await authority.sessions['s'].task
    finally:
        await connection.close()

    assert seen == [
        ('send-1', {'submission_id': 'send-1'}, {}),
        ('send-2', {'title_preview': 'Notes', 'submission_id': 'send-2'}, {}),
        ('send-3', {'submission_id': 'send-3', 'turn_author': ALICE}, {}),
        ('send-4', {'submission_id': 'send-4'}, {}),
    ]


def test_a_restarted_gateway_returns_who_wrote_each_turn(tmp_path):
    """Two people write into one session: after a restart the transcript still names each author, and
    the model was never sent either name."""
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    model = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    model.requests, model.blocked, model.release = [], threading.Event(), threading.Event()
    thread = threading.Thread(target=model.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{model.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'local-wire-stub', 'base_url': base},
        'auxiliary': {'title_generation': {'enabled': False}},
        'platform_toolsets': {'gui': []}, 'terminal': {'cwd': str(home)},
    }))
    env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
                             OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1')
    bob = {'id': 'bob@example.com', 'name': 'Bob', 'is_bot': False}
    sends = {'from-alice': {'turn_author': ALICE}, 'from-bob': {'turn_author': bob}, 'unnamed': {}}

    async def submit(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='shared', source='gui', cwd=str(home), toolsets=[])
            sid = created['result']['session_id']
            for name, extra in sends.items():
                reply = await rpc(ws, 'prompt.submit', session_id=sid, submission_id=name, text=name, **extra)
                assert reply.get('result', {}).get('status') == 'queued', reply
                await asyncio.to_thread(_wait_for, lambda: _admissions(home).get(name) == 'terminal')
            return sid

    async def reopen(desc, sid):
        async with websocket(home, desc) as ws:
            return (await rpc(ws, 'session.resume', session_id=sid))['result']['messages']

    try:
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            sid = asyncio.run(submit(desc))
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            messages = asyncio.run(reopen(desc, sid))
    finally:
        model.release.set()
        model.shutdown()
        model.server_close()
        thread.join(timeout=5)

    authors = {m['content']: (m.get('display_metadata') or {}).get('turn_author') for m in messages if m['role'] == 'user'}
    assert authors == {'from-alice': ALICE, 'from-bob': bob, 'unnamed': None}
    assert model.requests and 'example.com' not in json.dumps([r['messages'] for r in model.requests])


@pytest.mark.asyncio
async def test_a_retry_of_an_admitted_id_is_an_info_line_never_an_error(tmp_path, monkeypatch, caplog):
    """The client settles this refusal as the dedupe it is: errors.log must not report it as a failure."""
    from gateway.session_controls import AuthorityConnection

    async def answer(event):
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        for rid, text in ((2, 'look at this'), (3, 'look at this, edited')):
            with caplog.at_level('DEBUG', logger='gateway.session_controls'):
                reply = await connection.dispatch({'id': rid, 'method': 'prompt.submit', 'params': {
                    'session_id': 's', 'submission_id': 'send-1', 'text': text}})
            await authority.sessions['s'].task
    finally:
        await connection.close()

    assert reply['error']['data']['field'] == 'request_id', reply
    refusals = [r for r in caplog.records if 'refused for profile' in r.getMessage()]
    assert [r.levelname for r in refusals] == ['INFO'], [(r.levelname, r.getMessage()) for r in refusals]


@pytest.mark.asyncio
async def test_a_malformed_create_request_id_stays_a_warning(tmp_path, monkeypatch, caplog):
    """Only the admitted-send retry is lowered: session.create's ``invalid_params field=request_id`` still reaches errors.log."""
    from gateway.session_controls import AuthorityConnection

    async def answer(event):
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        with caplog.at_level('DEBUG', logger='gateway.session_controls'):
            reply = await connection.dispatch({'id': 1, 'method': 'session.create', 'params': {'request_id': 'x' * 300}})
    finally:
        await connection.close()

    assert reply['error']['data']['field'] == 'request_id', reply
    refusals = [r for r in caplog.records if 'refused for profile' in r.getMessage()]
    assert [r.levelname for r in refusals] == ['WARNING'], [(r.levelname, r.getMessage()) for r in refusals]
