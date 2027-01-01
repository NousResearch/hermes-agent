"""Ink's /save, /reload, /agents pause and /rollback on the shared owner (main's sidecar parity)."""
import asyncio
import json
import os
from pathlib import Path

import pytest

from hermes_constants import _container_or_chmod_skipped
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import transcript_rows
from tests.gateway.test_session_busy_controls import owner, settled
from tests.gateway.fixtures.local_recovery_probe import rpc, websocket


@pytest.mark.platforms("linux")
def test_session_save_exports_the_stored_transcript_under_the_profile_home(tmp_path):
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='save', source='tui', toolsets=[]))['result']['session_id']
                await rpc(ws, 'prompt.submit', session_id=sid, input_id='first', text='SAVE_ME')
                await settled(home)
                saved = await rpc(ws, 'session.save', session_id=sid)
                assert 'result' in saved, saved
                path = saved['result']['file']
                assert path.startswith(str(home / 'sessions' / 'saved' / 'hermes_conversation_')), path
                if not _container_or_chmod_skipped():
                    assert Path(path).stat().st_mode & 0o777 == 0o600
                data = json.loads(await asyncio.to_thread(Path(path).read_text, encoding='utf-8'))
                contents = [m.get('content') for m in data['messages']]
                assert 'SAVE_ME' in contents and 'CONTROL_ACK' in contents, data
                for params, reason in [({'session_id': sid, 'format': 'md'}, 'invalid_params'),
                                       ({'session_id': sid, 'profile': 'foreign'}, 'profile_mismatch'),
                                       ({}, 'invalid_params')]:
                    assert (await rpc(ws, 'session.save', **params))['error']['message'] == reason
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_session_export_returns_the_rendered_transcript_for_the_client_to_write(tmp_path):
    """T10/T11: ``session.export`` hands the client the rendered ``/save`` transcript; the gateway
    writes nothing, so a remote Desktop and a local Ink save to the user's own disk."""
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='exp', source='tui', toolsets=[]))['result']['session_id']
                await rpc(ws, 'prompt.submit', session_id=sid, input_id='first',
                          text='EXPORT_ME sk-ant-api03-' + 'a' * 40)
                await settled(home)
                saved = home / 'sessions' / 'saved'
                before = sorted(saved.iterdir()) if saved.exists() else []
                as_json = (await rpc(ws, 'session.export', session_id=sid))['result']
                assert as_json['format'] == 'json' and as_json['filename'].endswith('.json'), as_json
                contents = [m.get('content') for m in json.loads(as_json['content'])['messages']]
                assert any('EXPORT_ME' in (c or '') for c in contents), contents
                md = (await rpc(ws, 'session.export', session_id=sid, format='markdown', redact=True))['result']
                assert md['format'] == 'md' and md['filename'].endswith('.md')
                assert 'EXPORT_ME' in md['content'] and 'a' * 40 not in md['content']
                html = (await rpc(ws, 'session.export', session_id=sid, format='html'))['result']
                assert html['content'].lstrip().lower().startswith('<!doctype html')
                assert (sorted(saved.iterdir()) if saved.exists() else []) == before  # nothing written
                for params, reason in [({'session_id': sid, 'format': 'pdf'}, 'invalid_params'),
                                       ({'session_id': sid, 'redact': 'yes'}, 'invalid_params'),
                                       ({'session_id': sid, 'profile': 'foreign'}, 'profile_mismatch'),
                                       ({}, 'invalid_params')]:
                    assert (await rpc(ws, 'session.export', **params))['error']['message'] == reason, params
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_reload_env_rereads_the_profile_dotenv_for_a_controlled_session(tmp_path):
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='reload', source='tui', toolsets=[]))['result']['session_id']
                env = home / '.env'
                await asyncio.to_thread(env.write_text, 'TUI_RELOAD_PROBE=one\n')
                first = await rpc(ws, 'reload.env', session_id=sid)
                assert first.get('result', {}).get('updated', 0) >= 1, first
                assert (await rpc(ws, 'reload.env', session_id=sid))['result'] == {'updated': 0}
                # Same size, same inode, pinned mtime: only the bytes distinguish the versions. On a
                # kernel with coarse ctime a same-tick rewrite also kept ctime, and a stat-keyed .env
                # memo served the old value (CI run 39146191939); the memo now keys on content.
                pinned = env.stat()
                await asyncio.to_thread(env.write_text, 'TUI_RELOAD_PROBE=two\n')
                os.utime(env, ns=(pinned.st_atime_ns, pinned.st_mtime_ns))
                assert env.stat().st_size == pinned.st_size
                assert (await rpc(ws, 'reload.env', session_id=sid))['result'] == {'updated': 1}
                # A bare frame never rewrites the shared owner's environment.
                for params, reason in [({}, 'invalid_params'), ({'session_id': sid, 'profile': 'foreign'}, 'profile_mismatch'),
                                       ({'session_id': sid, 'force': True}, 'invalid_params')]:
                    assert (await rpc(ws, 'reload.env', **params))['error']['message'] == reason
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_delegation_pause_toggles_the_spawn_gate_and_status_reports_it(tmp_path):
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                await rpc(ws, 'session.create', request_id='pause', source='tui', toolsets=[])
                paused = await rpc(ws, 'delegation.pause', paused=True)
                assert paused.get('result') == {'paused': True}, paused
                assert (await rpc(ws, 'delegation.status'))['result']['paused'] is True
                assert (await rpc(ws, 'delegation.pause', paused=False))['result'] == {'paused': False}
                assert (await rpc(ws, 'delegation.status'))['result']['paused'] is False
                for params, reason in [({'paused': 'yes'}, 'invalid_params'), ({'paused': True, 'profile': 'foreign'},
                                       'profile_mismatch')]:
                    assert (await rpc(ws, 'delegation.pause', **params))['error']['message'] == reason
                assert (await rpc(ws, 'delegation.status'))['result']['paused'] is False
        asyncio.run(probe())


async def _git_rpc(ws, method, **params):
    """``rpc`` with room for checkpoint git calls: each one resolves Hermes' managed git first, which
    can take a second per call on a cold test home (the shared helper waits 20 s)."""
    await ws.send(json.dumps({'jsonrpc': '2.0', 'id': method, 'method': method, 'params': params}))
    async with asyncio.timeout(120):
        while True:
            reply = json.loads(await ws.recv())
            if reply.get('id') == method:
                return reply


@pytest.mark.platforms("linux")
def test_session_export_keeps_the_assistant_reply_and_refuses_a_client_path(tmp_path):
    """T11: the JSON export carries the assistant's reply, and a client cannot steer a gateway-side
    write with ``path`` (unknown params are refused; the client alone picks where the file goes)."""
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='export', source='tui', toolsets=[]))['result']['session_id']
                await rpc(ws, 'prompt.submit', session_id=sid, input_id='first', text='EXPORT_ME')
                await settled(home)
                exported = (await rpc(ws, 'session.export', session_id=sid, format='json'))['result']
                contents = [m.get('content') for m in json.loads(exported['content'])['messages']]
                assert 'CONTROL_ACK' in contents, contents
                refused = await rpc(ws, 'session.export', session_id=sid, format='md', path='/etc/x')
                assert refused['error']['message'] == 'invalid_params', refused
                assert not (home / 'sessions' / 'saved').exists(), 'session.export must not write on the gateway host'
        asyncio.run(probe())



@pytest.mark.platforms("linux")
def test_session_export_json_restores_with_its_title_through_import_sessions(tmp_path):
    """CLI-19: the classic CLI's ``/save json`` is this export, so it must be the canonical snapshot:
    ``import_sessions`` restores the session with its title and messages."""
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='rt', source='tui', toolsets=[]))['result']['session_id']
                await rpc(ws, 'prompt.submit', session_id=sid, input_id='first', text='SAVE_ME')
                await settled(home)
                revision = (await rpc(ws, 'session.resume', session_id=sid))['result']['revision']
                renamed = await rpc(ws, 'session.mutate', session_id=sid, request_id='title', expected_revision=revision,
                                    operation='rename', payload={'title': 'Saved Title'})
                assert 'result' in renamed, renamed
                data = json.loads((await rpc(ws, 'session.export', session_id=sid, format='json'))['result']['content'])
                assert data['title'] == 'Saved Title' and all('active' in m for m in data['messages']), data
                with open_persistence(profile_scope(home=tmp_path / 'restored')) as restored:
                    assert restored.maintenance.import_sessions([data]).ok
                    assert restored.sessions.get(data['id']).title == 'Saved Title'
                    assert 'SAVE_ME' in [m['content'] for m in transcript_rows(restored, data['id'])]
        asyncio.run(probe())

def _checkpoint(home, cwd, reason):
    """A checkpoint in the owner profile's shared store (what the agent takes before a write)."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from agent.checkpoints.manager import CheckpointManager
    token = set_hermes_home_override(str(home))
    try:
        assert CheckpointManager(enabled=True).ensure_checkpoint(str(cwd), reason)
    finally:
        reset_hermes_home_override(token)


def _agent_write(home, path, text):
    """A file write Hermes made (and recorded in the agent-write ledger that safe restore reads)."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from agent.checkpoints.manager import CheckpointManager
    path.write_text(text)
    token = set_hermes_home_override(str(home))
    try:
        CheckpointManager(enabled=True).record_agent_write(str(path))
    finally:
        reset_hermes_home_override(token)
