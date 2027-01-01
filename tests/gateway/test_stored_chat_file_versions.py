"""A listed file's versions, asked by its chat's stored id: the chat is not open on this socket or in this owner."""
import asyncio

import pytest

from tests.gateway.fixtures.local_recovery_probe import websocket
from tests.gateway.test_session_busy_controls import owner
from tests.gateway.test_session_file_versions import _session, _sha
from tests.gateway.test_session_tui_ops import _checkpoint, _git_rpc


@pytest.mark.platforms("linux", "macos")
def test_a_stored_chat_lists_and_restores_a_home_relative_file_without_being_opened(tmp_path):
    with owner(tmp_path) as (home, _peer, desc):
        user = tmp_path / 'user'  # the owner's own home
        work = user / 'work'
        work.mkdir()
        doc, outside = work / 'plan.md', user / 'outside.md'
        doc.write_text('first\n')
        outside.write_text('outside\n')

        async def probe():
            async with websocket(home, desc) as ws:
                sid = await _session(ws, work, 'made', checkpoints=True)
            await asyncio.to_thread(_checkpoint, home, work, 'before write_file')
            doc.write_text('second\n')
            async with websocket(home, desc) as ws:  # another window, which never opened the chat
                async def ask(method, path='~/work/plan.md', **params):
                    return await _git_rpc(ws, method, session_id=sid, path=path, **params)

                listed = await ask('rollback.file_history')
                assert 'result' in listed, listed
                seen = listed['result']
                [version] = seen['versions']
                assert seen['current_hash'] == _sha(b'second\n')
                refused = await ask('rollback.file_history', path='~/outside.md')
                assert "outside the session's folder" in refused['error']['data']['detail'], refused
                done = await ask('rollback.file_restore', hash=version['hash'], current_hash=seen['current_hash'])
                assert done['result'] == {'ok': True}
                assert doc.read_text() == 'first\n' and outside.read_text() == 'outside\n'
        asyncio.run(probe())
