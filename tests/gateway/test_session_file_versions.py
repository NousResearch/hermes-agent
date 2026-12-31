"""``rollback.file_history`` / ``rollback.file_restore`` on the shared owner: real gateway, git and files."""
import asyncio
import base64
import contextlib
import hashlib
import json

import pytest

from agent.checkpoints.pruning import store_lock
from tests.gateway.fixtures.local_recovery_probe import rpc, websocket
from tests.gateway.test_session_busy_controls import owner
from tests.gateway.test_session_tui_ops import _checkpoint, _git_rpc

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


async def _session(ws, work, name, **params):
    return (await rpc(ws, 'session.create', request_id=name, source='tui', toolsets=[], cwd=str(work),
                      **params))['result']['session_id']


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize('nested', [False, True])
def test_one_file_is_listed_compared_and_restored_without_losing_current_work(tmp_path, nested):
    with owner(tmp_path) as (home, _peer, desc):
        work = tmp_path / 'work'
        (work / 'src').mkdir(parents=True)
        # Exact names, never pathspecs: ``a[1].txt`` as a glob would also reach ``a1.txt``.
        doc, other = work / 'src' / 'a[1].txt', work / 'src' / 'a1.txt'
        name = 'src/a[1].txt'

        async def probe():
            async with websocket(home, desc) as ws:
                # A nested package can own the first file-tool checkpoint in a monorepo.
                cwd = tmp_path if nested else work
                off = await _session(ws, cwd, 'off')
                sid = await _session(ws, cwd, 'on', checkpoints=True)
                doc.write_bytes(b'one\r\ntail\n')
                doc.chmod(0o755)
                other.write_text('other 1\n')
                await asyncio.to_thread(_checkpoint, home, work, 'before write_file')
                other.write_text('other 2\n')  # a checkpoint in which the file did not change
                await asyncio.to_thread(_checkpoint, home, work, 'before patch')
                doc.write_bytes(b'two\ntail\n')
                await asyncio.to_thread(_checkpoint, home, work, 'before terminal')
                doc.write_bytes(b'unsaved work\ntail\n')

                async def history(**params):
                    reply = await _git_rpc(ws, 'rollback.file_history', session_id=sid, path=str(doc), **params)
                    assert 'result' in reply, reply
                    return reply['result']

                async def restore(**params):
                    return (await _git_rpc(ws, 'rollback.file_restore', **{
                        'session_id': sid, 'path': str(doc), **params}))['result']

                assert (await _git_rpc(ws, 'rollback.file_history', session_id=off, path=doc.relative_to(cwd).as_posix()))['result'] == {
                    'enabled': False, 'versions': [], 'current_hash': ''}
                seen = await history()
                assert [v['reason'] for v in seen['versions']] == ['before terminal', 'before write_file'], seen
                assert all(len(v['hash']) == 40 and v['timestamp'] > 1e9 for v in seen['versions']), seen
                assert seen['current_hash'] == _sha(doc.read_bytes()) and 'matches' not in seen, seen
                first = seen['versions'][1]['hash']
                shown = (await history(hash=first))['preview']
                assert shown['text'] == 'one\r\ntail\n', shown
                assert shown['diff'] == (f'--- a/{name}\n+++ b/{name}\n@@ -1,2 +1,2 @@\n'
                                         '-unsaved work\n+one\r\n tail\n'), shown

                # Written since it was compared: refused, and nothing on disk moves.
                doc.write_bytes(b'newer work\n')
                stale = await restore(hash=first, current_hash=seen['current_hash'])
                assert stale['ok'] is False and 'changed on disk' in stale['error'], stale
                gone = await restore(hash='0' * 40, current_hash=_sha(b'newer work\n'))
                assert gone['ok'] is False and 'no longer kept' in gone['error'], gone
                denied = await restore(session_id=off, hash=first, current_hash=_sha(b'newer work\n'))
                assert denied['ok'] is False and doc.read_bytes() == b'newer work\n', denied

                assert await restore(hash=first, current_hash=_sha(b'newer work\n')) == {'ok': True}
                assert doc.read_bytes() == b'one\r\ntail\n' and doc.stat().st_mode & 0o777 == 0o755
                assert other.read_text() == 'other 2\n'
                after = await history()
                assert after['matches'] == first, after
                # The replaced work is itself a version, so the restore can be undone.
                backup = after['versions'][0]
                assert backup['reason'].startswith('pre-rollback'), after
                assert (await history(hash=backup['hash']))['preview']['text'] == 'newer work\n'
                assert await restore(hash=backup['hash'], current_hash=after['current_hash']) == {'ok': True}
                assert doc.read_bytes() == b'newer work\n'
        asyncio.run(probe())


@pytest.mark.platforms("linux", "macos")
def test_a_file_that_cannot_be_served_or_backed_up_is_refused_untouched(tmp_path):
    with owner(tmp_path) as (home, _peer, desc):
        work = tmp_path / 'work'
        work.mkdir()
        big, picture, outside = work / 'big.txt', work / 'p.png', tmp_path / 'outside.txt'
        big.write_bytes(b'small\n')
        picture.write_bytes(PNG)
        outside.write_text('outside\n')
        (work / 'raw.bin').write_bytes(b'\0\1\2')
        (work / 'link.txt').symlink_to(big)

        async def probe():
            async with websocket(home, desc) as ws:
                sid = await _session(ws, work, 'on', checkpoints=True)
                await asyncio.to_thread(_checkpoint, home, work, 'before write_file')

                async def preview(path):
                    row = (await _git_rpc(ws, 'rollback.file_history', session_id=sid, path=path))['result']
                    [version] = row['versions']
                    assert row['matches'] == version['hash'], row
                    return (await _git_rpc(ws, 'rollback.file_history', session_id=sid, path=path,
                                           hash=version['hash']))['result']['preview'], version['hash']

                assert (await preview('p.png'))[0] == {
                    'image': 'data:image/png;base64,' + base64.b64encode(PNG).decode()}
                assert set((await preview('raw.bin'))[0]) == {'unavailable'}
                shown, version = await preview('big.txt')
                assert shown == {'text': 'small\n', 'diff': ''}, shown

                # Over the checkpoint size limit: the safety snapshot leaves it out, so it is not replaced.
                work_in_progress = b'x' * (11 * 1024 * 1024)
                big.write_bytes(work_in_progress)
                # Sent while the store is in use (the gateway's own prune takes this lock): it waits its turn,
                # and the same socket answers other requests meanwhile.
                replies = {}

                async def until(answered, seconds):
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(seconds):
                            while answered not in replies:
                                frame = json.loads(await ws.recv())
                                replies[frame.get('id')] = frame
                    return answered in replies

                with store_lock(home / 'checkpoints', timeout=30):
                    for method, params in [('rollback.file_restore', {
                            'session_id': sid, 'path': 'big.txt', 'hash': version,
                            'current_hash': _sha(work_in_progress)}), ('session.list', {})]:
                        await ws.send(json.dumps({'jsonrpc': '2.0', 'id': method, 'method': method, 'params': params}))
                    assert await until('session.list', 60)
                    assert not await until('rollback.file_restore', 2), replies['rollback.file_restore']
                assert await until('rollback.file_restore', 120)
                refused = replies['rollback.file_restore']['result']
                assert refused['ok'] is False and 'could not be backed up' in refused['error'], refused
                assert big.read_bytes() == work_in_progress

                for path in (str(outside), '../outside.txt', 'link.txt', '.', 'missing.txt'):
                    reply = await _git_rpc(ws, 'rollback.file_history', session_id=sid, path=path)
                    assert reply['error']['message'] == 'invalid_params', (path, reply)
                    reply = (await _git_rpc(ws, 'rollback.file_restore', session_id=sid, path=path, hash=version,
                                            current_hash=_sha(b'outside\n')))['result']
                    assert reply['ok'] is False and reply['error'], (path, reply)
                assert outside.read_text() == 'outside\n' and (work / 'link.txt').is_symlink()
                for method, params, reason in [
                    ('rollback.file_history', {'path': 'big.txt', 'hash': version[:8]}, 'invalid_checkpoint'),
                    ('rollback.file_history', {'path': 'big.txt', 'profile': 'foreign'}, 'profile_mismatch'),
                    ('rollback.file_history', {}, 'invalid_params'),
                    ('rollback.file_restore', {'path': 'big.txt', 'hash': version}, 'invalid_params'),
                ]:
                    reply = await _git_rpc(ws, method, session_id=sid, **params)
                    assert reply['error']['message'] == reason, (method, params, reply)
        asyncio.run(probe())


@pytest.mark.platforms("linux", "macos")
def test_file_versions_stop_at_the_oldest_checkpoint_rollback_lists(tmp_path):
    """The store keeps a few checkpoints past ``max_snapshots`` between count trims. Desktop must offer
    none of them: neither listed nor, by a hash it saw earlier, previewed or restored."""
    with owner(tmp_path, {'checkpoints': {'max_snapshots': 5}}) as (home, _peer, desc):
        work = tmp_path / 'work'
        work.mkdir()
        doc, still = work / 'doc.txt', work / 'still.txt'
        still.write_text('unchanged\n')

        async def probe():
            async with websocket(home, desc) as ws:
                sid = await _session(ws, work, 'on', checkpoints=True)

                async def call(method, **params):
                    return await _git_rpc(ws, method, session_id=sid, **params)

                async def take(index):
                    doc.write_text(f'{index}\n')
                    await asyncio.to_thread(_checkpoint, home, work, f'step-{index}')

                for index in range(5):
                    await take(index)
                first = (await call('rollback.file_history', path='doc.txt'))['result']['versions'][-1]
                assert first['reason'] == 'step-0', first
                await take(5)  # the store now holds six, one past the limit

                listed = [c['hash'] for c in (await call('rollback.list'))['result']['checkpoints']]
                changed = (await call('rollback.file_history', path='doc.txt'))['result']
                assert [v['hash'] for v in changed['versions']] == listed and len(listed) == 5, changed
                # Unchanged since before the window, so its one version is where the window starts.
                [only] = (await call('rollback.file_history', path='still.txt'))['result']['versions']
                assert only['hash'] == listed[-1], only

                past = await call('rollback.file_history', path='doc.txt', hash=first['hash'])
                assert past['error']['message'] == 'invalid_checkpoint', past
                refused = (await call('rollback.file_restore', path='doc.txt', hash=first['hash'],
                                      current_hash=changed['current_hash']))['result']
                assert refused['ok'] is False and 'no longer kept' in refused['error'], refused
                assert doc.read_text() == '5\n'
        asyncio.run(probe())
