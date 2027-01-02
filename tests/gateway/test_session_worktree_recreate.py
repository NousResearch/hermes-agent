"""A turn in a chat whose worktree was removed gets a new tree at the same path and a warning, instead
of the "folder is gone, start a new chat" refusal. Real gateway, real git, loopback model, both
execution routes (in-process; the managed worker of a safe-mode session), and both records of a
tree: the launcher's (a ``-w`` tree Hermes' quit removed) and git's own (a folder deleted by hand)."""
import asyncio
import json
import shutil
import sqlite3
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest


def _git(*args, cwd):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True,
                          encoding='utf-8', stdin=subprocess.DEVNULL).stdout.strip()


@pytest.mark.skipif(shutil.which('git') is None, reason='git required')
@pytest.mark.platforms("linux")
@pytest.mark.parametrize('safe_mode', [False, True], ids=['in_process', 'managed_worker'])
@pytest.mark.parametrize('recorded', [True, False], ids=['launcher_tree_removed', 'folder_deleted'])
def test_turn_in_removed_worktree_recreates_it_and_warns(tmp_path, safe_mode, recorded):
    from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
    from tests.waiting import async_wait_until

    root = Path(__file__).resolve().parents[2]
    home, user, repo = tmp_path / 'state', tmp_path / 'user', tmp_path / 'repo'
    home.mkdir(mode=0o700)
    user.mkdir()
    repo.mkdir()
    ident = ['-c', 'user.name=t', '-c', 'user.email=t@t']
    _git('init', '-q', '-b', 'main', cwd=repo)
    _git(*ident, 'commit', '-q', '--allow-empty', '-m', 'base', cwd=repo)
    tree = repo / '.worktrees' / 'wt'
    _git('worktree', 'add', '-q', '-b', 'hermes/wt', str(tree), cwd=repo)
    _git(*ident, 'commit', '-q', '--allow-empty', '-m', 'on the branch', cwd=tree)
    branch_head = _git('rev-parse', 'HEAD', cwd=tree)
    if recorded:  # what the ``-w`` launcher writes for each tree it makes
        (home / 'tui_worktrees.json').write_text(json.dumps({'version': 1, 'trees': {
            str(tree): {'path': str(tree), 'branch': 'hermes/wt', 'repo_root': str(repo)}}}))

    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests, peer.blocked, peer.release = [], threading.Event(), threading.Event()
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False}, 'model': {'provider': 'custom', 'default': 'm', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}}, 'platform_toolsets': {'cli': []}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')

    def admission(name):
        with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
            return db.execute('SELECT status, outcome FROM session_admissions WHERE request_id=?', (name,)).fetchone()

    async def drive(desc):
        async with websocket(home, desc) as ws:
            launch = dict(toolsets=[], safe_mode=True) if safe_mode else {}
            created = await rpc(ws, 'session.create', request_id='wt', source='cli', cwd=str(tree), model='m',
                                provider='custom', base_url=url, api_key='loopback-only', **launch)
            assert 'result' in created, created
            sid = created['result']['session_id']
            rounds = []
            # Twice: the first recovery locks the new tree for the session, and a locked tree whose
            # folder goes again must still come back.
            for name in ('gone', 'gone_again'):
                if recorded:  # --force twice: the tree is locked after the first recovery
                    _git('worktree', 'remove', '--force', '--force', str(tree), cwd=repo)
                else:
                    shutil.rmtree(tree)  # git still registers the tree on its branch
                assert not tree.exists()
                notices = []
                await ws.send(json.dumps({'jsonrpc': '2.0', 'id': name, 'method': 'prompt.submit',
                                          'params': {'session_id': sid, 'input_id': name, 'text': name.upper()}}))
                async with asyncio.timeout(60):
                    while True:  # the warning precedes the turn's reply on the same socket
                        params = json.loads(await ws.recv()).get('params') or {}
                        if params.get('type') == 'notification.show':
                            notices.append(params['payload'])
                        if params.get('type') == 'message.complete':
                            break
                await async_wait_until(lambda: admission(name) == ('terminal', 'completed'),
                                       timeout=30, what=f'{name}: turn after the worktree was recreated')
                rounds.append((notices, tree.is_dir() and _git('rev-parse', 'HEAD', cwd=tree)))
            return rounds

    try:
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            rounds = asyncio.run(drive(desc))
    finally:
        peer.shutdown()
    assert 'GONE_AGAIN' in json.dumps(peer.requests)
    for notices, head in rounds:
        assert head == branch_head  # back on its old branch, its commit with it
        assert [n['key'] for n in notices] == ['workspace.recreated'], notices
        assert str(tree) in notices[0]['text'] and notices[0]['level'] == 'warn'
