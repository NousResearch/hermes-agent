"""#154336: a cold managed worker must reach its first model request on Windows.

Only Git's stall and the provider are fixtures. The gateway, worker, provider
profile, version resolver and subprocess cleanup run unmodified.
"""
from __future__ import annotations

import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import jwt
import psutil
import pytest

from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until


_PROBE_DEADLINE = 9
_REPLY = 'LOOPBACK_VERSION_PROBE_OK'


def _install_git_fixture(tmp_path, checkout):
    from distlib.scripts import ScriptMaker

    git = shutil.which('git')
    if git is None:
        pytest.skip('Git is required for the install-stamp checkout')
    subprocess.run([git, 'init', '-q', str(checkout)], stdin=subprocess.DEVNULL,
                   check=True, capture_output=True, timeout=10)
    (checkout / 'install-stamp.json').write_text(json.dumps({
        'source': 'git', 'updateMechanism': 'self', 'commit': '1' * 40, 'baseVersion': '9.8.7',
    }), encoding='utf-8')

    shim = tmp_path / 'bin'
    shim.mkdir()
    script = tmp_path / 'git.py'
    script.write_text(f'''#!python
import os, subprocess, sys
from pathlib import Path
if (os.environ.get('HERMES_KANBAN_TASK') and Path.cwd() == Path({str(checkout)!r})
        and sys.argv[1:] == ['rev-parse', 'HEAD']):
    # No output redirection: this child owns duplicates of the probe's captured handles.
    subprocess.run([{sys.executable!r}, '-c', {"import json, os, threading, time; from pathlib import Path; Path('pipe-holder.json').write_text(json.dumps({'pid': os.getpid(), 'started': time.time()})); threading.Event().wait(24)"!r}], check=True)
else:
    sys.exit(subprocess.call([{git!r}, *sys.argv[1:]]))
''', encoding='utf-8')
    maker = ScriptMaker(str(tmp_path), str(shim))
    maker.executable = sys.executable
    maker.variants = {''}
    maker.make(script.name)
    assert (shim / 'git.exe').is_file()
    return shim


def _claim_card(home, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect

    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(home))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    workspace = home / 'workspace'
    workspace.mkdir()
    kb.create_board('owned')
    with closing(connect(board='owned')) as conn:
        tid = kb.create_task(conn, title='Version probe coverage', assignee='default',
                             workspace_kind='dir', workspace_path=str(workspace))
        task = kb.claim_task(conn, tid)
        assert task is not None
    return dict(board='owned', task_id=tid, run_id=task.current_run_id, claim_lock=task.claim_lock)


def _read_holder(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError:  # the subprocess just opened the marker for writing
        return None


async def _assert_worker_request(home, desc, card, model, marker, provider):
    async with websocket(home, desc) as ws:
        reply = await rpc(ws, 'kanban.run', **card)
        assert 'result' in reply, reply
        accepted = reply['result']
        holder = await async_wait_until(lambda: _read_holder(marker), timeout=40,
                                        what='the managed worker to start the Git pipe holder')
        request = await async_wait_until(
            lambda: next((r for r in model.requests if r['body'] and
                          any(f"work kanban task {card['task_id']}" in str(m.get('content'))
                              for m in r['body'].get('messages', []))), None),
            timeout=_PROBE_DEADLINE, what=f'{provider} first HTTP request after the Git pipe holder started',
        )
        elapsed = request['t'] - holder['started']
        assert 0 <= elapsed < _PROBE_DEADLINE, f'{provider} first HTTP request took {elapsed:.2f}s after Git started'
        if provider == 'nous':
            assert 'client=hermes-client-v9.8.7' in request['body']['tags']
        else:
            assert request['headers']['user-agent'] == 'HermesAgent/9.8.7'
        assert not psutil.pid_exists(holder['pid']), 'timed-out Git left its pipe holder alive'
        print(f'{provider}: first HTTP request {elapsed:.2f}s after Git pipe holder started')

        async def receipt():
            reply = await rpc(ws, 'prompt.receipt', session_id=accepted['session_id'],
                              admission_id=accepted['receipt']['admission_id'], include_result=True)
            result = reply['result']
            return result if result['status'] == 'terminal' else None

        result = await async_wait_until(receipt, timeout=25, what='managed worker turn to settle')
        # The receipt may trim the result for a receipt-only reader; the board is the
        # dispatcher's durable witness for the outcome of this exact claimed attempt.
        assert result['status'] == 'terminal', result
        from gateway.session_kanban import worker_result
        from hermes_cli.kanban_db import kanban_db_path

        worker = worker_result(kanban_db_path(board=card['board']), card)
        assert (worker.get('exit_code'), worker.get('last_output')) == (0, _REPLY), worker


def _seed_provider(home, env, provider, base_url):
    if provider == 'opencode-go':
        env['OPENCODE_GO_API_KEY'] = 'loopback-test-key'
        return
    from hermes_cli.auth_nous import NOUS_INFERENCE_INVOKE_SCOPE

    # A wholly local JWT fixture for the resolver's scope/expiry checks. No live
    # OAuth, refresh grant or production credential is used or copied.
    token = jwt.encode({'scope': NOUS_INFERENCE_INVOKE_SCOPE, 'exp': int(time.time()) + 7200},
                       key='local-fixture-signing-key-not-for-production', algorithm='HS256')
    (home / 'auth.json').write_text(json.dumps({'version': 1, 'providers': {'nous': {
        'access_token': token, 'scope': NOUS_INFERENCE_INVOKE_SCOPE,
    }}}), encoding='utf-8')
    env.update(NOUS_INFERENCE_BASE_URL=base_url, NOUS_PORTAL_BASE_URL=base_url)


@pytest.mark.platforms('windows')
@pytest.mark.parametrize('provider', ['nous', 'opencode-go'])
def test_kanban_worker_first_request_survives_a_stalled_version_probe(tmp_path, monkeypatch, provider):
    root = Path(__file__).resolve().parents[2]
    home, user, checkout = (tmp_path / name for name in ('state', 'user', 'checkout'))
    for directory in (home, user, checkout):
        directory.mkdir()
    shim = _install_git_fixture(tmp_path, checkout)
    card = _claim_card(home, monkeypatch)
    marker = checkout / 'pipe-holder.json'
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), HERMES_KANBAN_HOME=str(home),
               HERMES_INSTALL_ROOT=str(checkout), PYTHONPATH=str(root), PYTHONUNBUFFERED='1',
               PATH=str(shim) + os.pathsep + env['PATH'], NO_PROXY='127.0.0.1',
               HTTP_PROXY='http://127.0.0.1:1', HTTPS_PROXY='http://127.0.0.1:1')
    with FakeLLMServer(default_text=_REPLY, aux=lambda _: Text(_REPLY)) as model:
        _seed_provider(home, env, provider, model.base_url)
        cfg = {'gateway': {'multiplex_profiles': False}, 'kanban': {'dispatch_in_gateway': False},
               'platform_toolsets': {'cli': []}, 'updates': {'check': False},
               'auxiliary': {'title_generation': {'enabled': False}},
               'model': {'provider': provider, 'default': 'fake-model', 'base_url': model.base_url,
                         'context_length': 128000, 'api_mode': 'chat_completions'}}
        (home / 'config.yaml').write_text(json.dumps(cfg), encoding='utf-8')
        with daemon(root, home, env, barrier=False) as (_, desc):
            try:
                asyncio.run(_assert_worker_request(home, desc, card, model, marker, provider))
            except Exception:
                for log in (home / 'restart.log', home / 'logs' / 'managed-worker.log', home / 'logs' / 'errors.log'):
                    if log.is_file():
                        print(f'{log.name}:\n{log.read_text(encoding="utf-8", errors="replace")[-6000:]}')
                raise
            finally:
                if holder := _read_holder(marker):
                    try:
                        proc = psutil.Process(holder['pid'])
                        if abs(proc.create_time() - holder['started']) < 5:
                            proc.kill()
                            proc.wait(5)
                    except psutil.NoSuchProcess:
                        pass
