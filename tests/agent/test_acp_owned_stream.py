"""Teardown of real owned ACP children, including abrupt backend death."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

from tests.agent.test_acp_incremental_stream import StreamingACP, _open
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("posix")

_PEER = '''
import json, os, signal, subprocess, sys
from pathlib import Path
mode = sys.argv[1]

def term(*_):
    Path('shutdown').write_text('term')
    raise SystemExit(23)

if mode == 'term':
    signal.signal(signal.SIGTERM, term)
elif mode == 'stubborn':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
for line in sys.stdin:
    msg = json.loads(line)
    if msg['method'] == 'session/new':
        result = {'sessionId': 's'}
    elif msg['method'] == 'session/prompt':
        if mode == 'held':
            child = subprocess.Popen([sys.executable, '-c', 'import signal; signal.pause()'])
            # The parent (the ACP peer) reaps its worker in response to a TERM.
            signal.signal(signal.SIGTERM, lambda *_: (child.wait(), sys.exit(0)))
            temp = Path('pids.tmp')
            temp.write_text(f'{os.getpid()} {child.pid}')
            temp.rename('pids')
            signal.pause()
        result = {'stopReason': 'end_turn'}
    else:
        result = {'protocolVersion': 1}
    print(json.dumps(dict(jsonrpc='2.0', id=msg['id'], result=result)), flush=True)
if mode == 'term':
    signal.pause()
Path('shutdown').write_text('eof')
if mode == 'stubborn':
    signal.pause()
'''


@pytest.mark.parametrize(('mode', 'shutdown', 'code'), [('eof', 'eof', 0), ('term', 'term', 23), ('stubborn', 'eof', -9)])
def test_success_prefers_graceful_shutdown_and_bounds_escalation(tmp_path, mode, shutdown, code):
    client = StreamingACP(command=sys.executable, args=['-u', '-c', _PEER, mode], acp_cwd=str(tmp_path))
    stream = _open(client)
    try:
        chunks = list(stream)
        peer, = client.children
        assert any(choice.finish_reason == 'stop' for chunk in chunks for choice in chunk.choices)
        assert peer.returncode == code
        assert (tmp_path / 'shutdown').read_text() == shutdown
        assert peer.stdin.closed and peer.stdout.closed and peer.stderr.closed
    finally:
        stream.close()


def _running(proc):
    try:
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def test_sigkilling_backend_drains_its_held_acp_tree(tmp_path, monkeypatch):
    # An actual second Python process runs the same ACP class as a backend uses.
    # Give the backend only a synthetic stdio peer; nothing here calls a vendor.
    hermes_home = tmp_path / 'profile'
    hermes_home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(hermes_home))
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[2]))
    backend = '''
import os, sys
from agent.acp_client import ACPClient
class Client(ACPClient):
    supports_streaming = True
client = Client(command=sys.executable, args=['-u', '-c', sys.argv[1], 'held'], acp_cwd=os.getcwd())
list(client.chat.completions.create(stream=True, timeout=30, messages=[]))
'''
    owner = subprocess.Popen([sys.executable, '-u', '-c', backend, _PEER], cwd=tmp_path,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    children = []
    try:
        pids = tmp_path / 'pids'
        wait_until(lambda: pids.exists() or owner.poll() is not None, timeout=10, what='ACP child tree ready')
        assert owner.poll() is None
        peer_pid, helper_pid = map(int, pids.read_text().split())
        children = [psutil.Process(pid) for pid in (peer_pid, helper_pid)]
        assert os.getpgid(peer_pid) == os.getpgid(helper_pid) == peer_pid != os.getpgrp()
        assert all(_running(proc) for proc in children)
        owner.kill()  # On POSIX this is SIGKILL, so no Python finally or atexit handlers run.
        assert owner.wait(timeout=4) < 0
        wait_until(lambda: not any(map(_running, children)), timeout=7, what='owner-death supervisor reaped the ACP tree')
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=4)
        for proc in children:
            if _running(proc):
                proc.kill()  # Fence a failed test to its captured child identities.
