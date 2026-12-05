"""Real gateway, real SDK and loopback completion server."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.gateway.test_session_llm_oneshot import _gateway
from tests.gateway.fixtures.local_recovery_probe import child_env, rpc, websocket


@pytest.mark.platforms("linux")
def test_direct_rpc_and_cli(tmp_path):
    async def probe(home, work, peer, desc):
        async with websocket(home, desc) as ws:
            reply = await rpc(ws, 'session.create', request_id='direct', source='oneshot',
                              toolsets=[], cwd=str(work), model='session-model')
            sid = reply['result']['session_id']
            result = await rpc(ws, 'llm.oneshot', session_id=sid, direct=True, input='DIRECT_PROBE')
            assert 'result' in result, result
            data = result['result']
            assert data['text'] == 'RECOVERY_ACK_DIRECT_PROBE', data
            receipt = data['direct_receipt']
            assert receipt['status'] == 'completed' and receipt['api_calls'] == 1, receipt
            assert receipt['total_tokens'] == 15 and receipt['cost_status'] == 'unknown', receipt
            matching = [r for r in peer.requests if r.get('messages') == [{'role': 'user', 'content': 'DIRECT_PROBE'}]]
            assert len(matching) == 1, peer.requests
            assert matching[0]['model'] == 'session-model' and matching[0]['max_tokens'] == 64
            assert not matching[0].get('tools')
            assert any(token == 'edge-token' and 'DIRECT_PROBE' in body for token, body in peer.tokens)
            snap = (await rpc(ws, 'session.resume', session_id=sid))['result']
            assert 'DIRECT_PROBE' not in json.dumps(snap['messages'])
            before = len(peer.requests)
            bad = await rpc(ws, 'llm.oneshot', session_id=sid, direct=True, input='x', task='title')
            assert 'error' in bad and len(peer.requests) == before
            for limit in (0, 513, 1.5, True):
                bad = await rpc(ws, 'llm.oneshot', session_id=sid, direct=True, input='x', max_tokens=limit)
                assert 'error' in bad and len(peer.requests) == before
            larger = await rpc(ws, 'llm.oneshot', session_id=sid, direct=True, input='LONGER', max_tokens=256)
            assert larger['result']['direct_receipt']['status'] == 'completed', larger
            assert peer.requests[-1]['max_tokens'] == 256
            assert len(peer.requests) == before + 1

    with _gateway(tmp_path, named=True) as (home, work, peer, desc):
        asyncio.run(probe(home, work, peer, desc))
        env = child_env()
        env.update(HOME=str(home.parent / 'user'), USERPROFILE=str(home.parent / 'user'),
                   HERMES_HOME=str(home), PYTHONPATH=str(Path(__file__).resolve().parents[2]),
                   OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=f'http://127.0.0.1:{peer.server_port}/v1')
        report = work / 'usage.json'
        proc = subprocess.run([sys.executable, '-m', 'hermes_cli.main', '--execution-mode', 'direct',
                               '-z', 'Reply exactly OK', '--usage-file', str(report)],
                              cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=120, check=False)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        assert proc.stdout.strip() == 'RECOVERY_ACK_Reply exactly OK'
        usage = json.loads(report.read_text())
        assert usage['execution_mode'] == 'direct' and usage['api_calls'] == 1, usage
        assert usage['total_tokens'] == 15 and usage['cost_status'] == 'unknown'


@pytest.mark.parametrize('status', [307, 429, 503])
def test_direct_sdk_does_not_retry_or_redirect(status):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from gateway.session_direct_oneshot import _send

    attempts = []

    class Refusal(BaseHTTPRequestHandler):
        def do_POST(self):
            attempts.append(self.path)
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(status)
            self.send_header('Location', '/redirected')
            self.send_header('Content-Length', '0')
            self.end_headers()

        def log_message(self, *args):
            pass

    peer = ThreadingHTTPServer(('127.0.0.1', 0), Refusal)
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(Exception):
            _send('literal', 'model', f'http://127.0.0.1:{peer.server_port}/v1', 'local-key', {})
        assert attempts == ['/v1/chat/completions']
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)


def test_direct_guard_refusal_and_failure_receipts(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from gateway import session_direct_oneshot as direct

    policy = SimpleNamespace(client_env_scope=nullcontext)
    monkeypatch.setattr(direct, '_qualify', lambda *args: ('m', 'custom:edge', 'https://example.invalid/v1', 'key', {}))

    def no_send(*args):
        pytest.fail('selection warning must refuse before inference')

    monkeypatch.setattr(direct, '_send', no_send)
    monkeypatch.setattr('hermes_cli.model_selection_guards.selection_warnings', lambda *a, **kw: ['warning'])
    receipt = direct.run_direct(None, policy, 'literal')['direct_receipt']
    assert receipt['status'] == 'selection_refused' and receipt['api_calls'] == 0

    def failed(*args):
        raise RuntimeError('secret provider error')

    monkeypatch.setattr(direct, '_send', failed)
    monkeypatch.setattr('hermes_cli.model_selection_guards.selection_warnings', lambda *a, **kw: [])
    result = direct.run_direct(None, policy, 'literal')
    assert result['direct_receipt']['status'] == 'failed'
    assert result['direct_receipt']['api_calls'] == 1 and 'secret' not in json.dumps(result)
