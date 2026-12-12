"""A canonical /v1/runs turn reports its own cache reads and writes, as the direct path does (#102101)."""
import asyncio
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import threading

import aiohttp

from tests.gateway.fixtures.local_recovery_probe import daemon
from tests.gateway.fixtures.shared_authority_peer import ModelPeer


class CacheUsageModelPeer(ModelPeer):
    """Every streamed reply reports 100 prompt tokens, 60 of them read from the provider cache."""

    def do_POST(self):
        output = self.wfile

        class StreamUsage:
            def write(self, data):
                if data == b'data: [DONE]\n\n':
                    chunk = {'id': 'chatcmpl-local', 'object': 'chat.completion.chunk',
                             'model': 'local-wire-stub', 'created': 1, 'choices': [],
                             'usage': {'prompt_tokens': 100, 'completion_tokens': 5, 'total_tokens': 105,
                                       'prompt_tokens_details': {'cached_tokens': 60}}}
                    output.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
                return output.write(data)

            def flush(self):
                output.flush()

        self.wfile = StreamUsage()
        try:
            super().do_POST()
        finally:
            self.wfile = output


def test_canonical_run_reports_turn_cache_tokens(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), CacheUsageModelPeer)
    peer.requests, peer.metadata_requests = [], []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        api_port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{peer.server_port}/v1'
    cfg = {'model': {'provider': 'custom', 'default': 'local-wire-stub', 'base_url': base},
           'gateway': {'platforms': {'api_server': {'enabled': True, 'port': api_port, 'host': '127.0.0.1'}},
                       'multiplex_profiles': False},
           'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(home)}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    env = {k: os.environ[k] for k in ('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED') if k in os.environ}
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, API_SERVER_KEY='runs-usage-secret',
               API_SERVER_ENABLED='true', API_SERVER_PORT=str(api_port), PYTHONUNBUFFERED='1')
    headers = {'Authorization': 'Bearer runs-usage-secret'}

    async def run_turn(client, text):
        url = f'http://127.0.0.1:{api_port}/v1/runs'
        async with client.post(url, json={'input': text, 'session_id': 'runs-usage'}, headers=headers) as response:
            assert response.status == 202, await response.text()
            run_id = (await response.json())['run_id']
        for _ in range(400):
            async with client.get(f'{url}/{run_id}', headers=headers) as response:
                status = await response.json()
            if status['status'] not in ('queued', 'running'):
                return status
            await asyncio.sleep(.05)
        raise AssertionError(f'run did not finish: {status}')

    async def exercise():
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=40)) as client:
            # The second turn runs on the same session agent, so its counters already hold the
            # first turn: each run must still report only its own share.
            for text in ('FIRST', 'SECOND'):
                status = await run_turn(client, text)
                assert status['status'] == 'completed', status
                expected = {'input_tokens': 100, 'output_tokens': 5, 'total_tokens': 105,
                            'cache_read_tokens': 60, 'cache_write_tokens': 0}
                # Only the counters: usage may also carry the served runtime (#158798).
                assert {key: status['usage'].get(key) for key in expected} == expected, status

    try:
        with daemon(root, home, env, barrier=True, fixture='api_daemon_witness.py'):
            asyncio.run(exercise())
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
