"""A route with ``resume_session`` runs internal turns (delegation or process completion, wake) in the delivery's
closed session and finalizes it again. Without it the turn gets a new session; a reset session stays closed."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

MARK = 'TICKET-ALFA'
SECRET = 'owned-hook-secret'


@pytest.mark.parametrize('mode,producer', [('resume', 'delegation'), ('resume', 'wake'),
                                           ('resume', 'process'),
                                           ('default', 'delegation'), ('reset', 'wake')])
def test_internal_turn_after_webhook_complete(tmp_path, mode, producer):
    result = subprocess.run([sys.executable, __file__, mode, producer],
        env=dict(os.environ, HERMES_HOME=str(tmp_path)), capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-8000:]


async def probe(peer, mode, producer):
    import aiohttp
    from gateway.config import Platform, PlatformConfig
    from gateway.platforms.webhook import WebhookAdapter
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.wake import deliver_wake
    from tests.fixtures.storage_read import session_row
    from tests.gateway.fixtures.webhook_route_authority import standard_webhook_headers
    from tests.gateway.test_completion_admission import pending
    from tests.waiting import async_wait_until

    runner = GatewayRunner()
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='webhook-test')
    route = {'prompt': '{text}'}
    if mode != 'default':
        route['resume_session'] = True
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        'host': '127.0.0.1', 'port': 0, 'secret': SECRET, 'routes': {'fixture': route}}))
    sends = []
    real_send = adapter.send

    async def send(*args, **kwargs):
        result = await real_send(*args, **kwargs)
        sends.append(result.success)
        return result
    adapter.send = send
    adapter.gateway_runner = runner
    runner.adapters[Platform.WEBHOOK] = adapter
    runner._wire_adapter_handlers(adapter)
    assert await adapter.connect()
    port = next(iter(adapter._runner.sites))._server.sockets[0].getsockname()[1]

    def rows():
        return [row for sid in list(authority.sessions) for row in
                authority.persistence.admissions.list(session_id=sid, pending_only=False)]

    def row_of(sid):
        return session_row(authority.persistence, sid)

    async def closed(sid):
        await async_wait_until(lambda: row_of(sid)['end_reason'] == 'webhook_complete' and row_of(sid)['ended_at'],
                               timeout=20, what='the session to be finalized')

    try:
        body = json.dumps({'text': f'{MARK} la impresora no enciende'}).encode()
        async with aiohttp.ClientSession() as client:
            accepted = await client.post(f'http://127.0.0.1:{port}/webhooks/fixture', data=body,
                                         headers=standard_webhook_headers(SECRET, 'entrega-fija', body))
            assert accepted.status == 202, await accepted.text()
        await async_wait_until(lambda: rows() and rows()[0].status == 'terminal', timeout=25,
                               what='the delivery to settle')
        original, key = rows()[0].target_session_id, rows()[0].payload['native_text_v1']['route']
        await closed(original)
        if mode == 'reset':
            authority.persistence.sessions.reopen(original)
            authority.persistence.sessions.end(original, 'session_reset')

        # Two internal turns in a row on the resumed route: it can be resumed more than once.
        for turn in ('uno', 'dos') if mode == 'resume' else ('uno',):
            entry = runner.session_store.lookup_by_session_key(key)
            seen, sent = len(peer.requests), len(sends)
            if producer == 'delegation':
                event = dict(pending(key, f'deleg_{turn}'), parent_session_id=original)
                assert await runner._deliver_async_delegation_group([event]) is True
            elif producer == 'process':
                event = {'type': 'completion', 'session_id': f'proc_{turn}', 'started_at': 1700000000.0,
                         'command': 'make', 'exit_code': 0, 'output': 'listo', 'session_key': key,
                         'parent_session_id': original}
                assert await runner._deliver_completion_notification(f'AVISO {turn}', event) is True
            else:
                await deliver_wake(adapter, text=f'AVISO {turn}', source=entry.origin)
            if mode == 'reset':
                # The pinned session was closed by a reset: the wake settles without a model call.
                await async_wait_until(lambda: len(rows()) == 2 and all(r.status == 'terminal' for r in rows()),
                                       timeout=25, what='the wake to settle')
                assert len(peer.requests) == seen and row_of(original)['end_reason'] == 'session_reset'
                break
            await async_wait_until(lambda: len(peer.requests) > seen and len(sends) > sent, timeout=25,
                                   what='the internal turn and its reply')
            await async_wait_until(lambda: all(r.status == 'terminal' for r in rows()), timeout=20,
                                   what='the internal turn to settle')
            history = json.dumps(peer.requests[-1]['messages'])
            current = runner.session_store.lookup_by_session_key(key).session_id
            assert sends[-1] is True
            if mode == 'resume':
                assert MARK in history, history[-2000:]
                assert current == original
                await closed(original)
            else:
                assert MARK not in history and current != original
                assert row_of(original)['end_reason'] == 'webhook_complete'
    finally:
        await adapter.disconnect()


def main():
    from http.server import ThreadingHTTPServer
    import threading
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tests.gateway.fixtures.shared_authority_peer import ModelPeer
    peer = ThreadingHTTPServer(('127.0.0.1', 0), ModelPeer)
    peer.requests, peer.metadata_requests = [], []
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    os.environ.update(OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url)
    Path(os.environ['HERMES_HOME'], 'config.yaml').write_text(
        f'model:\n  default: local-wire-stub\n  provider: custom\n  base_url: {url}\n'
        'streaming:\n  enabled: false\nauxiliary:\n  title_generation:\n    enabled: false\n')
    try:
        asyncio.run(probe(peer, *sys.argv[1:]))
    finally:
        peer.shutdown()
        peer.server_close()


if __name__ == '__main__':
    import traceback
    status = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
