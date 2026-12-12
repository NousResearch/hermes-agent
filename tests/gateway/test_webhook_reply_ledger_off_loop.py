"""The webhook reply leg takes no admission-ledger access on the gateway's event loop.

``send()`` resolves its retained destination with ``webhook_ingress_payloads``, a scan of
``session_admissions``, and the finalizer that closes the delivery behind it reads the admission and
settles the session. All of it ran inline on the loop: with a 2 GB ``state.db`` on a stalled disk one
scan held the loop until the liveness watchdog exited 75.

Real runner, authority and store. Each case holds the store's own read or write on whichever thread
reaches it and requires the loop to keep running meanwhile: the stall's own thread releases it only
after a timeout, so a caller waiting on the loop thread is seen as that timeout having passed.
"""
import asyncio
import hashlib
import hmac
import json
import threading

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.platforms.webhook import WebhookAdapter, _WebhookDeliveryIdentity
from gateway.run import GatewayRunner
from gateway.session_authority import admission_row, initialize_session_authority
from tests.fixtures.storage_holder import holder_type
from tests.gateway.fixtures.webhook_route_authority import mount_authority
from tests.waiting import async_wait_until

STALL_S = 5.0


class _Stall:
    """Holds the store call on whichever thread reaches it until ``release()`` or ``STALL_S``;
    ``on_loop`` records whether the loop thread was the one held."""

    def __init__(self):
        self.reached, self.released, self.timed_out = threading.Event(), threading.Event(), threading.Event()
        self.on_loop = False
        self.loop_thread = threading.get_ident()

    def hold(self):
        self.on_loop |= threading.get_ident() == self.loop_thread
        self.reached.set()
        if not self.released.wait(STALL_S):
            self.timed_out.set()

    def release(self):
        self.released.set()


def _stall_store(monkeypatch, stall, *, writes=False):
    """Every store read (and write) holds at ``stall``; the real call still runs after it."""
    holder = holder_type()
    for name in ('_read_ctx', '_execute_write') if writes else ('_read_ctx',):
        real = getattr(holder, name)

        def held(self, *args, _real=real, **kwargs):
            stall.hold()
            return _real(self, *args, **kwargs)
        monkeypatch.setattr(holder, name, held)


async def _loop_keeps_running_while(stall, awaited, what):
    """Await ``awaited`` to completion while the store holds it. The wait for the stall is polled on
    the loop, so it cannot finish while the loop thread itself is the one held."""
    task = asyncio.create_task(awaited)
    try:
        await async_wait_until(stall.reached.is_set, timeout=STALL_S * 2, what=what)
        loop_ran_while_held = not stall.timed_out.is_set()
        stall.release()
        return await asyncio.wait_for(task, STALL_S * 2), loop_ran_while_held
    finally:
        stall.release()
        task.cancel()


@pytest.mark.asyncio
async def test_send_reads_its_retained_destination_off_the_loop(monkeypatch):
    config = PlatformConfig(enabled=True, extra={'secret': 'owned-secret', 'routes': {
        'fixture': {'prompt': '{text}', 'deliver': 'log'}}})
    adapter = WebhookAdapter(config)
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = json.dumps({'text': 'hello'}).encode()
        headers = {'X-GitHub-Delivery': 'off-loop', 'X-Hub-Signature-256':
                   'sha256=' + hmac.new(b'owned-secret', body, hashlib.sha256).hexdigest()}
        response = await client.post('/webhooks/fixture', data=body, headers=headers)
        assert response.status == 202, await response.text()
        chat_id = _WebhookDeliveryIdentity.from_parts(None, 'fixture', 'off-loop').session_chat_id
        stall = _Stall()
        _stall_store(monkeypatch, stall)
        result, loop_ran_while_held = await _loop_keeps_running_while(
            stall, adapter.send(chat_id, 'completed answer'), 'send reached the ledger read')
    assert loop_ran_while_held and not stall.on_loop, 'send held the gateway loop on the ledger read'
    assert result.success is True, result.error


@pytest.mark.asyncio
async def test_finalizer_reads_and_settles_the_admission_off_the_loop(tmp_path, monkeypatch):
    runner = GatewayRunner()
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='off-loop')
    runner._session_db = authority.persistence
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={'secret': 'owned-secret'}))
    adapter.gateway_runner = runner
    source = adapter.build_source(chat_id='webhook:off-loop:one', user_id='webhook:off-loop', chat_type='webhook')
    ref = authority.register(source)
    row, _created = authority.persistence.admissions.admit(epoch=authority.epoch, principal_id='fixture',
        session_id=ref.session_id, request_id='first', payload={'text': 'fixture'})
    claimed = authority.persistence.admissions.claim(epoch=authority.epoch, session_id=ref.session_id)
    receipt = authority._receipt(admission_row(authority.persistence.admissions.settle(epoch=authority.epoch,
        admission_id=row.admission_id, generation=claimed.generation, outcome='completed')))
    event = MessageEvent(text='fixture', source=source, message_id='first')
    stall = _Stall()
    _stall_store(monkeypatch, stall, writes=True)
    await _loop_keeps_running_while(stall, adapter._finalize_delivery(event, authority, receipt),
                                    'the finalizer reached the ledger read')
    held_on_loop = stall.on_loop
    assert not held_on_loop, 'the finalizer held the gateway loop on the ledger'
    assert authority.persistence.sessions.get(ref.session_id).end_reason == 'webhook_complete'
