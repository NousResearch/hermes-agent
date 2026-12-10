"""A webhook receipt an earlier build keyed by the provider's id header, met by a retry after the upgrade.

The earlier build committed a delivery's admission under its id header (``X-GitHub-Delivery``,
``X-Request-ID``); this build identifies it by what its signature covers. Each test seeds the first
admission under the header key through the real handler and authority, then sends the retry through
the current code.
"""
import hashlib
import hmac
import json
import time
from contextlib import nullcontext
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms import webhook
from gateway.platforms.webhook import WebhookAdapter
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.webhook_route_authority import mount_authority, standard_webhook_headers


def _headers(family, body, delivery):
    if family == 'v2':
        ts = str(int(time.time()))
        return {'X-Request-ID': delivery, 'X-Webhook-Timestamp': ts, 'X-Webhook-Signature-V2':
                hmac.new(b'owned-secret', ts.encode() + b'.' + body, hashlib.sha256).hexdigest()}
    if family in ('standard', 'svix'):
        # The signed message id; the earlier build keyed it by the overriding X-GitHub-Delivery.
        signed = standard_webhook_headers('owned-secret', 'msg_1', body)
        if family == 'svix':
            signed = {name.replace('webhook-', 'svix-'): value for name, value in signed.items()}
        return {**signed, 'X-GitHub-Delivery': delivery}
    return {'X-GitHub-Delivery': delivery, 'X-Hub-Signature-256':
            'sha256=' + hmac.new(b'owned-secret', body, hashlib.sha256).hexdigest()}


def _earlier_build():
    """The earlier build's key: the provider's id header, not the signed content."""
    return patch.object(webhook, '_delivery_id',
                        side_effect=lambda _family, headers, _body: webhook._header_delivery_id(headers))


async def _run(family, steps):
    """POST ``(body fields, delivery header, earlier build?)`` steps to one route; statuses and the
    admissions' request ids."""
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        'secret': 'owned-secret', 'routes': {'fixture': {'prompt': '{text}'}}}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    answers = []
    async with TestClient(TestServer(app)) as client:
        for fields, delivery, earlier in steps:
            body = json.dumps(fields).encode()
            with _earlier_build() if earlier else nullcontext():
                response = await client.post('/webhooks/fixture', data=body, headers=_headers(family, body, delivery))
            answers.append((response.status, (await response.json()).get('status')))
        runner = adapter._message_handler.__self__
        rows = raw_holder(runner.session_authority.persistence)._read_all(
            'SELECT request_id FROM session_admissions ORDER BY seq')
    return answers, [row['request_id'] for row in rows]


def _body_identity(fields):
    return 'sha256:' + hashlib.sha256(json.dumps(fields).encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize('family', ['github', 'v2'])
async def test_every_unchanged_retry_of_a_pre_upgrade_delivery_is_a_duplicate(family):
    """Each unchanged retry after the upgrade is answered by the header-keyed receipt; nothing more
    is admitted."""
    text = {'text': 'ordinary text'}
    answers, rows = await _run(family, [(text, 'd-old', True), (text, 'd-old', False), (text, 'd-old', False)])
    assert answers == [(202, 'accepted'), (200, 'duplicate'), (200, 'duplicate')]
    assert rows == ['d-old']


@pytest.mark.asyncio
async def test_the_header_alone_never_answers_a_different_delivery():
    """A header-keyed receipt with other content is not this delivery: the signed delivery runs."""
    answers, rows = await _run('github', [({'text': 'first event'}, 'd-old', True),
                                          ({'text': 'second event'}, 'd-old', False)])
    assert answers == [(202, 'accepted'), (202, 'accepted')]
    assert rows[0] == 'd-old' and rows[1].startswith('sha256:')


@pytest.mark.asyncio
async def test_a_current_build_receipt_is_never_read_through_a_header():
    """A row this build keyed by a signed identity is not a pre-upgrade receipt: another body that
    renders the same, sent with that identity as its id header, runs as its own delivery."""
    first, second = {'text': 'same text', 'n': 1}, {'text': 'same text', 'n': 2}
    answers, rows = await _run('github', [(first, 'd-1', False), (second, _body_identity(first), False)])
    assert answers == [(202, 'accepted'), (202, 'accepted')]
    assert rows == [_body_identity(first), _body_identity(second)]


@pytest.mark.asyncio
@pytest.mark.parametrize('family', ['standard', 'svix'])
async def test_a_signed_message_id_is_not_looked_up_under_an_overriding_header(family):
    """Standard Webhooks / Svix keep their signed message id's form across the upgrade, so a row an
    earlier build keyed by an overriding id header is not looked up: the first retry runs once more
    under the message id, later ones are its duplicates."""
    text = {'text': 'ordinary text'}
    answers, rows = await _run(family, [(text, 'd-old', True), (text, 'd-old', False), (text, 'd-old', False)])
    assert answers == [(202, 'accepted'), (202, 'accepted'), (200, 'duplicate')]
    assert rows == ['d-old', 'msg_1']
