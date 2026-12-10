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
from tests.gateway.fixtures.webhook_route_authority import mount_authority


def _headers(family, body, delivery):
    if family == 'v2':
        ts = str(int(time.time()))
        return {'X-Request-ID': delivery, 'X-Webhook-Timestamp': ts, 'X-Webhook-Signature-V2':
                hmac.new(b'owned-secret', ts.encode() + b'.' + body, hashlib.sha256).hexdigest()}
    return {'X-GitHub-Delivery': delivery, 'X-Hub-Signature-256':
            'sha256=' + hmac.new(b'owned-secret', body, hashlib.sha256).hexdigest()}


def _earlier_build():
    """The earlier build's key: the provider's id header, not the signed content."""
    return patch.object(webhook, '_delivery_id',
                        side_effect=lambda _family, headers, _body: webhook._header_delivery_id(headers))


async def _run(family, steps):
    """POST ``(text, delivery header, earlier build?)`` steps to one route; statuses and admission rows."""
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        'secret': 'owned-secret', 'routes': {'fixture': {'prompt': '{text}'}}}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    answers = []
    async with TestClient(TestServer(app)) as client:
        for text, delivery, earlier in steps:
            body = json.dumps({'text': text}).encode()
            with _earlier_build() if earlier else nullcontext():
                response = await client.post('/webhooks/fixture', data=body, headers=_headers(family, body, delivery))
            answers.append((response.status, (await response.json()).get('status')))
        runner = adapter._message_handler.__self__
        rows = raw_holder(runner.session_authority.persistence)._read_all(
            'SELECT request_id FROM session_admissions ORDER BY seq')
    return answers, [row['request_id'] for row in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize('family', ['github', 'v2'])
async def test_a_retry_after_the_first_resolves_without_the_header(family):
    """The first retry after the upgrade is answered by the header-keyed receipt; later retries
    resolve through the delivery's own identity, even under another id header."""
    answers, rows = await _run(family, [('ordinary text', 'd-old', True),
                                        ('ordinary text', 'd-old', False),
                                        ('ordinary text', 'd-other', False)])
    assert answers == [(202, 'accepted'), (200, 'duplicate'), (200, 'duplicate')]
    assert rows == ['d-old']


@pytest.mark.asyncio
async def test_the_header_alone_never_answers_a_different_delivery():
    """A header-keyed receipt with other content is not this delivery: the signed delivery runs."""
    answers, rows = await _run('github', [('first event', 'd-old', True), ('second event', 'd-old', False)])
    assert answers == [(202, 'accepted'), (202, 'accepted')]
    assert rows[0] == 'd-old' and rows[1].startswith('sha256:')
