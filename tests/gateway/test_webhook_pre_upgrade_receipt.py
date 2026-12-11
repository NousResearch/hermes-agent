"""A webhook receipt an earlier build keyed by the provider's id header, met by a retry after the upgrade.

The earlier build committed a delivery's admission under its id header (``X-GitHub-Delivery``,
``X-Request-ID``) and without this build's ``webhook_identity`` marker; this build identifies it by
what its signature covers. Each test seeds the first admission the earlier build's way through the
real handler and authority (``earlier_webhook_build``), then sends the retry through the current code.
"""
import hashlib
import hmac
import json
import time
from contextlib import nullcontext

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.webhook_route_authority import (
    earlier_webhook_build, mount_authority, standard_webhook_headers)


def _headers(family, body, delivery):
    if family == 'v2':
        ts = str(int(time.time()))
        return {'X-Request-ID': delivery, 'X-Webhook-Timestamp': ts, 'X-Webhook-Signature-V2':
                hmac.new(b'owned-secret', ts.encode() + b'.' + body, hashlib.sha256).hexdigest()}
    if family == 'standard':  # *delivery* is the signed message id
        return standard_webhook_headers('owned-secret', delivery, body)
    if family in ('standard-override', 'svix-override'):
        # The signed message id; the earlier build keyed it by the overriding X-GitHub-Delivery.
        signed = standard_webhook_headers('owned-secret', 'msg_1', body)
        if family == 'svix-override':
            signed = {name.replace('webhook-', 'svix-'): value for name, value in signed.items()}
        return {**signed, 'X-GitHub-Delivery': delivery}
    return {'X-GitHub-Delivery': delivery, 'X-Hub-Signature-256':
            'sha256=' + hmac.new(b'owned-secret', body, hashlib.sha256).hexdigest()}


async def _run(steps, route=None):
    """Run *steps* against one route (``{'prompt': '{text}'}`` unless *route*): a callable is called
    with the gateway runner, a ``(family, body fields, delivery header, earlier build?)`` step is
    POSTed. The statuses and the admissions' request ids."""
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        'secret': 'owned-secret', 'routes': {'fixture': route or {'prompt': '{text}'}}}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    answers = []
    async with TestClient(TestServer(app)) as client:
        runner = adapter._message_handler.__self__
        for step in steps:
            if callable(step):
                step(runner)
                continue
            family, fields, delivery, earlier = step
            body = json.dumps(fields).encode()
            with earlier_webhook_build() if earlier else nullcontext():
                response = await client.post('/webhooks/fixture', data=body, headers=_headers(family, body, delivery))
            answers.append((response.status, (await response.json()).get('status')))
        rows = raw_holder(runner.session_authority.persistence)._read_all(
            'SELECT request_id FROM session_admissions ORDER BY seq')
    return answers, [row['request_id'] for row in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize('family', ['github', 'v2'])
async def test_every_unchanged_retry_of_a_pre_upgrade_delivery_is_a_duplicate(family):
    """Each unchanged retry after the upgrade is answered by the header-keyed receipt; nothing more
    is admitted."""
    text = {'text': 'ordinary text'}
    answers, rows = await _run([(family, text, 'd-old', True), (family, text, 'd-old', False),
                                (family, text, 'd-old', False)])
    assert answers == [(202, 'accepted'), (200, 'duplicate'), (200, 'duplicate')]
    assert rows == ['d-old']


@pytest.mark.asyncio
async def test_the_header_alone_never_answers_a_different_delivery():
    """A header-keyed receipt with other content is not this delivery: the signed delivery runs."""
    answers, rows = await _run([('github', {'text': 'first event'}, 'd-old', True),
                                ('github', {'text': 'second event'}, 'd-old', False)])
    assert answers == [(202, 'accepted'), (202, 'accepted')]
    assert rows[0] == 'd-old' and rows[1].startswith('sha256:')


@pytest.mark.asyncio
async def test_a_session_grouping_change_is_not_the_same_delivery():
    """The earlier receipt is compared under the session route its chat id gets now: after a session
    grouping change the retry is a new delivery."""
    def regroup(runner):
        runner.config.group_sessions_per_user = not getattr(runner.config, 'group_sessions_per_user', True)
    text = {'text': 'ordinary text'}
    answers, rows = await _run([('github', text, 'd-old', True), regroup, ('github', text, 'd-old', False)])
    assert answers == [(202, 'accepted'), (202, 'accepted')]
    assert rows[0] == 'd-old' and rows[1].startswith('sha256:')


@pytest.mark.asyncio
@pytest.mark.parametrize('family', ['github', 'v2'])
@pytest.mark.parametrize('current', ['standard', 'mcp'])
async def test_a_receipt_this_build_wrote_is_never_read_through_a_header(current, family):
    """A row this build committed keeps the key it was given (a Standard Webhooks message id, an MCP
    ``eventId``) on a route that also accepts *family*; a request of that family whose id header
    equals that key and that renders the same is its own delivery."""
    text = {'text': 'same text'}
    if current == 'mcp':
        route = {'prompt': '{text}', 'mcp_event': {'server': 's', 'name': 'e', 'arguments': {}}}
        first, key = ('github', {**text, 'eventId': 'e-1'}, 'd-1', False), 'mcp-event:e-1'
    else:
        route, first, key = None, ('standard', text, 'd-std', False), 'd-std'
    answers, rows = await _run([first, (family, text, key, False)], route)
    assert answers == [(202, 'accepted'), (202, 'accepted')]
    assert rows[0] == key and rows[1].startswith('sha256:')


@pytest.mark.asyncio
async def test_an_earlier_build_row_under_an_unchanged_key_is_still_a_duplicate():
    """A Standard Webhooks message id keys the row in both builds: the earlier build's unmarked row
    answers this build's unchanged retry as a duplicate."""
    text = {'text': 'ordinary text'}
    answers, rows = await _run([('standard', text, 'msg_1', True), ('standard', text, 'msg_1', False)])
    assert answers == [(202, 'accepted'), (200, 'duplicate')]
    assert rows == ['msg_1']


@pytest.mark.asyncio
@pytest.mark.parametrize('family', ['standard-override', 'svix-override'])
async def test_a_signed_message_id_is_not_looked_up_under_an_overriding_header(family):
    """Standard Webhooks / Svix are not looked up through a header: the first retry of a row an earlier
    build keyed by an overriding id header runs once more under the message id, later ones are its
    duplicates."""
    text = {'text': 'ordinary text'}
    answers, rows = await _run([(family, text, 'd-old', True), (family, text, 'd-old', False),
                                (family, text, 'd-old', False)])
    assert answers == [(202, 'accepted'), (202, 'accepted'), (200, 'duplicate')]
    assert rows == ['d-old', 'msg_1']
