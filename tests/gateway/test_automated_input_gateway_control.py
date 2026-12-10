"""Text a non-human producer hands the gateway is conversation text, never a gateway command.

A message a plugin sends into a session and a webhook's rendered prompt can carry text an outside
party wrote; a leading ``/`` there is admitted and reaches the agent as text when the committed row
executes: it never runs a slash command (``/new``, ``/marker-text``) and is never refused as one.
Each test drives the real producer into the real FIFO and restores the committed row the way
``execute_admission`` does.
"""
import hashlib
import hmac
import json
from dataclasses import asdict
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms import webhook
from gateway.platforms.event import MessageEvent
from gateway.platforms.webhook import WebhookAdapter
from gateway.session_envelope import restore_native
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.webhook_route_authority import mount_authority
from tests.gateway.test_automation_notification_category import _authority, _native_owner


async def _plugin_row(authority, runner, adapter, source, route, session_id):
    assert await runner._admit_plugin_injection(adapter, source, session_key=route, session_id=session_id,
                                                content='/new', plugin_id='relay') is True
    owner = authority.logical_owner(session_id)
    rows = authority.persistence.admissions.list(session_id=owner, pending_only=False)
    return next(asdict(row) for row in rows if row.payload['text'] == '/new')


@pytest.mark.asyncio
async def test_plugin_sent_slash_text_restores_as_text_on_a_chat_route(tmp_path, monkeypatch):
    runner, authority, adapter, source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        row = await _plugin_row(authority, runner, adapter, source, metadata['gateway_session_key'],
                                metadata['gateway_session_id'])
        executed = restore_native(row['payload'], runner)
        assert executed.internal and executed.text == '/new'
        assert executed.get_command() is None
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_plugin_sent_slash_text_restores_as_text_on_a_local_session(tmp_path, monkeypatch):
    from gateway.session_automation import restore_local_automation
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    runner, authority = await _authority(tmp_path, monkeypatch)
    try:
        viewer = SessionActor('test-owner', 'default', frozenset(
            {'session:create', 'session:submit', 'session:read'}), 'viewer')
        ref = create_local_session(authority, viewer, dict(request_id='gui', source='gui', model='fixture',
                                                           toolsets=[]))
        live = authority.sessions[ref.session_id]
        entry = runner.session_store.lookup_by_session_key(live.route)
        row = await _plugin_row(authority, runner, runner._adapter_for_source(live.source), live.source,
                                live.route, entry.session_id)
        executed = restore_local_automation(authority, ref, row)
        assert executed.internal and executed.text == '/new'
        assert executed.get_command() is None
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('coalesce', [None, {'key': 'issue', 'window_seconds': 60}])
async def test_webhook_prompt_with_leading_slash_runs_as_text(coalesce):
    route = {'prompt': '{text}', **({'coalesce': coalesce} if coalesce else {})}
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        'secret': 'owned-secret', 'routes': {'fixture': route}}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = json.dumps({'text': '/marker-text', 'issue': 7}).encode()
        headers = {'X-GitHub-Delivery': 'slash-text', 'X-Hub-Signature-256':
                   'sha256=' + hmac.new(b'owned-secret', body, hashlib.sha256).hexdigest()}
        response = await client.post('/webhooks/fixture', data=body, headers=headers)
        assert response.status == 202, await response.text()
        await adapter._coalescer.flush()  # the coalesced delivery admits once its group settles
        runner = adapter._message_handler.__self__
        row = raw_holder(runner.session_authority.persistence)._read_one(
            'SELECT payload_json FROM session_admissions')
        executed = restore_native(json.loads(row['payload_json']))
    assert executed.text.startswith('/marker-text')
    assert executed.get_command() is None


def _flag_on_event(*args, **kwargs):
    """The webhook event an earlier build committed: the control flag left at its default."""
    kwargs['allow_gateway_control'] = True
    return MessageEvent(*args, **kwargs)


def _rewriting_hook():
    from hermes_cli.plugins import get_plugin_manager
    manager = get_plugin_manager()
    manager._discovered = True
    manager._hooks.setdefault('pre_gateway_dispatch', []).append(
        lambda event, **_kwargs: {'action': 'rewrite', 'text': 'rewritten ' + event.text})


@pytest.mark.asyncio
@pytest.mark.parametrize('rewritten', [False, True])
async def test_webhook_row_committed_by_an_earlier_build_dedups_an_unchanged_retry(rewritten):
    """Upgrade: a delivery committed before webhook prompts were admitted as text stores the flag on,
    keyed by its id header. The provider's unchanged retry after the upgrade gets the duplicate
    receipt; the committed row restores as text. The same signed body rendered differently (the
    route's prompt was edited) is not that delivery: a header-keyed row never blocks it, so it is
    admitted under its signed identity, and a retry of that identity rendered otherwise conflicts.
    ``rewritten`` covers a row a ``pre_gateway_dispatch`` hook rewrote (compared by its ingress
    fingerprint)."""
    if rewritten:
        _rewriting_hook()
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        'secret': 'owned-secret', 'routes': {'fixture': {'prompt': '{text}'}}}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        async def post(text):
            body = json.dumps({'text': text}).encode()
            return await client.post('/webhooks/fixture', data=body, headers={
                'X-GitHub-Delivery': 'd-old', 'X-Hub-Signature-256':
                'sha256=' + hmac.new(b'owned-secret', body, hashlib.sha256).hexdigest()})

        with patch.object(webhook, 'MessageEvent', _flag_on_event), patch.object(
                webhook, '_delivery_id', side_effect=lambda _family, headers, _body: webhook._header_delivery_id(headers)):
            assert (await post('ordinary text')).status == 202
        retry = await post('ordinary text')
        assert (retry.status, (await retry.json())['status']) == (200, 'duplicate')
        adapter._routes['fixture']['prompt'] = 'edited {text}'
        assert (await post('ordinary text')).status == 202
        adapter._routes['fixture']['prompt'] = '{text}'
        assert (await post('ordinary text')).status == 503
        runner = adapter._message_handler.__self__
        row, _edited = raw_holder(runner.session_authority.persistence)._read_all(
            'SELECT payload_json FROM session_admissions ORDER BY seq')
    payload = json.loads(row['payload_json'])
    assert payload['native_text_v1']['event']['allow_gateway_control'] is True
    assert ('ingress_sha256' in payload['native_text_v1']) is rewritten
    assert restore_native(payload).allow_gateway_control is False


@pytest.mark.parametrize('flags', [(True, False), (False, True)])
@pytest.mark.parametrize('merge', ['pending_text', 'pending_media', 'debounced_text'])
def test_a_merged_event_is_literal_when_either_input_is(merge, flags):
    """A pending slot or debounced turn that absorbs another event carries both inputs' text: it
    runs a gateway command only when both inputs could, whichever arrived first."""
    from gateway.platforms.base import merge_pending_message_event
    from gateway.platforms.event import MessageType
    kind = MessageType.PHOTO if merge == 'pending_media' else MessageType.TEXT
    head, tail = (MessageEvent(text=f'part {flag}', message_type=kind, allow_gateway_control=flag)
                  for flag in flags)
    if merge == 'debounced_text':
        head.absorb_debounced_text(tail)
        merged = head
    else:
        pending = {'room': head}
        merge_pending_message_event(pending, 'room', tail, merge_text=True)
        merged = pending['room']
    assert merged is head and tail.text in merged.text
    assert merged.allow_gateway_control is False
