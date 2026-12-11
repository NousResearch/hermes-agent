"""Native refusal replies obey the event platform's diagnostic policy, not queue state."""
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import hermes_yaml as yaml

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_ingress import admit_message
from persistence.authority.vocabulary import ADMITTED_REQUEST_CONFLICT
from persistence.core.errors import AuthorityRefusal


CASES = [
    ('invalid_params', 'media_urls', '⚠️ Hermes refused this message (invalid_params: media_urls), '
     'so it was not saved or answered. Ask the operator to check gateway.log.'),
    ('invalid_params', 'authorization_home_without_provenance', '⚠️ Hermes refused this message '
     '(invalid_params), so it was not saved or answered. Ask the operator to check gateway.log.'),
    ('admission_conflict', ADMITTED_REQUEST_CONFLICT['field'], '⚠️ Hermes already received a different '
     'message under this message id, so this version was not saved. Send it again as a new message to continue.'),
    ('queue_full', None, '⏳ Too many messages are already waiting in this conversation; '
     'send this again after the current reply.'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('reason,field,expected', CASES)
@pytest.mark.parametrize('display,muted', [
    ({}, False),
    ({'suppress_warning_notifications': False}, False),
    ({'suppress_warning_notifications': True}, True),
    ({'suppress_warning_notifications': True, 'platforms': {
        'slack': {'suppress_warning_notifications': False}}}, False),
    ({'suppress_warning_notifications': False, 'platforms': {
        'slack': {'suppress_warning_notifications': True}}}, True),
    ({'suppress_warning_notifications': True, 'platforms': {
        'slack': {'suppress_warning_notifications': None}}}, True),
    # The event platform, not the physical relay or a different platform override.
    ({'suppress_warning_notifications': False, 'platforms': {
        'relay': {'suppress_warning_notifications': True},
        'telegram': {'suppress_warning_notifications': True}}}, False),
])
async def test_admission_notice_policy(tmp_path, monkeypatch, caplog, reason, field, expected, display, muted):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump({'display': display}), encoding='utf-8')
    authority = SimpleNamespace(runner=SimpleNamespace(), admit_native=AsyncMock(side_effect=AuthorityRefusal(reason, field=field)))
    event = MessageEvent(text='input', message_id='m1', source=SessionSource(
        platform=Platform.SLACK, chat_id='chat', user_id='sender', chat_type='group'))
    with caplog.at_level(logging.INFO, logger='gateway.session_ingress'):
        reply = await admit_message(authority, event)
    assert reply == (None if muted else expected)
    authority.admit_native.assert_awaited_once_with(event)
    if muted:
        assert any('suppressed' in record.getMessage() and reason in record.getMessage()
                   for record in caplog.records)
    if reason == 'admission_conflict':
        assert any('its id is already admitted with other content' in record.getMessage()
                   for record in caplog.records)


@pytest.mark.asyncio
async def test_unrelated_authority_refusal_still_raises():
    authority = SimpleNamespace(runner=SimpleNamespace(), admit_native=AsyncMock(side_effect=AuthorityRefusal('forbidden')))
    event = MessageEvent(text='input', source=SessionSource(platform=Platform.SLACK, chat_id='chat'))
    with pytest.raises(AuthorityRefusal, match='forbidden'):
        await admit_message(authority, event)
