"""Viewer admission IDs are ledger identities, not native reply targets (e.g. QQ msg_id)."""
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.session import SessionSource
from gateway.session_authority import LiveSession
from gateway.session_contract import SessionActor, SessionRef, Submission
from tests.fixtures.storage_seed import seed_session
from tests.gateway.restart_test_helpers import RestartTestAdapter


@pytest.mark.asyncio
@pytest.mark.parametrize('native, override, expected', [
    (False, None, ''),
    (True, None, 'native-id'),
    (True, '', ''),
    (True, 'redirect', 'redirect'),
], ids=['viewer', 'native', 'unquoted', 'redirect'])
async def test_admission_reply_target(owner, monkeypatch, native, override, expected):
    seed_session(owner.persistence, 's', 'telegram')
    source = SessionSource(Platform.TELEGRAM, 'chat', user_id='human', chat_type='dm')
    owner.sessions['s'] = LiveSession(source, 'route')
    adapter = RestartTestAdapter()
    send = AsyncMock(wraps=adapter.send)
    monkeypatch.setattr(adapter, 'send', send)
    owner.runner._adapter_for_source = lambda source: adapter
    handle = AsyncMock(return_value='answer')
    owner.runner._handle_message = handle
    ref = SessionRef(owner.profile_id, 's')
    payload = {'text': 'question'}
    if native:
        payload['native_text_v1'] = {
            'source': {**source.to_dict(), 'is_bot': False},
            'timestamp': '2026-11-08T00:00:00+00:00',
            'event': {'message_id': 'native-id', 'reply_anchor_override': override},
        }
        # A recovered native row has no live waiter, so it uses the same final delivery path.
        route = AsyncMock(return_value=(source, 'route'))
        monkeypatch.setattr('gateway.session_envelope.check_native_route', route)
        row, _ = owner.persistence.admissions.admit(epoch=owner.epoch, principal_id='messaging:native',
                                                    session_id='s', request_id='native', payload=payload)
    else:
        monkeypatch.setattr(owner, '_schedule', lambda ref: None)
        actor = SessionActor('human', owner.profile_id, frozenset({'session:submit'}), 'viewer')
        row = await owner.submit(actor, Submission('desktop', ref, payload, 'queue'))

    await owner._drain(ref)

    call, = handle.await_args_list
    event, = call.args
    assert event.message_id == ('native-id' if native else row.admission_id)
    assert adapter.sent == ['answer']
    delivery, = send.await_args_list
    assert delivery.kwargs['reply_to'] == expected
