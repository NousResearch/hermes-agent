"""Desktop viewer admission must not impersonate a historical Telegram sender."""
from types import SimpleNamespace

import pytest

from gateway.run import GatewayRunner
from gateway.config import Platform
from gateway.platforms.base import MessageEvent
from gateway.session import SessionSource
from gateway.session_ingress import executing_admission, viewer_turn


@pytest.mark.asyncio
@pytest.mark.parametrize('executing,viewer,matching,accepted', [
    (True, True, True, True),
    (False, True, True, False),
    (True, False, True, False),
    (True, True, False, False),
    (False, False, True, False),
])
async def test_handoff_sender_requires_authorized_viewer_context(executing, viewer, matching, accepted):
    runner = object.__new__(GatewayRunner)
    runner._scale_to_zero_note_real_inbound = lambda: None
    async def passthrough(event, source):
        return event
    runner._hm_pre_gateway_dispatch_hook = passthrough
    runner._is_user_authorized_for_source = lambda source: False
    runner._admit_bot_message_for_source = lambda source: True
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='-100123',
                           chat_type='thread', thread_id='123',
                           user_id='system:handoff', user_name='Handoff')
    event = MessageEvent(text='desktop follow-up', source=source,
                         metadata={'local_operator_v1': True})
    live = SimpleNamespace(source=source if matching else SimpleNamespace())
    execution_token = executing_admission.set(executing)
    viewer_token = viewer_turn.set(live if viewer else None)
    try:
        result = await runner._hm_admit_event(event)
        assert (result is not None) is accepted
        if accepted:
            assert result == (event, source, False)
            assert event.source.user_id == 'system:handoff'
            assert not event.internal
    finally:
        viewer_turn.reset(viewer_token)
        executing_admission.reset(execution_token)
