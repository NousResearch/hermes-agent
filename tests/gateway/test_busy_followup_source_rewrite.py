"""A busy follow-up's final follows the routing rewrite the message handler made.

Regression for the control-channel -> forum-post collision: ``dispatch_shared_busy`` copies the
event BEFORE ``_message_handler`` runs, and a ``pre_gateway_dispatch`` hook rewrites the live
event's source inside that call. The copy used to keep the pre-rewrite chat identity, so the
answer landed in the control channel while the turn itself ran in the new thread.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, SessionSource
from gateway.session_ingress import dispatch_shared_busy


def _rewrite_to_post(event):
    event.source = SessionSource(
        platform=Platform.DISCORD, chat_id='post-1', chat_type='thread', thread_id='post-1',
    )
    event.reply_anchor_override = ''


@pytest.mark.asyncio
async def test_busy_followup_delivers_to_source_rewritten_by_handler(monkeypatch):
    import gateway.session_ingress as ingress

    async def handler(event):
        _rewrite_to_post(event)
        return 'answer for the post'

    adapter = SimpleNamespace(
        _background_tasks=set(), _message_handler=handler, _release_turn_marker=AsyncMock(),
    )
    delivery = AsyncMock()
    monkeypatch.setattr(ingress, 'deliver_response', delivery)
    event = MessageEvent(text='question', source=SessionSource(
        platform=Platform.DISCORD, chat_id='control', chat_type='channel'))
    await asyncio.wait_for(dispatch_shared_busy(adapter, event, 'group:control'), 5)
    await asyncio.gather(*adapter._background_tasks)
    delivery.assert_awaited_once()
    delivered_event = delivery.await_args.args[1]
    assert delivered_event.source.chat_id == 'post-1'
    assert delivered_event.source.thread_id == 'post-1'
    assert delivered_event.source.chat_type == 'thread'
    assert delivered_event.reply_anchor_override == ''


@pytest.mark.asyncio
async def test_busy_followup_error_notice_uses_rewritten_source(monkeypatch):
    import gateway.session_ingress as ingress

    async def handler(event):
        _rewrite_to_post(event)
        fut = ingress.busy_acceptance.get()
        if fut is not None and not fut.done():
            fut.set_result(None)  # the busy admission was accepted before the turn failed
        raise RuntimeError('turn failed')

    notify = AsyncMock()
    adapter = SimpleNamespace(
        name='Discord', _background_tasks=set(), _message_handler=handler,
        _release_turn_marker=AsyncMock(), _notify_turn_error=notify,
    )
    event = MessageEvent(text='question', source=SessionSource(
        platform=Platform.DISCORD, chat_id='control', chat_type='channel'))
    await asyncio.wait_for(dispatch_shared_busy(adapter, event, 'group:control'), 5)
    await asyncio.gather(*adapter._background_tasks)
    notify.assert_awaited_once()
    notified_event = notify.await_args.args[0]
    assert notified_event.source.chat_id == 'post-1'
    assert notified_event.reply_anchor_override == ''
