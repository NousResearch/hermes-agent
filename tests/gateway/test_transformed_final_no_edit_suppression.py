"""When a plugin transforms the final response after streaming, non-editable platforms
(``message_id == "__no_edit__"``) that already delivered the transformed text via the
stream consumer must not arm a second normal final send (edit is unsupported and the
fallback duplicates the reply).
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from gateway.run_turn import GatewayTurnMixin


class _Harness(GatewayTurnMixin):
    pass


def _turn_ctx(consumer):
    return SimpleNamespace(
        stream_consumer_holder=[consumer],
        source=SimpleNamespace(platform="wecom", chat_id="chat-1"),
        session_key="agent:main:wecom:dm:user-1",
    )


def _consumer_no_edit(*, content_delivered=True, response_sent=True):
    adapter = MagicMock()
    adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=False, error="Not supported"))

    final = "streamed answer\n\n[transformed suffix]"

    def _matcher(text):
        return text == final

    return SimpleNamespace(
        message_id="__no_edit__",
        adapter=adapter,
        final_content_delivered=content_delivered,
        final_response_sent=response_sent,
        delivered_final_matches=_matcher,
        stream_deltas_enabled=True,
        metadata=None,
        _run_still_current=lambda: True,
    )


def _mark_transformed_final(consumer):
    final = "streamed answer\n\n[transformed suffix]"
    response = {
        "final_response": final,
        "response_transformed": True,
        "response_previewed": False,
    }
    asyncio.run(_Harness()._run_agent_mark_streamed_delivery(response, _turn_ctx(consumer)))
    return response


def test_transformed_final_on_no_edit_platform_suppresses_duplicate_send():
    """Consumer already delivered the transformed final; gateway marks already_sent without edit."""
    consumer = _consumer_no_edit()
    response = _mark_transformed_final(consumer)
    assert response.get("already_sent") is True
    consumer.adapter.edit_message.assert_not_awaited()


def test_transformed_final_on_no_edit_without_prior_delivery_leaves_fallback_armed():
    """Nothing durably delivered yet: suppression must not fire so the normal send can deliver once."""
    consumer = _consumer_no_edit(content_delivered=False, response_sent=False)
    response = _mark_transformed_final(consumer)
    assert response.get("already_sent") is not True
