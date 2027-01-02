"""User-facing reply copy for gateway turns."""

import logging
from typing import Any, Optional

from agent.i18n import t
from agent.interrupt_control import is_partial_reply, partial_stop_notice, queued_followup_stop_notice, queued_followup_text
from gateway.bot_peer_notices import automatic_notices_allowed
from gateway.config import Platform

logger = logging.getLogger("gateway.run")


def _unexpected_silence_reply() -> str:
    """Reply when the model returned only a silence marker for a message that needed an answer."""
    return t("gateway.errors.unexpected_silence")


def chat_partial_stop_notice(source: Any, result: Any, text: Any) -> Optional[str]:
    """The line a chat shows under a partial reply a system producer cut short. None for a person's stop, for a
    known bot (it gets the model's words only) and for a local viewer, whose completion frame carries it
    (``session_settlement_recovery._publish_completion``)."""
    if getattr(source, "platform", None) == Platform.LOCAL or not automatic_notices_allowed(source):
        return None
    return partial_stop_notice(result, text)


async def send_stop_notice(adapter: Any, chat_id: Any, notice: str, metadata: Any) -> None:
    """The stop line as its own message, after a reply that already landed: its failure ends nothing."""
    try:
        await adapter.send(chat_id, notice, metadata=metadata)
    except Exception:
        logger.warning("Stop notice under a partial reply was not delivered", exc_info=True)


async def deliver_queued_followup_first_response(
    runner: Any, turn_ctx: Any, adapter: Any, response: Any, result: Any,
    stream_task: Any, register_bubble_cleanup: Any,
) -> None:
    """Deliver the interrupted turn's own first response before running the queued follow-up.

    User steers stay silent (the follow-up answers them); a system stop surfaces its reasoned
    notice through the shaped-response delivery path with bubble cleanup registered. A partial reply
    it cut short goes out as it is (or stays as streamed), with the notice as its own message."""
    trailing_notice = None
    if result.get("interrupted"):
        notice = queued_followup_stop_notice(response, result)
        if not notice:
            return
        text = queued_followup_text(response, result)
        if is_partial_reply(text):
            trailing_notice = chat_partial_stop_notice(turn_ctx.source, result, text)
        else:
            response = {**response, "final_response": notice} if isinstance(response, dict) else notice
    register_bubble_cleanup(response, turn_ctx)
    await runner._run_agent_deliver_first_response(turn_ctx, adapter, response, result, stream_task)
    if trailing_notice and adapter and not turn_ctx.mute_notification_reply:
        await send_stop_notice(adapter, turn_ctx.source.chat_id, trailing_notice, turn_ctx._status_thread_metadata)
