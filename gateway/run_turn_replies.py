"""User-facing reply copy for gateway turns."""

from typing import Any

from agent.i18n import t
from agent.interrupt_control import queued_followup_stop_notice


def _unexpected_silence_reply() -> str:
    """Reply when the model returned only a silence marker for a message that needed an answer."""
    return t("gateway.errors.unexpected_silence")


async def deliver_queued_followup_first_response(
    runner: Any, turn_ctx: Any, adapter: Any, response: Any, result: Any,
    stream_task: Any, register_bubble_cleanup: Any,
) -> None:
    """Deliver the interrupted turn's own first response before running the queued follow-up.

    User steers stay silent (the follow-up answers them); a system stop surfaces its reasoned
    notice through the shaped-response delivery path with bubble cleanup registered."""
    if result.get("interrupted"):
        notice = queued_followup_stop_notice(response, result)
        if not notice:
            return
        response = {**response, "final_response": notice} if isinstance(response, dict) else notice
    register_bubble_cleanup(response, turn_ctx)
    await runner._run_agent_deliver_first_response(turn_ctx, adapter, response, result, stream_task)
