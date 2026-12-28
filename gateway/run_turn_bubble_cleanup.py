"""Finalize Telegram heartbeats and optionally delete temporary progress bubbles."""

import asyncio
import logging
import sys
import time
from typing import Any

from agent.i18n import t
from gateway.config import Platform
from gateway.turn_context import TurnContext

logger = logging.getLogger("gateway.run")

# Per-delete bound: the callback runs under the post-delivery timeout (30 s), so one slow delete must
# not use it up and leave the remaining bubbles undeleted. Also caps the handoff's sender wait.
DELETE_TIMEOUT_SECONDS = 10.0


def track_bubble(ctx: TurnContext, mid: str, started: float, mode: str) -> None:
    if ctx._cleanup_progress:
        ctx._cleanup_msg_ids.append(mid)
    if ctx.source.platform == Platform.TELEGRAM:
        ctx._heartbeat_receipts.append((mid, started, mode == "generic"))


def _heartbeat_outcome(result: dict, restarting: bool) -> str:
    if result.get("interrupted"):
        return "interrupted"
    if result.get("failed") or result.get("error"):
        return "failed"
    if result.get("completed") and not result.get("partial"):
        return "completed"
    if restarting:
        return "restarted"
    reply = result.get("final_response")
    if result.get("completed") is None and not result.get("partial") and isinstance(reply, str) and reply.strip() not in ("", "(empty)"):
        return "completed"
    return "failed"


async def _edit_heartbeat(adapter: Any, chat: str, mid: str, text: str) -> None:
    try:
        # Telegram may silently skip an interim edit while the chat's send slot is busy.
        result = await adapter.edit_message(chat, mid, text, finalize=True)
        if not result.success or (isinstance(result.raw_response, dict) and result.raw_response.get("skipped")):
            logger.debug("Telegram heartbeat final edit not delivered")
    except Exception:  # health: allow BLE001 -- one rejected edit must not strand the other messages
        logger.debug("Telegram heartbeat final edit failed", exc_info=True)


async def settle_heartbeat(runner: Any, turn_ctx: TurnContext, response: Any) -> None:
    """Consume before awaiting: queued handoff and final cleanup share the same receipts (#131922)."""
    receipts, turn_ctx._heartbeat_receipts = turn_ctx._heartbeat_receipts, []
    if not receipts:
        return
    try:
        adapter = runner._delivery_adapter_for(turn_ctx.source)
        if adapter is None:
            return
        restarting = getattr(runner, "_restart_requested", False) or getattr(runner, "_draining", False)
        # A timeout returns a synthetic failure even if the worker subsequently produces a reply.
        result = response if isinstance(response, dict) else {}
        if response is None and isinstance(sys.exception(), asyncio.CancelledError) and not restarting:
            result = {"interrupted": True}
        outcome = _heartbeat_outcome(result, restarting)
        # A failed periodic edit may have created replacements. Prioritize the newest under one budget.
        async with asyncio.timeout(2):
            for mid, started, generic in reversed(receipts):
                minutes = max(0, int((time.monotonic() - started) // 60))
                text = t("gateway.progress.heartbeat_ended") if generic else t(
                    f"gateway.progress.heartbeat_{outcome}", minutes=minutes,
                )
                await _edit_heartbeat(adapter, turn_ctx.source.chat_id, mid, text)
    except Exception:  # health: allow BLE001 -- cosmetic edits must never replace or fail the answer
        logger.debug("Heartbeat finalization failed", exc_info=True)


async def settle_turn_senders(*tasks: Any) -> None:
    """Stop the turn's bubble senders (progress, heartbeat) and wait for them, as the turn's
    ``finally`` does, so every bubble id they mint is tracked before a queued follow-up takes over.

    Bounded by ``DELETE_TIMEOUT_SECONDS``: a sender whose cancel-time flush edit hangs is cancelled
    again and the follow-up goes ahead (ids it mints later are lost). ``asyncio.wait`` never raises
    the senders' own cancellation, so a cancel aimed at the turn (shutdown, /stop) propagates and no
    follow-up starts."""
    live = [task for task in tasks if task is not None]
    if not live:
        return
    for task in live:
        task.cancel()
    done, pending = await asyncio.wait(live, timeout=DELETE_TIMEOUT_SECONDS)
    for task in pending:
        task.cancel()
    for task in done:
        if not task.cancelled() and task.exception() is not None:
            logger.debug("Bubble sender failed at handoff", exc_info=task.exception())


def register_bubble_cleanup(response: Any, turn_ctx: TurnContext) -> None:
    """Register deletion of the turn's tracked progress bubbles as its post-delivery callback.

    The callback is async and awaits every delete, so whoever fires it (the adapter after the final
    send, or the queued-follow-up handoff before the next turn starts) waits for the deletion.
    Failed runs keep them as breadcrumbs. Only on adapters with ``delete_message``."""
    adapter, ids, session_key = turn_ctx._cleanup_adapter, turn_ctx._cleanup_msg_ids, turn_ctx.session_key
    if not (
        turn_ctx._cleanup_progress and adapter is not None and ids and session_key
        and isinstance(response, dict) and not response.get("failed")
        and hasattr(adapter, "register_post_delivery_callback")
    ):
        return
    ids_snapshot, chat_id = list(ids), turn_ctx.source.chat_id

    async def _delete(mid: str) -> bool:
        try:
            return await asyncio.wait_for(adapter.delete_message(chat_id, mid), DELETE_TIMEOUT_SECONDS) is not False
        except Exception:  # health: allow BLE001 -- one bad or slow delete must not stop the rest; logged below
            logger.debug("Temp bubble delete failed for %s", mid, exc_info=True)
            return False

    async def _cleanup_temp_bubbles() -> None:
        failed = sum(not ok for ok in await asyncio.gather(*(_delete(mid) for mid in ids_snapshot)))
        if failed:
            logger.info("Temp bubble cleanup for session %s: %d of %d deletes failed",
                        session_key, failed, len(ids_snapshot))

    adapter.register_post_delivery_callback(session_key, _cleanup_temp_bubbles, generation=turn_ctx.run_generation)
