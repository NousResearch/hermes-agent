"""The delivery-ledger bracket around a final reply (``BasePlatformAdapter.send_final_ledgered`` and
``ledger_attempted_final``): record the obligation before the send, settle it from the result, so a
refused or unconfirmed final leaves a row the boot sweep / timed redelivery can act on.

Calls go through the adapter's ``_record_delivery_obligation`` / ``_finalize_delivery_obligation``
methods so a subclass (the local session adapter) can opt out of ledgering.
"""
import asyncio
import logging
from collections import OrderedDict
from typing import Any, Awaitable, Callable, Optional

from hermes_cli.observability.shared_metrics_gateway import stop_reply_clock

logger = logging.getLogger("gateway.platforms.base")

# Rows whose reply is partly on screen, with the adapter and the ``send_chunks`` result that can send the rest.
# In memory only: after a restart the row goes out whole, behind its marker.
_owed_tails: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
_MAX_OWED_TAILS = 200


def remember_owed_tail(obligation_id: str, adapter: Any, result: Any) -> None:
    """Keep what a partly delivered row still owes, so its redelivery does not repeat the parts that landed."""
    _owed_tails.pop(obligation_id, None)
    if getattr(result, "resume", None) is not None:
        _owed_tails[obligation_id] = (adapter, result)
        while len(_owed_tails) > _MAX_OWED_TAILS:
            _owed_tails.popitem(last=False)


async def redeliver_row(row: dict[str, Any], adapter: Any, metadata: Optional[dict[str, Any]], marker: str) -> Any:
    """Send a claimed ledger row: the parts still owed when this adapter sent the others, else the whole reply.
    The marker goes out only ahead of something the reader may already have."""
    owner, partial = _owed_tails.get(row["obligation_id"], (None, None))
    if partial is None or owner is not adapter:
        result = await adapter.send(chat_id=row["chat_id"], content=marker + row["content"], metadata=metadata)
        if getattr(result, "resume", None) is not None:
            result.raw_response["never_left"] = False  # its first parts arrived: this attempt was not free
    else:
        if marker and partial.raw_response.get("delivery_uncertain"):
            notice = await adapter.send(chat_id=row["chat_id"], content=marker.strip(), metadata=metadata)
            if not notice.success:
                return notice
        result = await partial.resume()
    remember_owed_tail(row["obligation_id"], adapter, result)
    return result


async def ledger_bracket(adapter: Any, event: Any, session_key: str, text_content: str,
                         send: Callable[[Any, Optional[str], dict[str, Any]], Awaitable[Any]], *,
                         metadata: Optional[dict[str, Any]] = None,
                         is_ephemeral_response: bool = False) -> "tuple[Any, Any]":
    """Use the current delivery adapter and ledger the routing used by the same send. A row saved
    without a send (``ledger_attempted``) resolves the same routing, or a relay replay of it
    would have no tenant to send to."""
    delivery_adapter = adapter._final_delivery_adapter(event.source)
    send_metadata = delivery_adapter._final_delivery_metadata(event.source, metadata or {})
    obligation_id = await adapter._record_delivery_obligation(
        event, session_key, text_content, delivery_adapter, is_ephemeral_response,
        routing_metadata=send_metadata)
    result = await send(delivery_adapter, obligation_id, send_metadata)
    if obligation_id is not None:
        await adapter._finalize_delivery_obligation(obligation_id, result, event, delivery_adapter)
    return result, delivery_adapter


async def send_ledgered_final(adapter: Any, event: Any, session_key: str, text_content: str,
                              metadata: dict[str, Any], *, reply_to: Optional[str],
                              is_ephemeral_response: bool) -> "tuple[Any, Any]":
    async def _send(delivery_adapter: Any, obligation_id: Optional[str],
                    send_metadata: dict[str, Any]) -> Any:
        logger.info("[%s] Sending response (%d chars) to %s", delivery_adapter.name,
                    len(text_content), event.source.chat_id)
        if obligation_id is not None:
            await adapter._release_turn_marker(event)  # the ledger now owns the crash recovery
        result = await delivery_adapter._send_with_retry(
            chat_id=event.source.chat_id, content=text_content, reply_to=reply_to, metadata=send_metadata)
        stop_reply_clock(delivery_adapter, event.source.chat_id, result)
        return result

    return await ledger_bracket(adapter, event, session_key, text_content, _send, metadata=metadata,
                                is_ephemeral_response=is_ephemeral_response)


async def ledger_attempted(adapter: Any, event: Any, session_key: str, text: str, error: str) -> bool:
    """``BasePlatformAdapter.ledger_attempted_final``: ledger ``text`` on the CURRENT transport as a failed
    row instead of sending it again, so the timed redelivery sends it once more with the duplicate marker
    and a lost send is not silence. False when nothing was saved (ledger off, a refused reply)."""
    saved: list[str] = []

    async def _attempted(_delivery_adapter: Any, obligation_id: Optional[str],
                         _metadata: dict[str, Any]) -> Any:
        from gateway.platforms.base import SendResult
        if obligation_id:
            saved.append(obligation_id)
            logger.warning("Final for session %s may not have landed; the delivery ledger "
                           "redelivers it with the duplicate marker", session_key)
        return SendResult(success=False, error=error)
    await ledger_bracket(adapter, event, session_key, text, _attempted)
    return bool(saved)


def reply_is_private(adapter: Any, event: Any) -> bool:
    """True when *adapter* says *event*'s replies reach only its sender through a lane this process
    holds (Slack's native slash response_url, ``SlackAdapter.reply_is_private``). The delivery ledger
    and restart auto-resume deliver through the public lane, so both skip such a turn. An adapter
    without the hook answers False; a hook that raises answers True for that event (no recovery, the
    live send and the shutdown loop go on). ``event._reply_private`` (the runner's verdict on the turn
    a synthetic or chain-opening event stands for) wins over the hook."""
    override = getattr(event, "_reply_private", None)
    if isinstance(override, bool):
        return override
    try:
        check = getattr(adapter, "reply_is_private", None)
        return bool(check is not None and check(event))
    except Exception:
        logger.warning("%s.reply_is_private failed; this turn gets no restart recovery",
                       type(adapter).__name__, exc_info=True)
        return True


async def record_final_obligation(adapter: Any, event: Any, session_key: str, text_content: str,
                            delivery_adapter: Any, is_ephemeral_response: bool,
                            routing_metadata: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Ledger the final response BEFORE the send so a crash before platform ACK redelivers on
    next boot; best-effort, skips slash-command and ephemeral replies. Returns the obligation id
    or None."""
    if is_ephemeral_response or reply_is_private(adapter, event) or str(event.text or "").lstrip().startswith(
        ("/", adapter.typed_command_prefix or "!")):
        return None
    try:
        from gateway.delivery_ledger import (
            compute_obligation_id, ledger_enabled, mark_attempting, record_obligation)
        if not await asyncio.to_thread(ledger_enabled):
            return None
        source = event.source
        # ``ledger_message_id`` wins when set: a queued chain's final answers the last message
        # of the chain, not the event that opened it (see ``MessageEvent.ledger_message_id``).
        _ledger_id = getattr(event, "ledger_message_id", None)
        if _ledger_id is None:
            _ledger_id = getattr(event, "message_id", "")
        obligation_id = compute_obligation_id(
            session_key, str(_ledger_id or ""), text_content)
        await asyncio.to_thread(
            record_obligation, obligation_id=obligation_id, session_key=session_key,
            platform=str(getattr(source.platform, "value", source.platform)),
            chat_id=source.chat_id, thread_id=getattr(source, "thread_id", None),
            content=text_content,
            adapter_profile=getattr(delivery_adapter, "_owner_profile", None),
            routing_metadata=routing_metadata)
        await asyncio.to_thread(mark_attempting, obligation_id)
        return obligation_id
    except Exception:
        logger.debug("delivery ledger record failed", exc_info=True)
        return None


async def finalize_final_obligation(adapter: Any, obligation_id: str, result: Any, event: Any,
                              delivery_adapter: Any) -> None:
    """Mark the ledger row delivered/failed (best-effort). On ``send_path_degraded`` with a
    replacement adapter live, trigger another redelivery sweep (the watcher's may have run
    before this failure landed; atomic claiming keeps it idempotent). On any other rejection arm
    the runner's timed redelivery, so the reply goes out once the flood penalty or the retry
    backoff has passed instead of waiting for the next restart (#91653). A send the platform refused
    for good is settled: nothing is armed and no sweep picks it up."""
    try:
        from gateway.dead_targets import classify_dead_error
        from gateway.delivery_ledger import is_reconnect_only, mark_delivered, mark_refused
        if getattr(result, "success", False):
            await asyncio.to_thread(mark_delivered, obligation_id)
            return
        error = str(getattr(result, "error", "") or "")
        remember_owed_tail(obligation_id, delivery_adapter, result)  # before a sweep can claim the row
        if await asyncio.to_thread(mark_refused, obligation_id, result, error):
            return
        if is_reconnect_only(error):
            redeliver = getattr(
                adapter.gateway_runner, "_redeliver_failed_obligations_for_platform", None)
            live = adapter._final_delivery_adapter(event.source)
            if live is not delivery_adapter and callable(redeliver):
                await redeliver(event.source.platform,
                                profile=getattr(delivery_adapter, "_owner_profile", None))
        elif classify_dead_error(error) is None:  # a dead chat is never retried: no timer to wake
            schedule = getattr(adapter.gateway_runner, "_schedule_flood_redelivery", None)
            if callable(schedule):
                schedule(event.source.platform,
                         profile=getattr(delivery_adapter, "_owner_profile", None))
    except Exception:
        logger.debug("delivery ledger update failed", exc_info=True)
