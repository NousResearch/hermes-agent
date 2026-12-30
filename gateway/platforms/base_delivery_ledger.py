"""The delivery-ledger bracket around a final reply (``BasePlatformAdapter.send_final_ledgered`` and
``ledger_attempted_final``): record the obligation before the send, settle it from the result, so a
refused or unconfirmed final leaves a row the boot sweep / timed redelivery can act on.

Calls go through the adapter's ``_record_delivery_obligation`` / ``_finalize_delivery_obligation``
methods so a subclass (the local session adapter) can opt out of ledgering.
"""
import asyncio
import functools
import inspect
import logging
import weakref
from typing import Any, Awaitable, Callable, Optional

from hermes_cli.observability.shared_metrics_gateway import stop_reply_clock
from persistence.authority.coordination import is_peer_wait

logger = logging.getLogger("gateway.platforms.base")


async def _outbound_policy_refusal(adapter: Any, source: Any) -> Optional[str]:
    """The sending adapter's outbound-policy verdict for *source*'s chat: a refusal reason, or
    None to allow. An adapter without the hook allows everything (no platform has a policy until
    one is written); a hook that RAISES refuses the send, because a policy that cannot be
    evaluated must not silently let the message out."""
    hook = getattr(adapter, "outbound_policy_refusal", None)
    if not callable(hook):
        return None
    try:
        verdict = hook(source)
        if inspect.isawaitable(verdict):
            verdict = await verdict
    except Exception:
        logger.warning("[%s] Outbound policy check failed; refusing the send",
                       type(adapter).__name__, exc_info=True)
        return "outbound policy check failed"
    if verdict is None:
        return None
    reason = str(verdict).strip()
    return reason or None


async def ledger_bracket(adapter: Any, event: Any, session_key: str, text_content: str,
                         send: Callable[[Any, Optional[str], dict[str, Any]], Awaitable[Any]], *,
                         metadata: Optional[dict[str, Any]] = None,
                         is_ephemeral_response: bool = False) -> "tuple[Any, Any]":
    """Use the current delivery adapter and ledger the routing used by the same send. A row saved
    without a send (``ledger_attempted``) resolves the same routing, or a relay replay of it
    would have no tenant to send to.

    The delivery adapter's outbound policy is consulted FIRST: a chat the platform refuses to
    write in gets NO obligation row and NO send, and the refusal comes back as a permanent
    failure (``raw_response['permanent']``), so the ledger settles it (``mark_refused``) instead
    of redelivering a reply the platform will never accept."""
    delivery_adapter = adapter._final_delivery_adapter(event.source)
    refusal = await _outbound_policy_refusal(delivery_adapter, event.source)
    if refusal:
        from gateway.platforms.base import SendResult
        logger.warning("[%s] Outbound policy refused the reply for chat %s: %s",
                       getattr(delivery_adapter, "name", type(delivery_adapter).__name__),
                       getattr(event.source, "chat_id", ""), refusal)
        return (SendResult(success=False, error=refusal, raw_response={"permanent": True}),
                delivery_adapter)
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


# One release at a time per chat, so a cancelled one only ever gives back its own claim.
_PEER_LOCKS: weakref.WeakValueDictionary[tuple, asyncio.Lock] = weakref.WeakValueDictionary()


async def redeliver_after_peer_wrote(adapter: Any, chat_id: str, text: str) -> None:
    """Send what the platform refused until *chat_id*'s peer wrote again (``PEER_WAIT_ERROR`` rows), unless its
    conversation is over: oldest first, until one is not taken. An adapter method: such a platform calls it once
    per accepted inbound message with its *text*, after storing what the message renewed. A slash command releases
    nothing: ``/new`` has not ended the conversation yet at that point, so the rows wait for the next message."""
    from gateway.delivery_ledger import claim_after_peer_wrote
    runner = adapter.gateway_runner
    if runner is None or text.lstrip().startswith("/"):
        return
    if runner._early_peer_writes is not None:
        runner._early_peer_writes.append((adapter, chat_id, text))  # the previous process's rows are not this one's yet
        return
    store, profile = runner.session_store, getattr(adapter, "_owner_profile", None)

    def still_wanted(session_key: str, held_at: float) -> bool:
        if store is None or session_key.startswith("cron:"):  # a cron run has no conversation to end
            return True
        entry = store.lookup_by_session_key(session_key)
        if entry is None or entry.created_at.timestamp() > held_at:  # /new since then
            return False
        answered, row = store._owned_row(entry.session_id, session_key)
        return not answered or row is not None  # deleted from another surface

    claim = functools.partial(claim_after_peer_wrote, adapter.platform.value, chat_id, profile=profile, still_wanted=still_wanted)
    async with _PEER_LOCKS.setdefault((id(runner), adapter.platform.value, profile, str(chat_id)), asyncio.Lock()):
        while await runner._redeliver_failed_obligations_for_platform(adapter.platform, profile=profile, claim_rows=claim):
            pass
