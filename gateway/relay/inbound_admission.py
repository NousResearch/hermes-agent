"""Native admission of a connector-delivered relay message (``RelayAdapter._on_inbound``)."""
import asyncio
import logging

from gateway.bot_loop_guard import configured_bot_user
from gateway.config import PlatformConfig
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger("gateway.relay.adapter")


def mark_configured_bot(adapter, source):
    """Mark *source* as a bot when the operator listed its sender in the relay's ``bot_users``. The wire
    carries no bot flag, and ``_event_from_wire`` skips ``build_source``, where native adapters apply it.
    Read from ``platforms.relay.extra.<platform>`` and from the flat relay ``extra``."""
    section = PlatformConfig(extra=adapter._relay_platform_extra(source.platform.value))
    if configured_bot_user(section, source.user_id) or configured_bot_user(adapter.config, source.user_id):
        source.is_bot = True


async def admit_relay_delivery(adapter, runner, event):
    """Admit *event*; the transport ACKs the frame once this returns, or once the returned task does.

    Admission runs in a task off the socket reader, after any earlier admission of the same chat, so
    one chat's deliveries still commit in arrival order. It may await ``adapter.send()``, whose
    ``outbound_result`` only that reader delivers: plugin code (``pre_gateway_dispatch``,
    ``post_gateway_admission``) and answering the chat's running turn (``session_ingress_live_turn``:
    a busy ack, a resolved prompt's card), which can become possible while admission waits."""
    if not hasattr(event, '_relay_arrival'):  # transports without the WS reader callback
        from gateway.session_authority import route_order
        event._relay_arrival = next(route_order)
    lanes = adapter._admission_lanes
    lane = (event.source.platform.value, event.source.chat_id)
    task = asyncio.create_task(_admit_after(lanes.get(lane), adapter, runner, event))
    lanes[lane] = task
    task.add_done_callback(lambda done: lanes.pop(lane) if lanes.get(lane) is done else None)
    adapter._background_tasks.add(task)  # cancelled with the adapter's work on shutdown
    task.add_done_callback(adapter._background_tasks.discard)
    return task


async def _admit_after(previous, adapter, runner, event):
    if previous is not None:
        await asyncio.wait([previous])  # its outcome is its own frame's ACK, not this one's
    await _admit(adapter, runner, event)


async def _admit(adapter, runner, event):
    # A permanent refusal returns, so the transport ACKs it (a replay would be refused again: main's
    # runner dropped it too); any other failure withholds the ACK so the connector redelivers. A
    # parked target is refused to the sender and ACKed: it stays parked until a rescan or a restart,
    # and a withheld frame would stall the connector's ordered, ack-gated buffer drain for every
    # profile on this instance (a live frame is never redelivered anyway).
    from gateway.parked_route_refusal import ParkedProfileRefusal, refuse_parked_route
    from gateway.platforms.webhook_ingress import admit_producer
    from gateway.relay.adapter import _PERMANENT_REFUSALS
    try:
        receipt = await admit_producer(adapter, event)
    except ParkedProfileRefusal as exc:
        refuse_parked_route(adapter, event.source, exc.profile, reply_to=event.message_id)
        return
    except AuthorityRefusal as exc:
        if exc.reason == 'stale_generation' and exc.field == 'route':
            # A lost ACK must not give this delivery a fresh place after the stop.
            from gateway.session_ingress_live_turn import remember_stopped
            remember_stopped(event)
            return
        if exc.reason not in _PERMANENT_REFUSALS:
            raise
        logger.warning("relay inbound refused (%s) for %s chat=%s; acknowledged, not replayed",
                       exc.reason, event.source.platform.value, event.source.chat_id)
        return
    if receipt is None and getattr(event, '_consumer_reply', None):
        # A post_gateway_admission plugin consumed it (never committed); its reply is
        # sent off this reader, like an executed admission's.
        from gateway.session_ingress import deliver_response
        task = asyncio.create_task(deliver_response(
            adapter, event, runner._session_key_for_source(event.source), event._consumer_reply))
        adapter._background_tasks.add(task)
        task.add_done_callback(adapter._background_tasks.discard)
