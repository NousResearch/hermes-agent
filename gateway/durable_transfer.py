"""Durable batch input-to-output transfer helpers shared across gateway mixins."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote as _quote
from uuid import uuid4

logger = logging.getLogger("gateway.run")


def record_durable_queued_input(session_key: str, event: Any) -> bool:
    """Ensure a non-internal queued follow-up is persisted on disk before entering RAM queues."""
    if getattr(event, "internal", False):
        return True
    try:
        from gateway.shutdown_flush import record_durable_inbound_event

        if not record_durable_inbound_event(session_key, event):
            logger.error("Rejecting queued input without durable record for session %s", session_key)
            return False
        return True
    except Exception:
        logger.exception("Durable pending-input record failed for session %s", session_key)
        return False


def retire_rejected_durable_input(event: Any) -> None:
    """Best-effort spool removal when a queued follow-up is rejected at the queue cap."""
    if getattr(event, "internal", False):
        return
    try:
        from gateway.shutdown_flush import acknowledge_durable_inbound_event

        acknowledge_durable_inbound_event(event)
    except Exception:
        logger.debug("Unable to retire rejected durable inbound record", exc_info=True)


def resolve_durable_inbound_provenance(
    event: Any, session_key: str, source: Any,
) -> Optional[tuple[list[dict[str, Any]], list[dict[str, Any]], bool]]:
    """Classify each batch member against the delivery ledger; return ``None`` if all are owned.

    For mixed replay batches (some members already transferred, some new), rebuilds *event*
    in place from only the untransferred members and marks ``rebuilt=True`` so callers reset
    derived message text and STT state.
    """
    from gateway.delivery_ledger import inbound_transfer_state, resolve_reply_receipt

    members = event.original_inputs()
    platform_name = str(getattr(source.platform, "value", source.platform))
    provenance: list[dict[str, Any]] = []
    for member in members:
        state = inbound_transfer_state(session_key, member["inbound_id"]) if member["inbound_id"] else None
        entry: dict[str, Any] = {
            **member,
            "delivery_state": state,
            "kind": "internal_notification" if member["internal"] else "owner_message",
        }
        if member.get("reply_to_message_id"):
            entry["prior_output"] = resolve_reply_receipt(
                session_key, platform_name, source.chat_id, source.thread_id, member["reply_to_message_id"],
            )
        provenance.append(entry)

    if provenance and all(item["delivery_state"] for item in provenance):
        # The stored output, not another model turn, owns recovery.
        return None
    if any(item["delivery_state"] for item in provenance):
        # Remove already-transferred members from both model work and the next output's links.
        untransferred = [
            (member, item) for member, item in zip(members, provenance) if item["delivery_state"] is None
        ]
        members = [member for member, _ in untransferred]
        provenance = [item for _, item in untransferred]
        event.retain_inputs(members)
        return members, provenance, True
    return members, provenance, False


def attach_durable_ingress_provenance(
    event: Any, members: list[dict[str, Any]], provenance: list[dict[str, Any]], message_text: str,
) -> str:
    """Persist every input on the event. Only batches and replies need context in the prompt."""
    event.ingress_provenance = provenance
    if event.input_members or any(m["inbound_id"] and m.get("reply_to_message_id") for m in members):
        return "[Gateway ingress provenance]\n" + json.dumps(provenance, ensure_ascii=False) + "\n\n" + message_text
    return message_text


def attach_runtime_footer_to_manifest(
    adapter: Any, manifest: list[dict[str, Any]], footer_line: str, image_exts: frozenset[str],
) -> bool:
    """Persist a streamed runtime footer on the last captionable attachment batch."""
    if not footer_line:
        return False
    from gateway.runtime_footer import caption_with_footer

    for item in reversed(manifest):
        images: list[tuple[str, str]] = []
        if not item.get("force_document"):
            for path, is_voice in item.get("media_files") or []:
                if not is_voice and Path(path).suffix.lower() in image_exts:
                    images.append((f"file://{_quote(path)}", ""))
            for path in item.get("local_files") or []:
                if Path(path).suffix.lower() in image_exts:
                    images.append((f"file://{_quote(path)}", ""))
        if "images" in item:
            images.extend(item["images"])
        if images and caption_with_footer(adapter, images, footer_line)[1]:
            item["runtime_footer"] = footer_line
            return True
    return False


async def record_queued_durable_obligation(
    runner: Any, adapter: Any, transfer_event: Any, session_key: str, response: str, *,
    deliver_media: bool, metadata: Optional[dict[str, Any]], event_message_id: Optional[str],
    text_already_delivered: bool, stream_consumer: Any, footer_line: str,
    image_exts: frozenset[str],
) -> tuple[Optional[str], bool]:
    """Record a queued/streamed output obligation with any confirmed stream receipt."""
    from gateway.delivery_ledger import crash_reply_id, crash_reply_text
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.run import _strip_response_attachments_for_direct_send

    if not (session_key and isinstance(adapter, BasePlatformAdapter)):
        return None, False
    media_files, cleaned = adapter.extract_media(response)
    url_images, _ = adapter.extract_images(cleaned)
    manifest = (
        adapter._delivery_manifest(media_files, [], url_images, "[[as_document]]" in response)
        if deliver_media else []
    )
    attach_runtime_footer_to_manifest(adapter, manifest, footer_line, image_exts)
    text_receipt_ids = recovery_id = None
    if text_already_delivered and getattr(stream_consumer, "delivery_uncertain", False) is not True:
        text_receipt_ids = adapter._delivery_receipt_ids(stream_consumer)
        # A late /steer can reuse the marker and the exact answer. Capture the row
        # before starting the follow-up, even for transcripts without input links.
        token = getattr(transfer_event, "_gateway_active_turn_token", None) or getattr(
            transfer_event, "_stream_owner_token", None)
        if token:
            row_id = await runner.async_session_store.latest_assistant_row_id(session_key)
            reply = crash_reply_text(transfer_event.source.platform, response) if row_id is None else ""
            recovery_id = crash_reply_id(session_key, token, reply, row_id=row_id)
    delivery_adapter = adapter._final_delivery_adapter(transfer_event.source)
    recorded = await adapter._record_delivery_obligation(
        transfer_event, session_key,
        _strip_response_attachments_for_direct_send(response, adapter), delivery_adapter, False,
        attachments=manifest, metadata=metadata, reply_to=event_message_id,
        text_receipt_ids=text_receipt_ids, recovery_id=recovery_id,
    )
    if recorded is None:  # Local sessions publish through their own transcript.
        return None, False
    return recorded


async def deliver_queued_first_response(
    runner: Any, response: str, source: Any, adapter: Any, *,
    metadata: Optional[dict[str, Any]] = None, event_message_id: Optional[str] = None,
    text_already_delivered: bool = False, deliver_media: bool = True, stream_consumer: Any = None,
    session_key: Optional[str] = None, inbound_message_id: Optional[str] = None,
    inbound_event: Any = None, footer_line: str = "",
    delivery_state: Optional[dict[str, Any]] = None,
) -> bool:
    """Deliver a queued/streamed final response through the durable obligation ledger."""
    from gateway.platforms.base import _IMAGE_EXTS, SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import _strip_response_attachments_for_direct_send

    if delivery_state is not None:
        delivery_state["footer_delivered"] = False
    transfer_event = inbound_event or runner._queued_ledger_event(source, inbound_message_id, session_key)
    obligation_id, already_owned = await record_queued_durable_obligation(
        runner, adapter, transfer_event, session_key or "", response,
        deliver_media=deliver_media, metadata=metadata, event_message_id=event_message_id,
        text_already_delivered=text_already_delivered, stream_consumer=stream_consumer,
        footer_line=footer_line, image_exts=_IMAGE_EXTS,
    )
    if already_owned:
        return True
    if text_already_delivered and session_key and getattr(stream_consumer, "delivery_uncertain", False) is True:
        if obligation_id:
            await adapter._finalize_delivery_obligation(
                obligation_id, SendResult(success=False, error="Timed out: the streamed send may not have landed"),
                transfer_event, adapter)
            return True
        if await runner._ledger_uncertain_streamed_final(transfer_event, session_key, response, adapter):
            return True
    if not text_already_delivered:
        text_content = _strip_response_attachments_for_direct_send(response, adapter)
        if text_content:
            reconciled = await _reconcile_queued_stream_preview(
                adapter, source, stream_consumer, text_content, metadata, obligation_id, transfer_event, session_key,
            )
            if reconciled is None:
                return True
            if not reconciled:
                sent = await runner._send_queued_final_text(
                    adapter, source, text_content, metadata, event_message_id, session_key,
                    inbound_message_id, inbound_event=transfer_event, obligation_id=obligation_id,
                )
                if not getattr(sent, "success", False):
                    return False
    if not deliver_media:
        return True
    if obligation_id:
        await adapter._deliver_ledger_attachments(obligation_id, transfer_event, delivery_state=delivery_state)
        return True
    footer_delivered = await runner._deliver_media_from_response(
        response, inbound_event or MessageEvent(text="", source=source, message_id=event_message_id), adapter,
        thread_metadata=metadata, footer_line=footer_line,
    )
    if delivery_state is not None:
        delivery_state["footer_delivered"] = footer_delivered
    return True


async def _reconcile_queued_stream_preview(
    adapter: Any, source: Any, stream_consumer: Any, text_content: str,
    metadata: Optional[dict[str, Any]], obligation_id: Optional[str], transfer_event: Any,
    session_key: Optional[str],
) -> Optional[bool]:
    """Edit an existing stream preview in place when safe; ``None`` means stop delivery."""
    sc_msg_id = getattr(stream_consumer, "message_id", None)
    if not (sc_msg_id and sc_msg_id != "__no_edit__" and not getattr(stream_consumer, "_turn_split_delivery", False)):
        return False
    from gateway.platforms.base import SendResult
    from gateway.relay.egress import declined_send
    from gateway.run_turn_final_reconcile import TURN_REPLACED, edit_preview_to_final, may_show_whole

    try:
        result = await edit_preview_to_final(
            adapter, source.chat_id, sc_msg_id, text_content, metadata,
            still_current=getattr(stream_consumer, "_run_still_current", None),
        )
    except Exception:
        logger.debug("Queued-lane reconcile edit failed; falling back to send.", exc_info=True)
        return False
    if result is TURN_REPLACED or declined_send(result):
        # The ledger was created before editing. A later sweep must not send a
        # superseded turn or circumvent a connector's destination refusal.
        if obligation_id:
            refusal = SendResult(success=False, error="Turn replaced or destination declined",
                                 raw_response={"permanent": True})
            await adapter._finalize_delivery_obligation(obligation_id, refusal, transfer_event, adapter)
        return None
    success = getattr(result, "success", False)
    if success:
        logger.info("Queued-lane final reconciled by editing message %s in place (no duplicate send).", sc_msg_id)
    elif not (session_key and may_show_whole(result, text_content)):
        return False
    if obligation_id:
        await adapter._finalize_delivery_obligation(obligation_id, result, transfer_event, adapter)
        if not success:
            return None  # the ledger owns the uncertain text and any attachments
    return True


async def redeliver_durable_obligation(runner: Any, adapter: Any, row: dict[str, Any], content: str) -> Any:
    """Replay pending components. None denotes a released claim, False a component failure."""
    from gateway.config import Platform
    from gateway.delivery_ledger import output_payload
    from gateway.platforms.base import BasePlatformAdapter, SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.relay.obligation_replay import (
        RELAY_OBLIGATION_REPLAY, record_delivered, relay_replay_metadata, send_obligation,
    )
    from gateway.session import SessionSource

    metadata = {"thread_id": row["thread_id"]} if row.get("thread_id") else None
    payload = await asyncio.to_thread(output_payload, row["obligation_id"])
    if payload is not None:
        metadata = payload["metadata"]
    relay = getattr(adapter, "platform", None) is Platform.RELAY and row["platform"] != "relay"
    if relay:
        metadata = await relay_replay_metadata(runner, row, metadata)
        if metadata is None:
            return None
    result: Any = SendResult(success=True)
    if payload is None or not payload["text_complete"]:
        reply_to = payload.get("reply_to") if payload else None
        result = await send_obligation(adapter, row, content, metadata, reply_to, relay=relay)
        if not getattr(result, "success", False):
            return result
        settled = await record_delivered(row["obligation_id"], BasePlatformAdapter._delivery_receipt_ids(result))
        if not settled and payload and payload["attachments"]:
            return False  # keep the text receipt ahead of any attachment effects
    if not payload or not payload["attachments"]:
        return result
    source = SessionSource(
        platform=Platform(row["platform"]), chat_id=row["chat_id"], thread_id=row.get("thread_id"),
    )
    replay_metadata = {
        **(metadata or {}),
        "_relay_logical_platform": row["platform"],
        RELAY_OBLIGATION_REPLAY: True,
    } if relay else None
    complete = await adapter._deliver_ledger_attachments(
        row["obligation_id"], MessageEvent(text="", source=source), replay_metadata=replay_metadata,
    )
    if not complete:
        return False  # attachment sender already persisted the specific failure
    return result


def attach_queued_terminal_metadata(
    merged: Any, next_inbound_id: Optional[str], next_display_kind: Optional[str],
    next_reply_expected: Optional[bool], next_source: Any, private: bool, pending_event: Any,
) -> Any:
    """Attach the innermost follow-up turn's ledger identity and flags onto the merged result."""
    if not isinstance(merged, dict):
        return merged
    if "queued_terminal_inbound_id" not in merged:
        merged = {
            **merged,
            "queued_terminal_inbound_id": next_inbound_id,
            "queued_terminal_display_kind": next_display_kind,
            "queued_terminal_reply_expected": next_reply_expected,
            "queued_terminal_source": next_source,
            "queued_terminal_reply_private": private,
            "queued_terminal_notification_category": (
                (pending_event.metadata or {}).get("notification_category", "result")
                if pending_event is not None and pending_event.internal else "result"
            ),
        }
    if "queued_terminal_event" not in merged:
        merged = {**merged, "queued_terminal_event": pending_event}
    return merged


def apply_queued_terminal_result(event: Any, agent_result: Any) -> None:
    """Bind the terminal follow-up's identity and flags onto the outer chain opener event."""
    if not isinstance(agent_result, dict):
        return
    terminal_event = agent_result.get("queued_terminal_event")
    terminal_inbound = agent_result.get("queued_terminal_inbound_id")
    queued = "queued_terminal_event" in agent_result or "queued_terminal_inbound_id" in agent_result
    if queued and terminal_event is None and not terminal_inbound:
        from gateway.platforms.event import MessageEvent

        # A leftover steer has no inbound event to transfer. Give only its output a fresh
        # identity so an identical reply cannot reuse the opener's obligation or input links.
        terminal_event = MessageEvent(
            text="", source=agent_result.get("queued_terminal_source") or event.source,
            ledger_message_id=f"followup:{uuid4().hex}",
            _reply_private=agent_result.get("queued_terminal_reply_private"),
        )
    event.terminal_event = terminal_event
    if terminal_inbound:
        event.ledger_message_id = str(terminal_inbound)
    if "queued_terminal_reply_private" in agent_result:
        event._reply_private = agent_result["queued_terminal_reply_private"]
    if "queued_terminal_notification_category" in agent_result:
        event.metadata["notification_category"] = agent_result["queued_terminal_notification_category"]
    if isinstance(agent_result.get("_notification_reply_muted"), bool):
        event._notification_reply_muted = agent_result["_notification_reply_muted"]


def attach_stream_delivery_message_id(response: dict[str, Any], stream_consumer: Any) -> None:
    """Record only the confirmed terminal consumer's platform message id as a receipt."""
    if response.get("already_sent") and stream_consumer is not None:
        message_id = getattr(stream_consumer, "message_id", None)
        if isinstance(message_id, (str, int)) and message_id != "__no_edit__":
            response["delivery_message_id"] = str(message_id)
