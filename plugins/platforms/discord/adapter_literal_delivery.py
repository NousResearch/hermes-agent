"""Discord native forum loop and bounded, non-pinging literal tool progress."""
import logging
import re
from typing import Any
from gateway.platforms.base import SendResult

logger = logging.getLogger(__name__)


def suppressed_mentions(sdk: Any):
    return sdk.AllowedMentions.none()


def format_literal_message(content):
    return re.sub(r"([\\`*_~|>\[\]#])", r"\\\1", content)


def chunks_for(adapter, text):
    cap = adapter.MAX_MESSAGE_LENGTH
    chunks = []
    while text:
        lo, hi, best = 1, len(text), 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if len(format_literal_message(text[:mid])) <= cap:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        if not best:
            raise ValueError("Discord literal chunk cannot fit")
        chunks.append(format_literal_message(text[:best]))
        text = text[best:]
    return chunks


def receipt(ids, error=None):
    raw = {"message_ids": ids}
    if error:
        raw.update(partial_delivery=bool(ids), delivery_unknown=True)
    return SendResult(success=error is None, message_id=ids[0] if ids else None,
                      continuation_message_ids=tuple(ids[1:]), raw_response=raw, error=str(error) if error else None)


async def send_literal(adapter, chat_id, content, reply_to, metadata, allowed_mentions):
    ids = []
    try:
        target = (metadata or {}).get("thread_id") or chat_id
        channel = await adapter._resolve_channel(target)
        if channel is None:
            return SendResult(success=False, error="Channel not found")
        chunks = chunks_for(adapter, content)
        if adapter._is_forum_parent(channel):
            thread = await channel.create_thread(name="Tool progress", content=chunks.pop(0), allowed_mentions=allowed_mentions)
            channel, _, _, mid = adapter._forum_thread_parts(thread)
            ids.append(mid)
        reference = adapter._reply_reference_for_send(reply_to, channel)
        for chunk in chunks:
            ref = reference if not ids or adapter._reply_to_mode == "all" else None
            try:
                msg = await channel.send(content=chunk, reference=ref, allowed_mentions=allowed_mentions, suppress_embeds=True)
            except Exception as exc:
                if ref is None or not adapter._is_reply_reference_rejected(exc):
                    raise
                reference = None
                msg = await channel.send(content=chunk, reference=None, allowed_mentions=allowed_mentions, suppress_embeds=True)
            ids.append(str(msg.id))
        await adapter._nonconversational_messages.mark_many(ids)
        return receipt(ids)
    except Exception as exc:
        logger.debug("Literal delivery failed", exc_info=True)
        return receipt(ids, exc)


async def edit_literal(adapter, chat_id, message_id, content, metadata, allowed_mentions):
    ids = []
    try:
        target = (metadata or {}).get("thread_id") or chat_id
        channel = await adapter._resolve_channel(target)
        msg = channel.get_partial_message(int(message_id))
        chunks = chunks_for(adapter, content)
        await msg.edit(content=chunks[0], allowed_mentions=allowed_mentions, suppress=True)
        ids.append(message_id)
        for chunk in chunks[1:]:
            sent = await channel.send(content=chunk, allowed_mentions=allowed_mentions, suppress_embeds=True)
            ids.append(str(sent.id))
        await adapter._nonconversational_messages.mark_many(ids)
        return receipt(ids)
    except Exception as exc:
        logger.debug("Literal delivery failed", exc_info=True)
        # Only a rejected initial edit permits a fresh entry. Once a chunk
        # landed, even a definitive 404 on a continuation is a partial receipt.
        status = getattr(exc, "status", None)
        if not ids and isinstance(status, int) and 400 <= status < 500 and status not in (408, 425, 429):
            return SendResult(success=False, error=str(exc))
        result = receipt(ids, exc)
        result.retryable = not ids
        return result


async def send_to_forum(self, forum_channel: Any, content: str, thread_name: str) -> SendResult:
    """Create a forum thread post with the message as starter (forum channels reject direct
    sends; name from the first line). Chunk failures land in ``raw_response['warnings']``."""
    formatted = self.format_message(content)
    chunks = self.truncate_message(formatted, self.MAX_MESSAGE_LENGTH)
    starter_content = chunks[0] if chunks else thread_name
    try:
        thread = await forum_channel.create_thread(name=thread_name, content=starter_content)
    except Exception as e:
        logger.error("[%s] Failed to create forum thread in %s: %s", self.name, forum_channel.id, e, exc_info=True)
        return SendResult(success=False, error=f"Forum thread creation failed: {e}")
    thread_channel, thread_id, _starter_msg, message_id = self._forum_thread_parts(thread)
    message_ids = [message_id]
    warnings: list[str] = []
    for chunk in chunks[1:]:
        try:
            msg = await thread_channel.send(content=chunk)
            message_ids.append(str(msg.id))
        except Exception as e:
            warning = f"Failed to send follow-up chunk to forum thread {thread_id}: {e}"
            logger.warning("[%s] %s", self.name, warning, exc_info=True)
            warnings.append(warning)
    raw_response: dict[str, Any] = {"message_ids": message_ids, "thread_id": thread_id}
    if warnings:
        raw_response["warnings"] = warnings
    return SendResult(success=True, message_id=message_ids[0], raw_response=raw_response)
