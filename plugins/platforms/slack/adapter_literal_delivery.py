"""Slack native chunk loop and opt-in literal progress payloads."""
import logging

logger = logging.getLogger(__name__)

from typing import Any, Optional
from gateway.platforms.base import SendResult


def payload(content):
    return {"text": content, "mrkdwn": False, "parse": "none", "link_names": False,
            "unfurl_links": False, "unfurl_media": False,
            "blocks": [{"type": "section", "text": {"type": "plain_text", "text": content[i:i + 3000], "emoji": False}}
                       for i in range(0, len(content), 3000)]}


async def send_literal(adapter, chat_id, content, reply_to, metadata):
    thread = adapter._resolve_thread_ts(reply_to, metadata)
    team = adapter._metadata_team_id(metadata)
    ids = []
    cap = min(adapter.MAX_MESSAGE_LENGTH, 39000)
    try:
        for start in range(0, len(content), cap):
            args = {"channel": chat_id, **payload(content[start:start + cap])}
            if thread:
                args["thread_ts"] = thread
            response = await adapter._client_for(chat_id, metadata).chat_postMessage(**args)
            if response.get("ok") is False:
                return SendResult(success=False, message_id=ids[-1] if ids else None,
                                  error=response.get("error", "Slack rejected literal payload"),
                                  raw_response={"message_ids": ids, "partial_delivery": bool(ids)})
            mid = response.get("ts")
            if mid is not None:
                ids.append(str(mid))
                adapter._bot_message_ts.add(adapter._workspace_message_marker(team, mid))
        if thread:
            adapter._bot_message_ts.add(adapter._workspace_message_marker(team, thread))
        adapter._trim_bot_message_timestamps()
    except Exception as exc:
        logger.debug("Literal delivery failed", exc_info=True)
        return SendResult(success=False, message_id=ids[-1] if ids else None, error=str(exc),
                          raw_response={"message_ids": ids, "partial_delivery": bool(ids), "delivery_unknown": True})
    return SendResult(success=True, message_id=ids[-1] if ids else None, raw_response={"message_ids": ids})


async def edit_literal(adapter, chat_id, message_id, content, metadata):
    if len(content) > min(adapter.MAX_MESSAGE_LENGTH, 39000):
        return SendResult(success=False, error="literal edit exceeds Slack limit")
    try:
        response = await adapter._client_for(chat_id, metadata).chat_update(channel=chat_id, ts=message_id, **payload(content))
        if response.get("ok") is False:
            return SendResult(success=False, error=response.get("error", "Slack rejected literal edit"))
        return SendResult(success=True, message_id=message_id)
    except Exception as exc:
        logger.debug("Literal delivery failed", exc_info=True)
        from plugins.platforms.slack.adapter import _is_transient_transport_error

        # Slack raises for definitive API rejections too (e.g. message_not_found).
        retryable = _is_transient_transport_error(exc) or adapter._is_retryable_upload_error(exc)
        return SendResult(success=False, error=str(exc), retryable=retryable)


async def post_chunks(
    self, chat_id: str, team_id: str, content: str, formatted: str, thread_ts: Optional[str], unfurl_kwargs
) -> Any:
    """``chat.postMessage`` each ``MAX_MESSAGE_LENGTH`` chunk; returns the last response.
    Block Kit only for single-chunk messages (a >39k response is pathological for the 50-block /
    3000-char limits); ``text`` stays the notification/accessibility fallback. With
    ``reply_broadcast`` only the first chunk is also posted to the main channel."""
    chunks = self.truncate_message(formatted, self.MAX_MESSAGE_LENGTH)
    broadcast = self.config.extra.get("reply_broadcast", False)
    blocks = self._maybe_blocks(content) if len(chunks) == 1 else None
    last_result = None
    for i, chunk in enumerate(chunks):
        kwargs = {
            "channel": chat_id, "text": chunk,
            "mrkdwn": True, **unfurl_kwargs}
        if blocks and i == 0:
            kwargs["blocks"] = blocks
        if thread_ts:
            kwargs["thread_ts"] = thread_ts
            if broadcast and i == 0:
                kwargs["reply_broadcast"] = True
        client_fn = lambda: self._get_client(chat_id, team_id=team_id)
        last_result = await self._call_with_block_fallback(
            client_fn, "chat_postMessage", kwargs, "send")
    return last_result
