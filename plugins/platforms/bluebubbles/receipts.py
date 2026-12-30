"""Opt-in BlueBubbles text receipts. Never identify a message by its text."""
from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import httpx

from gateway.platforms.base import SendResult

if TYPE_CHECKING:
    from .adapter import BlueBubblesAdapter

Resend = Callable[[str], Awaitable[SendResult]]

# The ledger retains '<platform> receipt pending: <id>' until a new dispatch.
_PENDING = "BlueBubbles receipt pending: "
_GUID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_UNKNOWN = "BlueBubbles delivery unconfirmed; check Messages before resending"


def _stop(reason: str = _UNKNOWN) -> SendResult:
    return SendResult(success=False, error=reason, raw_response={"no_resend": True, "permanent": True})


def _pending(guid: str) -> SendResult:
    return SendResult(success=False, error=_PENDING + guid, raw_response={"no_resend": True})


def _record(body: object) -> dict:
    if not isinstance(body, dict) or str(body.get("status", 200)) != "200":
        return {}
    data = body.get("data")
    return data if isinstance(data, dict) else {}


def _guid(row: dict) -> str:
    value = row.get("guid") or row.get("messageGuid")
    return value if isinstance(value, str) and _GUID.fullmatch(value) else ""


def _delivered(row: dict) -> bool:
    date = row.get("dateDelivered")
    return row.get("isDelivered") is True or (
        isinstance(date, (int, float)) and not isinstance(date, bool) and date > 0)


def _unavailable(row: dict) -> bool:
    return (str(row.get("error")) == "22" and row.get("isDelivered") is False
            and row.get("dateDelivered") in (None, 0))


def _matches(row: dict, guid: str, chat: str) -> bool:
    chats = row.get("chats")
    return (_guid(row) == guid and row.get("isFromMe") is True and isinstance(chats, list)
            and any(isinstance(item, dict) and item.get("guid") == chat for item in chats))


async def _lookup(adapter: BlueBubblesAdapter, guid: str, chat: str) -> dict:
    response = await adapter._api_get(f"/api/v1/message/{guid}?with=chat")
    row = _record(response)
    return row if _matches(row, guid, chat) else {}


async def _confirm(adapter: BlueBubblesAdapter, guid: str, chat: str, row: dict) -> SendResult:
    try:
        async with asyncio.timeout(12):
            for attempt in range(13):
                error = str(row.get("error", 0))
                if _unavailable(row):
                    return _pending(guid)  # Only a later read can authorize another attempt.
                if error != "0":
                    return _stop("BlueBubbles reported a message error")
                if _delivered(row):
                    return SendResult(success=True, message_id=guid)
                if attempt == 12:
                    break
                if attempt:
                    await asyncio.sleep(1)
                row = await _lookup(adapter, guid, chat)
                if not row:
                    break
    except (TimeoutError, httpx.HTTPError, ValueError):
        return _pending(guid)
    return _pending(guid)


async def submit(adapter: BlueBubblesAdapter, payload: dict) -> SendResult:
    """Submit once. No transport exception authorizes a second POST."""
    try:
        body = await adapter._api_post("/api/v1/message/text", payload)
    except httpx.HTTPStatusError as exc:
        # Server versions that return a failed Message inside an HTTP error.
        try:
            data = exc.response.json().get("data")
        except (AttributeError, ValueError):
            return _stop()
        if not isinstance(data, dict) or str(data.get("error")) != "22":
            return _stop()
    except (httpx.HTTPError, ValueError, TimeoutError):
        return _stop()
    else:
        data = _record(body)
    guid = _guid(data)
    if not guid or data.get("tempGuid", payload["tempGuid"]) != payload["tempGuid"]:
        return _stop()
    if data.get("isFromMe", True) is not True or (data.get("chats") and not _matches(data, guid, payload["chatGuid"])):
        return _stop()
    return await _confirm(adapter, guid, payload["chatGuid"], data)


async def reconcile(adapter: BlueBubblesAdapter, chat_id: str, last_error: str, resend: Resend) -> SendResult | None:
    """Only a verified, still failed submission may be posted again."""
    if not last_error.startswith(_PENDING):
        if not adapter.confirm_delivery or last_error == "BlueBubbles iMessage availability not confirmed":
            return None
        return _stop()  # e.g. a crash between POST and recording its GUID
    guid = last_error.removeprefix(_PENDING)
    if not _GUID.fullmatch(guid):
        return _stop()
    try:
        async with asyncio.timeout(12):
            chat = await adapter._resolve_chat_guid(chat_id)
            if not chat:
                return _pending(guid)
            row = await _lookup(adapter, guid, chat)
    except (TimeoutError, httpx.HTTPError, ValueError):
        return _pending(guid)
    if not row:
        return _pending(guid)
    error = str(row.get("error", 0))
    if _unavailable(row) and adapter.confirm_delivery:
        return await resend(chat)
    if error != "0":
        return _stop("BlueBubbles reported a message error")
    if _delivered(row):
        return SendResult(success=True, message_id=guid)
    return _pending(guid)
