"""Native Telegram checklists for task-list replies (Bot API ``sendChecklist``).

Opt-in via ``telegram.extra.checklist_emoji``: a reply whose whole body is one markdown
task list is delivered as a native checklist instead of text. ``sendChecklist`` sends on
behalf of a connected business account, so a bot without a business connection (the normal
case) keeps the existing MarkdownV2/rich rendering — the fallback is the ordinary send path,
never a lost message.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

from gateway.platforms.base import SendResult
from plugins.platforms.telegram.telegram_ids import normalize_telegram_chat_id

logger = logging.getLogger("gateway.telegram")

MAX_TASKS = 30          # Bot API: 1-30 tasks per checklist
MAX_TASK_CHARS = 100    # Bot API: a task's text is 1-100 characters
MAX_TITLE_CHARS = 255   # Bot API: the checklist title is 1-255 characters
_PARSE_MODE = "MarkdownV2"

_TASK_RE = re.compile(r"^[-*+][ \t]+\[([ xX>~])\][ \t]+(.+?)\s*$")
_HEADING_RE = re.compile(r"^#{1,6}[ \t]+(.+?)\s*#*\s*$")


@dataclass(frozen=True)
class ChecklistDraft:
    """A parsed task list: an optional title and ``(completed, text)`` tasks."""
    title: Optional[str]
    tasks: tuple[tuple[bool, str], ...]


def parse_checklist(content: str) -> Optional[ChecklistDraft]:
    """One task list, or ``None`` when the message is not exactly a checklist.

    The strict shape (optional leading title, then only ``- [ ]``/``- [x]``-style items)
    is what makes a native conversion lossless: prose, mixed content or an unsupported
    size all fall back to the ordinary text path."""
    lines = [line.strip() for line in (content or "").splitlines() if line.strip()]
    if not lines:
        return None
    title: Optional[str] = None
    tasks: list[tuple[bool, str]] = []
    for index, line in enumerate(lines):
        match = _TASK_RE.match(line)
        if match:
            tasks.append((match.group(1).lower() == "x", match.group(2).strip()))
            continue
        if index == 0:  # a leading heading (or plain title line) before the list
            heading = _HEADING_RE.match(line)
            title = (heading.group(1) if heading else line).strip("*_` ").strip()
            continue
        return None  # prose between/after the items would be lost by a checklist
    if not 1 <= len(tasks) <= MAX_TASKS:
        return None
    return ChecklistDraft(title=title or None, tasks=tuple(tasks))


def build_checklist(adapter: Any, draft: ChecklistDraft, emoji: str) -> Optional[dict[str, Any]]:
    """Bot API ``InputChecklist`` payload, or ``None`` when a field exceeds its cap.

    The API checklist has no completed state, so a done item keeps its state as the
    configured emoji prefix (``✅ Ship it``) — the emoji is what opts in, so it is always set.
    Built as a plain dict: the pinned python-telegram-bot's models are not needed here and
    the rest of the newer Bot API surface is raw ``do_api_request`` too.
    """
    title = adapter.format_message(draft.title or "Tasks")
    if not 1 <= len(title) <= MAX_TITLE_CHARS:
        return None
    tasks = []
    for index, (done, text) in enumerate(draft.tasks, start=1):
        body = f"{emoji} {text}" if done and not text.startswith(emoji) else text
        formatted = adapter.format_message(body)
        if not 1 <= len(formatted) <= MAX_TASK_CHARS:
            return None
        tasks.append({"id": index, "text": formatted, "parse_mode": _PARSE_MODE})
    return {"title": title, "parse_mode": _PARSE_MODE, "tasks": tasks}


async def maybe_send_checklist(adapter: Any, chat_id: str, content: str,
                               reply_to: Optional[str], metadata: Optional[dict[str, Any]]) -> Optional[SendResult]:
    """Send *content* as a native checklist when the feature applies, else ``None``.

    Applies only when opt-in is on, the body parses as one task list, and a business
    connection is known (``metadata["business_connection_id"]`` for a plugin-driven send,
    else the connection learned from a ``business_connection`` update). A definite
    rejection (unsupported account/endpoint, invalid checklist) returns ``None`` so the
    caller's normal path renders the same text. A transient/unknown failure returns a
    ``delivery_uncertain`` result: the request may have landed, so it is never re-sent.
    """
    emoji = getattr(adapter, "_checklist_emoji", "")
    if not emoji or (metadata or {}).get("expect_edits"):
        return None  # off, or a streamed preview (the final send owns the delivery)
    connection_id = str(
        (metadata or {}).get("business_connection_id") or getattr(adapter, "_checklist_business_connection_id", ""))
    if not connection_id:
        return None  # no business account: MarkdownV2/rich renders the list as before
    draft = parse_checklist(content)
    if draft is None:
        return None
    checklist = build_checklist(adapter, draft, emoji)
    if checklist is None:
        return None
    payload: dict[str, Any] = {
        "chat_id": normalize_telegram_chat_id(chat_id),
        "business_connection_id": connection_id,
        "checklist": checklist,
        **adapter._notification_kwargs(metadata),
    }
    if reply_to and str(reply_to).isdigit():
        payload["reply_to_message_id"] = int(reply_to)
    try:
        message = await adapter._bot.do_api_request("sendChecklist", api_kwargs=payload)
    except (AttributeError, NotImplementedError):
        return None  # endpoint unavailable on this install: the normal path owns the message
    except Exception as exc:  # health: allow BLE001 -- one boundary for every API failure; classified below
        from plugins.platforms.telegram.adapter import _redact_telegram_error_text

        safe_error = _redact_telegram_error_text(exc)
        if adapter._is_bad_request_error(exc):
            logger.debug("[Telegram] sendChecklist rejected (%s) — falling back to text", safe_error)
            return None
        logger.warning("[Telegram] sendChecklist failed (no text fallback): %s", safe_error)
        return SendResult(success=False, error=safe_error, retryable=False,
                          raw_response={"delivery_uncertain": True})
    message_id = message.get("message_id") if isinstance(message, dict) else getattr(message, "message_id", None)
    if message_id is None:
        return SendResult(success=False, error="checklist idless", retryable=False,
                          raw_response={"delivery_uncertain": True})
    await adapter._record_sent_text(chat_id, message_id, content)
    return SendResult(success=True, message_id=str(message_id))
