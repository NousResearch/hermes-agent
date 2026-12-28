"""Telegram approval card delivery and edits that keep the request visible.

Replacing an approval or slash-confirm prompt with only the decision ("✅ Approved once by Ana")
erases what was approved, so a shared chat loses its record. The edit keeps the prompt's own
rendering (``Message.text_html`` rebuilds it from the entities, code block included), drops the
"if you don't answer within N minutes" line that no longer applies, and appends the decision.
"""

from __future__ import annotations

from asyncio import sleep
from collections.abc import Awaitable, Callable
import html
import logging
from typing import Any

from gateway.platforms.base import SendResult
from plugins.platforms.telegram.dm_topic_callbacks import DmPromptIndex
from plugins.platforms.telegram.telegram_media_flood import flood_wait_seconds
from plugins.platforms.telegram.telegram_send_errors import FLOOD, may_have_delivered, send_error_kind

logger = logging.getLogger(__name__)


async def send_approval_card(
    send: Callable[[], Awaitable[Any]], on_sent: Callable[[Any], None], keyboard: Any,
    index: DmPromptIndex, inline_wait_cap: float,
) -> SendResult:
    """Retry only a short flood refusal. A lost reply still needs a working button binding."""
    try:
        try:
            msg = await send()
        except Exception as exc:  # health: allow BLE001 -- retry only explicit flood refusals
            delay = flood_wait_seconds(exc) if send_error_kind(exc) == FLOOD else None
            if delay is None or not 0 <= delay <= inline_wait_cap:
                raise
            await sleep(delay)
            msg = await send()
    except Exception as exc:  # health: allow BLE001 -- definite failures go to the shared redacted prompt handler
        if not may_have_delivered(exc):
            raise
        msg = None

    message_id = getattr(msg, "message_id", None)
    on_sent(msg)
    if message_id is None:
        return SendResult(success=False, error="No approval card receipt", raw_response={"delivery_uncertain": True})
    # Losing the optional message-less tap index cannot turn an acknowledged card into a second prompt.
    try:
        index.remember(keyboard, msg)
    except Exception:  # health: allow BLE001 -- the acknowledged card and its request binding are already live
        logger.debug("Could not index the acknowledged approval card", exc_info=True)
    return SendResult(success=True, message_id=str(message_id))


async def edit_keeping_prompt(adapter: Any, query: Any, decision: str) -> None:
    """Append *decision* to the prompt and drop its buttons; the adapter's decision-only edit runs when
    the prompt has no readable body or the appended line pushes it past Telegram's length cap."""
    from telegram.error import BadRequest, NetworkError

    body = getattr(query.message, "text_html", None) if query.message else None
    if isinstance(body, str) and body:
        body = body.replace(adapter._ea_deadline_line(), "")  # same escaping as text_html
        try:
            await query.edit_message_text(text=f"{body}\n\n— {html.escape(decision)}", parse_mode="HTML", reply_markup=None)
            return
        except BadRequest:  # too long / unparsable: the decision-only edit below still clears the buttons
            pass
        except NetworkError as exc:  # network/timeout: the edit may have landed, so keep the prompt as is
            logger.debug("Telegram resolved-prompt edit failed: %s", exc)
            return
    await adapter._edit_md_quiet(query, decision)
