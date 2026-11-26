"""Portal secret intake on Telegram: Portal's masked Mini App, opened from a ``web_app`` button.

The gateway asks through ``send_portal_secret_intake`` (``gateway/session_portal_secret_intake.py``) with a
link Portal minted for ``surface=telegram`` (``surface_subject`` = the author's Telegram id, so Portal
accepts the Mini App's signed ``initData`` only from them). In a private chat the card is one
``InlineKeyboardButton(web_app=WebAppInfo(url))``: the author types the secret inside Telegram's Mini App
and Portal's page posts it to Portal directly. No chat message carries the secret, nothing uses
``ForceReply``, and the bot never sees the value.

Telegram refuses ``web_app`` buttons outside private chats, and a link in a group is readable by every
member. So a group turn hands off privately: the bot DMs the author the same card and tells the group
only that it did; if the author never started the bot (Telegram forbids the DM), the group gets a
``t.me/<bot>?start=si_<id>`` button carrying an opaque local id, and the author's ``/start`` in the
private chat (only theirs: anyone else is refused) receives the card there. The secret is never asked
for in the group.

The Mini App closes itself; Hermes learns the outcome from Portal's status read (the gateway polls it).
"""
from __future__ import annotations

import asyncio
import html
import logging
import re
import secrets
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from gateway.platforms.base import SendResult

logger = logging.getLogger(__name__)

_TEXT_LIMIT = 300
_START_PREFIX = "si_"
_START_RE = re.compile(r"^/start(?:@\w+)?\s+si_([A-Za-z0-9_-]{8,40})\s*$")
_PENDING_MAX = 200


class _DropIntakeLinkRecords(logging.Filter):
    """python-telegram-bot logs every Bot API call's parameters (``telegram.Bot`` / ``telegram.ext.ExtBot``)
    at DEBUG, so the ``web_app`` button would put the link's ``#intake=`` token in agent.log with
    ``logging.level: DEBUG``. Drop those records."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "intake=" not in record.getMessage()


for _name in ("telegram.Bot", "telegram.ext.ExtBot", "telegram._bot", "telegram.ext.Updater", "httpx"):
    _logger = logging.getLogger(_name)
    if not any(isinstance(f, _DropIntakeLinkRecords) for f in _logger.filters):
        _logger.addFilter(_DropIntakeLinkRecords())


@dataclass
class _PendingStart:
    request: Any
    user_id: str
    expires_at: float


def _t(key: str, **kwargs: Any) -> str:
    from plugins.platforms.telegram.adapter import t
    return t(key, **kwargs)


def _card_text(request) -> str:
    title = _t("platform.shared.secret_intake.title", env_name=request.env_name or "secret")
    parts = [f"<b>{html.escape(title)}</b>"]
    parts += [html.escape(p[:_TEXT_LIMIT]) for p in (request.purpose, request.hint) if p]
    parts.append(html.escape(_t("platform.shared.secret_intake.body")))
    return "\n".join(parts)


class TelegramSecretIntakeMixin:
    """``send_portal_secret_intake`` (the capability the gateway detects) and the ``/start`` handoff."""

    _bot: Any
    #: The ``surface`` Portal's link must carry here: Portal's Telegram Mini App.
    portal_secret_intake_surface = "telegram"

    def _secret_intake_starts(self) -> dict:
        starts = getattr(self, "_secret_intake_start_state", None)
        if starts is None:
            starts = self._secret_intake_start_state = {}
        return starts

    async def send_portal_secret_intake(self, chat_id: str, request: Any, *, user_id: str,
                                        finish: Callable[[dict], bool], timeout_s: float,
                                        metadata: Optional[dict] = None) -> SendResult:
        user_id = str(user_id)
        if str(chat_id) == user_id:  # the author's private chat: the Mini App button right here
            return await self._send_intake_web_app(chat_id, request, timeout_s, metadata=metadata)
        # A group (or anything else): never a web_app button or a link here. DM the author first.
        dm = await self._send_intake_web_app(user_id, request, timeout_s, metadata=None)
        if dm.success:
            await self._intake_group_notice(chat_id, metadata, _t("platform.shared.secret_intake.private_sent"))
            return dm
        username = self._current_bot_username()
        if not username:
            return SendResult(success=False, error="no private chat available for the secret request")
        correlation = secrets.token_urlsafe(12)
        starts = self._secret_intake_starts()
        starts[correlation] = _PendingStart(request=request, user_id=user_id, expires_at=time.monotonic() + timeout_s)
        while len(starts) > _PENDING_MAX:
            starts.pop(next(iter(starts)))
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup  # late: test doubles may lack them
        keyboard = InlineKeyboardMarkup([[InlineKeyboardButton(
            _t("platform.shared.secret_intake.private_button"), url=f"https://t.me/{username}?start={_START_PREFIX}{correlation}")]])
        text = f'<a href="tg://user?id={int(user_id)}">\u2063</a>' + html.escape(
            _t("platform.shared.secret_intake.private_start")) if user_id.isdigit() else html.escape(
            _t("platform.shared.secret_intake.private_start"))
        result = await self._send_intake_prompt(chat_id, text, keyboard, metadata)
        asyncio.get_running_loop().call_later(timeout_s, lambda: starts.pop(correlation, None))
        return result

    async def _send_intake_prompt(self, chat_id, text, keyboard, metadata, remember=None) -> SendResult:
        from plugins.platforms.telegram.adapter import ParseMode
        return await self._send_prompt("send_portal_secret_intake", str(chat_id), metadata,
                                       lambda: (text, keyboard, remember), parse_mode=ParseMode.HTML,
                                       thread_id=self._metadata_thread_id(metadata))

    async def _send_intake_web_app(self, chat_id, request, timeout_s: float, *, metadata) -> SendResult:
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup, WebAppInfo
        text = _card_text(request)
        keyboard = InlineKeyboardMarkup([[InlineKeyboardButton(
            _t("platform.shared.secret_intake.button"), web_app=WebAppInfo(url=request.url))]])
        sent: dict = {}
        result = await self._send_intake_prompt(chat_id, text, keyboard, metadata,
                                                remember=lambda msg: sent.update(message_id=msg.message_id))
        if result.success and sent:
            asyncio.get_running_loop().call_later(timeout_s, lambda: asyncio.ensure_future(
                self._close_intake_card(str(chat_id), sent["message_id"], text, request)))
        return result

    async def _intake_group_notice(self, chat_id, metadata, text: str) -> None:
        result = await self._send_intake_prompt(chat_id, html.escape(text), None, metadata)
        if not result.success:
            logger.debug("[%s] secret intake group notice failed", getattr(self, "name", "Telegram"))

    async def _close_intake_card(self, chat_id: str, message_id: Any, text: str, request) -> None:
        """When the link's lifetime ends: drop the button and say what Portal recorded."""
        outcome = await asyncio.to_thread(request.read_status) or {}
        if outcome.get("status") == "stored":
            notice = _t("platform.shared.secret_intake.stored", version=outcome.get("stored_version"))
        else:
            notice = _t("platform.shared.secret_intake.ended")
        try:
            from plugins.platforms.telegram.adapter import ParseMode
            await self._bot.edit_message_text(chat_id=int(chat_id), message_id=int(message_id),
                                              text=f"{text}\n\n{html.escape(notice)}", parse_mode=ParseMode.HTML)
        except Exception:  # health: allow BLE001 -- the card's outcome line is cosmetic; Portal already settled it
            logger.debug("[%s] secret intake card edit failed", getattr(self, "name", "Telegram"), exc_info=True)

    async def consume_secret_intake_start(self, msg) -> bool:
        """True when ``msg`` is a ``/start si_<id>`` handoff: answered here, never a turn."""
        match = _START_RE.match((getattr(msg, "text", "") or "").strip())
        if match is None:
            return False
        self._accept_update()
        chat_id = str(getattr(msg, "chat_id", "") or "")
        user_id = str(getattr(getattr(msg, "from_user", None), "id", "") or "")
        starts = self._secret_intake_starts()
        pending = starts.get(match.group(1))
        private = str(getattr(getattr(msg, "chat", None), "type", "")) == "private"
        if pending is None or time.monotonic() >= pending.expires_at:
            starts.pop(match.group(1), None)
            await self._intake_group_notice(chat_id, None, _t("platform.shared.secret_intake.ended"))
            return True
        if not private or user_id != pending.user_id:
            await self._intake_group_notice(chat_id, None, _t("platform.shared.secret_intake.not_author"))
            return True
        starts.pop(match.group(1), None)
        await self._send_intake_web_app(chat_id, pending.request, max(1.0, pending.expires_at - time.monotonic()),
                                        metadata=None)
        return True
