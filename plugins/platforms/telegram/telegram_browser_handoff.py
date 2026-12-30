"""Inline 3-state 'Computer — Action needed / Done' browser handoff card for Telegram.

State 1 (Action needed):
  Posts a clean card in chat explaining what the agent needs, an explicit security notice
  (signing in happens in the bot's browser and may trigger a new-device alert), and two buttons:
  - "Take over": native Telegram Mini App (``WebAppInfo``) button when ``webapp.public_url`` is
    HTTPS (opens the live browser + blind secret sheet right inside Telegram!), or a setup note
    when running HTTP-only on localhost.
  - "I'm done": inline callback button bound strictly to the turn author's ``user_id``.

State 2 (Live takeover):
  Happens inside the Telegram Mini App sheet served at ``/api/browser-handoff/{token}`` — anything
  typed goes directly over CDP and never enters Telegram chat history or model context.

State 3 (Done):
  As soon as the user taps "I'm done" (inside the Mini App OR on the Telegram card), the card
  edits in place to "Computer · Done" with an optional "Open computer" button (or clean summary)
  and wakes the waiting agent thread immediately so the turn continues on the authenticated page.
"""
from __future__ import annotations

import asyncio
import html
import logging
from dataclasses import dataclass
from typing import Any, Optional, TYPE_CHECKING

from browser.handoff import SECURITY_DISCLOSURE, HandoffSession, complete_handoff_with_snapshot
from gateway.platforms.base import SendResult

logger = logging.getLogger(__name__)

HANDOFF_DONE_PREFIX = "bh_done:"


@dataclass
class _TelegramHandoffCard:
    session: HandoffSession
    user_id: str
    chat_id: str
    message_id: str
    takeover_url: str
    is_https: bool
    loop: asyncio.AbstractEventLoop


def _build_action_needed_text(sess: HandoffSession, *, is_https: bool) -> str:
    s = sess.public_summary()
    site = html.escape(s["site"])
    reason = html.escape(s["reason"])
    disclosure = html.escape(SECURITY_DISCLOSURE)
    lines = [
        "🖥 <b>Computer — Action needed</b>",
        f"<b>Site:</b> <code>{site}</code>",
        "",
        reason,
        "",
        f"<i>{disclosure}</i>",
    ]
    if not is_https:
        # Never post a raw capability token into Telegram message history.
        lines.append("")
        lines.append(
            "<i>In-chat Mini App takeover requires an HTTPS <code>webapp.public_url</code> "
            "(e.g. Tailscale Serve). Open Hermes Desktop/Webapp to take over, then tap I'm done.</i>"
        )
    return "\n".join(lines)


def _build_done_text(sess: HandoffSession) -> str:
    s = sess.public_summary()
    site = html.escape(s["site"])
    status = s["status"]
    badge = "Done" if status == "completed" else status.title()
    extra = ""
    if s["fields_filled"]:
        extra = f"\n<i>Blindly filled: {html.escape(', '.join(s['fields_filled']))}</i>"
    return f"🖥 <b>Computer · {html.escape(badge)}</b>\n<b>Site:</b> <code>{site}</code>{extra}"


def _build_action_keyboard(handoff_id: str, *, takeover_url: str, is_https: bool) -> Any:
    import telegram as _tg

    row: list[Any] = []
    if is_https:
        row.append(_tg.InlineKeyboardButton("Take over", web_app=_tg.WebAppInfo(url=takeover_url)))  # ty: ignore[unresolved-attribute]
    row.append(_tg.InlineKeyboardButton("I'm done", callback_data=f"{HANDOFF_DONE_PREFIX}{handoff_id}"))  # ty: ignore[unresolved-attribute]
    return _tg.InlineKeyboardMarkup([row])  # ty: ignore[unresolved-attribute]


def _build_done_keyboard(*, takeover_url: str, is_https: bool) -> Any:
    if not is_https:
        return None
    import telegram as _tg

    return _tg.InlineKeyboardMarkup([[_tg.InlineKeyboardButton("Open computer", web_app=_tg.WebAppInfo(url=takeover_url))]])  # ty: ignore[unresolved-attribute]


class TelegramBrowserHandoffMixin:
    """Adds ``send_browser_handoff_prompt`` and ``handle_browser_handoff_callback`` to TelegramAdapter."""

    _bot: Any

    if TYPE_CHECKING:
        _metadata_thread_id: Any
        _send_prompt: Any

    def _handoff_cards(self) -> dict[str, _TelegramHandoffCard]:
        cards = getattr(self, "_browser_handoff_cards", None)
        if cards is None:
            cards = self._browser_handoff_cards = {}
        return cards

    async def send_browser_handoff_prompt(
        self,
        chat_id: str,
        *,
        handoff_session: HandoffSession,
        takeover_url: str,
        is_https: bool,
        user_id: str,
        timeout_s: float,
        metadata: Optional[dict] = None,
    ) -> SendResult:
        from telegram.constants import ParseMode

        # Fail closed in groups, supergroups, AND Telegram channels (where adapter sets both
        # chat_id and user_id to negative "-100..."): only positive 1:1 DM user IDs are allowed.
        try:
            chat_id_num = int(str(chat_id).strip())
            user_id_num = int(str(user_id).strip())
        except (ValueError, TypeError):
            chat_id_num, user_id_num = -1, -2
        if chat_id_num <= 0 or chat_id_num != user_id_num:
            return SendResult(
                success=False,
                error="Browser handoff Mini App cards are restricted to private direct messages.",
            )

        text = _build_action_needed_text(handoff_session, is_https=is_https)
        markup = _build_action_keyboard(handoff_session.handoff_id, takeover_url=takeover_url, is_https=is_https)
        pending: dict[str, str] = {}

        def build():
            def remember(msg):
                pending["message_id"] = str(msg.message_id)
                pending["chat_id"] = str(getattr(msg, "chat_id", chat_id))
            return text, markup, remember

        result = await self._send_prompt(
            "send_browser_handoff_prompt",
            chat_id,
            metadata,
            build,
            parse_mode=ParseMode.HTML,
            thread_id=self._metadata_thread_id(metadata),
        )
        if result.success and pending:
            loop = asyncio.get_running_loop()
            card = _TelegramHandoffCard(
                session=handoff_session,
                user_id=str(user_id),
                chat_id=pending["chat_id"],
                message_id=pending["message_id"],
                takeover_url=takeover_url,
                is_https=is_https,
                loop=loop,
            )
            self._handoff_cards()[handoff_session.handoff_id] = card
            handoff_session.add_settle_callback(
                lambda _s, cid=handoff_session.handoff_id: self._schedule_card_done_edit(cid)
            )
        return result

    def _schedule_card_done_edit(self, handoff_id: str) -> None:
        card = self._handoff_cards().pop(handoff_id, None)
        if card is None or card.loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self._mark_handoff_card_done(card), card.loop)
        except Exception:  # health: allow BLE001 -- loop teardown must not break handoff settle
            logger.debug("[%s] could not schedule handoff card edit", getattr(self, "name", "Telegram"), exc_info=True)

    async def _mark_handoff_card_done(self, card: _TelegramHandoffCard) -> None:
        from telegram.constants import ParseMode

        try:
            # Only attach the read-only "Open computer" button when completed with snapshot;
            # cancelled/expired sessions return 410 and must not leave a dead button on the card.
            done_markup = (
                _build_done_keyboard(takeover_url=card.takeover_url, is_https=card.is_https)
                if card.session.status == "completed"
                else None
            )
            await self._bot.edit_message_text(
                chat_id=int(card.chat_id),
                message_id=int(card.message_id),
                text=_build_done_text(card.session),
                parse_mode=ParseMode.HTML,
                reply_markup=done_markup,
            )
        except Exception:
            logger.debug("[%s] browser handoff card edit failed", getattr(self, "name", "Telegram"), exc_info=True)

    async def handle_browser_handoff_callback(self, query: Any) -> bool:
        """Handle inline ``bh_done:<handoff_id>`` button taps. Returns True if consumed."""
        data = str(getattr(query, "data", "") or "")
        if not data.startswith(HANDOFF_DONE_PREFIX):
            return False
        handoff_id = data[len(HANDOFF_DONE_PREFIX):]
        card = self._handoff_cards().get(handoff_id)
        tapper_id = str(getattr(getattr(query, "from_user", None), "id", "") or "")
        if card is None:
            await query.answer("This computer handoff has already ended.", show_alert=False)
            return True
        if card.user_id and tapper_id != card.user_id:
            await query.answer("Only the user who started this turn can finish the handoff.", show_alert=True)
            return True
        changed = await asyncio.to_thread(complete_handoff_with_snapshot, card.session, completed_by="telegram_card")
        await query.answer("Control returned to the agent." if changed else "Already finished.", show_alert=False)
        return True
