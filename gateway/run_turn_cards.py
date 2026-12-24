"""Chat cards on a messaging platform (Telegram, Slack, Discord, ...): the card's words and its link.

The link is the only way to answer here. A button or a reply in the chat proves nothing about who pressed it when
the agent holds the bot's token, so the person answers on the page behind the link, and the tool that opened the card
reads the outcome there. A message they send instead closes the card (:func:`dismiss_cards`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from gateway.bot_peer_notices import automatic_notices_allowed
from gateway.platforms.card_links import CardLinksMixin
from tools.cards.model import SETTLED_STATES, CardView
from tools.cards.text import chat_text

if TYPE_CHECKING:
    from gateway.platforms.base import BasePlatformAdapter

logger = logging.getLogger(__name__)

_open: dict[str, Callable[[], None]] = {}
# session key -> the adapter and chat whose typing its card holds back. Threads of one chat share that pause.
_holding: dict[str, tuple[BasePlatformAdapter, str]] = {}


def dismiss_cards(session_key: str) -> None:
    if (dismiss := _open.pop(session_key, None)) is not None:
        dismiss()


class MessagingCards:
    def draws(self, card_type):
        return card_type != "connect"

    def __init__(self, turn):
        self._turn = turn
        self._session_key = str(turn._ctx.session_key or "")
        self._sent: set[str] = set()

    def ask(self, request, on_answer):
        _open[self._session_key] = lambda: on_answer({"rev": request["rev"], "action": None})
        # Asked again at a later revision, the message already in the chat still carries the same link.
        if request["card_id"] not in self._sent:
            self._sent.add(request["card_id"])
            self._send(CardView.model_validate(request["view"]), lambda: on_answer(None))
        return lambda reason: _open.pop(self._session_key, None)

    def send(self, event, payload):
        if payload["state"] not in SETTLED_STATES:
            return
        held = _holding.pop(self._session_key, None)
        self._turn.resume_after_prompt()
        if held is not None and held in _holding.values():
            adapter, chat_id = held
            adapter.pause_typing_for_chat(chat_id)  # another thread's card still waits here

    def _send(self, view: CardView, undelivered: Callable[[], None]) -> None:
        context, text = self._turn._ctx, chat_text(view)
        if view.link is None or text is None:
            undelivered()
            return
        _holding[self._session_key] = (context._status_adapter, context._status_chat_id)
        self._turn.make_way_for_prompt("Card")
        # Telegram's "important" mode pushes only prompts marked this way.
        metadata: dict[str, Any] = {**(context._status_thread_metadata or {}), "is_approval_prompt": True}
        sent = self._turn._schedule(
            context._status_adapter.send_card_link(context._status_chat_id, text, label=view.link.label, url=view.link.url,
                                                   metadata=metadata),
            "Card message failed to schedule")
        if sent is None:
            undelivered()
            return

        def settle(future) -> None:
            if future.cancelled() or future.exception() is not None or not future.result().success:
                logger.warning("A card message could not be sent; the tool that opened it is told so")
                undelivered()

        sent.add_done_callback(settle)


def messaging_card_channel(turn) -> MessagingCards | None:
    """None where no person would see the card: the tool then gives the agent the link for its reply."""
    adapter = turn._ctx._status_adapter
    # A plugin may register an adapter that is not built on BasePlatformAdapter.
    reached = isinstance(adapter, CardLinksMixin) and adapter.reaches_person and automatic_notices_allowed(turn._ctx.source)
    return MessagingCards(turn) if reached else None
