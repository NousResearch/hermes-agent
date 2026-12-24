"""Chat cards on a messaging platform (Telegram, Slack, Discord, ...): the card's words and its link.

The link is the only way to answer here. A button or a reply in the chat proves nothing about who pressed it when
the agent holds the bot's token, so the person answers on the page behind the link, and the tool that opened the card
reads the outcome there. A message they send instead closes the card (:func:`dismiss_cards`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from tools.cards.model import CardView
from tools.cards.text import card_text

logger = logging.getLogger(__name__)

# session key -> closes that chat's open card. A turn runs one card at a time.
_open: dict[str, Callable[[], None]] = {}


def dismiss_cards(session_key: str) -> None:
    """The person sent a message instead of answering: free the tool that waits, granting nothing."""
    if (dismiss := _open.pop(session_key, None)) is not None:
        dismiss()


class MessagingCards:
    """``tools.cards.run.CardChannel`` for the chat a turn answers in."""

    def __init__(self, turn):
        self._turn = turn
        self._session_key = str(turn._ctx.session_key or "")
        self._sent: set[str] = set()

    def ask(self, request, on_answer):
        _open[self._session_key] = lambda: on_answer({"rev": request["rev"], "action": None})
        # Asked again at a later revision, the message already in the chat still carries the same link.
        if request["card_id"] not in self._sent:
            self._sent.add(request["card_id"])
            self._send(card_text(CardView.model_validate(request["view"])), lambda: on_answer(None))
        return lambda reason: _open.pop(self._session_key, None)

    def publish(self, update):
        """The agent's own reply says how it ended."""

    def _send(self, text: str | None, undelivered: Callable[[], None]) -> None:
        context = self._turn._ctx
        if text is None:
            undelivered()
            return
        # Telegram's "important" mode pushes only prompts marked this way.
        metadata: dict[str, Any] = {**(context._status_thread_metadata or {}), "is_approval_prompt": True}
        sent = self._turn._schedule(
            context._status_adapter.send(chat_id=context._status_chat_id, content=text, metadata=metadata),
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
    return MessagingCards(turn) if turn._ctx._status_adapter else None
