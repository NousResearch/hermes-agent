"""Bind SDK button presses to the card this connection actually delivered."""

from __future__ import annotations

import json
from threading import Event
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from approval import clarify_gateway
from gateway.platform_adapter import ApprovalCard, CardResponse, ClarifyCard, Outbound

if TYPE_CHECKING:
    from gateway.platforms.plugin import PluginAdapter


class CardReplies:
    """One connection. Waiter events are unique and weakly held, so timeouts need no sweeper."""

    def __init__(self) -> None:
        self._sent: WeakKeyDictionary[Event, tuple[str, str | None, ApprovalCard | ClarifyCard]] = WeakKeyDictionary()

    @staticmethod
    def target(card: ApprovalCard | ClarifyCard) -> Event | None:
        from approval.gate import pending_card_target

        if isinstance(card, ApprovalCard) and card.request_id:
            target = pending_card_target(card.session_key, card.request_id)
            return target[0] if target else None
        if isinstance(card, ClarifyCard):
            pending = clarify_gateway.get_pending(card.clarify_id)
            if (pending and pending.session_key == card.session_key and pending.multi_select == card.multi_select
                    and tuple(pending.choices or ()) == card.choices):
                return pending.event
        return None

    def remember(self, event: Event, message: Outbound) -> None:
        if isinstance(message.payload, (ApprovalCard, ClarifyCard)):
            self._sent[event] = message.chat_id, message.thread_id, message.payload

    def answer(self, adapter: PluginAdapter, tap: CardResponse) -> bool:
        from approval.gate import pending_card_target, resolve_gateway_approval_card

        if not isinstance(tap, CardResponse) or not all(
            isinstance(value, str) and value.strip() for value in (tap.user_id, tap.chat_id, tap.session_key, tap.prompt_id)
        ):
            return False
        question = None
        if tap.kind == "approval":
            target = pending_card_target(tap.session_key, tap.prompt_id)
            if not target:
                return False
            event, scope = target
        elif tap.kind == "clarify":
            question = clarify_gateway.get_pending(tap.prompt_id)
            if not question or question.session_key != tap.session_key:
                return False
            event, scope = question.event, (question.authority or {}).get("chat_type")
        else:
            return False
        sent = self._sent.get(event)
        if not sent or sent[:2] != (tap.chat_id, tap.thread_id) or scope not in ("dm", "group", "channel", "forum"):
            return False
        card = sent[2]
        if not adapter._admits(tap.user_id, scope, tap.chat_id):
            return False
        source = adapter.build_source(tap.chat_id, chat_type=scope, user_id=tap.user_id, thread_id=tap.thread_id)
        identity = adapter._canonicalize(source)
        if source.is_bot or source.profile_route_rejected:
            return False
        if adapter.gateway_runner is not None and (
            identity is None or not tap.session_key.startswith(identity.namespace + ":")
        ):
            return False
        if adapter._is_sender_authorized(tap.user_id, scope, tap.chat_id, thread_id=tap.thread_id) is not True:
            return False
        if isinstance(card, ClarifyCard) and question is not None:
            return _answer_question(adapter, tap, card, question)
        if (not isinstance(card, ApprovalCard) or not isinstance(tap.choice, str) or tap.selection
                or tap.choice not in {row[1] for row in card.actions}):
            return False
        return resolve_gateway_approval_card(tap.session_key, tap.choice, tap.prompt_id, actor_id=tap.user_id,
                                             extra=adapter.config.extra, expected_event=event) == 1


def _answer_question(adapter: PluginAdapter, tap: CardResponse, card: ClarifyCard,
                     question: clarify_gateway._ClarifyEntry) -> bool:
    from gateway.approval_actor import clarify_refusal

    indices = tap.selection
    if (tap.choice is not None or not isinstance(indices, tuple) or not indices
            or (not card.multi_select and len(indices) != 1)
            or any(type(i) is not int or not 0 <= i < len(card.choices) for i in indices)
            or len(set(indices)) != len(indices)):
        return False
    if clarify_refusal(card.clarify_id, tap.user_id, extra=adapter.config.extra) is not None:
        return False
    selected = [card.choices[i] for i in indices]
    answer = json.dumps(selected, ensure_ascii=False) if card.multi_select else selected[0]
    return clarify_gateway.resolve_gateway_clarify(card.clarify_id, answer, expected=question)
