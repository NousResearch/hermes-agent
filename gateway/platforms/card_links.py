from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from gateway.platforms.base import SendResult


class CardLinksMixin:
    # A person reads what ``send()`` delivers in the middle of a turn and can act on it. False where another program is
    # on the line, or where only the final reply arrives: a card's link then goes into the agent's answer.
    reaches_person: bool = True

    def hold_typing(self, chat_id: str, holder: str) -> None:
        """Show no typing in the chat until *holder* lets go. Slack locks its reply box while an agent types. Kept apart
        from ``pause_typing_for_chat``, whose one pause every question and turn of the chat clears."""
        holders = getattr(self, "_typing_holders", None)
        if holders is None:
            holders = {}
            self._typing_holders = holders
        holders[holder] = chat_id

    def release_typing(self, holder: str) -> None:
        if holders := getattr(self, "_typing_holders", None):
            holders.pop(holder, None)

    def typing_held(self, chat_id: str) -> bool:
        holders = getattr(self, "_typing_holders", None)
        return bool(holders) and chat_id in holders.values()

    async def send_card_link(self, chat_id: str, text: str, *, label: str, url: str,
                             metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """Send ``text`` with a button that opens ``url``, or with the address written out where the platform has no
        button or refused it. After a timeout nothing more is sent: both could arrive."""
        sent = await self._send_card_link_button(chat_id, text, label, url, metadata)
        if sent is not None and sent.error_kind != "bad_format":
            return sent
        return await self.send(chat_id=chat_id, content=f"{text}\n\n{label}: {url}", metadata=metadata)  # ty: ignore[unresolved-attribute]  # BasePlatformAdapter

    async def _send_card_link_button(self, chat_id: str, text: str, label: str, url: str,
                                     metadata: Optional[dict[str, Any]]) -> Optional[SendResult]:
        return None
