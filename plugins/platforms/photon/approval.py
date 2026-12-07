"""Tapback exec approvals for the Photon adapter: 👍 approves once, 👎 denies.

iMessage has no buttons, so the prompt is plain text. A tapback on it resolves the pending
approval through the same gate and authority checks as the button surfaces.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from agent.i18n import t
from gateway.approval_actor import approval_is_list_only, approval_refusal, refusal_text
from gateway.platforms.base import BasePlatformAdapter, ExecApprovalPrompt, SendResult
from gateway.platforms.helpers import bounded_put

logger = logging.getLogger(__name__)

_TAPBACK_CHOICES = {"\U0001f44d": "once", "\U0001f44e": "deny"}
_VARIATION_SELECTOR = "\ufe0f"
_SKIN_TONES = {chr(cp) for cp in range(0x1F3FB, 0x1F400)}
_TYPED_CHOICE_ORDER = ("once", "session", "always", "deny")
_APPROVAL_PROMPTS_MAX = 200


@dataclass
class _ApprovalPrompt:
    """A sent approval prompt awaiting a tapback."""
    session_key: str
    chat_id: str
    request_id: Optional[str]
    offered: tuple[str, ...]
    expires_at: float
    resolved: bool = False


def tapback_choice(emoji: Any) -> Optional[str]:
    """Approval choice for a tapback emoji (variation selectors and skin tones ignored), else None."""
    cleaned = "".join(ch for ch in str(emoji or "") if ch != _VARIATION_SELECTOR and ch not in _SKIN_TONES)
    return _TAPBACK_CHOICES.get(cleaned)


def typed_instructions(choices: list[str], prefix: str) -> str:
    """The typed ``/approve`` / ``/deny`` sentence for the offered ``choices``, in the shared wording."""
    parts = [t(f"gateway.exec_approval.text_choice_{c}", prefix=prefix) for c in _TYPED_CHOICE_ORDER if c in choices]
    if len(parts) == 1:
        return f"{parts[0]}."
    joined = t("gateway.exec_approval.text_choice_joiner").join(parts[:-1])
    return (joined + t("gateway.exec_approval.text_choice_last", choice=parts[-1])).strip()


def approval_legend(choices: list[str], prefix: str) -> str:
    """Typed instructions plus the tapback hint. Deny-only prompts never say how to approve."""
    tap_key = "tap_legend" if "once" in choices else "tap_legend_deny_only"
    return f"{typed_instructions(choices, prefix)}\n{t(f'platform.photon.approval.{tap_key}')}"


class PhotonApprovalBase(BasePlatformAdapter):
    """Adapter layer that registers sent approval prompts and resolves them from inbound tapbacks."""

    reports_partial_delivery = False  # send() cuts text past MAX_MESSAGE_LENGTH without saying so

    if TYPE_CHECKING:
        @classmethod
        def _normalize_chat_key(cls, chat_id: str) -> str: ...

    def _init_approval_state(self) -> None:
        """Create the prompt registries; called from the adapter's ``__init__``."""
        self._approval_prompts: dict[str, _ApprovalPrompt] = {}
        self._approval_prompt_by_session: dict[str, str] = {}

    async def _send_exec_approval_prompt(self, prompt: ExecApprovalPrompt) -> SendResult:
        """Send the approval as text with typed and tapback instructions, and register it by message id."""
        choices = prompt.choices
        legend = approval_legend(choices, getattr(self, "typed_command_prefix", "/"))
        result = await self.send(prompt.chat_id, f"{prompt.text}\n\n{legend}", metadata=prompt.metadata)
        if result.success and result.message_id:
            self._register_approval_prompt(result.message_id, _ApprovalPrompt(
                session_key=prompt.session_key, chat_id=prompt.chat_id, request_id=prompt.request_id,
                offered=tuple(choices), expires_at=self._approval_expiry()))
        return result

    @staticmethod
    def _approval_expiry() -> float:
        """Monotonic deadline for a prompt sent now, from ``approvals.timeout``."""
        from gateway.platforms.base_exec_approval import approval_timeout_seconds
        return time.monotonic() + max(approval_timeout_seconds(), 0)

    def _register_approval_prompt(self, message_id: str, prompt: _ApprovalPrompt) -> None:
        """Index by message id; a session keeps one live prompt, so its previous entry is dropped."""
        previous = self._approval_prompt_by_session.get(prompt.session_key)
        if previous:
            self._approval_prompts.pop(previous, None)
        self._approval_prompt_by_session[prompt.session_key] = message_id
        bounded_put(self._approval_prompts, message_id, prompt, _APPROVAL_PROMPTS_MAX)

    def _settle_approval_prompt(self, message_id: str, prompt: _ApprovalPrompt) -> None:
        """Mark done but keep the entry, so a later tapback change on it never wakes the agent."""
        prompt.resolved = True
        if self._approval_prompt_by_session.get(prompt.session_key) == message_id:
            del self._approval_prompt_by_session[prompt.session_key]

    async def _handle_approval_tapback(
            self, chat_id: str, chat_type: str, target_id: Optional[str], emoji: Any, sender_id: str) -> bool:
        """Resolve a pending approval from a tapback. True when the tapback targeted an approval
        prompt (consumed, resolved or not); False leaves it to the normal tapback routing."""
        prompt = self._approval_prompts.get(target_id) if target_id else None
        if target_id is None or prompt is None:
            return False
        if prompt.resolved or self._normalize_chat_key(chat_id) != self._normalize_chat_key(prompt.chat_id):
            return True
        if self._is_sender_authorized(sender_id, chat_type, chat_id) is not True:
            logger.info("[photon] ignoring approval tapback from unauthorized sender")
            return True
        if time.monotonic() > prompt.expires_at:
            await self._expire_approval_prompt(target_id, prompt)
            return True
        choice = tapback_choice(emoji)
        if choice is None:
            return True
        if choice not in prompt.offered:
            await self._send_approval_feedback(prompt.chat_id, t("platform.photon.approval.deny_only"))
            return True
        await self._resolve_approval_tapback(target_id, prompt, choice, sender_id)
        return True

    async def _resolve_approval_tapback(
            self, message_id: str, prompt: _ApprovalPrompt, choice: str, sender_id: str) -> None:
        """Run the authority check, then resolve the prompt's own request with the tapped choice."""
        refusal = approval_refusal(prompt.session_key, sender_id, extra=self.config.extra,
                                   request_id=prompt.request_id, choice=choice)
        if refusal:
            # Peer-bot chats stay silent: feedback there can become another bot's input.
            if not approval_is_list_only(prompt.session_key, prompt.request_id):
                await self._send_approval_feedback(prompt.chat_id, refusal_text(refusal))
            return
        try:
            from approval.gate import resolve_gateway_approval_card
            count = resolve_gateway_approval_card(
                prompt.session_key, choice, prompt.request_id, actor_id=sender_id, extra=self.config.extra)
        except Exception:
            logger.exception("[photon] failed to resolve gateway approval from tapback")
            return
        if count:
            self._settle_approval_prompt(message_id, prompt)
            logger.info("[photon] tapback resolved %d approval(s) for session %s (choice=%s)",
                        count, prompt.session_key, choice)
        else:
            await self._expire_approval_prompt(message_id, prompt)

    async def _expire_approval_prompt(self, message_id: str, prompt: _ApprovalPrompt) -> None:
        """Settle a prompt whose request is gone and tell the chat it expired."""
        self._settle_approval_prompt(message_id, prompt)
        await self._send_approval_feedback(prompt.chat_id, t("platform.photon.approval.expired"))

    async def _send_approval_feedback(self, chat_id: str, text: str) -> None:
        """Best-effort short reply about a tapback; a failed send is only logged."""
        result = await self.send(chat_id, text)
        if not result.success:
            logger.debug("[photon] approval tapback feedback failed: %s", result.error)
