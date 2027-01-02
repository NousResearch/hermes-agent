"""Tell the chat when an exec-approval prompt times out (messaging platforms).

``approval.gateway_wait._await_gateway_decision`` calls ``entry.settle(reason)`` once the
wait ends. Only the TUI registered such a hook, so on Telegram / Slack / WhatsApp a card whose
timer ran out kept live buttons and the user never learned the command did NOT run. The turn
runner registers the hook here right after the prompt was delivered.

A card answered anywhere but on its own buttons (a typed ``/approve``, Desktop) or withdrawn by a stop
had the same fault; ``watch_card`` retires it.

Best-effort by design: a failed notice is logged at debug — the approval already resolved as
"no", and nothing here may block the agent thread.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Callable, Optional

from agent.async_utils import safe_schedule_threadsafe
from agent.i18n import t
from gateway.platforms.base import fit_prefix
from gateway.platforms.base_exec_approval import (
    WATCHED_REQUESTS, ExecApprovalPrompt, approval_expired_text, approval_kind_of, approval_timeout_seconds, is_prose_kind, ea_default_reason_text, ea_reason_label_text, ea_t,
    format_approval_timed_out_notice, with_approval_kind)

logger = logging.getLogger(__name__)

_CARD_EDIT_RETRY_DELAYS_S = (5.0, 30.0)  # a busy chat's flood limit outlasts one attempt


def watch_card(adapter, prompt: ExecApprovalPrompt, chat_id: str, message_id: Optional[str],
               live: Callable[[], bool], *, on_retire: Optional[Callable[[], None]] = None) -> None:
    """Retire a delivered button card once its request ends without a tap. ``live`` is false once a tap has the
    card: that tap draws the outcome. Runs on the adapter's loop. A timeout is left to
    ``register_timeout_notice``, which names the window that passed."""
    from approval.gate import observe_gateway_settle

    request_id, loop = prompt.request_id, asyncio.get_running_loop()
    if prompt.pending is None or not request_id or not message_id:
        return

    async def retire(reason: str) -> None:
        if reason != "timeout":
            notice = approval_expired_text(
                "approval.summary.cancelled", request_id=request_id, noun=t("approval.noun.command"))
            flagged = "" if is_prose_kind() else prompt.description
            for delay in (0, *_CARD_EDIT_RETRY_DELAYS_S):
                await asyncio.sleep(delay)
                if not live() or await _edit_card(
                        adapter, chat_id, message_id, notice, prompt.command, flagged, metadata=prompt.metadata):
                    break
            else:
                return  # the buttons are still there: a later tap draws the outcome
        WATCHED_REQUESTS.pop(request_id, None)
        if on_retire is not None:
            on_retire()

    def settled(reason: str) -> None:
        safe_schedule_threadsafe(with_approval_kind(prompt.kind, retire(reason)), loop, logger=logger)

    WATCHED_REQUESTS[request_id] = prompt.pending
    if not observe_gateway_settle(prompt.session_key, request_id, settled):
        settled("resolved")  # it ended while the card was being sent


def register_timeout_notice(
    runner, approval_data: dict, *, command: str, card_message_id: Optional[str], card_future=None) -> None:
    """Arm a settle hook that posts the timed-out notice for ``approval_data['request_id']``.

    ``runner`` is the ``TurnRunner`` (for ``_ctx`` and ``_schedule``); ``card_message_id`` is the
    delivered BUTTON card's id when the adapter returned one, so the card itself is edited in place
    (which also drops its buttons). The plain-text prompt passes ``None``: it has no buttons to
    drop and rewriting it would erase the record of what was asked. ``command`` is the
    already-redacted command shown to the user. The notice is skipped when the run is no longer
    current (``ctx._run_still_current``).
    """
    from approval.gate import register_gateway_settle

    request_id = approval_data.get("request_id")
    session_key = runner._ctx.session_key or ""
    if not request_id or not session_key:
        return
    timeout_s, armed = approval_data.get("timeout_s"), time.monotonic()
    # An MCP form expires with its tool call, which can be before approvals.timeout: that window never passed.
    full_wait_s = timeout_s or 0
    if timeout_s is None:
        timeout_s = approval_timeout_seconds()
    kind = approval_kind_of(approval_data)
    # A schedule card's body already is the description: repeating it as "why it was flagged" says nothing.
    flagged = "" if is_prose_kind(kind) else approval_data.get("description") or ea_default_reason_text()

    def settle(reason: str) -> None:
        if reason != "timeout":
            return  # answered / interrupted / notify_failed already produced their own feedback
        # Same guard as every other late notice in TurnRunner: after /stop, /new or a restart the
        # turn is over and this chat belongs to a newer run — do not edit or post into it.
        still_current = getattr(runner._ctx, "_run_still_current", None)
        if callable(still_current) and not still_current():
            return
        early = time.monotonic() - armed < full_wait_s
        message_id = card_message_id
        if card_future is not None:
            # A late ACK lets us close the actual card. Never block settlement or resend the prompt.
            try:
                receipt = card_future.result(timeout=0)
                if getattr(receipt, "success", False):
                    message_id = getattr(receipt, "message_id", None)
            except Exception:
                logger.debug("Approval receipt unavailable at expiry", exc_info=True)
        runner._schedule(
            with_approval_kind(kind, _post_timeout_notice(
                runner._ctx, command, message_id, timeout_s, flagged, early=early)),
            "Approval timeout notice scheduling error")

    register_gateway_settle(session_key, request_id, settle)


async def _post_timeout_notice(
        ctx, command: str, card_message_id: Optional[str], timeout_s: int, reason: str = "",
        early: bool = False) -> None:
    from gateway.run import _interim_metadata

    from gateway.bot_peer_notices import automatic_notices_allowed

    adapter = ctx._status_adapter
    if not automatic_notices_allowed(getattr(ctx, "source", None)):
        return
    notice = t("gateway.approval_expired") if early else format_approval_timed_out_notice(timeout_s)
    metadata = _interim_metadata(ctx._status_thread_metadata)
    try:
        # Plain markdown, not the card's platform markup: ``edit_message`` re-formats it itself.
        if card_message_id and await _edit_card(adapter, ctx._status_chat_id, card_message_id, notice, command, reason):
            return
        await adapter.send(ctx._status_chat_id, notice, metadata=metadata)
    except Exception:
        logger.debug("Approval timeout notice failed", exc_info=True)


def _timed_out_card_body(adapter, chat_id: str, notice: str, command: str, reason: str = "") -> str:
    """The notice plus the reason and command, which are now the card's only record of the request. It must fit one
    message in the platform's own units (Telegram counts UTF-16), or the edit is truncated in
    place behind a dangling "(1/N)" and keeps streaming-preview state. A run of backticks in the
    command would close the card's fence and let the platform's formatter rewrite, and grow,
    the rest, so it is split with zero-width spaces (which also ride along in a copy)."""
    command, reason = (re.sub(r"`{3,}", lambda run: "\u200b".join(run.group()), s) for s in (command, reason))
    measure, suffix = adapter.message_len_fn_for_chat(chat_id), "..."
    if reason:  # capped like the card's own reason, so the command keeps most of the budget
        notice = f"{notice}\n{ea_reason_label_text()}: {fit_prefix(reason, 500, measure, suffix)}"
    frame = measure(ea_t("gateway.exec_approval.timed_out_card_body", notice=notice, command=""))
    budget = adapter.max_message_length_for_chat(chat_id) - frame - measure(suffix)
    return ea_t("gateway.exec_approval.timed_out_card_body", notice=notice,
             command=fit_prefix(command, max(0, budget), measure, suffix))


async def _edit_card(adapter, chat_id: str, message_id: str, notice: str, command: str, reason: str = "",
                     metadata: Optional[dict[str, Any]] = None) -> bool:
    """Edit the card in place to the timed-out body; False sends the notice as a new message.
    Platforms whose edit replaces the markup drop the buttons here; Discord's edit keeps them,
    and its card's settle observer removes them."""
    edit: Optional[Callable[..., Any]] = getattr(adapter, "edit_message", None)
    if edit is None:
        return False
    try:
        # No later preview will replace a timeout that the adapter drops for pacing.
        body = _timed_out_card_body(adapter, chat_id, notice, command, reason)
        # The workspace the card was sent from (Slack); not every adapter's edit takes it.
        routed = {"metadata": metadata} if metadata else {}
        result = await edit(chat_id, message_id, body, finalize=True, **routed)
    except Exception:
        logger.debug("Approval card edit failed; sending the notice as a new message", exc_info=True)
        return False
    raw = getattr(result, "raw_response", None)
    return bool(getattr(result, "success", False)) and not (isinstance(raw, dict) and raw.get("skipped"))
