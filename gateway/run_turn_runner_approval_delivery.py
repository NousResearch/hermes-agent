"""Exec-approval prompt delivery helpers for ``TurnRunner._approval_notify_sync``.

The combined approval description carries an optional, unverified model annotation
(purpose/effect/risk, one code-fenced block: ``approval.model_context._build_enhanced_description_with_context``)
composed for uncapped surfaces. A chat prompt re-fits that annotation to the adapter's own budget at
send time, or leaves it out where none is declared; the scanner text is never shortened here. The
budget is the ``BasePlatformAdapter`` class attribute ``_EA_CARD_CAP`` (default 0): the finished card
text's cap as the adapter delivers it (rejected or cut past it), in ``message_len_fn`` units; the card
template already sizes the command preview from it (``base_exec_approval.render_exec_approval``).

* A card carries the annotation within that cap, as its own section after the reason and its policy
  line, outside the reason's own budget (``card_prompt``). 0 = no cap established here, e.g. the relay, whose
  connector renders the card natively under a per-platform cap the contract does not negotiate, or
  Matrix and Teams, which budget only the preview: the card renders as without it.
* A text prompt carries it only on an adapter that declares that cap and renders fenced code
  (``supports_code_blocks``): Discord, Telegram, Slack and WhatsApp Cloud, whose ``send()`` splits
  only above the cap and whose renderer keeps the block as literal code. And only when the whole
  prompt, as ``format_message`` renders it, is within the cap, so it is one message. Elsewhere (and
  when it does not fit) the prompt goes out as without it: ``send()`` may split it, or show the
  block's text with its markup interpreted.

The annotation never changes what else a prompt shows or offers: a card keeps the plain card's
command preview, fence and cut notice (so its Deny-only decision is the plain card's), and a text
prompt keeps the plain prompt's layout and choices.

``gateway.run`` internals are imported lazily (import cycle), so ``patch("gateway.run.X")`` keeps
intercepting them at call time.
"""

from __future__ import annotations

import logging
from typing import Optional

from approval.model_context import _build_enhanced_description_with_context
from gateway.platforms.base import BasePlatformAdapter

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


class ApprovalDeliveryError(RuntimeError):
    """No actionable approval prompt reached the user; fail the pending request."""


def _fit_approval_description(adapter, desc: str, approval_data: dict, session_key: str, fits_for) -> Optional[str]:
    """Fit the unverified model annotation in ``desc`` to one approval prompt.

    ``desc`` was composed for uncapped surfaces. ``fits_for()`` returns ``fits(candidate, plain)``,
    which tells whether the prompt shows ``candidate`` whole within the prompt's budget and shows
    everything it shows for the scanner-only ``plain``, or None when that budget is not established
    for this adapter and chat; the annotation is then left out and the prompt renders exactly as it
    would without it. Otherwise the annotation is shortened inside its fence, or left out, until it
    fits. The scanner text comes from the queued request, which never carries the
    annotation, and is never shortened here. None when the request is no longer queued (answered or
    withdrawn since): there is nothing left to approve.
    """
    from gateway.run import _redact_approval_command
    from approval.gate import list_gateway_approvals

    explanation = approval_data.get("explanation")
    if not explanation or not isinstance(adapter, BasePlatformAdapter):
        return desc
    pending = next((a for a in list_gateway_approvals(session_key)
                    if a.get("request_id") == approval_data.get("request_id")), None)
    if pending is None:
        return None
    scanner = pending.get("description")
    if not scanner or not str(scanner).strip():
        return desc
    scanner = _redact_approval_command(scanner)
    fits = fits_for()
    if fits is None:
        return scanner
    if fits(desc, scanner):
        return desc
    best, lo, hi = scanner, 0, len(desc)
    while lo <= hi:  # longest annotation budget that still fits
        mid = (lo + hi) // 2
        candidate = _redact_approval_command(_build_enhanced_description_with_context(scanner, explanation, mid))
        if fits(candidate, scanner):
            best, lo = candidate, mid + 1
        else:
            hi = mid - 1
    return best


def _card_fits(adapter, command: str, smart_denied: bool, audience: str = "", why: str = ""):
    """``fits`` for ``adapter``'s approval card, or None when it declares no ``_EA_CARD_CAP``. The card
    renders the context as its own section after the reason (``render_exec_approval(context=)``), outside
    the reason's budget (``_EA_REASON_BUDGET``), and sizes the command preview from what both leave
    (``card_layout``). The reason is the plain card's: the scanner text with the policy line
    ``card_reason_with_why`` adds exactly when the plain card carries it. A candidate fits when, on
    both cards ``send_exec_approval`` may send (full command above, or Deny only), that reason is
    uncut, its preview, fence and cut notice are the plain card's, and the whole text is within the
    cap. ``audience`` is the who-may-answer line the card is sent with
    (``approval_actor.request_audience_line``), measured as it is sent."""
    from approval.model_context import split_context_block
    from gateway.platforms.base_exec_approval import card_layout, card_reason_with_why, render_exec_approval
    cap = adapter._EA_CARD_CAP
    if not cap or cap <= 0:
        return None

    def fits(candidate: str, plain: str) -> bool:
        head, context = split_context_block(candidate)
        reason = card_reason_with_why(adapter, command, plain, why, smart_denied, audience)
        for shown_above in (True, False):
            layout = card_layout(adapter, command, reason, smart_denied, shown_above, audience, context)
            if head != plain or layout[0] != reason or layout != card_layout(
                    adapter, command, reason, smart_denied, shown_above, audience):
                return False
            card = render_exec_approval(adapter, command, reason, smart_denied, shown_above, audience, context)[0]
            if adapter.message_len_fn(card) > cap:
                return False
        return True
    return fits


def card_prompt(adapter, desc: str, approval_data: dict, session_key: str, command: str, smart_denied: bool,
                audience: str = "", why: str = "") -> Optional[tuple[str, dict]]:
    """``(description, extra send_exec_approval kwargs)`` for the card: the reason with the policy line
    where the plain card has it (``card_reason_with_why``) and, on a card with a declared cap, the fitted
    context as its own ``context`` section. None when the request is no longer queued."""
    from approval.model_context import split_context_block
    from gateway.platforms.base_exec_approval import card_reason_with_why
    fitted = _fit_approval_description(adapter, desc, approval_data, session_key,
                                       lambda: _card_fits(adapter, command, smart_denied, audience, why))
    if fitted is None:
        return None
    capped = isinstance(adapter, BasePlatformAdapter) and adapter._EA_CARD_CAP > 0
    reason, context = split_context_block(fitted) if capped else (fitted, "")
    return (card_reason_with_why(adapter, command, reason, why, smart_denied, audience),
            {"context": context} if context else {})


def _text_fits(adapter, chat_id: str, render):
    """``fits`` for the text prompt ``render(description) -> (text, layout, why shown)`` (``text_prompt``),
    or None (left out) unless the adapter renders fenced code (``supports_code_blocks``) and declares
    ``_EA_CARD_CAP``. A candidate fits when the prompt has the plain prompt's whole layout with every
    choice (``"split"``: a Deny-only prompt would shorten its command for it) and its policy (``why``)
    line exactly when the plain prompt has it, and, as ``format_message`` renders it for ``send()`` to
    chunk, is within that cap in the chat's units: one message, the annotation inside its fence."""
    cap = getattr(adapter, "_EA_CARD_CAP", 0)
    if not getattr(adapter, "supports_code_blocks", False) or not cap or cap <= 0:
        return None
    measure = adapter.message_len_fn_for_chat(chat_id)

    def fits(candidate: str, plain: str) -> bool:
        (text, layout, why_shown), (_, base_layout, base_why_shown) = render(candidate), render(plain)
        return (layout == base_layout == "split" and why_shown == base_why_shown
                and measure(adapter.format_message(text)) <= cap)
    return fits


def _timeout_notice_data(approval_data: dict, session_key: str) -> dict:
    """``approval_data`` as the expiry notice shows it. The timed-out card keeps why the command was
    flagged (``register_timeout_notice`` reads ``description``), which is the queued request's scanner
    text. The optional annotation is context for the live prompt only: cut to the notice's reason
    budget it could lose its closing delimiter, and a prompt that left it out would show it only
    after expiry. Not queued any more: no notice can be armed; the annotation is dropped all the same."""
    if not approval_data.get("explanation"):
        return approval_data
    from gateway.run import _redact_approval_command
    from approval.gate import list_gateway_approvals

    pending = next((a for a in list_gateway_approvals(session_key)
                    if a.get("request_id") == approval_data.get("request_id")), None)
    scanner = pending.get("description") if pending else None
    return {**approval_data,
            "description": _redact_approval_command(scanner) if scanner and str(scanner).strip() else None}


def arm_timeout_notice(runner, approval_data: dict, *, command: str, card_message_id) -> None:
    """Register the expiry notice for a prompt that was (or may have been) delivered. Notice
    bookkeeping failing must neither re-send the prompt as text nor raise, which would withdraw
    the user's pending decision."""
    from gateway.run_turn_runner_approval_settle import register_timeout_notice
    try:
        register_timeout_notice(runner, _timeout_notice_data(approval_data, runner._ctx.session_key or ""),
                                command=command, card_message_id=card_message_id)
    except Exception:
        logger.warning("Approval expiry-notice registration failed", exc_info=True)


def send_text_approval_prompt(runner, approval_data: dict, *, desc: str, command: str, flags: dict,
                              why: str = "", audience: str = "", background: bool = False) -> None:
    """Send the plain-text ``/approve`` prompt for ``approval_data`` from the agent thread.

    Uses the adapter's typed prefix (e.g. ``!approve``): typed "/" is blocked in Slack threads and
    reserved by Matrix clients. A prompt that offers Deny alone marks the request Deny-only
    (``approval_text_prompt``). Raises :class:`ApprovalDeliveryError` when no actionable prompt
    reached the user (the pending request then fails), for a connector decline its subclass
    ``gateway.run_turn_runner._ExecApprovalDeclined``; an ambiguous send (a receipt that timed out,
    a lost ack) stays armed. A turn whose session authority publishes the request to its own viewers
    after this send (``runner._approval_owner``: hosted rooms, local sessions; ``_approval_notify_sync``)
    has a second surface, so only a connector decline fails it; a failed chat send is logged, as on
    main. A ``background`` child's prompt (``run_turn_runner_approval_transport``) has no other surface.
    ``audience`` is the who-may-answer line (``approval_actor.request_audience_line``) and ``why`` the
    policy line (``approval.provenance.prompt_reason``) the prompt is sent with, and so also fitted with.
    """
    from approval.model_context import split_context_block
    from gateway.run import _approval_send_outcome, _interim_metadata
    from gateway.run_turn_runner_approval_text import approval_text_prompt, text_prompt
    ctx = runner._ctx
    adapter, chat_id, session_key = ctx._status_adapter, ctx._status_chat_id, ctx.session_key or ""
    prefix = getattr(adapter, "typed_command_prefix", "/")

    def render(description: str):  # the context is its own section after the reason and its policy line
        reason, context = split_context_block(description)
        return text_prompt(adapter, chat_id, command, reason, prefix, why, audience=audience, context=context, **flags)
    text_desc = _fit_approval_description(adapter, desc, approval_data, session_key,
                                          lambda: _text_fits(adapter, chat_id, render))
    if text_desc is None:
        logger.info("Approval request settled before its prompt was sent; not sending it")
        return
    reason, context = split_context_block(text_desc)
    msg = approval_text_prompt(adapter, chat_id, session_key, approval_data.get("request_id"), command, reason,
                               prefix, why, audience=audience, context=context, **flags)
    fut, cause = None, "Failed to send approval request"
    try:
        # Mark as approval prompt: WeCom routes it through the control lane and Telegram pushes it
        # in "important" mode (#132516). Never ``notify`` — A2A reads that as the turn-final reply.
        metadata = {**(ctx._status_thread_metadata or {}), "is_approval_prompt": True}
        fut = runner._schedule(
            adapter.send(chat_id, msg, metadata=_interim_metadata(metadata)), "Approval text-send scheduling error",
        )
        if fut is None:
            cause = "Approval text-send: loop unavailable"
        outcome = _approval_send_outcome(fut, timeout=15)  # no future: "failed", logged there
    except Exception as e:
        logger.error("Failed to send approval request: %s", e, exc_info=True)
        outcome = "failed"
    if fut is not None:
        _log_text_receipt(fut, outcome, approval_data.get("request_id"), ctx.session_key)
    if outcome == "declined" or (outcome == "failed" and (background or getattr(runner, "_approval_owner", None) is None)):
        # A decline is the connector's refusal, as on the card path: a background transport then tells that chat nothing more.
        from gateway.run_turn_runner import _ExecApprovalDeclined
        raise (_ExecApprovalDeclined if outcome == "declined" else ApprovalDeliveryError)(cause)
    # Ambiguous delivery keeps the pending request armed for a late reply;
    # the decision wait still blocks on silence. Never send a duplicate.
    # No card to edit on the text path: the prompt has no buttons to drop and carries
    # the /approve instructions, so the timeout notice is posted as a new message.
    arm_timeout_notice(runner, approval_data, command=command, card_message_id=None)


def _settled_result(fut, outcome: str):
    """The send's result for the receipt log; None when it never resolved or raised."""
    if outcome == "ambiguous":
        return None
    try:
        return fut.result(timeout=0)
    except Exception:  # health: allow BLE001 -- already classified and logged by _approval_send_outcome
        return None


def _log_text_receipt(fut, outcome: str, request_id, session_key) -> None:
    """Text-lane receipt (#138133): a card failure lands here, and a failed fallback was silent too.
    Correlation fields only, never the command text."""
    res = _settled_result(fut, outcome)
    logger.log(logging.INFO if outcome == "sent" else logging.WARNING,
               "Exec approval text prompt send (success=%s, outcome=%s, message_id=%s, error=%s, request_id=%s, session=%s)",
               getattr(res, "success", None), outcome, getattr(res, "message_id", None), getattr(res, "error", None),
               request_id, session_key)
