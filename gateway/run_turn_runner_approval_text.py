"""Plain-text ``/approve`` prompt for adapters whose ``send`` cuts long text instead of splitting it.

ntfy, Photon, LINE and plugin adapters such as DingTalk (``splits_long_messages = False``) deliver
only the first N characters of a message. The default prompt puts the command first, so on those
surfaces a long command pushed the answer instructions and the deadline past the cut. Here the
instructions come first, and a command that would still be cut is shown shortened with the prompt
marked Deny-only (a command that fits only beside Deny is shown whole, with a notice saying why only
Deny is offered): the same rule and notice the button cards use (``render_exec_approval``).
"""

from __future__ import annotations

from typing import Any

from agent.i18n import t


def approval_text_prompt(adapter: Any, chat_id: str, session_key: str, request_id: str | None, command: str,
                         description: str, prefix: str, why: str = "", audience: str = "",
                         contextual_reason: str = "", **flags: bool) -> str:
    """The plain-text approval prompt for ``adapter``. An adapter that splits long messages gets the
    default layout; one whose send cuts text gets ``_cutting_text_prompt``, and when even that cannot
    show the whole command the request is marked Deny-only like a card that could not. The optional
    ``why`` line rides as the reason's tail only on a prompt that offers every choice; otherwise it is
    left out before the command is shortened or a choice dropped. ``contextual_reason`` is display-only."""
    from gateway.platforms.base_exec_approval import with_why
    for reason in ((with_why(description, why), description) if why else (description,)):
        text, deny_only = _text_prompt(
            adapter, chat_id, command, reason, prefix, audience=audience,
            contextual_reason=contextual_reason, **flags)
        if not deny_only:
            return text
    from approval.gate import restrict_gateway_approval_text_to_deny
    restrict_gateway_approval_text_to_deny(session_key, request_id)  # once, for the prompt actually sent
    return text


def _text_prompt(adapter: Any, chat_id: str, command: str, description: str, prefix: str,
                 audience: str = "", contextual_reason: str = "", **flags: bool) -> tuple[str, bool]:
    """``(prompt, deny_only)`` without registering anything."""
    from gateway.platforms.base_exec_approval import send_cannot_prove_whole
    from gateway.run import _format_exec_approval_fallback
    if getattr(adapter, "splits_long_messages", True):
        text = _format_exec_approval_fallback(
            command, description, prefix, audience=audience, contextual_reason=contextual_reason, **flags)
        if not send_cannot_prove_whole(adapter, chat_id, text):  # a capped split drops the instructions too
            return text, False
    return _cutting_text_prompt(
        adapter, chat_id, command, description, prefix, audience=audience,
        contextual_reason=contextual_reason, **flags)


def _cutting_text_prompt(adapter: Any, chat_id: str, command: str, description: str, prefix: str, *,
                         allow_permanent: bool = True, allow_session: bool = True,
                         smart_denied: bool = False, audience: str = "", contextual_reason: str = "") -> tuple[str, bool]:
    """``(prompt, deny_only)``: instructions and deadline ahead of the command, so a cut can only
    shorten the command; when the whole prompt does not fit, a shortened command and Deny alone.
    LINE has no ``MAX_MESSAGE_LENGTH``, so its 4096 default is used: conservative, never cut."""
    from gateway.platforms.base import fit_prefix
    from gateway.platforms.base_exec_approval import (
        approval_timeout_seconds, code_fence, ea_header_text, fit_fenced, ea_reason_label_text, format_approval_deadline_line)
    limit = adapter.max_message_length_for_chat(chat_id)
    measure = adapter.message_len_fn_for_chat(chat_id)
    heading = t("gateway.exec_approval.smart_deny_heading") if smart_denied else f"⚠️ **{ea_header_text()}**"

    rationale = str(contextual_reason or "").strip()
    if len(rationale) > 800:
        rationale = rationale[:797] + "..."
    rationale_block = f"{rationale}\n\n" if rationale else ""

    def prompt(choices: list[str], notice: str, shown: str, fence: str) -> str:
        instructions = (t("gateway.exec_approval.text_choice_joiner").join(choices[:-1])
                        + t("gateway.exec_approval.text_choice_last", choice=choices[-1])) if choices[1:] else f"{choices[0]}.\n"
        who = f"\n{audience}" if audience else ""
        return (f"{heading}\n\n{rationale_block}{instructions}{notice}{format_approval_deadline_line(approval_timeout_seconds())}{who}"
                f"\n\n{ea_reason_label_text()}: {description}\n{fence}\n{shown}\n{fence}")

    choices = [t("gateway.exec_approval.text_choice_once", prefix=prefix)]
    if not smart_denied and allow_session:
        choices.append(t("gateway.exec_approval.text_choice_session", prefix=prefix))
        if allow_permanent:
            choices.append(t("gateway.exec_approval.text_choice_always", prefix=prefix))
    choices.append(t("gateway.exec_approval.text_choice_deny", prefix=prefix))
    full = prompt(choices, "", command, code_fence(command))
    if measure(full) <= limit:
        return full, False
    deny = [t("gateway.exec_approval.text_choice_deny", prefix=prefix)]
    # The whole command fits beside Deny alone but not beside every choice: say so, not "shortened".
    whole = prompt(deny, t("gateway.exec_approval.text_prompt_deny_only") + "\n", command, code_fence(command))
    if measure(whole) <= limit:
        return whole, True
    notice = t("gateway.exec_approval.truncated_deny_only", total=len(command)) + "\n"
    # The fence is sized from the shortened command, so it always closes within the cut; the budget stays
    # under the whole command so the "shortened" notice is never shown beside the full text.
    shown, fence = fit_fenced(command, lambda fence: fit_prefix(command, max(0, min(
        measure(command) - 1, limit - measure(prompt(deny, notice, "", fence)) - measure("..."))), measure))
    return prompt(deny, notice, shown, fence), True
