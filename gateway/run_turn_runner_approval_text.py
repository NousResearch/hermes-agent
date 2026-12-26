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
from gateway.platforms.base_exec_approval import approval_kind_of, ea_t, is_schedule_kind


def kind_and_body(approval_data: dict, command: str, description: str) -> tuple[str, str]:
    """``(kind, body)`` of the prompt: a schedule prompt's body is the job description; the
    ``command`` it carries is a synthetic ``<cronjob_manage> ...`` label nobody needs to read."""
    kind = approval_kind_of(approval_data)
    return kind, (description if is_schedule_kind(kind) else command)


def approval_text_prompt(adapter: Any, chat_id: str, session_key: str, request_id: str | None, command: str,
                         description: str, prefix: str, why: str = "", audience: str = "", context: str = "",
                         **flags: bool) -> str:
    """The plain-text approval prompt for ``adapter`` (``text_prompt``); when it offers Deny alone the
    request is marked Deny-only for typed answers as well as card taps."""
    text, layout, _why_shown = text_prompt(adapter, chat_id, command, description, prefix, why, audience=audience,
                                           context=context, **flags)
    if layout == "deny":
        from approval.gate import restrict_gateway_approval_text_to_deny
        restrict_gateway_approval_text_to_deny(session_key, request_id)  # once, for the prompt actually sent
    return text


def text_prompt(adapter: Any, chat_id: str, command: str, description: str, prefix: str, why: str = "",
                audience: str = "", context: str = "", **flags: bool) -> tuple[str, str, bool]:
    """``(prompt, layout, why shown)``, without marking the request. An adapter that splits long messages
    gets the default layout (``"split"``) when its send can prove the prompt arrives whole; otherwise
    ``_cutting_text_prompt``: instructions first with every choice (``"cut"``), or Deny alone (``"deny"``).
    The optional ``why`` line rides as the reason's tail only on a prompt that offers every choice;
    otherwise it is left out before the command is shortened or a choice dropped. The optional unverified
    *context* (``approval.model_context``) follows the reason and that line, after a blank line."""
    from gateway.platforms.base_exec_approval import with_why
    section = f"\n\n{context}" if context else ""
    for reason in ((with_why(description, why), description) if why else (description,)):
        text, deny_only, split = _text_prompt(adapter, chat_id, command, reason + section, prefix, audience=audience,
                                              **flags)
        if not deny_only:
            break
    return text, "deny" if deny_only else "split" if split else "cut", reason != description


def _text_prompt(adapter: Any, chat_id: str, command: str, description: str, prefix: str,
                 audience: str = "", **flags: bool) -> tuple[str, bool, bool]:
    """``(prompt, deny_only, split)`` without registering anything; ``split``: the default layout."""
    from gateway.platforms.base_exec_approval import send_cannot_prove_whole
    from gateway.run import _format_exec_approval_fallback
    if getattr(adapter, "splits_long_messages", True):
        text = _format_exec_approval_fallback(command, description, prefix, audience=audience, **flags)
        if not send_cannot_prove_whole(adapter, chat_id, text):  # a capped split drops the instructions too
            return text, False, True
    return *_cutting_text_prompt(adapter, chat_id, command, description, prefix, audience=audience, **flags), False


def _cutting_text_prompt(adapter: Any, chat_id: str, command: str, description: str, prefix: str, *,
                         allow_permanent: bool = True, allow_session: bool = True,
                         smart_denied: bool = False, audience: str = "") -> tuple[str, bool]:
    """``(prompt, deny_only)``: instructions and deadline ahead of the command, so a cut can only
    shorten the command; when the whole prompt does not fit, a shortened command and Deny alone.
    LINE has no ``MAX_MESSAGE_LENGTH``, so its 4096 default is used: conservative, never cut."""
    from gateway.platforms.base import fit_prefix
    from gateway.platforms.base_exec_approval import (
        approval_kind, approval_timeout_seconds, code_fence, ea_header_text, fit_fenced, ea_reason_label_text,
        format_approval_deadline_line)
    limit = adapter.max_message_length_for_chat(chat_id)
    measure = adapter.message_len_fn_for_chat(chat_id)
    heading = t("gateway.exec_approval.smart_deny_heading") if smart_denied else f"⚠️ **{ea_header_text()}**"

    def prompt(choices: list[str], notice: str, shown: str, fence: str) -> str:
        instructions = (t("gateway.exec_approval.text_choice_joiner").join(choices[:-1])
                        + t("gateway.exec_approval.text_choice_last", choice=choices[-1])) if choices[1:] else f"{choices[0]}.\n"
        deadline = format_approval_deadline_line(approval_timeout_seconds())
        who = f"\n{audience}" if audience else ""
        if schedule:  # the body is the model-written job description: fenced like a command, nothing "flagged"
            return f"{heading}\n\n{instructions}{notice}{deadline}{who}\n{fence}\n{shown}\n{fence}"
        return (f"{heading}\n\n{instructions}{notice}{deadline}{who}"
                f"\n\n{ea_reason_label_text()}: {description}\n{fence}\n{shown}\n{fence}")

    schedule = is_schedule_kind()
    choices = [ea_t("gateway.exec_approval.text_choice_once", prefix=prefix)]
    if not smart_denied and allow_session:
        choices.append(ea_t("gateway.exec_approval.text_choice_session", prefix=prefix))
        if allow_permanent:
            choices.append(ea_t("gateway.exec_approval.text_choice_always", prefix=prefix))
    choices.append(t("gateway.exec_approval.text_choice_deny", prefix=prefix))
    full = prompt(choices, "", command, code_fence(command))
    if measure(full) <= limit:
        return full, False
    deny = [t("gateway.exec_approval.text_choice_deny", prefix=prefix)]
    # The whole command fits beside Deny alone but not beside every choice: say so, not "shortened".
    whole = prompt(deny, t("gateway.exec_approval.text_prompt_deny_only") + "\n", command, code_fence(command))
    if measure(whole) <= limit:
        return whole, True
    notice = ea_t("gateway.exec_approval.truncated_deny_only", total=len(command)) + "\n"
    # The fence is sized from the shortened command, so it always closes within the cut; the budget stays
    # under the whole command so the "shortened" notice is never shown beside the full text.
    shown, fence = fit_fenced(command, lambda fence: fit_prefix(command, max(0, min(
        measure(command) - 1, limit - measure(prompt(deny, notice, "", fence)) - measure("..."))), measure))
    return prompt(deny, notice, shown, fence), True
