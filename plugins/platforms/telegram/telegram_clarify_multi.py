"""Multi-select clarify on Telegram: toggle buttons, then Send.

A ``multi_select`` clarify renders one ``cl:<id>:t<idx>`` toggle per choice plus "Other" and
"Send" (``cl:<id>:go``). A toggle only flips the checkmark; Send resolves the entry once with a
JSON array of the checked labels, the same shape the typed ``"1, 3"`` reply resolves to, so the
tool reports each pick as its own answer.
"""

from __future__ import annotations

import html
import json
import logging
import re
from typing import Any, Optional

from gateway.platforms.base import utf16_len
from gateway.platforms.base_exec_approval import (
    approval_timeout_seconds, ea_t, format_approval_deadline_line,
)
from gateway.platforms.helpers import display_width, numbered_clarify_choices
from plugins.platforms.telegram.telegram_markdown import _escape_mdv2

logger = logging.getLogger(__name__)

# Single-button-per-row mobile width budget (display columns, CJK = 2): short labels
# ("Allow once", "Don't allow", "Yes", "No") go straight onto buttons; wider or multiline
# options fall back to numbered buttons with the full list in the message body.
_CLARIFY_BUTTON_MAX_COLS = 36
_NUMBERED_PREFIX_RE = re.compile(r"(?m)^(\d+)\. ")


def choices_fit_buttons(choices: Optional[list]) -> bool:
    """True when every choice fits directly on a Telegram inline keyboard button."""
    if not choices:
        return False
    for raw in choices:
        text = str(raw).strip()
        if not text or "\n" in text or "\r" in text or display_width(text) > _CLARIFY_BUTTON_MAX_COLS:
            return False
    return True


def clarify_allows_other(clarify_id: str) -> bool:
    """Whether *clarify_id* allows free-text 'Other' answers (False for fixed-option elicitations)."""
    from approval.clarify_gateway import get_pending
    entry = get_pending(clarify_id)
    return True if entry is None else bool(entry.allow_other)


def pending_multi_entry(clarify_id: str) -> Optional[Any]:
    """The pending entry when it is a multi-select with choices, else None."""
    from approval.clarify_gateway import get_pending
    entry = get_pending(clarify_id)
    return entry if entry is not None and entry.multi_select and entry.choices else None


def multi_keyboard(
    adapter: Any,
    clarify_id: str,
    count: int,
    selected: set[int],
    *,
    choices: Optional[list] = None,
    allow_other: Optional[bool] = None,
) -> Any:
    """One toggle row per choice, optional Other, and Send; callback data stays under 64 bytes."""
    from plugins.platforms.telegram import adapter as tg
    button, t = tg.InlineKeyboardButton, tg.t
    if choices is None or allow_other is None:
        entry = pending_multi_entry(clarify_id)
        if choices is None and entry is not None:
            choices = entry.choices
        if allow_other is None:
            allow_other = True if entry is None else bool(entry.allow_other)
    choice_list = list(choices) if choices is not None else []
    short = choices_fit_buttons(choice_list) and len(choice_list) == count
    rows = [
        [button(
            f"{'☑' if idx in selected else '☐'} {str(choice_list[idx]).strip() if short else idx + 1}",
            callback_data=f"cl:{clarify_id}:t{idx}",
        )]
        for idx in range(count)
    ]
    if allow_other:
        rows.append([button(t("platform.telegram.prompt.other"), callback_data=f"cl:{clarify_id}:other")])
    rows.append([button(t("platform.telegram.prompt.send"), callback_data=f"cl:{clarify_id}:go")])
    return tg.InlineKeyboardMarkup(rows)


def multi_prompt_extras(
    adapter: Any,
    clarify_id: str,
    count: int,
    *,
    choices: Optional[list] = None,
) -> Optional[tuple[str, Any]]:
    """``(hint_mdv2, keyboard)`` for a multi-select prompt, None for a single-select one."""
    from plugins.platforms.telegram.adapter import t
    entry = pending_multi_entry(clarify_id)
    if entry is None:
        return None
    hint = _escape_mdv2(t("platform.telegram.prompt.multi_hint"))
    return (
        f"\n\n_{hint}_",
        multi_keyboard(
            adapter, clarify_id, count, set(),
            choices=choices if choices is not None else entry.choices,
            allow_other=bool(entry.allow_other),
        ),
    )


def build_clarify_prompt(
    adapter: Any, question: str, choices: Optional[list], clarify_id: str,
) -> tuple[str, Any]:
    """Render a Telegram clarify card as MarkdownV2 with short choice buttons (or numbered fallback)."""
    from plugins.platforms.telegram import adapter as tg
    button, markup, t = tg.InlineKeyboardButton, tg.InlineKeyboardMarkup, tg.t

    suffix = ""
    keyboard = None
    if choices:
        short = choices_fit_buttons(choices)
        if not short:
            # Reserve at most half the message cap for the numbered option list (accounting for
            # the backslash MarkdownV2 requires before each leading period).
            max_list_room = max(256, adapter.MAX_MESSAGE_LENGTH // 2 - len(choices) - 4)
            listed = numbered_clarify_choices(
                choices, max_label_cols=0, escape=_escape_mdv2,
                max_chars=max_list_room, len_fn=utf16_len,
            )
            if listed:
                suffix += "\n\n" + _NUMBERED_PREFIX_RE.sub(r"\1\\. ", listed)
        multi = multi_prompt_extras(adapter, clarify_id, len(choices), choices=choices)
        if multi is not None:
            suffix += multi[0]
            keyboard = multi[1]
        else:
            # Telegram caps callback_data at 64 bytes; keep "cl:<id>:<idx>" short.
            rows = [
                [button(
                    str(c).strip() if short else str(idx + 1),
                    callback_data=f"cl:{clarify_id}:{idx}",
                )]
                for idx, c in enumerate(choices)
            ]
            if clarify_allows_other(clarify_id):
                rows.append([button(t("platform.telegram.prompt.other"), callback_data=f"cl:{clarify_id}:other")])
            keyboard = markup(rows)

    prefix = "❓ "
    ellipsis_cost = utf16_len(adapter.format_message("..."))
    budget = max(32, adapter.MAX_MESSAGE_LENGTH - utf16_len(prefix) - utf16_len(suffix) - ellipsis_cost)
    fitted = adapter._ea_fit(question or "", budget, escape=adapter.format_message)
    return f"{prefix}{adapter.format_message(fitted)}{suffix}", keyboard


def format_mcp_form_approval_mdv2(adapter: Any, prompt: Any) -> Optional[str]:
    """Render an ``mcp_form`` permission approval card in MarkdownV2 so MCP prose
    (``**From:**``, ``[text](url)``, inline code) formats cleanly instead of appearing literally
    inside ``<pre>``. Returns ``None`` to keep the HTML card if the body was already truncated or
    exceeds Telegram's 4096 UTF-16 limit once MarkdownV2-formatted."""
    if getattr(prompt, "kind", None) != "mcp_form":
        return None
    raw_block = f"{adapter._EA_CODE_OPEN}{adapter._ea_escape(prompt.command)}{adapter._EA_CODE_CLOSE}"
    if raw_block not in prompt.text:
        return None
    from plugins.platforms.telegram.adapter import t

    header = f"⚠️ *{_escape_mdv2(ea_t('gateway.exec_approval.header', kind=prompt.kind))}*\n\n"
    body = adapter.format_message(prompt.command)
    reason_desc = str(prompt.description or "")
    if adapter._EA_REASON_BUDGET:
        reason_desc = adapter._ea_fit(reason_desc, adapter._EA_REASON_BUDGET)
    reason = (
        f"\n\n{_escape_mdv2(t('gateway.exec_approval.reason_label'))}: {_escape_mdv2(reason_desc)}"
        if reason_desc else ""
    )
    deadline = f"\n\n{_escape_mdv2(format_approval_deadline_line(approval_timeout_seconds()))}"
    audience = getattr(prompt, "audience", "")
    who = f"\n\n{_escape_mdv2(audience)}" if audience else ""
    smart = f"\n\n{_escape_mdv2(t('gateway.exec_approval.smart_deny_line'))}" if prompt.smart_denied else ""
    rendered = f"{header}{body}{reason}{deadline}{who}{smart}"
    return rendered if utf16_len(rendered) <= adapter.MAX_MESSAGE_LENGTH else None


async def handle_multi_token(adapter: Any, query: Any, clarify_id: str, token: str, prompt: Any,
                             user_display: str) -> bool:
    """Handle a ``t<idx>`` toggle or the ``go`` Send tap; False when *token* is neither."""
    from plugins.platforms.telegram.adapter import _toast
    from plugins.platforms.telegram.callback_answer import answer_callback
    is_toggle = token.startswith("t") and token[1:].isdigit()
    if not is_toggle and token != "go":
        return False
    entry = pending_multi_entry(clarify_id)
    if entry is None:  # timed out, answered by text, or reset: retire the card instead of a dead keyboard
        adapter._clarify_state.pop(clarify_id, None)
        adapter._clarify_multi.pop(clarify_id, None)
        await adapter._notify_clarify_expired(query, user_display)
        return True
    idx = int(token[1:]) if is_toggle else -1
    if is_toggle and not 0 <= idx < len(entry.choices):
        await answer_callback(query, _toast("platform.telegram.prompt.invalid_choice"))
        return True
    selected = adapter._clarify_multi.setdefault(clarify_id, set())
    if is_toggle:
        await _toggle(adapter, query, clarify_id, entry, selected, idx, user_display)
        return True
    # The tool strips the "(Recommended)" display label per item when it decodes the array.
    labels = [str(entry.choices[i]).strip() for i in sorted(selected) if i < len(entry.choices)]
    if not labels:
        await answer_callback(query, _toast("platform.telegram.prompt.select_one"))
        return True
    await resolve_clarify_choice(adapter, query, clarify_id, prompt, json.dumps(labels, ensure_ascii=False),
                                 user_display, shown=", ".join(labels))
    return True


async def _toggle(adapter: Any, query: Any, clarify_id: str, entry: Any, selected: set[int], idx: int,
                  user_display: str) -> None:
    """Flip *idx* only once Telegram may show the new ticks, so Send never submits a pick the card hides."""
    from telegram.error import TelegramError
    from plugins.platforms.telegram.adapter import _toast
    from plugins.platforms.telegram.callback_answer import answer_callback
    from plugins.platforms.telegram.telegram_send_errors import MAY_HAVE_DELIVERED, send_error_kind
    from approval.clarify_gateway import get_pending
    failure = None
    try:
        await query.edit_message_reply_markup(
            reply_markup=multi_keyboard(
                adapter, clarify_id, len(entry.choices), selected ^ {idx},
                choices=entry.choices, allow_other=bool(entry.allow_other),
            ))
    except TelegramError as exc:
        failure = exc
    # A reset or timeout while the edit was in flight retired this question: retire the card too.
    if get_pending(clarify_id) is not entry:
        adapter._clarify_state.pop(clarify_id, None)
        adapter._clarify_multi.pop(clarify_id, None)
        await adapter._notify_clarify_expired(query, user_display)
        return
    # "Not modified" proves the card already shows the requested ticks (an earlier unconfirmed edit
    # that did not land, re-tapped): adopt them, or every later tap is refused the same way.
    if failure is not None and "not modified" not in str(failure).lower():
        if send_error_kind(failure) not in MAY_HAVE_DELIVERED:  # refused, flood-waited or never sent
            logger.warning("Telegram clarify toggle not applied (id=%s): %s", clarify_id, failure)
            await answer_callback(query, _toast("platform.telegram.prompt.toggle_failed"))
            return
        # The request left and no answer came back: the edit may be on screen, so keep the flip.
        logger.warning("Telegram clarify toggle edit unconfirmed (id=%s): %s", clarify_id, failure)
    selected.symmetric_difference_update({idx})
    await answer_callback(query, _toast("platform.telegram.prompt.selected_count", count=len(selected)))


async def resolve_clarify_choice(adapter: Any, query: Any, clarify_id: str, prompt: Any, resolved_text: str,
                                 user_display: str, shown: Optional[str] = None) -> None:
    """Resolve the pending entry with *resolved_text* and replace the prompt body with *shown*
    (default: the same text); an entry already gone gets the expired notice."""
    from plugins.platforms.telegram.callback_answer import answer_callback
    from plugins.platforms.telegram.telegram_clarify_binding import log_resolved
    shown = resolved_text if shown is None else shown
    adapter._clarify_state.pop(clarify_id, None)
    adapter._clarify_multi.pop(clarify_id, None)
    from approval.clarify_gateway import resolve_gateway_clarify
    resolved = resolve_gateway_clarify(clarify_id, resolved_text)  # a locked dict read + Event.set
    if not resolved:  # entry evicted / gateway restarted between ask and tap
        await adapter._notify_clarify_expired(query, user_display)
        logger.warning("Telegram clarify button: resolve_gateway_clarify returned False (id=%s)", clarify_id)
        return
    await answer_callback(query, f"✓ {shown[:60]}")
    body = html.escape(query.message.text or "")
    await adapter._edit_html_quiet(query, f"❓ {body}\n\n<b>{html.escape(user_display)}:</b> {html.escape(shown)}")
    log_resolved(query, clarify_id, prompt, shown, user_display)
