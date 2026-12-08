"""Matrix dangerous-command approval card formatting helpers.

Presentation-only helpers for the Matrix adapter. Does not change core
approval policy, allowlists, or smart-approve verdicts.

Card lifecycle:
  t0 pending_expanded — full force-redacted command visible; user can decide
  t1 terminal_*       — compact outcome header + redacted command for audit
"""

from __future__ import annotations

import html
import logging
from typing import Optional

logger = logging.getLogger(__name__)

_OUTCOME_LABELS = {
    "once": "Approved once",
    "session": "Approved for session",
    "always": "Approved always",
    "deny": "Denied",
    "expired": "Expired",
    "resolved": "Resolved",
    "withdrawn": "Withdrawn",
}


def force_redact_command(command: str) -> str:
    """Belt-and-suspenders redact for Matrix approval presentation."""
    text = str(command or "")
    try:
        from agent.redact import redact_sensitive_text

        return redact_sensitive_text(text, force=True)
    except Exception as exc:
        logger.warning("Matrix approval redact unavailable; command hidden: %s", exc, exc_info=True)
        return "[command hidden because secret redaction failed]"


def _md_code_block(command: str) -> str:
    body = str(command or "").replace("```", "'''")
    return f"```\n{body}\n```"


def _html_pre(command: str) -> str:
    return f"<pre>{html.escape(str(command or ''))}</pre>"


def _pending_scope_and_reactions(
    *,
    allow_permanent: bool,
    allow_session: bool,
    smart_denied: bool,
    deny_only: bool = False,
) -> tuple[str, str]:
    """Return user-visible approval scope and reaction legend."""
    if deny_only:
        # The core request is Deny-only (base ``send_exec_approval``): never say how to approve it.
        return "Approve is unavailable for this command. `!deny` cancel.", "Reactions: ❌ deny"
    if smart_denied:
        scope = "Smart DENY: owner override applies to this one operation only."
    elif not allow_session:
        scope = "`!approve` once · `!deny` cancel."
    else:
        scope = "Reply `!approve session` for this session"
        if allow_permanent:
            scope += ", `!approve always` permanently"
        scope += ". `!approve` once · `!deny` cancel."

    reactions = "Reactions: ✅ once"
    if allow_session and not smart_denied:
        reactions += " · 🌀 session"
        if allow_permanent:
            reactions += " · ♾️ always"
    reactions += " · ❌ deny"
    return scope, reactions


def format_pending_expanded(
    *,
    command: str,
    description: str,
    allow_permanent: bool = True,
    allow_session: bool = True,
    smart_denied: bool = False,
    deny_only: bool = False,
) -> tuple[str, Optional[str]]:
    """t0: scannable header + expanded force-redacted command.

    Returns (plain_text, optional_html_body).
    """
    redacted = force_redact_command(command)
    reason = (description or "dangerous command").strip() or "dangerous command"

    scope, reactions = _pending_scope_and_reactions(
        allow_permanent=allow_permanent,
        allow_session=allow_session,
        smart_denied=smart_denied,
        deny_only=deny_only,
    )

    text = (
        "⚠️ **Dangerous command requires approval**\n"
        f"Reason: {reason}\n\n"
        f"{_md_code_block(redacted)}\n\n"
        f"{scope}\n\n"
        f"{reactions}"
    )

    html_body = (
        "<p>⚠️ <strong>Dangerous command requires approval</strong><br/>"
        f"Reason: {html.escape(reason)}</p>"
        f"{_html_pre(redacted)}"
        f"<p>{html.escape(scope)}<br/>"
        f"{html.escape(reactions)}</p>"
    )
    return text, html_body


def format_terminal_compact(
    *,
    choice: str,
    command: str,
    description: str,
    actor: str = "",
) -> tuple[str, Optional[str]]:
    """t1: compact outcome header + audit command."""
    redacted = force_redact_command(command)
    reason = (description or "dangerous command").strip() or "dangerous command"
    label = _OUTCOME_LABELS.get(choice, choice or "Resolved")
    actor_bit = f" · {actor}" if actor else ""

    text = f"**{label}**{actor_bit} · {reason}\n\n{_md_code_block(redacted)}"
    html_body = (
        f"<p><strong>{html.escape(label)}</strong>"
        f"{html.escape(actor_bit)} · {html.escape(reason)}</p>"
        f"{_html_pre(redacted)}"
    )
    return text, html_body
