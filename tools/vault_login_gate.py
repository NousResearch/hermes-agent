"""The approval gate in front of a ``browser_vault`` login fill on a site listed in ``vault.confirm_logins``.

Order: an approval earlier in this session, then an unexpired grant (an earlier "Always", valid for
``vault.login_grant_days``), then a prompt on the session's approval surface. Headless sessions cannot be
asked, so only a grant lets them fill. Every decision is audited (``agent.vault_login_approval``); the
gate runs before the backend's fill context is entered, so a refusal never resolves the secret.
"""

from __future__ import annotations

from typing import Any, Optional

from agent.vault_login_approval import LoginApprovalConfigError, LoginGrants, load_policy
from agent.vault_store import VaultItemMeta
from tools import approval, approval_context, approval_prompt

SURFACE = "vault-login"


def _site(origin: str) -> str:
    host = origin.split("://", 1)[-1]
    return host.removeprefix("www.")


def _card(grant_days: int) -> dict[str, Any]:
    """Gateway wording (``gateway.platforms.base_exec_approval.ApprovalCopy``); "Always" is a time-limited grant."""
    days = f"{grant_days} days"
    return {
        "header": "🔐 Allow a saved login?",
        "reason_label": "Details",
        "actions": {"once": "✅ Once", "session": "✅ This session", "always": f"✅ {days}", "deny": "❌ Deny"},
        "resolved": {"once": "✅ Allowed once", "session": "✅ Allowed for this session",
                     "always": f"✅ Allowed for {days}", "deny": "❌ Denied"},
    }


def _prompt_text(meta: VaultItemMeta, page_origin: str, grant_days: int) -> tuple[str, str]:
    account = f" as {meta.identifier}" if meta.identifier else ""
    message = f"Sign in to {_site(page_origin)}{account} (saved login '{meta.label}', {page_origin})"
    description = ("The password never enters the conversation and is typed only into this exact site. "
                   "Approve only if you asked for this.")
    if grant_days:
        description += (f" Session = until this chat session ends; {grant_days} days = this login on this site, "
                        f"also for scheduled jobs (revoke: hermes vault grants --revoke).")
    return message, description


def login_fill_refusal(handle: str, meta: VaultItemMeta, page_origin: str) -> Optional[dict[str, Any]]:
    """None when the login may fill on *page_origin*, else the tool's refusal result."""
    try:
        policy = load_policy()
    except LoginApprovalConfigError as exc:
        return {"success": False, "error_type": "login_approval_misconfigured",
                "error": f"{exc}. The login was not filled; ask the user to fix config.yaml."}
    origins = (page_origin, *((meta.origin,) if meta.origin else ()), *meta.allowed_origins)
    if not policy.needs_approval(origins):
        return None

    grants = LoginGrants()
    session_key = approval_context.get_current_session_key()
    approval_key = f"{SURFACE}:{handle}@{page_origin}"

    def audit(decision: str) -> None:
        grants.audit(decision, handle=handle, origin=page_origin, label=meta.label, session=session_key)

    if approval.is_session_approved(session_key, approval_key):
        audit("session")
        return None
    if grants.is_granted(handle, page_origin):
        audit("grant")
        return None

    message, description = _prompt_text(meta, page_origin, policy.grant_days)
    answer = approval_prompt.request_consent(message, description, surface=SURFACE, title="Allow a saved login?",
                                             offer_scopes=policy.grant_days > 0, card=_card(policy.grant_days))
    if answer.verdict != "accept":
        audit("declined" if answer.verdict == "decline" else "unanswered")
        return {"success": False, "error_type": "login_declined",
                "error": ("The user did not approve filling this login (a headless session cannot ask, and fills "
                          "only with an unexpired grant). Do not retry; ask them instead.")}
    if answer.scope == "session":
        approval.approve_session(session_key, approval_key)
    elif answer.scope == "always":
        grants.grant(handle, page_origin, meta.label, policy.grant_days)
    audit(f"approved_{answer.scope}")
    return None
