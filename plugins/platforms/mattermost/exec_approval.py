"""Mattermost exec-approval cards (interactive attachment buttons + action callbacks).

The Mattermost server POSTs button presses server-to-server to a small HTTP endpoint the
gateway hosts (``POST /mattermost/approval/<secret>``, see ``approval_server``). The press
payload carries the presser's ``user_id`` (attribution is native), and the action ``context``
is server-only, so the session key and request id never reach clients.

Each button carries the ``request_id`` of the one request its card was rendered for. A press
is first checked against the adapter's platform allowlist (the gate a typed ``/approve`` passes
on the way in); the result rides as ``admitted`` into
``gateway.approval_actor.approval_refusal`` (``approvals.approvers``, the platform admins and the
chat's slash policy) and ``approval.gate.resolve_gateway_approval_card`` (that request only,
never the next queued one; Deny-only until the card shows the whole command).

A settled card keeps its command and reason text; only the buttons go, and the outcome becomes
the post line.

Optionally escalates: after ``escalate_after`` seconds with no answer, publish an ntfy
notification whose ``view`` action deep-links to the approval post (single point of truth
stays the Mattermost button; ntfy is only a doorbell).

Pure helpers here; ``MattermostAdapter`` (adapter.py) owns the timers, ``approval_server``
the listener shared by every bot in the process.
"""

from __future__ import annotations

import base64
import secrets as _secrets
from typing import Any, Optional

from agent.i18n import t

# choices resolve_gateway_approval_card accepts — vocabulary shared with the base adapter.
VALID_CHOICES = {"once", "session", "always", "deny"}

_KEY = "platform.mattermost.approval."

# Attachment accent bar: pending, approved, denied, retired (expired / answered elsewhere).
COLOR_PENDING, COLOR_APPROVED, COLOR_DENIED, COLOR_RETIRED = "#FF851B", "#2ECC40", "#FF4136", "#AAAAAA"

DEFAULT_PORT = 8647


def header() -> str:
    """The short post line above a pending card (the attachment carries the full wording)."""
    return t(_KEY + "header")


def deny_only_notice() -> str:
    return t(_KEY + "deny_only")


def approval_actions_config(extra: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Buttons config from PlatformConfig.extra; None (disabled) unless URL + secret are set.

    Keys: ``approval_actions_url`` (external base URL the Mattermost server can reach),
    ``approval_actions_secret`` (path token), ``approval_actions_port`` (local bind, default
    8647; every bot in the process that names the same port shares one listener, so several
    profiles can carry identical settings), ``approval_escalate_after`` (seconds; default =
    half the approval timeout, 0 = off).
    """
    url = str(extra.get("approval_actions_url") or "").strip().rstrip("/")
    secret = str(extra.get("approval_actions_secret") or "").strip()
    if not url or not secret:
        return None
    raw_port = extra.get("approval_actions_port")
    return {
        "url": url,
        "secret": secret,
        "port": int(raw_port) if raw_port is not None else DEFAULT_PORT,  # 0 = ephemeral (tests)
        # None = "half the configured approvals.timeout" (resolved at send time)
        "escalate_after": extra.get("approval_escalate_after"),
    }


def callback_path(secret: str) -> str:
    """The endpoint path Mattermost registers for every button on the card."""
    return f"/mattermost/approval/{secret}"


def build_approval_props(prompt, callback_url: str, bot_id: str = "") -> dict[str, Any]:
    """``props`` for the approval post, using legacy attachment actions — the interactive
    format every Mattermost renders natively. (Native ``mm_blocks`` requires the server-side
    ``MmBlocksEnabled`` feature flag; on servers without it the blocks props are silently
    stripped and the card degrades to plain text — observed live on Mattermost 11.9.0.)

    *bot_id* names the bot that posted the card, so a listener shared by several bots hands the
    press to the adapter whose allowlist it must pass."""
    actions: list[dict[str, Any]] = []
    for label, choice, style in prompt.actions:
        # Action IDs must match [A-Za-z0-9]+ — no underscores or hyphens. Mattermost 11.9.0
        # registers the action route with that narrow pattern; "approve_once" 404s at the
        # router with the generic "could not find the page" error (live-verified).
        context = {"session_key": prompt.session_key, "choice": choice}
        if prompt.request_id:  # the one request this card answers — never the next queued one
            context["request_id"] = prompt.request_id
        if bot_id:
            context["bot_id"] = bot_id
        actions.append({
            "id": f"approve{choice}", "name": label, "type": "button",
            "integration": {"url": callback_url, "context": context},
        })
    return {
        "attachments": [{
            "color": COLOR_PENDING,  # attention accent bar beside the button row
            "text": prompt.text,
            "actions": actions,
        }],
    }


def settled_post(card_text: str, outcome: str, color: str = COLOR_RETIRED) -> dict[str, Any]:
    """``message`` + ``props`` for a settled card (post-action ``update`` or a post patch).

    The outcome becomes the post line (what notifications, search and thread previews show);
    the attachment keeps the command and reason with no buttons, so the post stays a record of
    what was answered. Without the card text (a card this process no longer tracks) only the
    outcome line remains."""
    props: dict[str, Any] = {}
    if card_text:
        props["attachments"] = [{"color": color, "text": card_text}]
    return {"message": outcome, "props": props}


def parse_action_payload(payload: Any) -> tuple[str, Optional[dict[str, Any]]]:
    """Validate a post-action callback → (verdict, fields).

    verdict: "ok" (fields: session_key/choice/request_id/bot_id/user_id/user_name/post_id/
    channel_id), "stale" (well-formed but no ``request_id`` — a card from an older build cannot
    say which request it answers, so it resolves nothing), or "invalid". Authority is NOT decided
    here: the adapter checks its allowlist, then asks ``gateway.approval_actor`` against the
    request the press resolves.
    """
    if not isinstance(payload, dict):
        return "invalid", None
    user_id = str(payload.get("user_id") or "")
    context = payload.get("context") or {}
    if not isinstance(context, dict):
        return "invalid", None
    session_key = str(context.get("session_key") or "")
    choice = str(context.get("choice") or "")
    if not user_id or not session_key or choice not in VALID_CHOICES:
        return "invalid", None
    fields = {
        "session_key": session_key, "choice": choice, "user_id": user_id,
        "request_id": str(context.get("request_id") or ""),
        "bot_id": str(context.get("bot_id") or ""),
        "user_name": str(payload.get("user_name") or user_id),
        "post_id": str(payload.get("post_id") or ""),
        "channel_id": str(payload.get("channel_id") or ""),
    }
    return ("ok" if fields["request_id"] else "stale"), fields


def outcome_text(choice: str, user: str) -> str:
    """The resolved-by line for a press that settled its request."""
    key = {"once": "resolved_once", "session": "resolved_session", "always": "resolved_always",
           "deny": "resolved_deny"}.get(choice, "resolved_once")
    return t(_KEY + key, user=user or "?")


def action_response(verdict: str, fields: Optional[dict[str, Any]], choice: str = "",
                    refusal: str = "", card_text: str = "") -> dict[str, Any]:
    """Post-action response body. Settled outcomes update the card in place (buttons replaced by
    the outcome, the command text kept); a refused, stale or malformed press answers the presser
    alone and leaves the card live, so whoever may answer still can."""
    if verdict == "refused":
        return {"ephemeral_text": refusal}
    if verdict == "stale":
        return {"ephemeral_text": t(_KEY + "stale_card")}
    if verdict == "ok":
        outcome = outcome_text(choice, (fields or {}).get("user_name") or "")
        return {"update": settled_post(card_text, outcome, COLOR_DENIED if choice == "deny" else COLOR_APPROVED)}
    if verdict == "already":
        return {"update": settled_post(card_text, t("platform.shared.approval_expired"))}
    return {"ephemeral_text": t(_KEY + "invalid_action")}


def retired_notice(reason: str) -> str:
    """Outcome line for a card whose request settled outside it (``resolved``) or was withdrawn."""
    return t(_KEY + ("answered_elsewhere" if reason == "resolved" else "withdrawn"))


def _header_value(value: str) -> str:
    """HTTP header values must be Latin-1: non-ASCII (translated) text goes RFC 2047-encoded,
    which ntfy decodes on every header it reads."""
    if value.isascii():
        return value
    return "=?UTF-8?B?" + base64.b64encode(value.encode("utf-8")).decode("ascii") + "?="


def build_ntfy_escalation(command: str, permalink: str) -> tuple[str, dict[str, str]]:
    """Header-style ntfy publish for the T+escalate nudge → (message body, headers).

    ``Actions`` uses the short ``view`` form: ``view, <label>, <url>[, clear=true]`` — verified
    working against a stock ntfy server (JSON-body publish was rejected there, live-tested).
    """
    snippet = (command or "").strip()
    if len(snippet) > 400:
        snippet = snippet[:397] + "..."
    message = snippet or t(_KEY + "ntfy_default")
    label = t(_KEY + "ntfy_open").replace(",", " ").replace(";", " ")  # , and ; delimit actions
    headers = {
        "Title": _header_value(t(_KEY + "ntfy_title")),
        "Priority": "high",
        "Tags": "warning",
        "Actions": _header_value(f"view, {label}, {permalink}, clear=true"),
    }
    return message, headers


def new_secret() -> str:
    return _secrets.token_urlsafe(24)
