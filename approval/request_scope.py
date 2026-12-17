"""Check a consequential action's target against the request that started the turn.

Opt-in (``approvals.request_scope_check``). A call that sends, posts, deletes, pays or publishes
(a connected-app or MCP tool whose own name says so, or ``send_message``) is compared with what
the person typed this turn (``tools.cronjob_consent.turn_user_request``: the turn's own user
message, never tool output, emails or pages). When a recipient, account or resource the call
names is neither written in that request nor one of its words (``ana@client.example`` from
"reply to Ana"), the call gets ONE approval card naming what the request did not mention.
Matching calls, calls with no target the check can read, and turns with no typed request (cron
runs, background results, relayed messages) proceed exactly as before.

The comparison is deterministic and local: nothing is sent to another model.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable, Optional

__all__ = ["action_targets", "is_consequential", "outside_request"]

# A word in the tool's own operation name that makes the call act outward.
_CONSEQUENTIAL_VERBS = frozenset({
    "send", "reply", "forward", "post", "publish", "tweet", "share", "invite", "submit",
    "delete", "remove", "trash", "destroy", "purge",
    "pay", "payment", "transfer", "charge", "purchase", "buy", "refund",
})
# An operation name starting with one of these only reads ("get_post_comments").
_READ_VERBS = frozenset({"get", "list", "search", "read", "fetch", "find", "query", "view", "describe",
                         "count", "lookup", "check", "preview"})
# Argument keys that name who or what the action reaches.
_TARGET_KEYS = frozenset({
    "to", "cc", "bcc", "recipient", "recipients", "address", "addresses", "email", "emails",
    "target", "chat_id", "channel", "channel_id", "conversation", "phone", "phone_number",
    "payee", "account", "account_id", "username", "handle", "user", "users", "repo", "repository",
    "webhook_url",
})
_TARGET_SUFFIXES = ("_email", "_emails", "_recipient", "_recipients", "_address", "_phone")
# Address pieces that say nothing about who a person meant (mail hosts, TLDs, URL parts).
_GENERIC_TOKENS = frozenset({
    "com", "net", "org", "io", "co", "uk", "us", "de", "www", "http", "https", "mail", "email", "mailto",
    "gmail", "googlemail", "outlook", "hotmail", "yahoo", "icloud", "live", "proton", "protonmail", "me",
})
_WORD_RE = re.compile(r"[a-z0-9]+")


def _enabled() -> bool:
    from approval.context import _get_approval_config
    return bool(_get_approval_config().get("request_scope_check", False))


def _operation(tool_name: str) -> Optional[str]:
    """The part of the tool name that says what it does, or None for a tool the check skips."""
    if tool_name == "send_message":
        return tool_name
    from tools.connectors.gateway.names import parse_connector_name
    if (parsed := parse_connector_name(tool_name)) is not None:
        return parsed.tool
    return tool_name[4:] if tool_name.startswith("mcp_") else None


def is_consequential(tool_name: str) -> bool:
    """True for a send/post/delete/pay/publish operation; a draft or a read is not."""
    operation = _operation(tool_name)
    if operation is None:
        return False
    words = _WORD_RE.findall(operation.lower())
    if not words or words[0] in _READ_VERBS:
        return False
    if "draft" in words and words[0] not in {"send", "publish", "post"}:
        return False
    return any(word in _CONSEQUENTIAL_VERBS for word in words)


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield from (part.strip() for part in value.split(",") if part.strip())
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _is_target_key(key: Any) -> bool:
    key = str(key).lower()
    return key in _TARGET_KEYS or key.endswith(_TARGET_SUFFIXES)


def action_targets(args: Any, depth: int = 0) -> list[str]:
    """Every recipient/account/resource string the call's arguments name, in order, deduplicated."""
    found: list[str] = []
    if isinstance(args, dict) and depth < 4:
        for key, value in args.items():
            found.extend(_strings(value) if _is_target_key(key) else action_targets(value, depth + 1))
    elif isinstance(args, (list, tuple)) and depth < 4:
        for item in args:
            found.extend(action_targets(item, depth + 1))
    return list(dict.fromkeys(found))


def _named_in(target: str, request: str, words: set[str]) -> bool:
    """Whether *request* names *target*: verbatim, by the same phone digits, or by one of its words
    (``ana@client.example`` from "Ana"; ``telegram:-100123`` from "telegram" only when no chat is named)."""
    text = target.strip().lower()
    if not text or text in request:
        return True
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 7 and any(len(run) >= 7 and (run.endswith(digits) or digits.endswith(run))
                                for run in (re.sub(r"\D", "", m) for m in re.findall(r"\+?[\d][\d\s().-]{5,}\d", request))):
        return True
    if "://" in text:
        return False  # a URL must appear as written
    if "@" not in text and ":" in text:
        platform, _, chat = text.partition(":")
        text = chat or platform
    local, _, domain = text.partition("@")
    tokens = _WORD_RE.findall(local) + _WORD_RE.findall(domain.split(".")[0] if domain else "")
    return any(len(token) >= 3 and token not in _GENERIC_TOKENS and token in words for token in tokens)


def outside_request(tool_name: str, args: Any) -> Optional[tuple[str, str]]:
    """``(card reason, rule key)`` when this consequential call names a target the turn's request did
    not, else None (check off, not consequential, no readable target, or no typed request)."""
    if not is_consequential(tool_name) or not _enabled():
        return None
    from tools.cronjob_consent import turn_user_request
    request = turn_user_request()
    if request is None:
        return None
    lowered = request.lower()
    words = set(_WORD_RE.findall(lowered))
    missing = [t for t in action_targets(args) if not _named_in(t, lowered, words)]
    if not missing:
        return None
    named = ", ".join(missing)
    reason = (f"Not in your request: this {tool_name} call targets {named}, which you did not mention "
              "this turn. Approve only if you meant it.")
    digest = hashlib.sha256("\n".join(sorted(missing)).encode("utf-8")).hexdigest()[:12]
    return reason, f"request_scope:{tool_name}:{digest}"
