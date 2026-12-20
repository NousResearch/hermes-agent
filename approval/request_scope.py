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
from email.utils import getaddresses, parseaddr
from typing import Any, Iterable, Optional

from utils.env import TRUTHY_STRINGS

__all__ = ["action_targets", "is_consequential", "outside_request", "request_scope_enabled"]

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
# Words any request may contain that say nothing about WHO is meant: an address piece equal to one
# of these ("the@…", "latest@…", "info@…") is not named by a request that uses the word.
_COMMON_WORDS = frozenset({
    "the", "and", "for", "from", "with", "about", "into", "onto", "this", "that", "these", "those",
    "your", "our", "their", "his", "her", "its", "you", "him", "them", "all", "any", "some", "not",
    "are", "was", "were", "been", "has", "have", "had", "can", "could", "would", "should", "will",
    "please", "thanks", "what", "when", "where", "which", "who", "why", "how", "too", "also", "just",
    "new", "latest", "last", "recent", "first", "next", "unread", "inbox", "message", "messages",
    "summarize", "summarise", "summary", "reply", "send", "forward", "tell", "read", "check", "draft",
    "info", "admin", "support", "contact", "team", "hello", "noreply", "notifications",
    "billing", "sales", "help", "office", "news", "newsletter", "user", "account", "example",
})
_WORD_RE = re.compile(r"[a-z0-9]+")
_MCP_PREFIX = "mcp__"


def request_scope_enabled() -> bool:
    """``approvals.request_scope_check``, strictly: ``true`` or a truthy string; "false" stays off."""
    from approval.context import _get_approval_config
    value = _get_approval_config().get("request_scope_check", False)
    if isinstance(value, str):
        return value.strip().lower() in TRUTHY_STRINGS
    return value is True


def _operation(tool_name: str) -> Optional[str]:
    """The part of the tool name that says what it does, or None for a tool the check skips.
    ``mcp__<server>__<operation>`` yields the operation, so a server name never decides."""
    if tool_name == "send_message":
        return tool_name
    from tools.connectors.gateway.names import parse_connector_name
    if (parsed := parse_connector_name(tool_name)) is not None:
        return parsed.tool
    if not tool_name.startswith(_MCP_PREFIX):
        return None
    _server, sep, operation = tool_name[len(_MCP_PREFIX):].partition("__")
    return operation if sep and operation else None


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
        # "a@x.io; b@y.io" is two recipients just as "a@x.io, b@y.io" is (getaddresses parses a
        # ";" list to nothing, so it is read as ","; inside a quoted name either stays quoted).
        if "<" in value:  # "Doe, Jane" <jd@x.io>, ...: split by address, never inside a quoted name
            addresses = [addr for _name, addr in getaddresses([value.replace(";", ",")]) if addr]
            yield from addresses or [value.strip()]  # unparseable: the whole value, never nothing
        else:
            yield from (part.strip() for part in re.split(r"[,;]", value) if part.strip())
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


def _written(text: str, request: str) -> bool:
    """*text* appears in *request* as a whole run, not inside a longer word ("bo" is not in "bob")."""
    return re.search(rf"(?<![a-z0-9]){re.escape(text)}(?![a-z0-9])", request) is not None


def _identifies(token: str, words: set[str]) -> bool:
    return len(token) >= 3 and token not in _GENERIC_TOKENS and token not in _COMMON_WORDS and token in words


def _named_in(target: str, request: str, words: set[str]) -> bool:
    """Whether *request* names *target*: verbatim, by the same phone digits, or by one of its words
    (``ana@client.example`` from "Ana"; ``telegram:-100123`` from "telegram" only when no chat is named).
    An email (``Name <local@domain>`` too) is judged by its address alone: the full address, or a
    specific local-part or domain word; display-name words and common request words never count."""
    text = target.strip().lower()
    if not text:
        return True
    address = parseaddr(text)[1]
    local, at, domain = address.partition("@")
    if local and at and domain:  # an email address; "@handle" is a username, judged below
        labels = domain.split(".")
        tokens = _WORD_RE.findall(local) + _WORD_RE.findall(" ".join(labels[:-1] or labels))
        return _written(address, request) or any(_identifies(token, words) for token in tokens)
    if _written(text, request):
        return True
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 7 and any(len(run) >= 7 and (run.endswith(digits) or digits.endswith(run))
                                for run in (re.sub(r"\D", "", m) for m in re.findall(r"\+?[\d][\d\s().-]{5,}\d", request))):
        return True
    if "://" in text:
        return False  # a URL must appear as written
    if ":" in text:
        platform, _, chat = text.partition(":")
        text = chat or platform
    return any(_identifies(token, words) for token in _WORD_RE.findall(text))


def outside_request(tool_name: str, args: Any) -> Optional[tuple[str, str]]:
    """``(card reason, rule key)`` when this consequential call names a target the turn's request did
    not, else None (check off, not consequential, no readable target, or no typed request)."""
    if not is_consequential(tool_name) or not request_scope_enabled():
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
