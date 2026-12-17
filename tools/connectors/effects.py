"""What a connector call will do, read from the call itself, for the approval card.

An approval for a connector write (a plugin ``approve`` rule on ``connectors__gmail__SEND_EMAIL``)
used to show only a label. The card now carries an effect summary built here: who receives it,
which signed-in account acts, whether it can be undone, and what the card could not read. Every
field comes from the call's own arguments and from the account the gateway last reported for the
connector, never from model or plugin prose, and the summary names a field it cannot know as
unknown instead of guessing.

An adapter per connector family turns arguments into an :class:`Effect`. A call no adapter knows
gets no summary: the card stays as it was. ``Effect.fingerprint`` keys the approval, so an
approval granted for one set of recipients and one account does not cover another.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from hermes_constants import get_hermes_home
from tools.connectors.gateway.names import parse_connector_name

SEND = "send"
DRAFT = "draft"
DELETE = "delete"

_RECIPIENT_KEYS = ("to", "recipient", "recipient_email", "recipients", "cc", "bcc", "extra_recipients")
_ATTACHMENT_KEYS = ("attachment", "attachments", "file", "files")
_CHANNEL_KEYS = ("channel", "channel_id", "channel_name", "conversation", "user", "user_id")


@dataclass(frozen=True)
class Effect:
    """``reversible`` is None when the adapter cannot tell; ``account`` is None when no call on this
    connector has reported its account yet."""

    action: str
    recipients: tuple[str, ...] = ()
    account: Optional[str] = None
    reversible: Optional[bool] = None
    unreadable: tuple[str, ...] = ()

    def to_wire(self) -> dict[str, Any]:
        return {
            "action": self.action, "recipients": list(self.recipients), "account": self.account,
            "reversible": self.reversible, "unreadable": list(self.unreadable),
        }

    def fingerprint(self) -> str:
        """Who and as whom: an approval for this effect covers no other recipients or account."""
        key = json.dumps([self.action, sorted(self.recipients), self.account], ensure_ascii=False)
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _strings(value: Any) -> list[str]:
    """Addresses as written: a list, or one string split on commas and semicolons."""
    if isinstance(value, str):
        return [part.strip() for part in re.split(r"[,;]", value) if part.strip()]
    if isinstance(value, (list, tuple)):
        found: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                item = item.get("email") or item.get("address") or item.get("name")
            found.extend(_strings(item))
        return found
    return []


def _collect(arguments: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for key in keys:
        for value in _strings(arguments.get(key)):
            seen.setdefault(value, None)
    return tuple(seen)


def _attachment_names(arguments: Mapping[str, Any]) -> tuple[str, ...]:
    """The card shows no attachment's contents, so every attachment is named as unread."""
    names: list[str] = []
    for key in _ATTACHMENT_KEYS:
        value = arguments.get(key)
        items = value if isinstance(value, (list, tuple)) else [value] if value else []
        for item in items:
            if isinstance(item, Mapping):
                item = item.get("name") or item.get("filename") or item.get("path") or item.get("s3key") or "attachment"
            if isinstance(item, str) and item.strip():
                names.append(item.strip().rsplit("/", 1)[-1])
    return tuple(names)


def _email(tool: str, arguments: Mapping[str, Any]) -> Optional[Effect]:
    if "DRAFT" in tool:
        action, reversible = DRAFT, True
    elif "SEND" in tool or "REPLY" in tool or "FORWARD" in tool:
        action, reversible = SEND, False
    elif "DELETE" in tool and "TRASH" not in tool:
        action, reversible = DELETE, False
    else:
        return None
    return Effect(action=action, recipients=_collect(arguments, _RECIPIENT_KEYS), reversible=reversible,
                  unreadable=_attachment_names(arguments))


def _chat(tool: str, arguments: Mapping[str, Any]) -> Optional[Effect]:
    if "DELETE" in tool:
        return Effect(action=DELETE, recipients=_collect(arguments, _CHANNEL_KEYS), reversible=False)
    if "SEND" in tool or "POST" in tool:
        # A posted message can be deleted later, but the recipients may already have read it.
        return Effect(action=SEND, recipients=_collect(arguments, _CHANNEL_KEYS), reversible=False,
                      unreadable=_attachment_names(arguments))
    return None


# Connector slug -> adapter. A slug not listed gets no summary.
_ADAPTERS: dict[str, Callable[[str, Mapping[str, Any]], Optional[Effect]]] = {
    "gmail": _email,
    "outlook": _email,
    "slack": _chat,
}

# (profile home, connector) -> the account the gateway last reported a call ran under. Keyed by
# profile: one gateway serves every profile, and each profile signs in its own accounts.
_accounts: dict[tuple[str, str], str] = {}
_accounts_lock = threading.Lock()


def _account_key(connector: str) -> tuple[str, str]:
    return (str(get_hermes_home()), connector.lower())


def remember_account(name: str, account: Optional[str]) -> None:
    """Record the account the gateway reported a call on this connector ran under."""
    parsed = parse_connector_name(name)
    if parsed is None or not isinstance(account, str) or not account.strip():
        return
    with _accounts_lock:
        _accounts[_account_key(parsed.connector)] = account.strip()


def effect_summary(name: str, arguments: Any) -> Optional[Effect]:
    """The effect of calling connector tool *name* with *arguments*, or None when no adapter knows it."""
    parsed = parse_connector_name(name)
    if parsed is None or not isinstance(arguments, Mapping):
        return None
    connector = parsed.connector.lower()
    adapter = _ADAPTERS.get(connector)
    effect = adapter(parsed.tool.upper(), arguments) if adapter else None
    if effect is None:
        return None
    with _accounts_lock:
        account = _accounts.get(_account_key(connector))
    return Effect(action=effect.action, recipients=effect.recipients, account=account,
                  reversible=effect.reversible, unreadable=effect.unreadable)
