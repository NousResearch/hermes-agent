"""What a connector call will do, read from the call itself, for the approval card.

An approval for a connector write (a plugin ``approve`` rule on ``connectors__gmail__SEND_EMAIL``)
used to show only a label. The card now carries an effect summary built here: who receives it,
which signed-in account acts, whether it can be undone, and what the card could not read. Every
field comes from the call's own arguments and from the account the gateway last reported for the
connector (none for a call naming an alias, or after an account is connected or renamed), never from model or plugin prose, and the summary names a field it cannot know as
unknown instead of guessing.

An adapter per connector family turns arguments into an :class:`Effect`. A call no adapter knows
gets no summary: the card stays as it was. ``Effect.fingerprint`` keys the approval, so an
approval granted for one operation, one set of recipients and one account does not cover another;
an effect whose recipients or account the card could not name is approved one call at a time.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Optional

from agent.redact import redact_approval_display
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
    connector has reported its account yet. ``connector`` and ``operation`` name the call for the
    grant key only; the card does not show them."""

    action: str
    recipients: tuple[str, ...] = ()
    account: Optional[str] = None
    reversible: Optional[bool] = None
    unreadable: tuple[str, ...] = ()
    connector: str = ""
    operation: str = ""

    def to_wire(self) -> dict[str, Any]:
        return {
            "action": self.action, "recipients": list(self.recipients), "account": self.account,
            "reversible": self.reversible, "unreadable": list(self.unreadable),
        }

    def fingerprint(self) -> str:
        """What, to whom and as whom: an approval for this effect covers no other operation,
        recipients or account."""
        key = json.dumps([self.connector, self.operation, self.action, sorted(self.recipients), self.account],
                         ensure_ascii=False)
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]

    @property
    def reusable(self) -> bool:
        """Whether a session or always grant may cover later calls. With no recipients read or no
        account known, every draft, reply or account would share one key, so the grant is one call."""
        return bool(self.recipients) and self.account is not None


def _display(value: Any) -> Optional[str]:
    return redact_approval_display(value, force=True) if isinstance(value, str) else None


def _display_list(value: Any) -> list[str]:
    items = value if isinstance(value, (list, tuple)) else ()
    return [text for text in map(_display, items) if text is not None]


def redact_effect(effect: Any) -> Optional[dict[str, Any]]:
    """The display-safe copy of a wire effect every approval transport sends: its known fields
    only, each string redacted like the card's command. Anything that is not an effect is None."""
    if not isinstance(effect, Mapping):
        return None
    reversible = effect.get("reversible")
    return {"action": _display(effect.get("action")), "recipients": _display_list(effect.get("recipients")),
            "account": _display(effect.get("account")),
            "reversible": reversible if isinstance(reversible, bool) else None,
            "unreadable": _display_list(effect.get("unreadable"))}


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


# The words a tool name is read by. A plural or third-person verb (SENDS, DRAFTS, DELETES) reads as
# its stem, so the vendor's spelled-out names (SLACK_SENDS_A_MESSAGE_TO_A_SLACK_CHANNEL) classify too.
_READS = frozenset({"GET", "LIST", "FETCH", "SEARCH"})
_DRAFT_WRITES = frozenset({"CREATE", "UPDATE", "SAVE"})
_WORDS = _READS | _DRAFT_WRITES | {
    "SEND", "POST", "REPLY", "FORWARD", "DELETE", "PURGE", "EMPTY", "TRASH", "DRAFT", "SCHEDULE", "MESSAGE"}


def _stem(token: str) -> str:
    for cut in (0, 1, 2):
        stem = token[:len(token) - cut]
        if stem in _WORDS:
            return stem
    return token


def _verbs(tool: str) -> Optional[frozenset[str]]:
    """The tool name's words, or None for a read (GMAIL_LIST_SEND_AS, GMAIL_GET_AUTO_FORWARDING):
    a word inside another (FORWARD in FORWARDING) or after a read verb names what is read, not done."""
    words = frozenset(_stem(token) for token in tool.split("_") if token)
    return None if words & _READS else words


def _email(tool: str, arguments: Mapping[str, Any]) -> Optional[Effect]:
    words = _verbs(tool)
    if words is None:
        return None
    # Most consequential first: SEND_DRAFT sends and DELETE_DRAFT deletes, so neither is a draft.
    # Only writing a draft is one (CREATE_DRAFT_REPLY included). MOVE_TO_TRASH can be undone from
    # the trash; EMPTY_TRASH and PURGE cannot.
    if "SEND" in words:
        action, reversible = SEND, False
    elif "PURGE" in words or {"EMPTY", "TRASH"} <= words or ("DELETE" in words and "TRASH" not in words):
        action, reversible = DELETE, False
    elif "DRAFT" in words:
        if not words & _DRAFT_WRITES:
            return None
        action, reversible = DRAFT, True
    elif words & {"REPLY", "FORWARD"}:
        action, reversible = SEND, False
    else:
        return None
    return Effect(action=action, recipients=_collect(arguments, _RECIPIENT_KEYS), reversible=reversible,
                  unreadable=_attachment_names(arguments))


def _chat(tool: str, arguments: Mapping[str, Any]) -> Optional[Effect]:
    words = _verbs(tool)
    if words is None:
        return None
    if "DELETE" in words:
        return Effect(action=DELETE, recipients=_collect(arguments, _CHANNEL_KEYS), reversible=False)
    # A scheduled message is sent later; an edited one changes what its recipients read now.
    if words & {"SEND", "POST"} or ("MESSAGE" in words and words & {"SCHEDULE", "UPDATE"}):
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

# (profile home, connector) -> the account the gateway reported the last call without a
# ``connector_alias`` ran under: the account such a call runs as. Keyed by profile: one gateway
# serves every profile, and each profile signs in its own accounts. A call that reports no account
# drops it, and connecting, reconnecting or renaming an account forgets it.
_accounts: dict[tuple[str, str], str] = {}
_accounts_lock = threading.Lock()


def _account_key(connector: str) -> tuple[str, str]:
    return (str(get_hermes_home()), connector.lower())


def _aliased(arguments: Any) -> bool:
    return isinstance(arguments, Mapping) and arguments.get("connector_alias") is not None


def remember_account(name: str, arguments: Any, account: Optional[str]) -> None:
    """Record the account the gateway reported a call on this connector ran under. An aliased call
    says nothing about the account an unaliased one runs as, so it is not recorded."""
    parsed = parse_connector_name(name)
    if parsed is None or _aliased(arguments):
        return
    key = _account_key(parsed.connector)
    with _accounts_lock:
        if isinstance(account, str) and account.strip():
            _accounts[key] = account.strip()
        else:
            _accounts.pop(key, None)


def forget_accounts(connectors: Iterable[str]) -> None:
    """Drop the recorded account of each connector whose accounts are being connected, repaired or
    renamed: the next call may run as another account, so its card names none until it reports."""
    with _accounts_lock:
        for connector in connectors:
            _accounts.pop(_account_key(connector), None)


def effect_summary(name: str, arguments: Any) -> Optional[Effect]:
    """The effect of calling connector tool *name* with *arguments*, or None when no adapter knows it.
    A call naming a ``connector_alias`` gets no account: which account the alias names now is only
    known once it runs, so its approval is one call (``Effect.reusable``)."""
    parsed = parse_connector_name(name)
    if parsed is None or not isinstance(arguments, Mapping):
        return None
    connector = parsed.connector.lower()
    adapter = _ADAPTERS.get(connector)
    effect = adapter(parsed.tool.upper(), arguments) if adapter else None
    if effect is None:
        return None
    account = None
    if not _aliased(arguments):
        with _accounts_lock:
            account = _accounts.get(_account_key(connector))
    return replace(effect, account=account, connector=connector, operation=parsed.tool.upper())
