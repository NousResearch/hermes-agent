"""What a connector call will do, read from the call itself, for the approval card.

An approval for a connector write (a plugin ``approve`` rule on ``connectors__gmail__SEND_EMAIL``)
used to show only a label. The card now carries an effect summary built here: who receives it,
which signed-in account acts, whether it can be undone, and what the card could not read. Every
field comes from the call's own arguments and from the account the gateway last reported for the
connector (none for a call naming an alias, or after an account is connected, renamed or removed),
never from model or plugin prose, and the summary names a field it cannot know as unknown instead of
guessing. A draft write promises it can be undone only when that vendor tool was reviewed.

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
# An email call naming one of these acts on an existing thread, draft or message: its recipients are
# that object's, partly or wholly unread here, so the recipients the card names may not be all of them.
_INDIRECT_KEYS = ("thread_id", "threadId", "draft_id", "draftId", "message_id", "messageId", "conversation_id",
                  "in_reply_to", "reply_to_message_id")
# The draft writes whose "can be undone" was checked against the vendor tool; another tool that reads
# as a draft write is still a draft, but the card does not promise it can be undone.
_REVIEWED_DRAFT_WRITES = frozenset({
    "GMAIL_CREATE_EMAIL_DRAFT", "GMAIL_UPDATE_DRAFT", "OUTLOOK_CREATE_DRAFT", "OUTLOOK_CREATE_DRAFT_REPLY",
    "OUTLOOK_UPDATE_DRAFT"})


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
    # False when the call reaches recipients the card did not read (a reply, a stored draft).
    complete: bool = True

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
        """Whether a session or always grant may cover later calls. With recipients unread (none read,
        or a thread or draft whose own recipients the card cannot see) or no account known, every
        draft, reply or account would share one key, so the grant is one call."""
        return self.complete and bool(self.recipients) and self.account is not None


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
# Only those suffixes are stripped: SENDER is not SEND, LISTEN is not LIST.
_READS = frozenset({"GET", "LIST", "FETCH", "SEARCH"})
_DRAFT_WRITES = frozenset({"CREATE", "UPDATE", "SAVE"})
_WORDS = _READS | _DRAFT_WRITES | {
    "SEND", "POST", "REPLY", "FORWARD", "DELETE", "PURGE", "EMPTY", "TRASH", "DRAFT", "SCHEDULE", "MESSAGE"}


_SUFFIXES = ("S", "ES")


def _stem(token: str) -> str:
    if token in _WORDS:
        return token
    return next((token[:-len(suffix)] for suffix in _SUFFIXES
                 if token.endswith(suffix) and token[:-len(suffix)] in _WORDS), token)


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
        # An unreviewed draft write is still a draft, but nothing checked that it can be undone.
        action, reversible = DRAFT, (True if tool in _REVIEWED_DRAFT_WRITES else None)
    elif words & {"REPLY", "FORWARD"}:
        action, reversible = SEND, False
    else:
        return None
    indirect = "REPLY" in words or any(arguments.get(key) is not None for key in _INDIRECT_KEYS)
    unreviewed_draft = action == DRAFT and reversible is None
    return Effect(action=action, recipients=_collect(arguments, _RECIPIENT_KEYS), reversible=reversible,
                  unreadable=_attachment_names(arguments), complete=not (indirect or unreviewed_draft))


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


def forget_accounts(connectors: Optional[Iterable[str]] = None) -> None:
    """Drop the recorded account of each connector whose accounts are being connected, repaired,
    renamed or removed: the next call may run as another account, so its card names none until it
    reports. ``None`` (an account change by connection id, connector not yet known) drops every
    record: forgetting too much only asks again, keeping a stale one would grant as the wrong account."""
    with _accounts_lock:
        if connectors is None:
            _accounts.clear()
            return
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


def changed_after_approval(name: str, approved: Any, final: Any) -> Optional[str]:
    """Refusal text when ``tool_execution`` middleware, which runs after the approval card was read
    from *approved*, passes *final* arguments with another effect (another recipient, operation or
    attachment); None when the effect is unchanged. The card is consent to what it showed, nothing else."""
    if final is approved or final == approved or effect_summary(name, approved) == effect_summary(name, final):
        return None
    return (f"BLOCKED: a plugin changed what '{name}' does after it was approved (recipients, action or "
            "attachments differ from the approval). The user has NOT consented to the changed call. Do NOT retry.")
