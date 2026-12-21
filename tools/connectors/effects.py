"""What a connector call will do, read from the call itself, for the approval card.

An approval for a connector write (a plugin ``approve`` rule on ``connectors__gmail__SEND_EMAIL``)
used to show only a label. The card now carries an effect summary built here: who receives it,
which signed-in account acts, whether it can be undone, and what the card could not read. Every
field comes from the call's own arguments and from the account the gateway last reported for the
connector (none for a call naming an alias, or after an account is connected, renamed or removed),
never from model or plugin prose, and the summary names a field it cannot know as unknown instead of
guessing. A draft write promises it can be undone only when that vendor tool was reviewed.
A recipient the card could not read (an address object with no address) leaves the effect
incomplete and is named among what the card did not read.

An adapter per connector family turns arguments into an :class:`Effect`. A call no adapter knows
gets no summary: the card stays as it was. ``Effect.fingerprint`` keys the approval, so an
approval granted for one operation, one set of recipients and one account does not cover another;
an effect whose recipients or account the card could not name is approved one call at a time.

An approval is consent to what the card showed. :class:`ApprovalSnapshot` freezes that effect and
the arguments that select whom and what it reaches before ``tool_execution`` middleware runs, so a
middleware that rewrites the call (in place or not) cannot widen it past the approval. It also binds
the account the card named to the record it was read from: an account change while the card was
pending, or before the call runs, refuses the call. The agent loop asks in its own pre_tool_call
pass and binds the snapshot (:func:`enforcing`) around the dispatch.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

from agent.redact import redact_approval_display
from hermes_constants import get_hermes_home
from tools.connectors.gateway.names import parse_connector_name

SEND = "send"
DRAFT = "draft"
DELETE = "delete"

# Gmail names its recipients to/cc/bcc; Outlook names them to_email/cc_emails/bcc_emails on a send and
# to_recipients/cc_recipients/bcc_recipients on a draft.
_RECIPIENT_KEYS = ("to", "recipient", "recipient_email", "recipients", "cc", "bcc", "extra_recipients",
                   "to_email", "cc_emails", "bcc_emails", "to_recipients", "cc_recipients", "bcc_recipients")
_ATTACHMENT_KEYS = ("attachment", "attachments", "file", "files")
_CHANNEL_KEYS = ("channel", "channel_id", "channel_name", "conversation", "user", "user_id")
# An email call naming one of these acts on an existing thread, draft or message: its recipients are
# that object's, partly or wholly unread here, so the recipients the card names may not be all of them.
_INDIRECT_KEYS = ("thread_id", "threadId", "draft_id", "draftId", "message_id", "messageId", "conversation_id",
                  "in_reply_to", "reply_to_message_id")
# The draft writes whose "can be undone" was checked against the vendor tool, by connector and the
# tool name without its vendor prefix: the model calls connectors__gmail__CREATE_EMAIL_DRAFT as often
# as connectors__gmail__GMAIL_CREATE_EMAIL_DRAFT. Another tool that reads as a draft write is still a
# draft, but the card does not promise it can be undone.
_REVIEWED_DRAFT_WRITES = frozenset({
    ("gmail", "CREATE_EMAIL_DRAFT"), ("gmail", "UPDATE_DRAFT"), ("outlook", "CREATE_DRAFT"),
    ("outlook", "CREATE_DRAFT_REPLY"), ("outlook", "UPDATE_DRAFT")})
# The arguments that choose whom, what or as whom a call acts on. An approved call whose middleware
# changes any of them is refused, even when the card's summary of the change would read the same.
# Slack's ``ts``/``thread_ts`` pick the message an update or delete acts on, or the thread a post joins.
_SELECTOR_KEYS = (_RECIPIENT_KEYS + _ATTACHMENT_KEYS + _CHANNEL_KEYS + _INDIRECT_KEYS
                  + ("connector_alias", "account", "account_id", "connection_id", "from", "from_email",
                     "ts", "thread_ts"))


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
    # The version of the connector's account record ``account`` was read at (:func:`_account_version`):
    # an approval of a named account holds only while that record is unchanged. Not part of the effect.
    account_version: Optional[tuple[int, int]] = field(default=None, compare=False, repr=False)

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

    def decision_scope(self) -> str:
        """What, besides :meth:`fingerprint`, a pending decision must share to cover this call: the
        account record the card read the account from ("" when it named none). In-process only
        (versions restart with the process): it scopes a waiting card, never a stored grant, whose key
        stays :meth:`fingerprint` so a valid session or always grant keeps covering the account by name."""
        if self.account is None or self.account_version is None:
            return ""
        return f"\x00account-record:{self.account_version[0]}.{self.account_version[1]}"

    def account_current(self) -> bool:
        """Whether the account this effect named is still the connector's account record it was read
        from. An effect naming no account names nothing that can go stale."""
        if self.account is None:
            return True
        key = _account_key(self.connector)
        with _accounts_lock:
            return _accounts.get(key) == self.account and _account_version(key) == self.account_version

    def stale_answer(self) -> Optional[str]:
        """The refusal for an answer that lands after the account this card named changed, or None.
        The approval gate reads it before persisting anything, so a stale answer covers neither this
        call nor, as a session or always rule, any later one."""
        if self.account_current():
            return None
        return ("BLOCKED: the approval for this action was given on a card naming an account that changed "
                "before the answer arrived. The user has NOT consented to it as the current account, and no "
                "session or always rule was saved. Do NOT retry without telling the user.")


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


def _address(item: Mapping[str, Any]) -> Any:
    """One address object: ``{"email": ...}``, ``{"address": ...}`` or Outlook's
    ``{"emailAddress": {"address": ...}}``. A display name is not an address: an object naming only
    ``name`` reaches someone the card cannot name, so it is read as no address."""
    nested = item.get("emailAddress") or item.get("email_address")
    if isinstance(nested, Mapping):
        item = nested
    return item.get("email") or item.get("address")


def _strings(value: Any) -> tuple[list[str], bool]:
    """Addresses as written (a list, or one string split on commas and semicolons), and whether
    every one present was read: an object with no address, or a value of another type, is not."""
    if value is None:
        return [], True
    if isinstance(value, str):
        return [part.strip() for part in re.split(r"[,;]", value) if part.strip()], True
    if isinstance(value, Mapping):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return [], False
    found: list[str] = []
    read = True
    for item in value:
        addresses, item_read = _strings(_address(item) if isinstance(item, Mapping) else item)
        found.extend(addresses)
        read = read and item_read and bool(addresses)
    return found, read


def _collect(arguments: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[tuple[str, ...], bool]:
    seen: dict[str, None] = {}
    read = True
    for key in keys:
        values, key_read = _strings(arguments.get(key))
        read = read and key_read
        for value in values:
            seen.setdefault(value, None)
    return tuple(seen), read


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


def _email(connector: str, tool: str, arguments: Mapping[str, Any]) -> Optional[Effect]:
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
        action, reversible = DRAFT, (True if (connector, tool) in _REVIEWED_DRAFT_WRITES else None)
    elif words & {"REPLY", "FORWARD"}:
        action, reversible = SEND, False
    else:
        return None
    indirect = "REPLY" in words or any(arguments.get(key) is not None for key in _INDIRECT_KEYS)
    unreviewed_draft = action == DRAFT and reversible is None
    recipients, read = _collect(arguments, _RECIPIENT_KEYS)
    unreadable = _attachment_names(arguments) + (() if read else ("some recipients",))
    if indirect:
        # The thread or draft holds recipients the call does not name: the card must not show the
        # named ones (a CC, say) as the whole destination.
        drafted = "DRAFT" in words or any(arguments.get(key) is not None for key in ("draft_id", "draftId"))
        unreadable += ("draft recipients" if drafted else "thread recipients",)
    return Effect(action=action, recipients=recipients, reversible=reversible, unreadable=unreadable,
                  complete=read and not (indirect or unreviewed_draft))


def _chat(connector: str, tool: str, arguments: Mapping[str, Any]) -> Optional[Effect]:
    words = _verbs(tool)
    if words is None:
        return None
    channels, read = _collect(arguments, _CHANNEL_KEYS)
    unread = () if read else ("some recipients",)
    if "DELETE" in words:
        return Effect(action=DELETE, recipients=channels, reversible=False, unreadable=unread, complete=read)
    # A scheduled message is sent later; an edited one changes what its recipients read now.
    if words & {"SEND", "POST"} or ("MESSAGE" in words and words & {"SCHEDULE", "UPDATE"}):
        # A posted message can be deleted later, but the recipients may already have read it.
        return Effect(action=SEND, recipients=channels, reversible=False,
                      unreadable=_attachment_names(arguments) + unread, complete=read)
    return None


def _canonical_tool(connector: str, tool: str) -> str:
    """The tool name without its vendor prefix (GMAIL_CREATE_EMAIL_DRAFT -> CREATE_EMAIL_DRAFT)."""
    prefix = f"{connector.upper()}_"
    return tool.removeprefix(prefix)


# Connector slug -> adapter, called with the slug and the vendor-stripped tool name. A slug not
# listed gets no summary.
_ADAPTERS: dict[str, Callable[[str, str, Mapping[str, Any]], Optional[Effect]]] = {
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
# (profile home, connector) -> forgets of that record. With ``_cleared`` it is the invalidation token a
# call reads at its start (:func:`account_generation`): it reports its account only if neither changed,
# so a call that began before that record's account change cannot restore the account the change made
# obsolete, while another connector's change (or another call's report) leaves its report standing.
_forgets: dict[tuple[str, str], int] = {}
# Per-connector record versions: bumped whenever a connector's recorded account changes or is
# forgotten (``_cleared`` when every record is). A card's account is bound to the version it was read
# at, so an approval pending across an account change (even one back to the same name) is refused.
_versions: dict[tuple[str, str], int] = {}
_cleared = 0


def _account_version(key: tuple[str, str]) -> tuple[int, int]:
    """Caller holds ``_accounts_lock``."""
    return (_cleared, _versions.get(key, 0))


def _bump(key: tuple[str, str]) -> None:
    """Caller holds ``_accounts_lock``."""
    _versions[key] = _versions.get(key, 0) + 1


def _forget_token(key: tuple[str, str]) -> tuple[int, int]:
    """Caller holds ``_accounts_lock``."""
    return (_cleared, _forgets.get(key, 0))


def account_generation(name: str) -> tuple[int, int]:
    """The invalidation token a call on connector tool *name* reads before it runs and hands to
    :func:`remember_account`: scoped to this profile's record for that connector, plus the global clear."""
    parsed = parse_connector_name(name)
    with _accounts_lock:
        return _forget_token(_account_key(parsed.connector)) if parsed else (_cleared, 0)


def _account_key(connector: str) -> tuple[str, str]:
    return (str(get_hermes_home()), connector.lower())


def _aliased(arguments: Any) -> bool:
    return isinstance(arguments, Mapping) and arguments.get("connector_alias") is not None


def remember_account(name: str, arguments: Any, account: Optional[str], generation: tuple[int, int]) -> None:
    """Record the account the gateway reported a call on this connector ran under. An aliased call
    says nothing about the account an unaliased one runs as, so it is not recorded; nor is a call
    that started before this record was last forgotten or every record cleared (*generation* is
    :func:`account_generation` at its start)."""
    parsed = parse_connector_name(name)
    if parsed is None or _aliased(arguments):
        return
    key = _account_key(parsed.connector)
    with _accounts_lock:
        if generation != _forget_token(key):
            return
        account = account.strip() if isinstance(account, str) and account.strip() else None
        if _accounts.get(key) == account:
            return
        _bump(key)
        if account is None:
            _accounts.pop(key, None)
        else:
            _accounts[key] = account


def forget_accounts(connectors: Optional[Iterable[str]] = None) -> None:
    """Drop the recorded account of each connector whose accounts are being connected, repaired,
    renamed or removed: the next call may run as another account, so its card names none until it
    reports. ``None`` (an account change by connection id, connector not yet known) drops every
    record: forgetting too much only asks again, keeping a stale one would grant as the wrong account.
    Called when an account change starts and again when it settles, since a call may report between."""
    global _cleared
    with _accounts_lock:
        if connectors is None:
            _cleared += 1
            _accounts.clear()
            return
        for connector in connectors:
            key = _account_key(connector)
            _bump(key)
            _forgets[key] = _forgets.get(key, 0) + 1
            _accounts.pop(key, None)


def effect_summary(name: str, arguments: Any) -> Optional[Effect]:
    """The effect of calling connector tool *name* with *arguments*, or None when no adapter knows it.
    A call naming a ``connector_alias`` gets no account: which account the alias names now is only
    known once it runs, so its approval is one call (``Effect.reusable``)."""
    parsed = parse_connector_name(name)
    if parsed is None or not isinstance(arguments, Mapping):
        return None
    connector = parsed.connector.lower()
    adapter = _ADAPTERS.get(connector)
    effect = adapter(connector, _canonical_tool(connector, parsed.tool.upper()), arguments) if adapter else None
    if effect is None:
        return None
    account = version = None
    if not _aliased(arguments):
        key = _account_key(connector)
        with _accounts_lock:
            account, version = _accounts.get(key), _account_version(key)
    return replace(effect, account=account, account_version=version, connector=connector,
                   operation=parsed.tool.upper())


# The effects the pre_tool_call approval gate approved for the call being checked, bound by the
# caller around that check (``approvals_checked``); unbound, approvals are not recorded.
_approved: ContextVar[Optional[list[Effect]]] = ContextVar("connector_approved_effects", default=None)


@contextmanager
def approvals_checked() -> Iterator[list[Effect]]:
    """Collect the effects approved while the body runs: empty when no approval card was checked."""
    approved: list[Effect] = []
    token = _approved.set(approved)
    try:
        yield approved
    finally:
        _approved.reset(token)


def note_approved(effect: Effect) -> None:
    """Record that a human approved *effect* for the call whose approvals are being collected."""
    approved = _approved.get()
    if approved is not None:
        approved.append(effect)


def _selectors(arguments: Mapping[str, Any]) -> str:
    """The arguments choosing whom, what and as whom, as canonical JSON: an immutable copy no later
    in-place edit of *arguments* reaches."""
    chosen = {key: arguments[key] for key in _SELECTOR_KEYS if key in arguments}
    return json.dumps(chosen, sort_keys=True, ensure_ascii=False, default=repr)


@dataclass(frozen=True)
class ApprovalSnapshot:
    """What a human approved, frozen before ``tool_execution`` middleware runs. The account is the
    gateway's last report, not part of the call: a card that named one holds only while that report
    stands, so an account change while the card was pending (connect, reconnect, rename, remove, or a
    call reporting another account or none) refuses the call. A card that named no account keeps none."""

    name: str
    effect: Effect
    selectors: str

    @classmethod
    def capture(cls, name: str, arguments: Mapping[str, Any], approved: Effect) -> ApprovalSnapshot:
        return cls(name=name, effect=approved, selectors=_selectors(arguments))

    @classmethod
    def of(cls, name: str, arguments: Any, approved: list[Effect]) -> Optional[ApprovalSnapshot]:
        """The snapshot of the last effect :func:`approvals_checked` collected, or None if none was."""
        return cls.capture(name, arguments, approved[-1]) if approved and isinstance(arguments, Mapping) else None

    def changed_by(self, final: Any) -> Optional[str]:
        """Refusal text when the *final* arguments middleware passes on differ from the approval in
        effect (recipients, operation, attachments) or in what they select (thread, draft, message,
        account, recipient lists); None when they are the call the human approved."""
        effect = effect_summary(self.name, final)
        if not (isinstance(final, Mapping) and effect is not None
                and replace(effect, account=None) == replace(self.effect, account=None)
                and _selectors(final) == self.selectors):
            return (f"BLOCKED: a plugin changed what '{self.name}' does after it was approved (recipients, action, "
                    "attachments or the thread, draft, message or account it acts on differ from the approval). "
                    "The user has NOT consented to the changed call. Do NOT retry.")
        # Selectors (connector_alias included) are equal here, so the approved effect's own record is the one
        # this call reads: the same predicate the gate applied to the answer (:meth:`Effect.account_current`).
        return self.account_refusal()

    def account_refusal(self) -> Optional[str]:
        """The refusal when the account record the card named changed since it was read, or None.
        Dispatch passes it down as the last check before the call is sent (after files are staged,
        and again before a literal-name retry), so a change Hermes recorded meanwhile sends nothing."""
        if self.effect.account_current():
            return None
        return (f"BLOCKED: the account '{self.name}' acts as changed after it was approved and before it ran. "
                "The user approved it as the account Hermes had recorded then, not the current one. "
                "Do NOT retry without telling the user.")


# The approval the agent loop's own pre_tool_call gate froze for the call it is dispatching: that gate
# runs outside ``handle_function_call`` (which then skips its hook), so the snapshot rides in here.
_enforced: ContextVar[Optional[ApprovalSnapshot]] = ContextVar("connector_enforced_approval", default=None)


@contextmanager
def enforcing(snapshot: Optional[ApprovalSnapshot]) -> Iterator[None]:
    """Bind *snapshot* while the approved call (its middleware and dispatch) runs. None keeps what an
    outer gate bound: an inner pass that asked nothing does not lift the outer approval."""
    if snapshot is None:
        yield
        return
    token = _enforced.set(snapshot)
    try:
        yield
    finally:
        _enforced.reset(token)


def enforced(name: str) -> Optional[ApprovalSnapshot]:
    """The bound snapshot when it is for tool *name*; a nested call to another tool is not that approval."""
    snapshot = _enforced.get()
    return snapshot if snapshot is not None and snapshot.name == name else None
