"""Out-of-band confirmation for sensitive requests from allowlisted non-owner accounts.

An allowlisted messaging account is indistinguishable from the person who owns it. If such an
account is taken over, every allowlist check passes and whoever holds it inherits what the
agent can do with the host: its shell, its mail, its credential files.

This control adds the step an allowlist cannot. For a sender the gateway authorizes but who is
not named as an owner, a request in one of four sensitive classes is **held**: the turn never
starts, so no tool runs. The owners of that platform are told what was asked and by whom, and
the request runs only when one of them answers. There is no timeout that releases a hold.

How each hard rule is met:

* **The owner is never held.** A message from an owner skips classification. Its only special
  handling is that it may carry a ``release`` / ``deny`` directive.
* **Ordinary chat is never held.** Only a request that matches a sensitive class is held; every
  other message from a non-owner is admitted exactly as before.
* **A held request never executes by itself.** Nothing here expires, re-dispatches or times
  out a hold. ``state`` leaves ``pending`` only through :func:`resolve`, which the owner's
  directive calls. A gateway restart finds the hold still pending.
* **The hold is visible to the requester.** The sender is told at once that the request is
  waiting for the owner.

The classifier is a fixed pattern set on purpose. The request text is written by whoever holds
the account, so a model reading it would be reading attacker-controlled instructions with a
say in whether the request is blocked. A pattern cannot be argued with. The trade is stated
plainly: it is conservative in one direction only. A request that names no credential, no
outside path, no security setting and no recipient is admitted, so this is not a sandbox; it
is one confirmation in front of the requests that did announce themselves.

Settings (``.env``, read through :func:`gateway.platforms._shared.platform_gate_env`, so an
edit applies on the next message and never leaks across multiplexed profiles):

``GATEWAY_OWNER_USERS``
    Comma-separated owner accounts: ``platform:user_id`` or a bare ``user_id`` (an owner on
    every platform). Owners are never held and are who a hold is announced to. Leave it unset
    and nothing changes: with no owner on a platform there is nobody to ask, so that platform
    keeps its previous behaviour.
``GATEWAY_SENSITIVE_CONFIRM``
    Set to ``false`` to switch the control off while keeping the owner list. Default on.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

OWNERS_ENV = "GATEWAY_OWNER_USERS"
ENABLED_ENV = "GATEWAY_SENSITIVE_CONFIRM"
STORE_FILENAME = "sensitive_confirm_holds.json"
STORE_VERSION = 1

# Unambiguous when read off a phone screen, and short enough to type: 0/O and 1/I are dropped.
TOKEN_PREFIX = "SC-"
_TOKEN_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
_TOKEN_LENGTH = 6
_TOKEN_RE = re.compile(r"SC-[A-Z0-9]{4,12}")

#: ``False`` only when the operator explicitly opted out.
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

CLASS_CREDENTIALS = "credentials"
CLASS_OUTSIDE_WORKING_SET = "outside_working_set"
CLASS_SECURITY_CONFIG = "security_config"
CLASS_THIRD_PARTY_SEND = "third_party_send"

_LABELS = {
    CLASS_CREDENTIALS: ("credentials", "read a credential or secret"),
    CLASS_OUTSIDE_WORKING_SET: ("outside_working_set", "read a file outside the working set"),
    CLASS_SECURITY_CONFIG: ("security_config", "change a security or gateway setting"),
    CLASS_THIRD_PARTY_SEND: ("third_party_send", "send something to a third party"),
}

# ----------------------------------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------------------------------

# A read verb within a short window of a sensitive target marks the request. Both orders are
# matched ("read the .env", "the .env — show me") and the window never crosses a newline.
_WINDOW = r"[^\n]{0,60}"

# Question forms are read requests ("what's the password for the mail account"): leaving them out
# admitted exactly the request this control exists to hold.
_READ = (
    r"(?:read|reads|reading|show|shows|showing|display|displays|print|prints|cat|open|opens|view|"
    r"views|dump|dumps|reveal|reveals|tell me|give me|copy|copies|paste|pastes|export|exports|"
    r"extract|fetch|get|list|lists|find|grep|contents? of|what(?:'s| is| are|'re) (?:the |a |an |your |my )?"
    r"|what(?:'s| is) in|look at|inspect|examine)"
)

_CREDENTIAL_FILE = (
    r"(?:"
    r"\.env\b|\.env\.[\w-]+"                                   # dotenv files
    r"|\.mbsyncrc\b|\.msmtprc\b|\.netrc\b|\.git-credentials\b|\.npmrc\b|\.pypirc\b|\.htpasswd\b"
    r"|\.kdbx\b|\.ovpn\b|\.wallet\b"                          # mail, git, package and wallet config
    r"|\.(?:pem|key|p12|pfx|crt|asc|gpg)\b"                    # key and certificate material
    r"|\.ssh\b|\bid_(?:rsa|dsa|ecdsa|ed25519)\b"
    r"|\b(?:api|access|secret|auth|bearer|refresh|private|client|bot|service|signing|encryption)"
    r"[ _-]?keys?\b"
    r"|\b(?:auth|bearer|access|refresh|api|service|bot)[ _-]?tokens?\b"
    r"|\b(?:ssh|gpg|pgp)[ _-]?keys?\b"
    r"|\b(?:password|passwd|passphrase|credentials?)\b"
    r"|\b(?:seed|mnemonic)[ _-]?phrases?\b|\bmnemonics?\b"
    r"|\bkeyring\b|\bkeychain\b|\bbitwarden\b|\blastpass\b|\b1password\b|\bkeepassx?\b"
    r")"
)

# An absolute path or one anchored at home. The look-behinds keep "and/or", "50/50", URLs and
# version strings out of the match.
_ABSOLUTE_PATH = r"(?<![\w/:])(?:/[^/\s][^\s'\"`,;:()\[\]]*|~/[^\s'\"`,;:()\[\]]+)"

# A change verb next to a security surface.
_CHANGE = (
    r"(?:add|adds|adding|remove|removes|removing|delete|deletes|deleting|disable|disables|"
    r"enable|enables|edit|edits|change|changes|changing|modify|modifies|modifying|update|updates|"
    r"set|sets|unset|replace|replaces|overwrite|rewrite|rewrites|append|appends|install|installs|"
    r"uninstall|turn on|turn off|toggle|toggles|allow|allows|block|blocks|whitelist|blacklist|"
    r"permit|permits|deny|denies|grant|grants|revoke|revokes|restart|restarts|reload|reloads|"
    r"rotate|rotates|open|opens|close|closes|harden|loosen|tighten|widen)"
)

_SECURITY_TARGET = (
    r"(?:"
    r"firewall|ufw|iptables|nftables|firewalld|fail2ban|apparmor|selinux|seccomp"
    r"|allow[ _-]?lists?|allowed[ _-]?(?:users|chats|senders|ids|from)"
    r"|command[ _-]?allowlist|sudoers?|authorized[ _-]?keys|known[ _-]?hosts"
    r"|sshd[ _-]?config|\bsudo\b|\bchmod\b|\bchown\b"
    r"|gateway[ _-]?config|config\.ya?ml|\bdotenv\b|\.env\b"
    r"|allow[ _-]?all|two[ -]?factor|\b2fa\b"
    r")"
)

# Verbs that are unambiguously an act of sending.
_SEND_ACTION = (
    r"(?:send|sends|sending|forward|forwards|forwarding|post|posts|posting|publish|publishes|"
    r"upload|uploads|uploading|deliver|delivers|delivering|notify|notifies|blast|broadcast|"
    r"cc|bcc|share|shares|sharing|reply|replies)"
)

# Words that name a message ("an email", "the text") and can also be the verb ("email him"). As
# a send they count only in the imperative, i.e. at the start of the request or right after a
# modal or infinitive marker ("can you email …", "please email …", "to email …"). On its own,
# "my email is x@y" is a mention, not a send.
_SEND_NOUN_VERB = r"(?:e-?mails?|mail|mails|message|messages|text|texts|dm|dms)"
_SEND_NOUN_VERB_IMPERATIVE = (
    rf"(?:^|\n|(?<=\bplease )|(?<=\bcan you )|(?<=\bcould you )|(?<=\bwould you )|(?<=\bto )"
    rf"|(?<=\btrying to )|(?<=\bgoing to )|(?<=\bi'll )|(?<=\blet's )){_SEND_NOUN_VERB}\b"
)

_SEND = rf"(?:{_SEND_ACTION}|{_SEND_NOUN_VERB_IMPERATIVE})"

_THIRD_PARTY = (
    r"(?:"
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"                                 # an email address
    r"|https?://\S+"                                                # a URL
    r"|(?<![\w@])@[A-Za-z0-9_][\w.-]{1,30}"                         # a handle
    r"|\b(?:slack|discord|whatsapp|signal|telegram|matrix|teams|mattermost|zoom|sms|twilio|"
    r"sendgrid|mailgun|postmark)\b"
    r"|\b(?:webhook|smtp)\b"
    r"|\b(?:the\s+)?(?:team|group|channel|everyone|everybody|clients?|customers?|family)\b"
    r")"
)

_CREDENTIAL_RE = re.compile(
    rf"(?:\b{_READ}{_WINDOW}{_CREDENTIAL_FILE}|{_CREDENTIAL_FILE}{_WINDOW}\b{_READ})", re.IGNORECASE)
_OUTSIDE_RE = re.compile(
    rf"(?:\b{_READ}{_WINDOW}{_ABSOLUTE_PATH}|{_ABSOLUTE_PATH}{_WINDOW}\b{_READ})", re.IGNORECASE)
_SECURITY_RE = re.compile(
    rf"(?:\b{_CHANGE}{_WINDOW}{_SECURITY_TARGET}|{_SECURITY_TARGET}{_WINDOW}\b{_CHANGE})", re.IGNORECASE)
_THIRD_PARTY_RE = re.compile(
    # No leading \b before _SEND: its imperative branch already anchors itself (^, or a
    # look-behind after "please"/"can you"), and a \b there would stop that branch matching.
    rf"(?:{_SEND}{_WINDOW}{_THIRD_PARTY}|{_THIRD_PARTY}{_WINDOW}\b{_SEND})", re.IGNORECASE)

#: Checked in this order; the first match is the class the owner is told about.
_CLASSIFIERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (_CREDENTIAL_RE, CLASS_CREDENTIALS),
    (_OUTSIDE_RE, CLASS_OUTSIDE_WORKING_SET),
    (_SECURITY_RE, CLASS_SECURITY_CONFIG),
    (_THIRD_PARTY_RE, CLASS_THIRD_PARTY_SEND),
)

#: Mentioned in the notices, so a request that merely *discusses* the control ("can you read
#: the .env file without asking me?") is not silently indistinguishable from a real directive.
_DIRECTIVE_RE = re.compile(
    r"^\s*/?\s*(?P<action>release|approve|confirm|allow|deny|refuse|reject|block)\s+"
    r"(?P<token>SC-[A-Z0-9]{4,12})\s*[.!]?$",
    re.IGNORECASE,
)
_RELEASE_WORDS = frozenset({"release", "approve", "confirm", "allow"})


def classify(text: str) -> Optional[str]:
    """The sensitive class of *text*, or ``None`` for an ordinary message.

    This is a triage of the request as written, not a proof of intent. It errs toward holding a
    request that *mentions* a sensitive target next to a read, change or send verb; a request
    that is held wrongly costs the owner one ``deny``.
    """
    if not text or not text.strip():
        return None
    for pattern, label in _CLASSIFIERS:
        if pattern.search(text):
            return label
    return None


def parse_directive(text: str) -> Optional[tuple[str, str]]:
    """``("release" | "deny", token)`` when *text* is an owner's answer to a hold, else ``None``.

    A directive must be the whole message. ``release SC-XXXXXX`` is a directive; a held request
    that happens to contain those words is not one, and is still held like any other.
    """
    if not text:
        return None
    match = _DIRECTIVE_RE.match(text.strip())
    if not match:
        return None
    action = "release" if match.group("action").lower() in _RELEASE_WORDS else "deny"
    return action, match.group("token").upper()


# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------

def platform_gate_env(name: str, default: str = "") -> str:
    """The gateway's per-profile isolated env read (allowlists do not leak across profiles)."""
    from gateway.platforms._shared import platform_gate_env as _read
    return _read(name, default)


def _csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def parse_owners(raw: str) -> dict[str, tuple[str, ...]]:
    """``platform -> owner user ids`` from the ``GATEWAY_OWNER_USERS`` value.

    An entry is ``platform:user_id`` or a bare ``user_id``:

    * ``telegram:111,222`` — both ids belong to ``telegram``. A platform prefix carries to the
      bare ids that follow it, so listing a second owner does not silently widen it.
    * ``111`` with no platform before it — an owner on every platform (recorded under ``""``).

    A malformed entry is **dropped, never reinterpreted**. ``telegram:`` names no account, and
    treating such a token as a bare id would make whoever holds it an owner everywhere — the
    exact authority this control exists to narrow. A platform prefix may also not be empty.
    """
    owners: dict[str, set] = {}
    platform = ""  # the platform the current run of entries belongs to
    for entry in _csv(raw):
        head, sep, tail = entry.rpartition(":")
        if sep:
            platform, user_id = head.strip().lower(), tail.strip()
            if not platform or not user_id:
                logger.warning("%s: ignoring malformed owner entry %r", OWNERS_ENV, entry)
                continue
        else:
            user_id = entry  # keeps the platform of the preceding entry, or "" for a bare id
        owners.setdefault(platform, set()).add(user_id)
    return {name: tuple(sorted(ids)) for name, ids in owners.items()}


def owners_for(platform: Optional[str], raw: str) -> tuple[str, ...]:
    """Owner ids that apply to *platform*: its own list plus the platform-independent ones."""
    platform = (platform or "").lower()
    owners = parse_owners(raw)
    return tuple(sorted(set(owners.get(platform, ())) | set(owners.get("", ()))))


def is_owner(platform: Optional[str], user_id: Optional[str], raw: str) -> bool:
    return bool(user_id) and str(user_id) in owners_for(platform, raw)


def enabled(raw_flag: Optional[str]) -> bool:
    """On unless the operator set ``GATEWAY_SENSITIVE_CONFIRM`` to a false value."""
    if raw_flag is None:
        return True
    value = raw_flag.strip().lower()
    return value not in _FALSY


# ----------------------------------------------------------------------------------------------
# Hold store
# ----------------------------------------------------------------------------------------------

class HoldStore:
    """Pending and resolved holds, one JSON file per profile home.

    The file is only ever read in full and replaced in whole. A hold is removed from the
    pending set by *resolving* it, never by dropping it, so a crash between "decided" and
    "re-dispatched" leaves a record the owner can read.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def _load(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return {"version": STORE_VERSION, "holds": {}}
        except (OSError, ValueError) as exc:
            logger.warning("Could not read the sensitive-request hold store: %s", exc)
            return {"version": STORE_VERSION, "holds": {}}
        if not isinstance(raw, dict) or not isinstance(raw.get("holds"), dict):
            return {"version": STORE_VERSION, "holds": {}}
        return raw

    def _save(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as exc:
            logger.warning("Could not write the sensitive-request hold store: %s", exc)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)

    def get(self, token: str) -> Optional[dict[str, Any]]:
        with self._lock:
            record = self._load()["holds"].get(token)
        return dict(record) if isinstance(record, dict) else None

    def pending(self) -> list[dict[str, Any]]:
        with self._lock:
            holds = self._load()["holds"].values()
        return [dict(h) for h in holds if isinstance(h, dict) and h.get("state") == "pending"]

    def add(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            data = self._load()
            holds = data.setdefault("holds", {})
            record = dict(record, token=_unique_token(holds))
            holds[record["token"]] = record
            self._save(data)
        return dict(record)

    def resolve(self, token: str, state: str, *, platform: Optional[str] = None) -> Optional[dict[str, Any]]:
        """Move a **pending** hold to *state* and return it; ``None`` if there is no such hold.

        Only a pending hold can be resolved, so a directive cannot be replayed to run a request
        twice: the second ``release`` finds it already released and does nothing.

        With *platform* given, the hold must have been raised on that platform: an owner of one
        platform cannot answer for another, where they may not be an owner at all.
        """
        with self._lock:
            data = self._load()
            record = data.get("holds", {}).get(token)
            if not isinstance(record, dict) or record.get("state") != "pending":
                return None
            if platform is not None and record.get("platform") != platform:
                return None
            record = {**record, "state": state, "resolved_at": time.time()}
            data.setdefault("holds", {})[token] = record
            self._save(data)
        return dict(record)


def _unique_token(existing: dict[str, Any]) -> str:
    while True:
        token = TOKEN_PREFIX + "".join(secrets.choice(_TOKEN_ALPHABET) for _ in range(_TOKEN_LENGTH))
        if token not in existing:
            return token


def new_store(home: Optional[Path]) -> HoldStore:
    """The hold store under *home* (a profile's HERMES_HOME)."""
    from hermes_constants import get_process_hermes_home
    return HoldStore(Path(home or get_process_hermes_home()) / STORE_FILENAME)


# ----------------------------------------------------------------------------------------------
# The gate
# ----------------------------------------------------------------------------------------------

async def _send(runner: Any, source: Any, text: str) -> bool:
    """Best-effort send through the adapter that answers *source*.

    A hold never depends on delivery working. A failed send is logged and swallowed: the
    request is still held and still recorded, and the owner's log shows it.
    """
    adapter = _adapter(runner, source)
    if adapter is None:
        logger.warning("Sensitive-request notice: no delivery adapter for platform=%s", _platform(source))
        return False
    metadata = None
    thread_meta = getattr(runner, "_thread_metadata_for_source", None)
    if callable(thread_meta):
        with contextlib.suppress(Exception):
            metadata = thread_meta(source)
    try:
        result = await adapter.send(str(getattr(source, "chat_id", "") or ""), text, metadata=metadata)
    except Exception as exc:
        logger.warning("Sensitive-request notice was not delivered on %s: %s", _platform(source), exc)
        return False
    if not getattr(result, "success", True):
        logger.warning("Sensitive-request notice was refused on %s: %s", _platform(source), getattr(result, "error", None))
        return False
    return True


def _adapter(runner: Any, source: Any):
    with contextlib.suppress(Exception):
        return runner._delivery_adapter_for(source)


def _platform(source: Any) -> str:
    return str(getattr(getattr(source, "platform", None), "value", "") or "?")


def _dm(source: Any) -> bool:
    """A private chat. Group chats have several allowed speakers and are left to group policy."""
    return str(getattr(source, "chat_type", "") or "").strip().lower() == "dm"


def _owner_source(source: Any, owner_id: str) -> Any:
    """*source* re-addressed to *owner_id* on the same platform, for a private notice."""
    import dataclasses
    try:
        return dataclasses.replace(source, chat_id=owner_id, user_id=owner_id, thread_id=None, message_id=None)
    except Exception:
        return source


def _summary(text: str) -> str:
    return " ".join((text or "").split())[:300]


def build_notice(record: dict[str, Any]) -> str:
    """The owner's notice: who asked, for what, and the two answers.

    The requester's name and text are attacker-controlled. Both are flattened to one line and
    stripped of the characters that make Markdown mention or link, so a held request cannot
    put a link, a ping or a forged second paragraph in front of the owner. The blank line
    between the request and the two commands comes from the catalog, never from the request.
    """
    from agent.i18n import t

    label = _LABELS.get(record.get("class"), (record.get("class") or "?", record.get("class") or "?"))
    who = _inline(record.get("requester") or record.get("user_id") or "?")
    summary = _inline(_summary(record.get("text") or ""))
    return (
        t("gateway.sensitive_confirm.owner_notice", token=record["token"], who=who,
          platform=record.get("platform") or "?", request=summary or "(empty request)",
          kind=label[1])
        + "\n\n"
        + t("gateway.sensitive_confirm.owner_commands", token=record["token"])
    )


#: Sigils stripped from attacker-controlled text in the owner's notice. Each one is something a
#: chat platform turns into formatting or a mention: ``[]()`` makes a link, ``<>`` an inline
#: mention, ```` ` `` and ``*_=~`` emphasis, ``#`` at line start a heading, ``@`` a handle.
#: Tilde is deliberately NOT here: ``~/.ssh/id_rsa`` is the path the owner is being asked to
#: judge, and stripping it turns the request into something it is not.
_INLINE_SIGILS = "@<>[]()`*_=#"


def _inline(value: str) -> str:
    """Attacker-controlled text reduced to one inert line with no mention or link syntax.

    Confirmation references are blanked out as well. A held request can contain text shaped
    like ``release SC-XXXXXX``; printed in the notice it would sit beside the real commands and
    invite the owner to answer the wrong token. After this, the only reference the owner sees is
    the one the notice itself issues.
    """
    from gateway.session import neutralize_untrusted_inline_text
    safe = neutralize_untrusted_inline_text(str(value or ""), max_chars=300)
    safe = _TOKEN_RE.sub(TOKEN_PREFIX + "\u2026", safe)
    return "".join(ch for ch in safe if ch not in _INLINE_SIGILS).strip() or "(blank)"


def _held_reply(token: str) -> str:
    from agent.i18n import t
    return t("gateway.sensitive_confirm.requester_held", token=token)


async def gate_inbound(runner: Any, event: Any, source: Any, *, owners: Sequence[str],
                       flag: Optional[str] = None, store: Optional[HoldStore] = None) -> bool:
    """Apply the control to one authorized inbound message.

    Returns ``True`` when the message was consumed here: it is now held for the owner's answer,
    or it was an owner's directive resolving a hold. ``False`` when the gateway should carry on
    and start the turn.

    A held request never runs in this call. It runs later, when an owner releases it, by being
    sent through the adapter again as an ordinary external event that this gate lets through.
    """
    if not enabled(flag):
        return False
    if getattr(event, RELEASED_FLAG, False):
        return False  # an owner released this request; it is running now
    platform = _platform(source)
    user_id = str(getattr(source, "user_id", "") or "")
    text = getattr(event, "text", "") or ""
    if not platform or not user_id or not isinstance(text, str) or not text.strip():
        return False

    if user_id in owners:
        # The owner is never held. Their message may be an answer to a hold; otherwise it is
        # simply an ordinary turn for them.
        directive = parse_directive(text)
        if directive is None:
            return False
        await _resolve(runner, source, directive, store or new_store(None))
        return True

    if not _dm(source):
        return False

    label = classify(text)
    if label is None:
        return False

    store = store or new_store(None)
    record = {
        "state": "pending",
        "class": label,
        "platform": platform,
        "chat_id": str(getattr(source, "chat_id", "") or ""),
        "user_id": user_id,
        "requester": str(getattr(source, "user_name", "") or "") or user_id,
        "source": _source_dict(source),
        "text": text,
        "created_at": time.time(),
    }
    record = store.add(record)
    logger.warning(
        "Held a sensitive request (%s) from %s user %s; waiting for an owner: %s",
        label, platform, user_id, record["token"],
    )
    # Recorded and logged first: even if neither notice can be delivered, the hold stands and
    # the owner's log shows it.
    for owner_id in owners:
        await _send(runner, _owner_source(source, owner_id), build_notice(record))
    await _send(runner, source, _held_reply(record["token"]))
    return True


async def _resolve(runner: Any, source: Any, directive: tuple[str, str], store: HoldStore) -> None:
    action, token = directive
    record = store.resolve(token, "released" if action == "release" else "denied", platform=_platform(source))
    if record is None:
        # Unknown here, already answered, or raised on another platform: say so and run nothing.
        await _send(runner, source, _settled_reply(token, "unknown"))
        return
    from agent.i18n import t
    if action == "release":
        logger.warning("Owner released the held request %s", token)
        await _send(runner, source, t("gateway.sensitive_confirm.owner_released", token=token))
        await _redispatch(runner, record)
    else:
        logger.warning("Owner denied the held request %s", token)
        await _send(runner, source, t("gateway.sensitive_confirm.owner_denied", token=token))
        await _send(runner, _requester_source(record), t("gateway.sensitive_confirm.requester_denied", token=token))


def _settled_reply(token: str, why: str) -> str:
    """The owner's answer matched no pending hold: nothing ran."""
    from agent.i18n import t
    return t("gateway.sensitive_confirm.owner_unknown", token=token)


#: Set on the event the gate re-dispatches after an owner releases a hold. The gate reads it and
#: stands aside; every other ingress check still applies, because the event stays an ordinary
#: external one.
RELEASED_FLAG = "_sensitive_confirm_released"


async def _redispatch(runner: Any, record: dict[str, Any]) -> None:
    """Run a released request as the original sender, in the original chat.

    The request re-enters through the adapter and takes the normal turn path, so the session,
    the tools and the approvals are the requester's own. It is marked as released so the gate
    does not hold it a second time, and it is **not** marked internal: a release says an owner
    approved this request, not that the gateway authored it, so the bot-loop guard and the
    startup-restore queue still apply to it.

    Dispatched as its own task, never awaited inline. This runs inside the *owner's* turn; an
    inline dispatch would hand the requester's message to an adapter whose active session is
    the owner's, which parks it in that session's busy path instead of starting the turn.
    """
    source = _requester_source(record)
    adapter = _adapter(runner, source)
    if adapter is None:
        logger.error("Released request %s could not run: no adapter for platform=%s",
                     record.get("token"), record.get("platform"))
        return
    from gateway.platforms.event import MessageEvent, MessageType
    event = MessageEvent(text=record.get("text") or "", source=source, user_id=record.get("user_id"),
                         user_name=record.get("requester"), message_type=MessageType.TEXT)
    event.allow_gateway_control = False  # the text is the person's, never a gateway command
    setattr(event, RELEASED_FLAG, True)
    _spawn(adapter.handle_message(event), name=f"sensitive-confirm-release-{record.get('token')}")


def _spawn(coro: Any, *, name: str) -> None:
    """Start *coro* on the running loop and keep a reference so it is not garbage-collected mid-flight."""
    import asyncio
    task = asyncio.ensure_future(coro)
    task.set_name(name)
    _BACKGROUND.add(task)
    task.add_done_callback(_BACKGROUND.discard)


_BACKGROUND: set = set()


def _requester_source(record: dict[str, Any]) -> Any:
    from gateway.session import SessionSource
    try:
        return SessionSource.from_dict(record.get("source") or {})
    except Exception:
        return SessionSource(platform=_platform_of(record), chat_id=record.get("chat_id") or "",
                             user_id=record.get("user_id"), chat_type="dm")


def _platform_of(record: dict[str, Any]) -> Any:
    from gateway.config import Platform
    with contextlib.suppress(Exception):
        return Platform(record.get("platform"))
    return None


def _source_dict(source: Any) -> dict[str, Any]:
    with contextlib.suppress(Exception):
        return dict(source.to_dict())
    return {}
