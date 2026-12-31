"""Email platform adapter for the Hermes gateway: users talk to Hermes by sending email; IMAP (polled)
receives, SMTP sends. Configured via EMAIL_* env vars or ``platforms.email`` in config.yaml (see website docs).

Behavioral toggles live in config.yaml under ``platforms.email`` (not env):
    done_folder         — IMAP folder where mail is moved once the agent turn
                          for it has finished.  Unset (default) disables all
                          folder moves: processed mail stays in INBOX with
                          ``\\Seen``.  Setting it enables the lifecycle below.
    working_folder      — IMAP folder where mail is parked while the agent
                          processes it (default: ``Hermes_Working``; ``""``
                          moves directly INBOX → Done).
    failed_folder       — IMAP folder for mail the agent turn failed on or that
                          could not be processed (default: ``Hermes_Failed``;
                          ``""`` falls back to ``done_folder``).
    rejected_folder     — IMAP folder for mail from senders the adapter rejects
                          (default: ``Hermes_Rejected``; ``""`` falls back to
                          ``done_folder``).

The Done move waits for ``on_processing_complete`` SUCCESS and covers every mail merged
into that turn; FAILURE goes to ``failed_folder``. A CANCELLED turn, a cancelled dispatch
or a completion that never arrives leaves the mail where it is. Mail that never reaches
background processing moves at once: rejected senders to ``rejected_folder``, errors to
``failed_folder``, inline commands to Done. Mail dropped without a reply while the session
is busy is re-dispatched from the poll loop once it is idle (5 attempts / 2 h, then
``failed_folder``, or it stays in Working without one).
"""

import asyncio
import email as email_lib
from contextlib import contextmanager, suppress
import imaplib
import itertools
import logging
import os
import re
import smtplib
import socket
import ssl
import string
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from email.header import decode_header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email.parser import BytesHeaderParser
from email.utils import formatdate, getaddresses, parseaddr
from html import unescape as _html_unescape
from email import encoders
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from agent.async_utils import safe_schedule_threadsafe
from agent.i18n import t
from gateway.platforms.base import (
    BasePlatformAdapter, SendResult,
    cache_document_from_bytes, cache_image_from_bytes,
)
from gateway.platforms.helpers import cancel_task, hash_for_log
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.config import Platform, PlatformConfig
from utils import is_truthy_value
from gateway.platforms._shared import get_scoped_secret as _get_secret, coerce_port, decode_json_list_literal, send_error
from gateway.platforms.send_targets import StandaloneSendPolicy, regex_stripped_parser

logger = logging.getLogger(__name__)

_OPEN_MAILS_MAX = 500
_ORPHAN_GRACE_SECONDS = 300.0
_RETRY_MAX_ATTEMPTS = 5
_RETRY_MAX_AGE_SECONDS = 7200.0


@dataclass
class _EmailMessageEvent(MessageEvent):
    """MessageEvent that remembers which fetched mails its turn answers (a field, so copies keep it)."""

    deliveries: frozenset = frozenset()

    def absorb_reply_expected(self, other: MessageEvent) -> None:
        super().absorb_reply_expected(other)
        self.deliveries = self.deliveries | getattr(other, "deliveries", frozenset())


class _Move(NamedTuple):
    state: str  # "moved", "partial" (copied, but the source copy is still there) or "failed"
    dest: Optional[tuple[bytes, bytes]] = None  # (UIDVALIDITY, UID) in the destination, from COPYUID


def _imap_response(imap: imaplib.IMAP4, code: str) -> bytes:
    """Pop the last *code* response the server sent, or b""."""
    data = imap.response(code)[1]
    value = data[-1] if isinstance(data, list) and data else None
    return value if isinstance(value, bytes) else b""


def _copy_destination(imap: imaplib.IMAP4) -> Optional[tuple[bytes, bytes]]:
    """Destination locator of a single-message MOVE/COPY (RFC 4315 ``COPYUID validity source destination``)."""
    parts = _imap_response(imap, "COPYUID").split()
    return (parts[0], parts[2]) if len(parts) == 3 and parts[2].isdigit() else None

_SECURITY_ALIASES = {"tls": "tls", "ssl": "tls", "implicit": "tls", "starttls": "starttls", "plain": "plain", "none": "plain"}
# Automated senders (address substrings / bulk-mail headers) are silently ignored.
_NOREPLY_PATTERNS = ("noreply", "no-reply", "no_reply", "donotreply", "do-not-reply", "mailer-daemon", "postmaster",
                     "bounce", "notifications@", "automated@", "auto-confirm", "auto-reply", "automailer")
_AUTOMATED_HEADERS = {"Auto-Submitted": lambda v: v.lower() != "no",
                      "Precedence": lambda v: v.lower() in {"bulk", "list", "junk"},
                      "X-Auto-Response-Suppress": lambda v: bool(v), "List-Unsubscribe": lambda v: bool(v)}
MAX_MESSAGE_LENGTH = 50_000  # Gmail-safe max length per email body
SMTP_CONNECT_TIMEOUT = 30
_TRUTHY = {"true", "1", "yes"}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
# Charset labels seen in the wild that Python's codec registry doesn't know: "unknown-8bit"/"x-unknown" are
# RFC 1428 placeholders (QQ Mail emits them); gb2312/gbk map to the gb18030 superset so GBK extensions decode.
_CHARSET_ALIASES = {"unknown-8bit": "utf-8", "unknown": "utf-8", "x-unknown": "utf-8", "default": "utf-8",
                    "ansi_x3.110-1983": "latin-1", "cp-850": "cp850",
                    "gb2312": "gb18030", "gbk": "gb18030", "ks_c_5601-1987": "cp949"}
# Ordered (pattern, replacement) substitutions for _strip_html.
_HTML_SUBS = ((re.compile(r"<br\s*/?>", re.IGNORECASE), "\n"), (re.compile(r"<p[^>]*>", re.IGNORECASE), "\n"),
              (re.compile(r"</p>", re.IGNORECASE), "\n"), (re.compile(r"<[^>]+>"), ""))
_BLANK_RUN_RE = re.compile(r"\n{3,}")
# ``display <bracketed>`` split for the _extract_email_address fallback (linear: neither part can match the other's delimiters).
_SINGLE_BRACKET_FROM_RE = re.compile(r'([^"<>]*)<([^<>\s]+)>\s*')
# Exactly one addr-spec: a bracketed ``a@x,b@y`` would become a multi-recipient chat_id and reply To:, and a ``:``
# makes the reply To: a group whose recipient is not the chat_id.
_SINGLE_ADDR_SPEC_RE = re.compile(r"[^@,;:]+@[^@,;:]+")
# Sender addresses fold ASCII case only: str.lower() maps U+212A KELVIN SIGN to "k", so a non-ASCII local part could
# fold onto an allowlisted address while authentication only proves the domain.
_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_COMMENT_RE = re.compile(r"\([^()]*\)")
# Longest From: value we parse. parseaddr is pure Python and superlinear on hostile input (~1s at 100KB, GIL held);
# a real mailbox plus display name stays far below this (RFC 5322 caps a line at 998 chars).
_MAX_FROM_LEN = 2048
# Only these headers are needed to reject a sender. Request one byte past the
# limit so a truncated preflight fails closed without downloading the MIME body.
_MAX_PREAUTH_HEADER_BYTES = 64 * 1024
_PREAUTH_FETCH = (
    f"(BODY.PEEK[HEADER.FIELDS (FROM AUTHENTICATION-RESULTS {' '.join(h.upper() for h in _AUTOMATED_HEADERS)})]"
    f"<0.{_MAX_PREAUTH_HEADER_BYTES + 1}>)"
)
# Authentication-Results clause head (``dmarc=pass``), matched only at the start of a clause.
_AUTH_METHOD_RE = re.compile(r"\s*(dmarc|dkim|spf)\s*=\s*([a-z]+)", re.IGNORECASE)
_NO_AUTH_RESULTS_REASON = "no Authentication-Results header"
_UNTRUSTED_AUTHSERV_REASON = "no Authentication-Results from trusted authserv-id"
_MISSING_AUTHSERV_REASON = "authserv-id is not configured; refusing to trust Authentication-Results"
_OPT_OUT_HINT = "set platforms.email.require_authenticated_sender: false (or EMAIL_TRUST_FROM_HEADER=true) to accept the risk."
# Operator-fixable reasons a granted sender's mail fails authentication, and the fix each log line names.
_DROP_HINTS = {
    _NO_AUTH_RESULTS_REASON: " If your mail server does not stamp Authentication-Results, " + _OPT_OUT_HINT,
    _UNTRUSTED_AUTHSERV_REASON: " Check that platforms.email.authserv_id (EMAIL_AUTHSERV_ID) names your mail server.",
}
# A missing pin is account config, not one sender's mail, so connect() names its fix once per account.
_MISSING_AUTHSERV_HINT = (" Set EMAIL_AUTHSERV_ID (or platforms.email.authserv_id) to the receiving MTA's exact authserv-id, "
                          "or " + _OPT_OUT_HINT)
# One token of a clause: a property we read (``header.from=x``; the value may be or contain a quoted-string), or
# any other whitespace-delimited token consumed whole, so text inside quotes or other values is never read as a prop.
_QUOTED = r'"(?:[^"\\]|\\.)*"'
_AUTH_PROP_RE = re.compile(
    r'(header\.from|header\.d|header\.i|'
    r'smtp\.mailfrom|smtp\.mail|smtp\.from|'
    rf'envelope-from|mailfrom|return-path)\s*=\s*((?:{_QUOTED}|[^\s";])+)'
    rf'|(?:{_QUOTED}|[^\s"])+',
    re.IGNORECASE,
)


def _esecret_int(name: str, default: int) -> int:
    """Scope-aware integer read."""
    return coerce_port(str(_get_secret(name, "")).strip() or default, default)


def _esecret_bool(name: str, default: bool = False) -> bool:
    """Scope-aware boolean read."""
    return is_truthy_value(raw, default=default) if (raw := str(_get_secret(name, "")).strip()) else default


def _normalize_security(value: Any, default: str = "tls") -> str:
    """Map to ``tls`` | ``starttls`` | ``plain``; unknown values warn and fall back to *default* (a typo never downgrades to plaintext)."""
    raw = str(value or "").strip().lower().replace("-", "").replace("_", "")
    if raw and raw not in _SECURITY_ALIASES:
        logger.warning("Unknown email security mode %r; using %r", value, default)
    return _SECURITY_ALIASES.get(raw, default)


def _tls_context(verify: bool, host: str) -> ssl.SSLContext:
    """Verified context by default; unverified only when explicitly opted out."""
    if verify:
        return ssl.create_default_context()
    if host not in ("127.0.0.1", "::1", "localhost"):
        logger.warning("TLS verification disabled for non-loopback host %s", host)
    return ssl._create_unverified_context()  # noqa: S323 -- explicit per-account verify opt-out (self-signed local bridges); non-loopback use is warned above


def _close_imap(imap: imaplib.IMAP4) -> None:
    """Teardown that guarantees the socket closes: ``logout()`` only guards ``OSError``, so ``IMAP4.abort`` on a
    broken connection skipped ``shutdown()`` and leaked one fd per failed poll (fatal on macOS's 256 soft limit).

    ``IMAP4.logout()`` only guards against ``OSError`` internally: a broken connection makes
    ``_simple_command('LOGOUT')`` raise ``IMAP4.abort`` (which is *not* an ``OSError``), so ``logout()``
    propagates before its own ``shutdown()`` call and the TCP socket stays open. On macOS, where the default
    soft fd limit is 256 and pollers may run through a local proxy, these abandoned sockets accumulate one
    per failed poll until the gateway hits ``[Errno 24] Too many open files`` (#79889).
    """
    try:
        imap.logout()
    except Exception:
        with suppress(Exception):
            imap.shutdown()


def _create_ipv4_connection(host: str, port: int, timeout: float, source_address: Any = None) -> socket.socket:
    """``socket.create_connection`` constrained to ``AF_INET`` (no process-global socket mutation — sends run in executor threads)."""
    last_error: OSError | None = None
    for family, socktype, proto, _canonname, sockaddr in socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM):
        sock = socket.socket(family, socktype, proto)
        sock.settimeout(timeout)
        try:
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            last_error = exc
            sock.close()
    raise last_error if last_error is not None else OSError(f"No IPv4 address found for {host}:{port}")


class _IPv4SMTP(smtplib.SMTP):
    def _get_socket(self, host, port, timeout):  # type: ignore[override]
        return _create_ipv4_connection(host, port, timeout, source_address=self.source_address)


class _IPv4SMTP_SSL(smtplib.SMTP_SSL):
    def _get_socket(self, host, port, timeout):  # type: ignore[override]
        return self.context.wrap_socket(_create_ipv4_connection(host, port, timeout, source_address=self.source_address), server_hostname=getattr(self, "_host", host))


def _open_smtp(host: str, port: int, security: str, ctx: ssl.SSLContext, smtp_cls: type, smtp_ssl_cls: type, **kwargs: Any) -> smtplib.SMTP:
    """Open one SMTP connection with TLS established per *security*; *kwargs* go to the constructor."""
    if security == "tls":
        return smtp_ssl_cls(host, port, context=ctx, **kwargs)
    smtp = smtp_cls(host, port, **kwargs)
    if security == "starttls":
        try:
            smtp.starttls(context=ctx)
        except Exception:
            smtp.close()
            raise
    return smtp


def _send_imap_id(imap: imaplib.IMAP4) -> None:
    """Send RFC 2971 IMAP ID: 163/NetEase require it after LOGIN (else every UID command
    returns ``BYE Unsafe Login``); other servers may reject it, so failures are swallowed.

    Sent only when the server advertises ``ID`` (RFC 2971 requires advertising it): a server
    without the extension can answer an untagged ``* BYE Unknown command.`` and close the
    connection, which imaplib cannot surface here — the failure appears one command later
    as a misleading SELECT error and the adapter retries forever (Purelymail, #39856).
    ``imap.capabilities`` is populated by imaplib at connect, so the check is free."""
    if "ID" not in imap.capabilities:
        logger.debug(
            "[Email] Server does not advertise IMAP ID capability; skipping ID"
        )
        return
    try:
        try:
            from hermes_cli.version_info import get_version_info
            version = get_version_info().base_version
        except Exception:
            version = "0"
        imap.xatom("ID", f'("name" "hermes-agent" "version" "{version}" '
                         '"vendor" "NousResearch" "support-email" "noreply@nousresearch.com")')
    except Exception as e:
        logger.debug("[Email] IMAP ID command not accepted: %s", e)


def _imap_quote(value: str) -> str:
    """Render *value* as an RFC 3501 quoted-string for an IMAP command.

    ``imaplib`` concatenates command arguments verbatim, so an unquoted
    value that contains a space or a quote is parsed by the server as
    additional search keys rather than as one literal.
    """
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _imap_safe_literal(value: str) -> bool:
    """Return True when *value* can be sent as a quoted-string at all.

    A quoted-string is 7-bit and cannot carry CR/LF: those would end the
    literal and let the remainder of the value be read as a new IMAP
    command.  Such values are refused rather than escaped — they only
    occur in malformed headers (RFC 5322 msg-id is ASCII and unfolded).
    """
    if not value.isascii():
        return False
    return not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _is_automated_sender(address: str, headers: dict) -> bool:
    """True if this email is from an automated/noreply source."""
    addr = address.lower()
    return any(pattern in addr for pattern in _NOREPLY_PATTERNS) or any(
        (value := headers.get(header, "")) and check(value) for header, check in _AUTOMATED_HEADERS.items())


def _imap_payload(data: Any) -> Optional[bytes]:
    """The bytes of a one-message IMAP FETCH response, or ``None`` for an unexpected shape (see #80032)."""
    try:
        payload = data[0][1]
    except (IndexError, TypeError):
        return None
    return bytes(payload) if isinstance(payload, (bytes, bytearray)) else None


def check_email_requirements() -> bool:
    """True when all email settings are present and non-blank (blank keys left by an abandoned setup must not enable the platform).

    Treats blank/whitespace-only values as missing so an abandoned setup that left empty ``EMAIL_*`` keys in
    ``.env`` does not enable the platform (#40715).
    """
    return all(_get_secret(name, "").strip() for name in ("EMAIL_ADDRESS", "EMAIL_PASSWORD", "EMAIL_IMAP_HOST", "EMAIL_SMTP_HOST"))


def _safe_decode(payload: bytes, charset: Optional[str]) -> str:
    """Decode without ever raising: ``errors="replace"`` does not guard a missing codec (``LookupError``), so fall back alias → UTF-8 → latin-1.

    Unknown or malformed charset labels (``unknown-8bit``, misspelled names, attacker-controlled garbage)
    previously raised ``LookupError`` from ``bytes.decode`` — ``errors="replace"`` only guards decode
    errors, not a missing codec — which aborted the whole IMAP fetch and dropped every message in the batch
    (#35901, #55381, #55383). Fall back through a small alias table, then UTF-8, then latin-1 (which never
    fails).
    """
    label = (charset or "utf-8").strip().strip("\"'").lower() or "utf-8"
    for candidate in (_CHARSET_ALIASES.get(label, label), "utf-8"):
        try:
            return payload.decode(candidate, errors="replace")
        except (LookupError, ValueError):
            continue
    return payload.decode("latin-1", errors="replace")


def _decode_header_value(raw: str) -> str:
    """Decode an RFC 2047 header into a plain string; never raises.

    Never raises: malformed encoded-words or unknown charsets degrade to replacement characters instead of
    crashing the fetch loop (#55381).
    """
    try:
        parts = decode_header(raw)
    except Exception:  # malformed RFC 2047 structure
        return raw
    return " ".join(_safe_decode(part, charset) if isinstance(part, bytes) else part for part, charset in parts)


def _first_body_part(msg: email_lib.message.Message, content_type: str) -> str:
    """Decoded text of the first non-attachment part of *content_type*, or ''."""
    for part in msg.walk():
        if "attachment" in str(part.get("Content-Disposition", "")) or part.get_content_type() != content_type:
            continue
        if payload := part.get_payload(decode=True):
            return _safe_decode(payload, part.get_content_charset())
    return ""


def _extract_text_body(msg: email_lib.message.Message) -> str:
    """Extract the plain-text body from a potentially multipart email."""
    if msg.is_multipart():
        html = _first_body_part(msg, "text/html")
        return _first_body_part(msg, "text/plain") or (_strip_html(html) if html else "")
    text = _safe_decode(payload, msg.get_content_charset()) if (payload := msg.get_payload(decode=True)) else ""
    return _strip_html(text) if msg.get_content_type() == "text/html" else text


def _strip_html(html: str) -> str:
    """Naive HTML tag stripper for fallback text extraction."""
    for pattern, repl in _HTML_SUBS:
        html = pattern.sub(repl, html)
    # One unescape pass after tag removal: each entity layer decodes once (``&amp;lt;`` stays ``&lt;``),
    # and named/numeric entities (``&#39;``, ``&rsquo;``) reach the agent as text, not markup.
    html = _html_unescape(html).replace("\xa0", " ")
    return _BLANK_RUN_RE.sub("\n\n", html).strip()


def _extract_email_address(raw: str) -> str:
    """Bare ASCII-lowercased addr-spec from a From: value. Uses parseaddr, not a first-<...> regex (GHSA-rxqh-5572-8m77);
    RFC 5322 folding is unfolded first because parseaddr misreads a folded quoted display name. Unquoted
    ``Name <addr>`` values parseaddr rejects (``Doe, John <j@x>``) fall back to their single bracketed addr-spec,
    but only when the display part (``(comments)`` removed) cannot hold another mailbox or group: no quotes, ``;``,
    ``:`` or stray parens, and no ``@`` unless it is exactly the bracketed address (``a@x <a@x>``). Values over
    ``_MAX_FROM_LEN`` (or with more than 64 ``(``) and results that are not exactly one round-tripping ``local@domain``
    mailbox return ``""`` so the caller drops the message."""
    value = re.sub(r"\r?\n[ \t]+", " ", str(raw or ""))
    if len(value) > _MAX_FROM_LEN or value.count("(") > 64:
        return ""  # hostile size/nesting: take the empty-sender drop (parseaddr recurses per nested comment)
    _, addr = parseaddr(value)
    if not addr and (m := _SINGLE_BRACKET_FROM_RE.fullmatch(value)):
        display, bracketed = _strip_comments(m.group(1)).strip(), m.group(2)
        if (_SINGLE_ADDR_SPEC_RE.fullmatch(bracketed) and not any(c in display for c in ";:()")
                and ("@" not in display or display.lower() == bracketed.lower())):
            addr = bracketed
    addr = addr.strip().translate(_ASCII_LOWER)
    # Both paths: the identity is the reply To:, so it must re-parse as exactly this one mailbox. An unterminated
    # quote makes parseaddr return ``a@x, b@evil`` verbatim, and ``victim"@evil`` re-parses as RCPT TO ``victim``.
    local, at, domain = addr.partition("@")
    if not (local and at and domain and "@" not in domain and getaddresses([addr]) == [("", addr)]):
        return ""  # also drops a bare word (``John``), which is not a sender identity
    return addr


def _strip_comments(text: str) -> str:
    """Remove (possibly nested) ``(comments)``, innermost first, until nothing changes."""
    while (stripped := _COMMENT_RE.sub(" ", text)) != text:
        text = stripped
    return text


def _ar_clauses(text: str) -> Optional[list[str]]:
    """Split an Authentication-Results value on ``;`` outside quoted-strings and (nested) comments; comments are
    dropped, quoted-strings kept (``header.from="x"`` stays readable). ``None`` when a quote or comment is unbalanced."""
    clauses, cur, depth, quoted, i = [], [], 0, False, 0
    while i < len(text):
        c = text[i]
        if c == "\\" and (quoted or depth):
            if quoted:
                cur.append(text[i:i + 2])
            i += 2
            continue
        if quoted:
            quoted = c != '"'
            cur.append(c)
        elif depth:
            depth += {"(": 1, ")": -1}.get(c, 0)
            if not depth:
                cur.append(" ")
        elif c == "(":
            depth = 1
        elif c == '"':
            quoted = True
            cur.append(c)
        elif c == ")":
            return None  # stray close paren: unbalanced
        elif c == ";":
            clauses.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    return None if quoted or depth else clauses + ["".join(cur)]


def _auth_props(text: str) -> list[tuple[str, str]]:
    """``(property, value)`` pairs (``header.from=x``) of one comment-free Authentication-Results clause, property
    lowercased, surrounding quotes stripped. Quoted-string contents are never scanned for properties."""
    return [(p.lower(), v.strip('"')) for p, v in _AUTH_PROP_RE.findall(text) if p]


def _domain_of(address: str) -> str:
    """Lowercased domain part of an email address, or ''."""
    return address.rpartition("@")[2].strip().translate(_ASCII_LOWER)  # A-Z only, like the identity (U+212A stays)


def _domains_aligned(a: str, b: str) -> bool:
    """Relaxed DMARC alignment: equal, or one is a dot-suffix of the other."""
    a = (a or "").strip().translate(_ASCII_LOWER).rstrip(".")
    b = (b or "").strip().translate(_ASCII_LOWER).rstrip(".")
    return bool(a and b) and (a == b or a.endswith("." + b) or b.endswith("." + a))


def _verify_sender_authentication(msg: email_lib.message.Message, from_addr: str, *, authserv_id: str) -> tuple[bool, str]:
    """Verify the ``From:`` domain is authenticated; returns ``(authenticated, reason)``.
    ``From:`` is attacker-controlled (GHSA-rxqh-5572-8m77); the only trustworthy signal is the
    ``Authentication-Results`` header stamped by the *receiving* server. It prepends, so only the
    FIRST instance is authoritative, and it must match the required, already-normalised *authserv_id* exactly. A matching id is a
    pin, not proof of provenance: the receiving MTA must strip inbound results claiming its id (RFC 8601).
    True on DMARC pass, aligned SPF pass, or aligned DKIM pass. No header or no pin → fail-closed
    (opt out via ``EmailAdapter._require_authenticated_sender``)."""
    from_domain = _domain_of(from_addr)
    if not from_domain:
        return False, "missing From domain"
    if not (headers := msg.get_all("Authentication-Results")):
        return False, _NO_AUTH_RESULTS_REASON
    trusted = " ".join(str(headers[0]).split())
    # _ar_clauses removes RFC 8601 CFWS comments and ignores semicolons inside them, so supported
    # receiver variants remain valid without allowing a lower field or a related domain to satisfy the pin.
    if (clauses := _ar_clauses(trusted)) is None:
        return False, "unbalanced quote or comment in Authentication-Results"
    if not authserv_id:  # without a pin the topmost header may be one the sender wrote
        return False, _MISSING_AUTHSERV_REASON
    if clauses[0].strip().lower() != authserv_id:
        return False, _UNTRUSTED_AUTHSERV_REASON
    # Each verdict comes from the head of its own clause (split outside quotes/comments) and its domains only from that
    # clause: a quoted local part or comment can otherwise smuggle ``spf=pass``/``header.d=`` (GHSA-rxqh-5572-8m77).
    results: dict[str, list[tuple[str, list[tuple[str, str]]]]] = {"dmarc": [], "spf": [], "dkim": []}
    for clause in clauses:
        if m := _AUTH_METHOD_RE.match(clause):
            results[m.group(1).lower()].append((m.group(2).lower(), _auth_props(clause)))

    def aligned(props: list[tuple[str, str]], names: tuple[str, ...], *, required: bool = True) -> bool:
        domains = [_domain_of(v) for p, v in props if p in names]
        return (bool(domains) or not required) and all(_domains_aligned(d, from_domain) for d in domains)

    if len(results["dmarc"]) > 1:
        return False, "ambiguous dmarc result"
    # every header.from in the dmarc clause must be the From domain we parsed (absent header.from: trust the verdict)
    if any(r == "pass" and aligned(props, ("header.from",), required=False) for r, props in results["dmarc"]):
        return True, "dmarc=pass"
    # one SMTP transaction has one MAIL FROM verdict: a second spf clause means the SPF signal is not trusted
    if len(results["spf"]) == 1 and (spf := results["spf"][0])[0] == "pass" and aligned(
        spf[1], ("smtp.mailfrom", "smtp.mail", "smtp.from", "envelope-from", "mailfrom", "return-path")
    ):
        return True, "spf=pass aligned"
    # Check each signature separately. Use header.i only when header.d is absent.
    # header.from identifies the visible sender and cannot establish DKIM alignment.
    for result, props in results["dkim"]:
        if result != "pass":
            continue
        identity = "header.d" if any(p == "header.d" for p, _ in props) else "header.i"
        if aligned(props, (identity,)):
            return True, "dkim=pass aligned"
    return False, f"authentication failed ({trusted[:120]})"


def _extract_attachments(msg: email_lib.message.Message, skip_attachments: bool = False) -> list[dict[str, Any]]:
    """Extract attachment metadata and cache files locally (nothing when *skip_attachments*)."""
    attachments = []
    if not msg.is_multipart():
        return attachments
    for part in msg.walk():
        disposition, content_type = str(part.get("Content-Disposition", "")), part.get_content_type()
        if skip_attachments or ("attachment" not in disposition and (
                "inline" not in disposition or content_type in {"text/plain", "text/html"})):
            continue  # not an attachment, or an inline text/html body part
        filename = _decode_header_value(fn) if (fn := part.get_filename()) else f"attachment.{part.get_content_subtype() or 'bin'}"
        if not (payload := part.get_payload(decode=True)):
            continue
        if (ext := Path(filename).suffix.lower()) in _IMAGE_EXTS:
            try:
                cached_path, kind = cache_image_from_bytes(payload, ext), "image"
            except ValueError:
                logger.debug("Skipping non-image attachment %s (invalid magic bytes)", filename)
                continue
        else:
            cached_path, kind = cache_document_from_bytes(payload, filename), "document"
        attachments.append({"path": cached_path, "filename": filename, "type": kind, "media_type": content_type})
    return attachments


def _attach_file(msg: MIMEMultipart, path: Path, filename: str) -> None:
    """Attach *path* to *msg* as base64 application/octet-stream."""
    with open(path, "rb") as f:
        part = MIMEBase("application", "octet-stream")
        part.set_payload(f.read())
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", f"attachment; filename={filename}")
        msg.attach(part)


class EmailAdapter(BasePlatformAdapter):
    """Email gateway adapter using IMAP (receive) and SMTP (send)."""
    serial_receive_loop = True  # the IMAP poll loop awaits each message before dispatching the next
    # One email carries the whole body, so cron delivery hands over the full payload untruncated.
    splits_long_messages = True

    # Per-account seen-UID snapshot surviving adapter recreation: the reconnect watcher builds a FRESH
    # adapter per retry; without this connect(is_reconnect=True) would re-mark the mailbox seen and skip
    # mail that arrived during the outage. Keyed by address (multiplex runs several accounts); same-process only.
    _seen_uids_snapshot: dict[str, set] = {}
    # SMTP auth failures since the last successful SMTP login, per address. A 535 is ambiguous —
    # a wrong password and a transient provider-side block look identical (Zoho answers 535 while
    # throttling auth right after a failed IMAP burst) — so the first few are retryable and only a
    # sustained run demotes the platform to fatal (see _probe_smtp, #161791).
    _smtp_auth_streak: dict[str, int] = {}
    _SMTP_AUTH_RETRY_LIMIT = 5
    # Accounts already warned about a missing authserv_id pin. Per address, not per first connect: an account whose
    # first connect fails is brought up by the reconnect watcher (is_reconnect=True) and must still warn once.
    _missing_pin_warned: set = set()

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform.EMAIL)
        # Env first, then PlatformConfig.extra (config.yaml-only setups). Host/address are stripped: a stray
        # newline made IMAP4_SSL raise ``[Errno 8] nodename nor servname`` instead of "host not set".
        extra = config.extra or {}
        setting = lambda env, key: _get_secret(env, "") or extra.get(key, "")
        tls_verify = lambda env, key: _esecret_bool(env, is_truthy_value(extra.get(key), default=True))
        self._address = setting("EMAIL_ADDRESS", "address").strip()
        self._password = _get_secret("EMAIL_PASSWORD", "")
        self._imap_host = setting("EMAIL_IMAP_HOST", "imap_host").strip()
        self._imap_port = _esecret_int("EMAIL_IMAP_PORT", 993)
        self._imap_security = _normalize_security(setting("EMAIL_IMAP_SECURITY", "imap_security"))
        self._imap_tls_verify = tls_verify("EMAIL_IMAP_TLS_VERIFY", "imap_tls_verify")
        self._smtp_host = setting("EMAIL_SMTP_HOST", "smtp_host").strip()
        self._smtp_port = _esecret_int("EMAIL_SMTP_PORT", 587)
        self._smtp_security = _normalize_security(setting("EMAIL_SMTP_SECURITY", "smtp_security"), default="tls" if self._smtp_port == 465 else "starttls")
        self._smtp_tls_verify = tls_verify("EMAIL_SMTP_TLS_VERIFY", "smtp_tls_verify")
        self._poll_interval = _esecret_int("EMAIL_POLL_INTERVAL", 15)

        # Behavioral toggles — configured via config.yaml:
        #   platforms:
        #     email:
        #       skip_attachments: true
        #       done_folder: "Hermes_Done"         # enables folder moves (unset = none)
        #       working_folder: "Hermes_Working"   # "" to skip the Working stage
        self._skip_attachments = extra.get("skip_attachments", False)

        # Require the sender's From: domain to be authenticated (SPF/DKIM/DMARC)
        # before trusting it for authorization. The From: header is
        # attacker-controlled and unauthenticated by IMAP, so an allowlist keyed
        # on it alone is spoofable (GHSA-rxqh-5572-8m77). Default ON (fail-closed).
        #
        # Operators whose receiving mail server does not stamp an
        # Authentication-Results header can opt out via config.yaml:
        #   platforms:
        #     email:
        #       require_authenticated_sender: false
        # or the EMAIL_TRUST_FROM_HEADER=true env mirror (parity with the other
        # EMAIL_* access-control vars). When allow-all is in effect the operator
        # has already chosen to accept any sender, so the check is moot and the
        # gate below is skipped.
        if "require_authenticated_sender" in extra:
            self._require_authenticated_sender = bool(extra["require_authenticated_sender"])
        else:
            self._require_authenticated_sender = not _esecret_bool("EMAIL_TRUST_FROM_HEADER", False)
        # Pin Authentication-Results to the operator's receiving MTA. With sender auth on, an absent pin fails
        # closed for EVERY sender rather than trusting a sender-supplied result header; connect() warns once per account.
        self._authserv_id = (extra.get("authserv_id", "") or _get_secret("EMAIL_AUTHSERV_ID", "")).strip().lower()

        # Folder lifecycle. An explicit empty string is the deliberate opt-out
        # signal (skip Working stage / disable moves) — keep it as "", never
        # collapse with `or`. Semantics:
        #   done_folder="" (default) ........ no moves at all (INBOX, \Seen)
        #   working_folder="", done set ..... INBOX -> Done directly
        #   both set ........................ INBOX -> Working -> Done
        #   failed_folder / rejected_folder "" fall back to done_folder
        self._working_folder = extra.get("working_folder", "Hermes_Working")
        self._done_folder = extra.get("done_folder", "")
        self._failed_folder = extra.get("failed_folder", "Hermes_Failed")
        self._rejected_folder = extra.get("rejected_folder", "Hermes_Rejected")

        # Long-lived connection for the per-message finalize MOVE, reused
        # across a poll batch instead of reconnecting per mail. Guarded by a
        # lock because it is touched from executor threads.
        self._finalize_conn: Optional[imaplib.IMAP4] = None
        self._finalize_lock = threading.Lock()
        # Keyed by a per-fetch delivery number: two deliveries may share a Message-ID.
        self._deliveries = itertools.count(1)
        # delivery -> (message_id, source_folder, locator, event, tracked_at) until its turn ends.
        self._open_mails: OrderedDict[int, tuple] = OrderedDict()
        # delivery -> [msg_data, event, first_ts, attempts] for mails refused without a reply while busy.
        self._retry: OrderedDict[int, list[Any]] = OrderedDict()
        # Message-IDs being dispatched that nothing has replied to yet.
        self._unanswered: set = set()
        # Folders whose CREATE already produced a warning — one signal per
        # folder, not one per reconnect.
        self._folder_create_warned: set = set()

        # Track message IDs we've already processed to avoid duplicates
        self._seen_uids: set = set()
        self._seen_uids_max: int = 2000   # cap to prevent unbounded memory growth
        self._poll_task: Optional[asyncio.Task] = None
        self._last_fetch_failed, self._last_fetch_error = False, ""  # "checked, nothing new" vs "the check itself failed"
        # chat_id (sender email) -> last subject + message-id for threading
        # Track the last IMAP fetch attempt so the poll loop can distinguish "checked, nothing new" from
        # "the check itself failed" (#80016).
        self._thread_context: dict[str, dict[str, str]] = {}
        logger.info("[Email] Adapter initialized for %s", self._address)

    def _trim_seen_uids(self) -> None:
        """Keep only the highest half of UIDs once over the cap (UIDs are monotonic; UNSEEN prevents re-delivery)."""
        if len(self._seen_uids) <= self._seen_uids_max:
            return
        try:
            sorted_uids = sorted(self._seen_uids, key=lambda u: int(u))  # UIDs are bytes like b'1234'
            self._seen_uids = set(sorted_uids[-(self._seen_uids_max // 2):])
            logger.debug("[Email] Trimmed seen UIDs to %d entries", len(self._seen_uids))
        except (ValueError, TypeError):
            self._seen_uids = set(list(self._seen_uids)[-self._seen_uids_max // 2:])

    def _connect_imap(self) -> imaplib.IMAP4:
        """Create an IMAP connection using implicit TLS, STARTTLS, or plaintext."""
        if self._imap_security == "tls":
            return imaplib.IMAP4_SSL(self._imap_host, self._imap_port, timeout=30, ssl_context=_tls_context(self._imap_tls_verify, self._imap_host))
        imap = imaplib.IMAP4(self._imap_host, self._imap_port, timeout=30)
        if self._imap_security == "starttls":
            try:
                imap.starttls(ssl_context=_tls_context(self._imap_tls_verify, self._imap_host))
            except Exception:
                _close_imap(imap)
                raise
        return imap

    @contextmanager
    def _inbox(self):
        """Logged-in IMAP handle on INBOX; always ``_close_imap``-ed on exit (a login/select failure used to leak one fd per reconnect)."""
        # Test IMAP connection. The handle is closed in ``finally`` — before this, a failure in
        # login/select/search left the TCP socket open with no owner, leaking one fd per connect attempt.
        # Under the gateway's reconnect watcher (fresh adapter instance per retry) against an
        # unreachable/proxied host this grew monotonically until fd exhaustion on macOS's 256 soft limit
        # (#79889).
        imap = self._connect_imap()
        try:
            imap.login(self._address, self._password)
            _send_imap_id(imap)
            imap.select("INBOX")
            yield imap
        finally:
            _close_imap(imap)

    def _connect_smtp(self) -> smtplib.SMTP:
        """SMTP connection with TLS established (callers go straight to ``login()``). An unreachable IPv6 address can
        hang until the socket timeout, so connection-level failures retry through an IPv4-only socket path (no global
        resolver mutation); TLS verification errors are not retried."""
        host, port, security, ctx = self._smtp_host, self._smtp_port, self._smtp_security, _tls_context(self._smtp_tls_verify, self._smtp_host)
        try:
            return _open_smtp(host, port, security, ctx, smtplib.SMTP, smtplib.SMTP_SSL, timeout=SMTP_CONNECT_TIMEOUT)
        except (TimeoutError, ConnectionError, OSError) as exc:
            if isinstance(exc, ssl.SSLError):
                raise
            return _open_smtp(host, port, security, ctx, _IPv4SMTP, _IPv4SMTP_SSL, timeout=SMTP_CONNECT_TIMEOUT)

    # ------------------------------------------------------------------
    # IMAP folder-lifecycle helpers
    # ------------------------------------------------------------------

    def _open_imap(self) -> imaplib.IMAP4:
        """Open an authenticated IMAP connection (caller must ``_close_imap()``)."""
        imap = self._connect_imap()
        try:
            imap.login(self._address, self._password)
            _send_imap_id(imap)
        except Exception:
            _close_imap(imap)
            raise
        return imap

    def _finalize_imap(self) -> imaplib.IMAP4:
        """Return the long-lived connection used for finalize MOVEs.

        ``_finalize_message`` runs once per processed mail, so opening a
        fresh connection there cost a TLS handshake + LOGIN + ID round trip
        per message: a poll batch of N messages serialised N full connects,
        each with a 30s timeout.  The connection is cached on the adapter
        instead and probed with a cheap ``NOOP``; a server-side idle timeout
        (or any other breakage) simply reopens it.

        Caller must hold ``_finalize_lock``.
        """
        imap = self._finalize_conn
        if imap is not None:
            try:
                status, _ = imap.noop()
                if status == "OK":
                    return imap
            except (imaplib.IMAP4.error, OSError) as e:
                logger.debug("[Email] Cached finalize connection is stale (%s), reopening", e)
            self._drop_finalize_conn()
        imap = self._open_imap()
        self._finalize_conn = imap
        return imap

    def _drop_finalize_conn(self) -> None:
        """Close and forget the cached finalize connection."""
        imap, self._finalize_conn = self._finalize_conn, None
        if imap is not None:
            _close_imap(imap)

    def _ensure_folder(self, imap: imaplib.IMAP4, name: str) -> None:
        """Idempotently CREATE *name* on the IMAP server.

        ``IMAP CREATE`` returns ``NO`` if the folder already exists; that
        response is accepted silently — there is no portable EXISTS-check
        across all IMAP servers.  Anything else (``imaplib`` raises on
        ``BAD``, e.g. a read-only account that may not create folders) is
        surfaced as a warning ONCE per folder: it is not fatal here, but it
        is why every later MOVE will fail, so the operator needs the signal
        at connect time rather than as a stream of move failures.
        """
        if not name:
            return
        try:
            status = imap.create(name)[0]
        except (imaplib.IMAP4.error, OSError) as e:
            if name not in self._folder_create_warned:
                self._folder_create_warned.add(name)
                logger.warning(
                    "[Email] Could not CREATE IMAP folder %r: %s. Moves into "
                    "this folder will fail unless it already exists.",
                    name,
                    e,
                )
            else:
                logger.debug("[Email] CREATE %r still failing: %s", name, e)
            return
        if status == "OK":
            logger.info("[Email] Created IMAP folder %r", name)
        else:
            # NO — on virtually every server this is "already exists".
            logger.debug("[Email] CREATE %r returned %s (assuming it exists)", name, status)

    @staticmethod
    def _imap_move(
        imap: imaplib.IMAP4,
        uid: Any,
        dst_folder: str,
    ) -> _Move:
        """MOVE *uid* (in the currently SELECTed folder) to *dst_folder*.

        Tries RFC 6851 ``UID MOVE`` first; falls back to
        ``UID COPY`` + ``UID STORE +FLAGS \\Deleted`` + ``UID EXPUNGE`` on
        servers that don't advertise MOVE.  The fallback requires RFC 4315
        UIDPLUS so that only the moved message is expunged — a server with
        neither MOVE nor UIDPLUS is left alone entirely.
        """
        imap.response("COPYUID")  # discard a stale one
        # Try native MOVE first.
        try:
            status, data = imap.uid("MOVE", uid, dst_folder)
            if status == "OK":
                return _Move("moved", _copy_destination(imap))
            logger.debug("[Email] UID MOVE %s → %r: %s %s", uid, dst_folder, status, data)
        except (imaplib.IMAP4.error, OSError) as e:
            logger.debug("[Email] UID MOVE %s → %r raised: %s", uid, dst_folder, e)

        # Fallback: COPY + flag deleted + UID EXPUNGE the single UID.
        #
        # Only attempted with UIDPLUS. Without it the sole way to retire the
        # source copy is a global EXPUNGE, which permanently removes EVERY
        # \Deleted message in the folder — including mail some other client
        # flagged and has not expunged yet. Destroying a user's unrelated
        # mail is a far worse outcome than not moving ours, so bail out and
        # say why; the mail stays in place and the caller reports the failed
        # move.
        if "UIDPLUS" not in getattr(imap, "capabilities", ()):
            logger.warning(
                "[Email] Cannot move UID %s → %r: server advertises neither MOVE "
                "nor UIDPLUS, and a global EXPUNGE would delete unrelated mail. "
                "Leaving the message in place.",
                uid,
                dst_folder,
            )
            return _Move("failed")
        try:
            status, _ = imap.uid("COPY", uid, dst_folder)
        except (imaplib.IMAP4.error, OSError) as e:
            status = str(e)
        if status != "OK":
            logger.warning("[Email] UID COPY %s → %r failed: %s", uid, dst_folder, status)
            return _Move("failed")
        dest = _copy_destination(imap)
        try:
            for command, args in (("STORE", (uid, "+FLAGS", "(\\Deleted)")), ("EXPUNGE", (uid,))):
                status, data = imap.uid(command, *args)
                if status != "OK":
                    raise imaplib.IMAP4.error(f"{command} returned {status} {data}")
        except (imaplib.IMAP4.error, OSError) as e:
            logger.warning(
                "[Email] UID %s was copied to %r but the source copy could not be removed: %s",
                uid,
                dst_folder,
                e,
            )
            return _Move("partial", dest)
        return _Move("moved", dest)

    @staticmethod
    def _search_message_id(
        imap: imaplib.IMAP4,
        message_id: str,
    ) -> list[bytes]:
        """Return UIDs in the currently SELECTed folder matching *message_id*.

        Used to re-locate a mail after a ``UID MOVE`` (UIDs are not preserved
        across moves, but the RFC 2822 ``Message-ID`` header is stable).
        """
        if not message_id:
            return []
        # The Message-ID comes straight from an external sender's header and
        # is searched BEFORE any allowlist/auth check has run, so it is fully
        # attacker-controlled. Quote it as one IMAP literal (and refuse the
        # values that cannot be quoted at all) — unquoted, a Message-ID
        # carrying spaces or quotes would be read by the server as extra
        # search keys and could match, and therefore MOVE, unrelated mail.
        if not _imap_safe_literal(message_id):
            logger.warning(
                "[Email] Refusing IMAP SEARCH for malformed Message-ID %r "
                "(non-ASCII or control characters)",
                message_id,
            )
            return []
        try:
            status, data = imap.uid(
                "SEARCH", "HEADER", "Message-ID", _imap_quote(message_id)
            )
            if status != "OK" or not data or not data[0]:
                return []
            return data[0].split()
        except (imaplib.IMAP4.error, OSError) as e:
            logger.debug("[Email] SEARCH Message-ID %r failed: %s", message_id, e)
            return []

    def _finalize_message(self, message_id: str, source_folder: str, target_folder: Optional[str] = None,
                          locator: Optional[tuple[bytes, bytes]] = None) -> None:
        """Move a handled mail from *source_folder* to *target_folder* (default ``self._done_folder``).

        Runs in an executor thread (synchronous IMAP).  No-op when:
        - ``_done_folder`` is empty (opt-out — mail stays with ``\\Seen``, no moves at all).
        - the target is empty or already equals *source_folder*.
        - *message_id* is empty (cannot re-locate the mail after a MOVE).

        *locator* is the delivery's ``(UIDVALIDITY, UID)`` in *source_folder*; without a usable one the
        Message-ID must match exactly one mail.  Best-effort: failures are logged but never re-raised.
        """
        target = self._done_folder if target_folder is None else target_folder
        if not self._done_folder or not target:
            return
        if target == source_folder:
            return
        if not message_id:
            logger.debug(
                "[Email] Skipping finalize MOVE — no Message-ID for mail in %r",
                source_folder,
            )
            return
        # Serialises the shared connection. Dispatch is sequential today
        # (_check_inbox awaits one message at a time), so this never contends;
        # it keeps the cached handle correct if that ever changes.
        with self._finalize_lock:
            # Two attempts: a connection idle since the last poll can be
            # dropped by the server between the NOOP probe and the SELECT.
            for attempt in (1, 2):
                try:
                    imap = self._finalize_imap()
                    imap.select(source_folder)
                    validity = _imap_response(imap, "UIDVALIDITY")
                    uids = self._search_message_id(imap, message_id)
                    if locator and locator[0] == validity:
                        uids = [uid for uid in uids if uid == locator[1]]
                    if len(uids) != 1:
                        logger.warning(
                            "[Email] %d matches for Message-ID %s in %r — leaving it there, not moving to %r",
                            len(uids),
                            message_id,
                            source_folder,
                            target,
                        )
                        return
                    state = self._imap_move(imap, uids[0], target).state
                    if state == "moved":
                        logger.info("[Email] Finalized %s: %r → %r", message_id, source_folder, target)
                    else:
                        logger.warning("[Email] Move of %s from %r to %r %s", message_id, source_folder, target,
                                       "is incomplete" if state == "partial" else "failed")
                    return
                except (imaplib.IMAP4.error, OSError) as e:
                    self._drop_finalize_conn()
                    if attempt == 1:
                        logger.debug(
                            "[Email] Finalize MOVE attempt failed (%s) — reconnecting", e
                        )
                        continue
                    logger.error("[Email] Finalize MOVE failed: %s", e)
                except Exception:
                    # Callers rely on this never raising.
                    self._drop_finalize_conn()
                    logger.error("[Email] Finalize MOVE failed unexpectedly", exc_info=True)
                    return

    # ------------------------------------------------------------------
    # End folder-lifecycle helpers
    # ------------------------------------------------------------------

    def _fail(self, log_fmt: str, err: object, code: str, detail: str, *, retryable: bool) -> bool:
        """Log *err*, record a fatal error for the gateway's reconnect machinery, return False."""
        logger.error(log_fmt, err)
        self._set_fatal_error(code, detail, retryable=retryable)
        return False

    def _probe_imap(self, is_reconnect: bool) -> bool:
        """Connection test + seen-UID baseline. Sets a fatal error and returns False on failure."""
        try:
            with self._inbox() as imap:
                # Ensure managed folders exist before any MOVE touches them.
                # CREATE is idempotent (NO = already exists), safe on every
                # reconnect. Only when the lifecycle is active (done_folder
                # set) — with no Done there are no moves, so nothing needs
                # creating. _ensure_folder itself no-ops on an empty name
                # (e.g. Working skipped).
                if self._done_folder:
                    for _folder in (self._working_folder, self._done_folder, self._failed_folder, self._rejected_folder):
                        self._ensure_folder(imap, _folder)
                snapshot = self._seen_uids_snapshot.get(self._address)
                if is_reconnect and snapshot is not None:
                    # Same-process reconnect: restore the previous adapter's baseline so mail that
                    # arrived during the outage stays eligible for the next poll.
                    self._seen_uids = set(snapshot)
                    passed = "[Email] IMAP reconnect test passed. Restored %d seen UIDs; messages received during the outage will be processed."
                else:  # first connect (or no snapshot): mark all existing messages seen
                    status, data = imap.uid("search", None, "ALL")
                    self._seen_uids.update(data[0].split() if status == "OK" and data and data[0] else ())
                    passed = "[Email] IMAP connection test passed. %d existing messages skipped."
                self._trim_seen_uids()
                logger.info(passed, len(self._seen_uids))
            self._seen_uids_snapshot[self._address] = set(self._seen_uids)
            return True
        except Exception as e:
            # Always set an explicit fatal code, else the gateway treats every failure as transient with zero
            # owner signal. retryable=True because imaplib raises the same generic IMAP4.error for bad credentials
            # AND transient NOs (Gmail "too many simultaneous connections"); loops surface via NEEDS_ATTENTION.
            return self._fail("[Email] IMAP connection failed: %s", e, "email_imap_connect_error",
                              f"IMAP connection to {self._imap_host}:{self._imap_port} failed: {e}", retryable=True)

    def _probe_smtp(self) -> bool:
        """SMTP connect + login test. Sets a fatal error and returns False on failure."""
        try:
            smtp = self._connect_smtp()
            try:
                smtp.login(self._address, self._password)
                EmailAdapter._smtp_auth_streak.pop(self._address, None)
            finally:
                try:
                    smtp.quit()
                except Exception:  # health: allow BLE001 -- preserve login() result; QUIT teardown error must not mask auth verdict
                    logger.debug("[Email] SMTP QUIT after probe failed", exc_info=True)
            logger.info("[Email] SMTP connection test passed.")
            return True
        except smtplib.SMTPAuthenticationError as e:
            # 535 is ambiguous (wrong password vs transient throttling after IMAP burst, #161791),
            # so retry up to _SMTP_AUTH_RETRY_LIMIT 5xx replies since last login; 4xx/malformed never spend budget.
            permanent_5xx = 500 <= (e.smtp_code or 0) < 600
            streak = EmailAdapter._smtp_auth_streak.get(self._address, 0) + (1 if permanent_5xx else 0)
            retryable = (not permanent_5xx) or streak < EmailAdapter._SMTP_AUTH_RETRY_LIMIT
            if retryable:
                EmailAdapter._smtp_auth_streak[self._address] = streak
            else:
                # Clear exhausted streak on terminal demotion so a later /platforms resume or password
                # fix starts with a fresh retry budget rather than failing on its first transient 535.
                EmailAdapter._smtp_auth_streak.pop(self._address, None)
            suffix = (
                f"(consecutive failure {streak}/{EmailAdapter._SMTP_AUTH_RETRY_LIMIT})"
                if permanent_5xx
                else "(temporary 4xx rejection; will retry)"
            )
            detail = (f"SMTP authentication failed for {self._address}: {e} {suffix}. Check "
                      "EMAIL_PASSWORD (for Gmail/Outlook this must be an app password, not the account password).")
            return self._fail("[Email] SMTP authentication failed: %s", e, "email_auth_error",
                              detail, retryable=retryable)
        except Exception as e:
            return self._fail("[Email] SMTP connection failed: %s", e, "email_smtp_connect_error",
                              f"SMTP connection to {self._smtp_host} failed: {e}", retryable=True)

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        """Connect to the IMAP server and start polling for new messages."""
        # Validate up front so a missing host is an actionable config error, not IMAP4_SSL("") raising ``[Errno 8]``.
        required = (("EMAIL_ADDRESS", self._address), ("EMAIL_PASSWORD", self._password), ("EMAIL_IMAP_HOST", self._imap_host), ("EMAIL_SMTP_HOST", self._smtp_host))
        if missing := [name for name, value in required if not value]:
            message = f"Not configured — missing {', '.join(missing)}. Set it via `hermes gateway setup` (env) or platforms.email in config.yaml."
            # Non-retryable: a blank-but-present env var used to drive an indefinite retry loop that leaked until OOM.
            return self._fail("[Email] %s", message, "email_missing_configuration", message, retryable=False)
        if not self._probe_imap(is_reconnect) or not self._probe_smtp():
            return False
        if self._require_authenticated_sender and not self._authserv_id and self._address not in EmailAdapter._missing_pin_warned:
            EmailAdapter._missing_pin_warned.add(self._address)
            logger.warning("[Email] %s: %s.%s", self._address, _MISSING_AUTHSERV_REASON, _MISSING_AUTHSERV_HINT)
        self._running = True
        self._poll_task = asyncio.create_task(self._poll_loop())
        print(f"[Email] Connected as {self._address}")
        self._wire_plugin_handlers(None)  # plugin-registered native handlers
        return True

    async def disconnect(self) -> None:
        """Stop polling and disconnect."""
        self._running = False
        await cancel_task(self._poll_task)
        self._poll_task = None
        # Release the cached finalize connection — the poll task is stopped,
        # so nothing will reopen it.
        with self._finalize_lock:
            self._drop_finalize_conn()
        self._open_mails.clear()
        self._retry.clear()
        logger.info("[Email] Disconnected.")

    async def _poll_loop(self) -> None:
        """Poll IMAP for new messages at regular intervals."""
        while self._running:
            try:
                await self._check_inbox()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("[Email] Poll error: %s", e)
            await asyncio.sleep(self._poll_interval)

    async def _check_inbox(self) -> None:
        """Check INBOX for unseen messages and dispatch them."""
        loop = asyncio.get_running_loop()

        async def authorize_on_loop(msg_data: dict[str, Any]) -> bool:
            return self._sender_accepted(msg_data["sender_addr"], msg_data)

        def gate(candidate: dict[str, Any]) -> bool:
            # Authorization reads profile-scoped policy and pairing state on the adapter's event loop;
            # the blocking IMAP worker waits for that verdict before asking the server for RFC822.
            # A closed loop (stop race) yields None: fail closed without leaking the coroutine.
            fut = safe_schedule_threadsafe(authorize_on_loop(candidate), loop, logger=logger,
                                           log_message="[Email] Could not schedule sender authorization")
            return fut is not None and fut.result()

        await self._reap_orphaned_mails()
        await self._retry_deferred()
        messages = await asyncio.to_thread(self._fetch_new_messages, gate)
        # Dispatch partial results BEFORE escalating a failure — a mid-batch exception returns what was fetched (already marked seen).
        for msg_data in messages:
            await self._dispatch_message(msg_data)
        if self._last_fetch_failed:
            # The IMAP check itself failed (not an empty inbox): route through the fatal-error hook so the gateway's
            # reconnect/backoff re-establishes the mailbox. The handler runs detached (gateway/run.py), so awaiting it is safe.
            # The handler runs in a detached task (gateway/run.py), so awaiting it from our own poll task is
            # safe even though teardown cancels this task. See #80016.
            self._last_fetch_failed = False
            self._set_fatal_error("email_imap_fetch_failed", self._last_fetch_error or "IMAP fetch failed", retryable=True)
            await self._notify_fatal_error()

    def _mark_uid_consumed(self, imap: imaplib.IMAP4, uid: Any) -> None:
        """Remember a rejected UID and mark it seen without fetching its MIME body."""
        self._seen_uids.add(uid)
        self._trim_seen_uids()
        status, _ = imap.uid("store", uid, "+FLAGS.SILENT", r"(\Seen)")
        if status != "OK":
            logger.warning("[Email] Could not mark rejected UID %s seen", uid)
        # Rejected before the RFC822 fetch, so the mail never reaches
        # _dispatch_message / _finalize_message. Move it INBOX → Done right
        # here (its UID is still valid in INBOX) so a drop leaves INBOX just
        # like a processed mail does; done_folder="" keeps upstream behaviour
        # (INBOX + \Seen).
        target = self._rejected_target()
        if target and self._imap_move(imap, uid, target).state == "failed":
            logger.warning("[Email] Rejected-folder MOVE to %r failed for UID %s — mail remains in INBOX", target, uid)

    def _fetch_new_messages(self, preauthorize: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
        """Fetch unseen messages; bounded headers pass *preauthorize* before RFC822 is requested."""
        results = []
        try:
            with self._inbox() as imap:
                validity = _imap_response(imap, "UIDVALIDITY")
                status, data = imap.uid("search", None, "UNSEEN")
                for uid in (data[0].split() if status == "OK" and data and data[0] else []):
                    if uid in self._seen_uids:
                        continue
                    header_status, header_data = imap.uid("fetch", uid, _PREAUTH_FETCH)
                    if header_status != "OK":
                        continue
                    raw_headers = _imap_payload(header_data)
                    if raw_headers is None or len(raw_headers) > _MAX_PREAUTH_HEADER_BYTES:
                        logger.warning("[Email] Unusable pre-authorization headers for UID %s, skipping", uid)
                        self._mark_uid_consumed(imap, uid)
                        continue
                    try:
                        candidate = self._parse_fetched_headers(uid, raw_headers)
                        accepted = candidate is not None and preauthorize(candidate)
                    except Exception as auth_exc:
                        logger.error("[Email] Failed to authorize message UID %s, skipping: %s", uid, auth_exc)
                        accepted = False
                    if not accepted:
                        self._mark_uid_consumed(imap, uid)
                        continue
                    status, msg_data = imap.uid("fetch", uid, "(RFC822)")
                    if status != "OK":
                        continue  # transient per-UID refusal: leave unseen so the next poll retries
                    # Mark seen once a response arrived (even malformed) so garbage is skipped once, not retried forever —
                    # but NOT before the fetch: a connection failure must leave the rest of the batch eligible for the next poll.
                    self._seen_uids.add(uid)
                    self._trim_seen_uids()
                    if (raw_email := _imap_payload(msg_data)) is None:
                        logger.warning("[Email] Unexpected IMAP response structure for UID %s, skipping", uid)
                        continue
                    # One poison message (unparseable headers, pathological attachment, DNS hiccup) must not abort the batch or force a reconnect.
                    try:
                        # See #80032.
                        parsed = self._parse_fetched_message(uid, raw_email)
                    except Exception as parse_exc:
                        logger.error("[Email] Failed to process message UID %s, skipping: %s", uid, parse_exc)
                        continue
                    if parsed is not None:
                        # Two-stage move: park the mail in the Working folder
                        # while the agent processes it.  A crash mid-processing
                        # leaves a visible "in-flight" trail in Hermes_Working
                        # instead of silently staying in INBOX with \Seen.
                        # Only mail that passed the pre-fetch *preauthorize*
                        # gate gets here; rejected UIDs went INBOX → Done in
                        # _mark_uid_consumed without a body fetch.
                        #
                        # Gated on the FULL lifecycle being enabled:
                        #   - done_folder must be set, else there are no moves
                        #     at all (done_folder="" = upstream behaviour,
                        #     INBOX + \Seen); moving to Working with no Done
                        #     would strand the mail.
                        #   - a Message-ID must be present: the mail is
                        #     re-located in Working by Message-ID for the final
                        #     MOVE → Done (UIDs do not survive a MOVE), so
                        #     without one it could not advance.
                        # Mail that skips the Working move stays in INBOX and
                        # is moved straight to Done by _finalize_message (when
                        # done is set). Skipped entirely for automated/noreply
                        # senders (parsed is None above) — those never land in
                        # results and so never get a Working/Done move either,
                        # same as pre-lifecycle behaviour.
                        message_id = parsed.get("message_id", "")
                        source_folder = "INBOX"
                        locator = (validity, uid) if validity else None
                        if self._done_folder and self._working_folder and message_id:
                            move = self._imap_move(imap, uid, self._working_folder)
                            if move.state != "failed":
                                source_folder, locator = self._working_folder, move.dest
                            else:
                                logger.warning(
                                    "[Email] Working-folder MOVE failed for UID %s "
                                    "— mail remains in INBOX",
                                    uid,
                                )
                        # Carries the folder where the mail now lives so
                        # _dispatch_message → _finalize_message knows where to
                        # find it for the final MOVE → Done.
                        parsed["source_folder"], parsed["locator"] = source_folder, locator
                        results.append(parsed)
        except Exception as e:
            # _close_imap guarantees the socket dies even when logout() raises IMAP4.abort on a broken
            # connection (#79889).
            logger.error("[Email] IMAP fetch error: %s", e)
            self._last_fetch_failed, self._last_fetch_error = True, str(e)
        # Keep the reconnect snapshot current so a mid-outage adapter recreation does not re-dispatch messages already processed.
        self._seen_uids_snapshot[self._address] = set(self._seen_uids)
        return results

    def _message_metadata(self, uid: bytes, msg: email_lib.message.Message) -> Optional[dict[str, Any]]:
        """Parse sender-facing headers and authentication without touching the MIME body."""
        if not (sender_addr := _extract_email_address(msg.get("From", ""))):  # never dispatch an empty identity
            logger.debug("[Email] Dropping message with no parseable From address: %r", msg.get("From", ""))
            return None
        sender_name = _decode_header_value(msg.get("From", ""))
        if "<" in sender_name:
            sender_name = sender_name.split("<")[0].strip().strip('"')
        subject = _decode_header_value(msg.get("Subject", "(no subject)"))
        if _is_automated_sender(sender_addr, dict(msg.items())):
            logger.debug("[Email] Skipping automated sender: %s", sender_addr)
            return None
        sender_authenticated, auth_reason = _verify_sender_authentication(msg, sender_addr, authserv_id=self._authserv_id)
        return {"uid": uid, "sender_addr": sender_addr, "sender_name": sender_name, "subject": subject,
                "message_id": msg.get("Message-ID", ""), "in_reply_to": msg.get("In-Reply-To", ""),
                "date": msg.get("Date", ""), "sender_authenticated": sender_authenticated, "auth_reason": auth_reason}

    def _parse_fetched_headers(self, uid: bytes, raw_headers: bytes | bytearray) -> Optional[dict[str, Any]]:
        """Parse the bounded IMAP header preflight without constructing a MIME tree."""
        return self._message_metadata(uid, BytesHeaderParser().parsebytes(bytes(raw_headers)))

    def _parse_fetched_message(self, uid: bytes, raw_email: bytes | bytearray) -> Optional[dict[str, Any]]:
        """Parse an authorized RFC822 payload into a dispatchable dict."""
        msg = email_lib.message_from_bytes(raw_email)
        if (metadata := self._message_metadata(uid, msg)) is None:
            return None
        metadata.update(body=_extract_text_body(msg),
                        attachments=_extract_attachments(msg, skip_attachments=self._skip_attachments))
        return metadata

    @staticmethod
    def _allow_all_senders() -> bool:
        """True when the operator opted into any sender (EMAIL_ or GATEWAY_ALLOW_ALL_USERS).

        Both names go through the scoped reader: under multiplex ``os.environ`` is the DEFAULT
        profile's opt-in, and borrowing it opened every secondary mailbox to any sender."""
        return any(_get_secret(name, "").strip().lower() in _TRUTHY
                   for name in ("EMAIL_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS"))

    def _answers_unknown_senders(self) -> bool:
        """True when ``platforms.email.unauthorized_dm_behavior`` opts into ``pair`` or ``decline``."""
        behavior = (self.config.extra or {}).get("unauthorized_dm_behavior")
        return isinstance(behavior, str) and behavior.strip().lower() in {"pair", "decline"}

    def _sender_accepted(self, sender_addr: str, msg_data: dict[str, Any]) -> bool:
        """Pre-dispatch sender gate: self, automated, authorization, From: authentication."""
        if sender_addr == self._address.translate(_ASCII_LOWER):
            return False
        if _is_automated_sender(sender_addr, {}):
            logger.debug("[Email] Dropping automated sender at dispatch: %s", sender_addr)
            return False
        allowed_raw = _get_secret("EMAIL_ALLOWED_USERS", "").strip()
        # Parsed like the gateway's allowlists (JSON list literals included), or '["alice"]' would dodge the guard below.
        listed = set()
        for raw in (allowed_raw, _get_secret("GATEWAY_ALLOWED_USERS", "")):
            raw = decode_json_list_literal(raw)
            listed.update(str(a).strip().translate(_ASCII_LOWER) for a in (raw if isinstance(raw, list) else str(raw).split(","))
                          if str(a).strip())
        is_listed = sender_addr in listed
        if is_listed:
            granted = True
        elif sender_addr.split("@", 1)[0] in listed:
            # The gateway's check also matches an address by its bare local part (#119446), so an entry like "alice"
            # would admit, or pair, alice@<any domain>; the domain is the sender's to choose.
            logger.debug("[Email] Dropping sender whose local part alone matches an allowlist entry: %s", sender_addr)
            return False
        else:
            # Approved pairings grant access too, and only the gateway's own check sees them. Its verdict also decides
            # open access: GATEWAY_ALLOW_ALL_USERS beside a GATEWAY_ALLOWED_USERS list grants a stranger nothing there.
            verdict = self._is_sender_authorized(sender_addr, "dm", sender_addr)
            granted = verdict if verdict is not None else (not allowed_raw and self._allow_all_senders())
        # Drop senders the gateway would neither authorize nor answer (pair/decline) before a MessageEvent (and thread
        # context) exists — otherwise a dispatch/authorization race can send a reply even though the handler returned None.
        if not granted and not self._answers_unknown_senders():
            logger.debug("[Email] Dropping unauthorized sender at dispatch (unknown senders are ignored): %s", sender_addr)
            return False
        # Reject spoofed senders (GHSA-rxqh-5572-8m77): every grant keys on the attacker-controlled From:, and a pairing
        # code or decline is mailed back to it; fail-closed. Open access is no exception: the session and every reply
        # key on From:, so a forged one lands in that address's conversation and makes the agent mail it.
        # Warn only where the operator can act: a known misconfiguration, or a listed contact's own mail failing.
        # Forged stranger mail (open access grants everyone) stays at debug.
        if self._require_authenticated_sender and not msg_data.get("sender_authenticated", False):
            auth_reason = msg_data.get("auth_reason", "no verdict")
            hint = _DROP_HINTS.get(auth_reason, "")
            if is_listed or (granted and hint):
                logger.warning("[Email] Dropping sender %s with unauthenticated From (%s).%s", hash_for_log(sender_addr), auth_reason, hint)
                logger.debug("[Email] Unauthenticated From address: %s", sender_addr)
            else:
                logger.debug("[Email] Dropping %s sender with unauthenticated From: %s (%s)",
                             "authorized" if granted else "unknown", sender_addr, auth_reason)
            return False
        return True

    def _failed_target(self) -> str:
        return self._failed_folder or self._done_folder

    def _rejected_target(self) -> str:
        return (self._rejected_folder or self._done_folder) if self._done_folder else ""

    async def _finalize_in_executor(self, message_id: str, source_folder: str, target_folder: Optional[str] = None,
                                    locator: Optional[tuple[bytes, bytes]] = None) -> None:
        try:
            await asyncio.get_running_loop().run_in_executor(
                None, self._finalize_message, message_id, source_folder, target_folder, locator)
        except Exception:
            logger.error("[Email] Finalize of %s failed unexpectedly", message_id, exc_info=True)

    def _track_open_mail(self, msg_data: dict[str, Any], event: MessageEvent) -> None:
        self._open_mails[msg_data["delivery"]] = (
            msg_data["message_id"], msg_data["source_folder"], msg_data.get("locator"), event, time.monotonic())
        while len(self._open_mails) > _OPEN_MAILS_MAX:
            _, evicted = self._open_mails.popitem(last=False)
            logger.warning("[Email] Open-mail tracking full; %s stays in its folder", evicted[0])

    async def _finalize_open_mail(self, delivery: int, target_folder: Optional[str] = None) -> None:
        """Pop *delivery* from the open map and move it to *target_folder* (default Done); a no-op when untracked (exactly-once)."""
        entry = self._open_mails.pop(delivery, None)
        if entry is not None:
            await self._finalize_in_executor(entry[0], entry[1], target_folder, entry[2])

    async def on_processing_start(self, event: MessageEvent) -> None:
        """Overridden so the runner also fires the hooks for queued follow-up turns."""
        await super().on_processing_start(event)

    async def on_processing_complete(self, event: MessageEvent, outcome: ProcessingOutcome) -> None:
        """Move the mail and every mail merged into its turn to Done (SUCCESS) or Failed (FAILURE); CANCELLED leaves them in Working."""
        try:
            await super().on_processing_complete(event, outcome)
        except Exception:
            logger.warning("[Email] Base on_processing_complete failed", exc_info=True)
        try:
            deliveries = sorted(getattr(event, "deliveries", ()))
            if not deliveries:  # a runtime-restored copy: only an unambiguous Message-ID identifies the mail
                matches = [key for key, entry in self._open_mails.items() if entry[0] == event.message_id]
                deliveries = matches if len(matches) == 1 else []
            for delivery in deliveries:
                if outcome == ProcessingOutcome.CANCELLED:
                    self._open_mails.pop(delivery, None)
                elif outcome == ProcessingOutcome.FAILURE:
                    await self._finalize_open_mail(delivery, self._failed_target())
                else:
                    await self._finalize_open_mail(delivery)
        except Exception:
            logger.warning("[Email] Finalize on processing complete failed", exc_info=True)

    def _session_idle(self, event: MessageEvent) -> bool:
        """True only when neither the adapter nor the runner holds a turn or queue for the event's session."""
        key = self._event_session_key(event)
        if key in self._active_sessions or key in self._pending_messages or key in self._text_debounce_store():
            return False
        runner = self.gateway_runner
        if runner is None:
            return True
        if runner._is_session_running(key):
            return False
        state = runner._peek_session_state(key)
        return not (state is not None and state.conversation.queued_events)

    async def _reap_orphaned_mails(self) -> None:
        """Stop tracking mails whose completion hook never fired; outcome unknown, so they stay where they are."""
        now = time.monotonic()
        for delivery, (message_id, folder, _, event, ts) in list(self._open_mails.items()):
            if now - ts < _ORPHAN_GRACE_SECONDS:
                continue
            try:
                idle = self._session_idle(event)
            except Exception as e:
                logger.debug("[Email] Idle check failed for %s: %s", message_id, e, exc_info=True)
                continue
            if idle:
                self._open_mails.pop(delivery, None)
                logger.warning("[Email] No completion hook for %s; outcome unknown, leaving it in %r", message_id, folder)

    async def _dispatch_message(self, msg_data: dict[str, Any]) -> None:
        """Convert a fetched email into a MessageEvent and dispatch it."""
        sender_addr = msg_data["sender_addr"]
        message_id = msg_data["message_id"]
        # Folder the mail lives in, set by _fetch_new_messages for every mail it hands over.
        # Mail dispatched without it was never moved, so there is nothing to finalize.
        source_folder = msg_data.get("source_folder")
        delivery = msg_data.setdefault("delivery", next(self._deliveries))  # a re-dispatch keeps its number
        tracked = deferred = defer = cancelled = False
        target = self._failed_target()
        event: Optional[MessageEvent] = None
        try:
            if not self._sender_accepted(sender_addr, msg_data):
                target = self._rejected_target()
                return
            subject, body, attachments = msg_data["subject"], msg_data["body"].strip(), msg_data["attachments"]
            text = f"[Subject: {subject}]\n\n{body}" if subject and not subject.startswith("Re:") else body  # subject unless reply
            # DOCUMENT wins over PHOTO for mixed attachments: run.py keys image handling off the per-path mime type regardless
            # of message_type, but document-context injection gates strictly on MessageType.DOCUMENT — so DOCUMENT surfaces both.
            kinds = {att["type"] for att in attachments}
            self._thread_context[sender_addr] = {"subject": subject, "message_id": message_id}
            name = msg_data["sender_name"] or sender_addr
            event = _EmailMessageEvent(
                text=text or "(empty email)", message_id=message_id,
                message_type=MessageType.DOCUMENT if "document" in kinds else MessageType.PHOTO if "image" in kinds else MessageType.TEXT,
                source=self.build_source(chat_id=sender_addr, chat_name=name, chat_type="dm", user_id=sender_addr, user_name=name,
                                         message_id=message_id),
                media_urls=[att["path"] for att in attachments], media_types=[att["media_type"] for att in attachments],
                reply_to_message_id=msg_data["in_reply_to"] or None, deliveries=frozenset({delivery}))
            logger.info("[Email] New message from %s (%d chars, %d attachments)", hash_for_log(sender_addr), len(body), len(attachments))
            logger.debug("[Email] Message from %s, subject: %s", sender_addr, subject)
            # Tracked before handle_message: the turn may complete before it returns.
            if self._done_folder and source_folder and message_id:
                self._track_open_mail(msg_data, event)
                tracked = True
            self._unanswered.add(message_id)
            await self.handle_message(event)
            deferred = event._gateway_accepted is True or self._queued_by_base(event)
            # A refusal the sender was told about is final; only a silent one is retried.
            defer = not deferred and message_id in self._unanswered and self._deferrable(event, msg_data, source_folder)
            if event.get_command():
                target = self._done_folder
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            self._unanswered.discard(message_id)
            # Accepted events finalize from on_processing_complete (or the reaper); everything else never will.
            if deferred:
                self._retry.pop(delivery, None)
            elif cancelled:  # outcome unknown: the mail stays where it is
                self._open_mails.pop(delivery, None)
                self._retry.pop(delivery, None)
            elif defer:
                self._open_mails.pop(delivery, None)
                await self._retry_note(msg_data, event)
            elif source_folder:
                self._retry.pop(delivery, None)
                if tracked:
                    await self._finalize_open_mail(delivery, target)
                else:
                    await self._finalize_in_executor(message_id, source_folder, target, msg_data.get("locator"))

    def _queued_by_base(self, event: MessageEvent) -> bool:
        """The busy text debounce and the pending slot never set _gateway_accepted; the shared runtime does."""
        if self._shared_runtime_owns_input(event) or event.get_command():
            return False
        key = self._event_session_key(event)
        return key in self._text_debounce_store() or key in self._pending_messages

    def _deferrable(self, event: MessageEvent, msg_data: dict[str, Any], source_folder: Optional[str]) -> bool:
        """Refused because the sender's session was busy, not a deliberate drop."""
        if not (self._done_folder and source_folder and msg_data["message_id"]) or event.get_command():
            return False
        try:
            return not self._session_idle(event)
        except Exception as e:
            logger.debug("[Email] Busy check failed for %s: %s", msg_data["message_id"], e, exc_info=True)
            return False

    async def _give_up_retry(self, msg_data: dict[str, Any], reason: str) -> None:
        """Stop retrying: the mail moves to the Failed folder, or stays in its folder when that is unset."""
        mid = msg_data["message_id"]
        self._retry.pop(msg_data["delivery"], None)
        failed = self._failed_folder
        logger.warning("[Email] %s for %s; %s", reason, mid,
                       f"moving it to {failed!r}" if failed else "leaving it in its folder")
        if failed:
            await self._finalize_in_executor(mid, msg_data["source_folder"], failed, msg_data.get("locator"))

    async def _retry_note(self, msg_data: dict[str, Any], event: MessageEvent) -> None:
        """Keep a refused mail in its folder for re-dispatch; at the bound it is given up."""
        mid, delivery = msg_data["message_id"], msg_data["delivery"]
        entry = self._retry.get(delivery)
        now = time.monotonic()
        attempts, first = (entry[3], entry[2]) if entry else (0, now)
        if attempts >= _RETRY_MAX_ATTEMPTS or now - first > _RETRY_MAX_AGE_SECONDS:
            await self._give_up_retry(msg_data, f"Giving up re-dispatch after {attempts} attempts")
            return
        self._retry[delivery] = [msg_data, event, first, attempts]
        while len(self._retry) > _OPEN_MAILS_MAX:
            _, dropped = self._retry.popitem(last=False)
            logger.warning("[Email] Retry map full; leaving %s in its folder", dropped[0]["message_id"])
        logger.info("[Email] %s refused while the session is busy; will re-dispatch (attempt %d)", mid, attempts + 1)

    async def _retry_deferred(self) -> None:
        """Re-dispatch refused mails whose session is idle now."""
        for delivery, (msg_data, event, first, attempts) in list(self._retry.items()):
            mid = msg_data["message_id"]
            if time.monotonic() - first > _RETRY_MAX_AGE_SECONDS:
                await self._give_up_retry(msg_data, "Re-dispatch timed out")
                continue
            try:
                if not self._session_idle(event):
                    continue
            except Exception as e:
                logger.debug("[Email] Idle check failed for %s: %s", mid, e, exc_info=True)
                continue
            missing = [a["path"] for a in msg_data["attachments"] if not await asyncio.to_thread(os.path.exists, a["path"])]
            if missing:
                await self._give_up_retry(msg_data, f"Attachments are gone ({missing})")
                continue
            self._retry[delivery][3] = attempts + 1
            await self._dispatch_message(msg_data)

    async def _run_send(self, fn, args: tuple, log_fmt: str, *log_args) -> SendResult:
        """Run a blocking SMTP sender in the executor; wrap its Message-ID in a SendResult."""
        try:
            return SendResult(success=True, message_id=await asyncio.get_running_loop().run_in_executor(None, fn, *args))
        except Exception as e:
            logger.error(log_fmt, *log_args, e)
            return SendResult(success=False, error=str(e))

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """Send an email reply to the given address."""
        self._unanswered.discard(reply_to)
        return await self._run_send(self._send_email, (chat_id, content, reply_to), "[Email] Send failed to %s: %s", chat_id)

    def _message_id_domain(self) -> str:
        """Domain for generated Message-IDs; ``localhost`` when EMAIL_ADDRESS lacks ``@``."""
        return (self._address.rsplit("@", 1)[-1] if "@" in self._address else "") or "localhost"

    def _new_reply(self, to_addr: str, body: str, reply_to_msg_id: Optional[str] = None, *,
                   attach_empty_body: bool = False) -> tuple[MIMEMultipart, str, str]:
        """Build a threaded reply skeleton. Returns ``(msg, msg_id, subject)``."""
        msg, ctx = MIMEMultipart(), self._thread_context.get(to_addr, {})
        subject = ctx.get("subject", "Hermes Agent")
        if not subject.startswith("Re:"):
            subject = f"Re: {subject}"
        original_msg_id = reply_to_msg_id or ctx.get("message_id")
        threading = (("In-Reply-To", original_msg_id), ("References", original_msg_id)) if original_msg_id else ()
        msg_id = f"<hermes-{uuid.uuid4().hex[:12]}@{self._message_id_domain()}>"
        for key, value in (("From", self._address), ("To", to_addr), ("Subject", subject), *threading,
                           ("Date", formatdate(localtime=True)), ("Message-ID", msg_id)):
            msg[key] = value
        if body or attach_empty_body:
            msg.attach(MIMEText(body, "plain", "utf-8"))
        return msg, msg_id, subject

    def _smtp_send(self, msg: MIMEMultipart) -> None:
        """Login, send, and always release the SMTP connection (quit, else close)."""
        smtp = self._connect_smtp()
        try:
            smtp.login(self._address, self._password)
            smtp.send_message(msg)
        finally:
            try:
                smtp.quit()
            except Exception:
                smtp.close()

    def _send_email(self, to_addr: str, body: str, reply_to_msg_id: Optional[str] = None) -> str:
        """Send an email via SMTP. Runs in executor thread."""
        msg, msg_id, subject = self._new_reply(to_addr, body, reply_to_msg_id, attach_empty_body=True)
        self._smtp_send(msg)
        logger.info("[Email] Sent reply %s to %s", msg_id, hash_for_log(to_addr))
        logger.debug("[Email] Reply to %s, subject: %s", to_addr, subject)
        return msg_id

    def _send_with_files(self, to_addr: str, body: str, files: list[tuple[Path, str]], *, lenient: bool,
                         reply_to_msg_id: Optional[str] = None) -> str:
        """Send a reply with attachments; *lenient* logs-and-skips unattachable files instead of raising.
        An explicit *reply_to_msg_id* threads the mail like ``_send_email`` does (#10131)."""
        msg, msg_id, _ = self._new_reply(to_addr, body, reply_to_msg_id)
        for path, name in files:
            try:
                _attach_file(msg, path, name)
            except Exception as e:
                if not lenient:
                    raise
                logger.warning("[Email] Failed to attach %s: %s", path, e)
        self._smtp_send(msg)
        return msg_id

    async def send_image(self, chat_id: str, image_url: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """Send an image URL as part of an email body (``metadata`` unused)."""
        return await self.send(chat_id, f"{caption or ''}\n\nImage: {image_url}".strip(), reply_to)

    async def send_multiple_images(self, chat_id: str, images: list[tuple[str, str]],
                                   metadata: Optional[dict[str, Any]] = None, human_delay: float = 0.0) -> SendResult:
        """One email per batch: local files attached, URL images linked in the body (no remote download); base-class fallback on failure."""
        if not images:
            return SendResult(success=False, error="no images to send")
        from urllib.parse import unquote as _unquote
        body_parts, local_paths = [], []
        for image_url, alt_text in images:
            if alt_text:
                body_parts.append(alt_text)
            if not image_url.startswith("file://"):
                body_parts.append(t("platform.email.image_line", url=image_url))  # parity with send_image
            elif Path(local_path := _unquote(image_url[7:])).exists():
                local_paths.append(local_path)
            else:
                logger.warning("[Email] Skipping missing image: %s", local_path)
        if not local_paths and not body_parts:
            return SendResult(success=False, error="no valid images in batch")
        try:
            message_id = await asyncio.get_running_loop().run_in_executor(None, self._send_email_with_attachments, chat_id, "\n\n".join(body_parts), local_paths)
        except Exception as e:
            logger.error("[Email] Multi-image send failed, falling back: %s", e, exc_info=True)
            return await super().send_multiple_images(chat_id, images, metadata, human_delay)
        return SendResult(success=True, message_id=message_id)

    def _send_email_with_attachments(self, to_addr: str, body: str, file_paths: list[str]) -> str:
        """Send an email with multiple file attachments via SMTP (unattachable files are skipped)."""
        msg_id = self._send_with_files(to_addr, body, [(Path(f), Path(f).name) for f in file_paths], lenient=True)
        logger.info("[Email] Sent multi-attachment email to %s (%d files)", hash_for_log(to_addr), len(file_paths))
        return msg_id

    async def send_document(self, chat_id: str, file_path: str, caption: Optional[str] = None,
                            file_name: Optional[str] = None, reply_to: Optional[str] = None, **kwargs) -> SendResult:
        """Send a file as an email attachment."""
        return await self._run_send(self._send_email_with_attachment, (chat_id, caption or "", file_path, file_name, reply_to),
                                    "[Email] Send document failed: %s")

    def _send_email_with_attachment(self, to_addr: str, body: str, file_path: str, file_name: Optional[str] = None,
                                    reply_to_msg_id: Optional[str] = None) -> str:
        """Send an email with a single file attachment via SMTP (raises if unattachable)."""
        return self._send_with_files(to_addr, body, [(Path(file_path), file_name or Path(file_path).name)], lenient=False,
                                     reply_to_msg_id=reply_to_msg_id)

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        """Return basic info about the email chat."""
        return {"name": chat_id, "type": "dm", "chat_id": chat_id, "subject": self._thread_context.get(chat_id, {}).get("subject", "")}


# Plugin glue: register() exposes the platform via the registry; EMAIL_* env → PlatformConfig seeding stays in core.
async def _standalone_send(pconfig, chat_id, message, *, thread_id=None, media_files=None, force_document=False):
    """Out-of-process Email delivery via SMTP (one-shot); standalone_sender_fn contract."""
    extra = getattr(pconfig, "extra", {}) or {}
    address, password = extra.get("address") or _get_secret("EMAIL_ADDRESS", ""), _get_secret("EMAIL_PASSWORD", "")
    smtp_host, smtp_port = extra.get("smtp_host") or _get_secret("EMAIL_SMTP_HOST", ""), _esecret_int("EMAIL_SMTP_PORT", 587)
    smtp_security = _normalize_security(_get_secret("EMAIL_SMTP_SECURITY", "") or extra.get("smtp_security"), default="tls" if smtp_port == 465 else "starttls")
    smtp_tls_verify = _esecret_bool("EMAIL_SMTP_TLS_VERIFY", is_truthy_value(extra.get("smtp_tls_verify"), default=True))
    if not all([address, password, smtp_host]):
        return send_error("Email not configured (EMAIL_ADDRESS, EMAIL_PASSWORD, EMAIL_SMTP_HOST required)")
    try:
        msg = MIMEText(message, "plain", "utf-8")
        for key, value in (("From", address), ("To", chat_id), ("Subject", t("platform.email.standalone_subject")), ("Date", formatdate(localtime=True))):
            msg[key] = value
        server = _open_smtp(smtp_host, smtp_port, smtp_security, _tls_context(smtp_tls_verify, smtp_host), smtplib.SMTP, smtplib.SMTP_SSL)
        server.login(address, password)
        server.send_message(msg)
        server.quit()
        return {"success": True, "platform": "email", "chat_id": chat_id}
    except Exception as e:
        try:
            from gateway.outbound.send import _error as _e
            return _e(f"Email send failed: {e}")
        except Exception:
            return send_error(f"Email send failed: {e}")


def _is_connected(config) -> bool:
    """Connected when an address is configured (PlatformConfig.extra or EMAIL_ADDRESS)."""
    if (getattr(config, "extra", {}) or {}).get("address"):
        return True
    import hermes_cli.gateway as gateway_mod
    return bool((gateway_mod.get_env_value("EMAIL_ADDRESS") or "").strip())


# System-prompt platform hint (PlatformEntry.platform_hint); cached-prompt bytes, keep stable.
_PLATFORM_HINT = (
    "You are communicating via email. Write clear, well-structured responses suitable for email. Use "
    "plain text formatting (no markdown). Keep responses concise but complete. You can send file "
    "attachments — include MEDIA:/absolute/path/to/file in your response. The subject line is preserved "
    "for threading. Do not include greetings or sign-offs unless contextually appropriate."
)


_SEND_TARGET_RE = re.compile(r"^\s*[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\s*$")


def register(ctx) -> None:
    """Plugin entry point — called by the Hermes plugin system."""
    from . import gateway_env  # env -> GatewayConfig bridge (gateway.config_env)
    ctx.register_platform(
        target_ref_syntax_fn=regex_stripped_parser(_SEND_TARGET_RE),
        standalone_send=StandaloneSendPolicy(text_direct=True),
        name="email", label="Email", adapter_factory=EmailAdapter, check_fn=check_email_requirements, is_connected=_is_connected,
        dashboard_description="Talk to Hermes through an IMAP/SMTP mailbox.",
        docs_url="https://hermes-agent.nousresearch.com/docs/user-guide/messaging/",
        dashboard_env_vars=("EMAIL_ADDRESS", "EMAIL_PASSWORD", "EMAIL_IMAP_HOST", "EMAIL_SMTP_HOST"),
        dashboard_required_env=("EMAIL_ADDRESS", "EMAIL_PASSWORD", "EMAIL_IMAP_HOST", "EMAIL_SMTP_HOST"),
        required_env=["EMAIL_ADDRESS", "EMAIL_PASSWORD", "EMAIL_SMTP_HOST"],
        install_hint="Email uses the Python stdlib (smtplib/imaplib) — no extra deps", cron_deliver_env_var="EMAIL_HOME_ADDRESS", standalone_sender_fn=_standalone_send,
        max_message_length=50_000, pii_safe=True, emoji="📧", allow_update_command=True,
        platform_hint=_PLATFORM_HINT,
        display_tier="minimal",
        env_overrides=gateway_env.ENV_OVERRIDES,
        env_enable_credentials=gateway_env.ENV_ENABLE_CREDENTIALS, **gateway_env.AUTHZ,
    )
