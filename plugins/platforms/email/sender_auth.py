"""Evaluate the receiving MTA's topmost Authentication-Results stamp before dispatch.

The configured receiver must strip incoming fields claiming any pinned identity,
including encoded forms if enabled. A matching name alone does not prove origin.
"""

import base64
import binascii
import logging
import quopri
import re
import string
from dataclasses import dataclass
from email.message import Message
from typing import Optional

logger = logging.getLogger(__name__)

# Sender addresses fold ASCII case only: str.lower() maps U+212A KELVIN SIGN to "k", so a non-ASCII local part could
# fold onto an allowlisted address while authentication only proves the domain.
_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
# Authentication-Results clause head (``dmarc=pass``), matched only at the start of a clause.
_AUTH_METHOD_RE = re.compile(r"\s*(dmarc|dkim|spf|auth)\s*=\s*([a-z]+)(?=\s|$)", re.IGNORECASE | re.ASCII)
_NO_AUTH_RESULTS_REASON = "no Authentication-Results header"
_UNTRUSTED_AUTHSERV_REASON = "no Authentication-Results from trusted authserv-id"
_MISSING_AUTHSERV_REASON = "authserv-id is not configured; refusing to trust Authentication-Results"
# One token of a clause: a property we read (``header.from=x``; the value may be or contain a quoted-string), or
# any other whitespace-delimited token consumed whole, so text inside quotes or other values is never read as a prop.
_QUOTED = r'"(?:[^"\\]|\\.)*"'
_SPF_IDENTITIES = ("smtp.mailfrom", "smtp.from", "envelope-from", "smtp.mail", "mailfrom", "return-path")
_AUTH_PROPERTIES = ("header.from", "header.d", "header.i", "smtp.auth", *_SPF_IDENTITIES)
_AUTH_PROP_RE = re.compile(
    rf'({"|".join(map(re.escape, _AUTH_PROPERTIES))})\s*=\s*((?:{_QUOTED}|[^\s";])+)'
    rf'|(?:{_QUOTED}|[^\s"])+',
    re.IGNORECASE,
)


# Receiver IDs are opaque, not necessarily hostnames. Keep the quotes as
# part of the pin, just as the topmost field comparison does.
_RECEIVER = re.compile(rf'(?:{_QUOTED}|[^\s",;()*?{{}}\\]+)')
_SEPARATOR = re.compile(rf'{_QUOTED}|,')
_POOL = re.compile(r"([a-zA-Z][a-zA-Z0-9._-]*)\{(0|[1-9][0-9]{0,5})\.\.(0|[1-9][0-9]{0,5})\}([a-zA-Z0-9._-]*)")
_MAX_PINS = 1024
_MAX_PIN_LENGTH = 1024  # Bound expanded pool storage independently of DNS naming rules.
_MAX_FIELDS = 8
_WORD = re.compile(r"=\?(?:utf-8|us-ascii)\?([bq])\?([!-~]+)\?=", re.ASCII | re.IGNORECASE)


def parse_receiver_ids(value: object) -> frozenset[str]:
    """Accept a YAML list or comma-delimited exact names. Reject the entire set on a typo."""
    if isinstance(value, str):
        # Split only on commas outside quoted IDs. YAML lists already have boundaries.
        names = []
        start = 0
        for match in _SEPARATOR.finditer(value):
            if match[0] == ",":
                names.append(value[start:match.start()])
                start = match.end()
        names.append(value[start:])
    elif isinstance(value, list):
        names = value
    else:
        return frozenset()
    pins: set[str] = set()
    remaining = _MAX_PINS
    for item in names:
        if not isinstance(item, str):
            return frozenset()
        name = item.strip()
        if len(name) > _MAX_PIN_LENGTH or not name.isascii() or not name.isprintable() or name == '""':
            return frozenset()
        if _RECEIVER.fullmatch(name):
            remaining -= 1
            if remaining < 0:
                return frozenset()
            pins.add(name.lower())
        elif match := _POOL.fullmatch(name):
            prefix, first, last, suffix = match.groups()
            start, end = int(first), int(last)
            remaining -= end - start + 1
            if end < start or remaining < 0:
                return frozenset()
            pins.update(f"{prefix}{i}{suffix}".lower() for i in range(start, end + 1))
        else:
            return frozenset()
    return frozenset(pins)


@dataclass(frozen=True)
class ReceiverPolicy:
    """Optional capabilities scoped to a subset of the account's exact pins."""
    split: frozenset[str] = frozenset()
    smtp: frozenset[str] = frozenset()
    encoded: frozenset[str] = frozenset()

    @classmethod
    def from_config(cls, extra: dict, pins: frozenset[str]) -> "ReceiverPolicy":
        def select(key: str) -> frozenset[str]:
            raw = extra.get(key)
            if not raw:
                return frozenset()
            if key == "allow_encoded_auth_results":
                if raw is True:
                    return pins
                if not isinstance(raw, list):
                    logger.warning("[Email] Expected a boolean or receiver list for %s", key)
                    return frozenset()
            ids = parse_receiver_ids(raw)
            if ids and ids <= pins:
                return ids
            logger.warning("[Email] Ignoring invalid %s: select only pinned receivers", key)
            return frozenset()

        return cls(split=select("split_authserv_ids"), smtp=select("smtp_authserv_ids"),
                   encoded=select("allow_encoded_auth_results"))

    def needs_wire_order(self, msg: Message) -> bool:
        """A filtered view preserves stamp order but can hide intervening headers."""
        stamps = (v for k, v in msg.raw_items() if k.lower() == "authentication-results")
        first = next(stamps, None)
        if first is None or next(stamps, None) is None:
            return False
        head = _parse_stamp(str(first), self.encoded)
        return bool(head and head[0] in self.split)


def _decode_stamp(text: str) -> Optional[str]:
    """Decode a wholly encoded stamp once. Never decode fragments inside cleartext."""
    parts = []
    for word in text.split():
        match = _WORD.fullmatch(word)
        if not match or len(word) > 75:
            return None
        encoding, payload = match.groups()
        if "?" in payload:
            return None
        if encoding.lower() == "b":
            try:
                part = base64.b64decode(payload, validate=True)
            except binascii.Error:
                return None
        else:
            if re.search(r"=(?![0-9a-fA-F]{2})", payload):
                return None
            part = quopri.decodestring(payload, header=True)
        if any(c < 32 or c > 126 for c in part):
            return None
        parts.append(part.decode("ascii"))
    return "".join(parts)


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


def _auth_identity_domain(name: str, value: str) -> str:
    # RFC 6376 §3.5: d= is a domain, i= is [local-part]@domain. Keep an
    # invalid identity as an empty domain so it cannot be ignored by all().
    if (name == "header.d" and "@" in value) or (name == "header.i" and value.count("@") != 1):
        return ""
    return _domain_of(value)


def _domains_aligned(a: str, b: str) -> bool:
    """Existing Hermes domain policy: equal or a dot-suffix, not a public suffix lookup."""
    a = (a or "").strip().translate(_ASCII_LOWER).rstrip(".")
    b = (b or "").strip().translate(_ASCII_LOWER).rstrip(".")
    return bool(a and b) and (a == b or a.endswith("." + b) or b.endswith("." + a))


def _parse_stamp(raw: str, encoded_ids: frozenset[str]) -> list[str] | None:
    # Unfold continuation lines without merging distinct spaces inside quoted IDs.
    stamp = re.sub(r"\r?\n(?=[ \t])", "", raw).strip()
    encoded = stamp.startswith("=?")
    if encoded:
        if not encoded_ids or (decoded := _decode_stamp(stamp)) is None:
            return None
        stamp = decoded
    clauses = _ar_clauses(stamp)
    if not clauses or not clauses[0].isascii():
        return None
    clauses[0] = clauses[0].strip().lower()
    if encoded and clauses[0] not in encoded_ids:
        return None
    return clauses


def _verify_sender_authentication(
    msg: Message, from_addr: str, *, authserv_id: str | frozenset[str],
    policy: ReceiverPolicy = ReceiverPolicy(),
) -> tuple[bool, str]:
    """Anchor trust to the first stamp. Never search for a better receiver further down."""
    from_domain = _domain_of(from_addr)
    if not from_domain:
        return False, "missing From domain"
    fields = iter(msg.raw_items())
    top = next((v for k, v in fields if k.lower() == "authentication-results"), None)
    if top is None:
        return False, _NO_AUTH_RESULTS_REASON
    pins = parse_receiver_ids(authserv_id) if isinstance(authserv_id, str) else authserv_id
    if not pins:
        return False, _MISSING_AUTHSERV_REASON
    head = _parse_stamp(str(top), policy.encoded)
    if not head:
        return False, "invalid or unsupported Authentication-Results"
    receiver, *clauses = head
    if receiver not in pins:
        return False, _UNTRUSTED_AUTHSERV_REASON
    if receiver in policy.split:
        # Only operators whose MTA strips competing stamps can opt in. Preserve wire
        # order: a Received line, any other header or a new receiver ends this block.
        for index, (name, raw) in enumerate(fields, 2):
            if name.lower() != "authentication-results":
                break
            following = _parse_stamp(str(raw), policy.encoded)
            if not following:
                return False, "invalid split Authentication-Results"
            if following[0] != receiver:
                break
            if index > _MAX_FIELDS:
                return False, "too many split Authentication-Results"
            clauses.extend(following[1:])
    return _evaluate_verdicts(clauses, from_addr, from_domain, receiver in policy.smtp)


def _submission_matches(props: list[tuple[str, str]], sender: str) -> bool:
    """RFC 8601 §2.7.4: smtp.auth is the authorization identity, not the envelope."""
    identities = [v.translate(_ASCII_LOWER) for p, v in props if p == "smtp.auth"]
    return identities == [sender] and all(
        v.translate(_ASCII_LOWER) == sender for p, v in props if p in _SPF_IDENTITIES
    )


def _evaluate_verdicts(
    clauses: list[str], from_addr: str, from_domain: str, allow_smtp: bool,
) -> tuple[bool, str]:
    # Each verdict comes from the head of its own clause (split outside quotes/comments) and its domains only from that
    # clause: a quoted local part or comment can otherwise smuggle ``spf=pass``/``header.d=`` (GHSA-rxqh-5572-8m77).
    results: dict[str, list[tuple[str, list[tuple[str, str]]]]] = {"dmarc": [], "spf": [], "dkim": [], "auth": []}
    for clause in clauses:
        if m := _AUTH_METHOD_RE.match(clause):
            results[m.group(1).lower()].append((m.group(2).lower(), _auth_props(clause)))

    def aligned(props: list[tuple[str, str]], names: tuple[str, ...], *, required: bool = True) -> bool:
        domains = [_auth_identity_domain(p, v) for p, v in props if p in names]
        return (bool(domains) or not required) and all(_domains_aligned(d, from_domain) for d in domains)

    if len(results["dmarc"]) > 1:
        return False, "ambiguous dmarc result"
    # every header.from in the dmarc clause must be the From domain we parsed (absent header.from: trust the verdict)
    if any(r == "pass" and aligned(props, ("header.from",), required=False) for r, props in results["dmarc"]):
        return True, "dmarc=pass"
    # one SMTP transaction has one MAIL FROM verdict: a second spf clause means the SPF signal is not trusted
    if len(results["spf"]) == 1 and (spf := results["spf"][0])[0] == "pass" and aligned(spf[1], _SPF_IDENTITIES):
        return True, "spf=pass aligned"
    # Prefer the signing domain for each signature. Some receivers report only
    # the DKIM user identifier. The visible From cannot identify the signer.
    for result, props in results["dkim"]:
        if result != "pass":
            continue
        identity = "header.d" if any(p == "header.d" for p, _ in props) else "header.i"
        if aligned(props, (identity,)):
            return True, "dkim=pass aligned"
    # An authenticated submission is a separate, opt-in path only when the
    # receiver reports no domain verdict. It never overrides a failure.
    if allow_smtp and len(results["auth"]) == 1:
        verdict, props = results["auth"][0]
        if (verdict == "pass" and _submission_matches(props, from_addr)
                and all(r == "none" for method in ("dmarc", "spf", "dkim") for r, _ in results[method])):
            return True, "authenticated submission matches From"
    # The stamp can contain addresses and sender-controlled text. Only log a fixed reason.
    if not any(results.values()):
        return False, "no supported sender authentication result"
    return False, "no aligned sender authentication pass"
