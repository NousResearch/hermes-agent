"""Sender authentication for the email gateway."""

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
_VERDICT_HEAD = re.compile(r"\s*(?:dmarc|dkim|spf)[0-9]*(?![\w.-])", re.ASCII | re.IGNORECASE)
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


# Receiver IDs are opaque, not necessarily hostnames. Keep the quotes as
# part of the pin, just as the topmost field comparison does.
_RECEIVER_NAME = rf'(?:{_QUOTED}|[^\s",;()*\\]+)'
_RECEIVER = re.compile(rf'{_RECEIVER_NAME}(?: [0-9]+)?')
_VERSIONED_RECEIVER = re.compile(rf'({_RECEIVER_NAME})[ \t]+([0-9]+)')
_SEPARATOR = re.compile(rf'{_QUOTED}|,')
_POOL = re.compile(r"([a-zA-Z][a-zA-Z0-9._-]*)\{([0-9]{1,6})\.\.([0-9]{1,6})\}([a-zA-Z0-9._-]*)")
_MAX_PINS = 1024
_MAX_PIN_LENGTH = 1024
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
                if len(names) >= _MAX_PINS - 1:
                    return frozenset()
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
        # Only a structured YAML entry requests expansion. Braces in an
        # existing receiver ID must continue to identify exactly one receiver.
        if isinstance(item, dict) and item.keys() == {"range"}:
            pattern = item["range"]
            if not isinstance(pattern, str) or len(pattern) > _MAX_PIN_LENGTH:
                return frozenset()
            match = _POOL.fullmatch(pattern)
            if not match:
                return frozenset()
            prefix, first, last, suffix = match.groups()
            start, end = int(first), int(last)
            padded = first != str(start) or last != str(end)
            if padded and len(first) != len(last):
                return frozenset()
            width = len(first) if padded else 0
            remaining -= end - start + 1
            if end < start or remaining < 0:
                return frozenset()
            prefix, suffix = prefix.lower(), suffix.lower()
            pins.update(f"{prefix}{i:0{width}d}{suffix}" for i in range(start, end + 1))
            continue
        if not isinstance(item, str):
            return frozenset()
        name = item.strip()
        if len(name) > _MAX_PIN_LENGTH:
            return frozenset()
        if versioned := _VERSIONED_RECEIVER.fullmatch(name):
            name = f"{versioned[1]} {versioned[2]}"
        if not name.isascii() or not name.isprintable() or name == '""':
            return frozenset()
        remaining -= 1
        if remaining < 0 or not _RECEIVER.fullmatch(name):
            return frozenset()
        pins.add(name.lower())
    return frozenset(pins)


@dataclass(frozen=True)
class ReceiverPolicy:
    """Optional capabilities scoped to a subset of the account's exact pins."""
    smtp: frozenset[str] = frozenset()
    split: frozenset[str] = frozenset()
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

        return cls(
            smtp=select("smtp_authserv_ids"),
            split=select("split_authserv_ids"),
            encoded=select("allow_encoded_auth_results"),
        )

    def needs_wire_order(self, msg: Message) -> bool:
        """A filtered view preserves stamp order but can hide intervening headers."""
        if not self.split:
            return False
        fields = iter(msg.raw_items())
        first = next((v for k, v in fields if k.lower() == "authentication-results"), None)
        name, raw = next(fields, ("", ""))
        # Filtering can hide a boundary, but a visible boundary is conclusive.
        if first is None or name.lower() != "authentication-results":
            return False
        head = _parse_stamp(str(first), self.encoded)
        if not head or head[0] not in self.split:
            return False
        second = _parse_stamp(str(raw), self.encoded)
        return second is None or second[0] == head[0]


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
    # Match the original spelling up to the version, then check the whole
    # comment-free ID. Trailing comments are fine, quoted spaces stay exact.
    if (versioned := _VERSIONED_RECEIVER.match(stamp)) and versioned[0] == clauses[0].strip():
        clauses[0] = f"{versioned[1]} {versioned[2]}".lower()
    else:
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
    blocks = [clauses]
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
            blocks.append(following[1:])
    result = _evaluate_verdicts(blocks, from_addr, from_domain, receiver in policy.smtp)
    if not result[0] and receiver not in policy.split:
        # Diagnostic only. Never use a later field to authorize the sender.
        name, raw = next(fields, ("", ""))
        if name.lower() == "authentication-results":
            other = _parse_stamp(str(raw), policy.encoded)
            if other and other[0] == receiver:
                return False, "repeated receiver fields; review split_authserv_ids and inbound header stripping"
    return result


def _submission_matches(props: list[tuple[str, str]], sender: str) -> bool:
    """RFC 8601 §2.7.4: smtp.auth is the authorization identity, not the envelope."""
    sender = sender.translate(_ASCII_LOWER)
    identities = [v.translate(_ASCII_LOWER) for p, v in props if p == "smtp.auth"]
    return identities == [sender] and all(
        v.translate(_ASCII_LOWER) == sender for p, v in props if p in _SPF_IDENTITIES
    )


_MethodResults = dict[str, list[tuple[str, list[tuple[str, str]]]]]


def _domain_verdict(results: _MethodResults, from_domain: str) -> tuple[bool, str] | None:
    """Return a decisive domain result, leaving submission policy to the caller."""
    def aligned(props: list[tuple[str, str]], names: tuple[str, ...], *, required: bool = True) -> bool:
        domains = [_domain_of(v) for p, v in props if p in names]
        return (bool(domains) or not required) and all(_domains_aligned(d, from_domain) for d in domains)

    if len(results["dmarc"]) > 1:
        return False, "ambiguous dmarc result"
    # every header.from in the dmarc clause must be the From domain we parsed (absent header.from: trust the verdict)
    if any(r == "pass" and aligned(props, ("header.from",), required=False) for r, props in results["dmarc"]):
        return True, "dmarc=pass"
    # one SMTP transaction has one MAIL FROM verdict: a second spf clause means the SPF signal is not trusted
    if len(results["spf"]) == 1 and (spf := results["spf"][0])[0] == "pass" and aligned(spf[1], _SPF_IDENTITIES):
        return True, "spf=pass aligned"
    # Check each signature separately. Use header.i only when header.d is absent.
    # header.from identifies the visible sender and cannot establish DKIM alignment.
    for result, props in results["dkim"]:
        if result != "pass":
            continue
        identity = "header.d" if any(p == "header.d" for p, _ in props) else "header.i"
        if aligned(props, (identity,)):
            return True, "dkim=pass aligned"
    return None


def _evaluate_verdicts(
    blocks: list[list[str]], from_addr: str, from_domain: str, allow_smtp: bool,
) -> tuple[bool, str]:
    # Each verdict comes from the head of its own clause (split outside quotes/comments) and its domains only from that
    # clause: a quoted local part or comment can otherwise smuggle ``spf=pass``/``header.d=`` (GHSA-rxqh-5572-8m77).
    results: _MethodResults = {"dmarc": [], "spf": [], "dkim": [], "auth": []}
    # A single field can contain independent signatures. Reject contradictory
    # evidence across fields in either order. "none" is neutral.
    passed = negative = False
    unsupported = False
    for block in blocks:
        field_unsupported = False
        field_pass = field_negative = False
        for clause in block:
            if not (match := _AUTH_METHOD_RE.match(clause)):
                # A bare or versioned method may carry a verdict we cannot interpret.
                # Never let a later stamp supply a pass across that boundary.
                field_unsupported |= bool(_VERDICT_HEAD.match(clause))
                continue
            method, verdict = match[1].lower(), match[2].lower()
            if method == "auth" and not allow_smtp:
                continue
            results[method].append((verdict, _auth_props(clause)))
            field_pass |= verdict == "pass"
            field_negative |= verdict not in ("pass", "none")
        if unsupported and field_pass:
            return False, "unsupported verdict before split results"
        unsupported |= field_unsupported
        if (passed and field_negative) or (negative and field_pass):
            return False, "conflicting receiver fields"
        passed |= field_pass
        negative |= field_negative

    decision = _domain_verdict(results, from_domain)
    if decision is not None:
        return decision
    # An authenticated submission is a separate, opt-in path only when the
    # receiver reports no domain verdict. It never overrides a failure.
    if allow_smtp and not unsupported and len(results["spf"]) <= 1 and len(results["auth"]) == 1:
        verdict, props = results["auth"][0]
        if (verdict == "pass" and _submission_matches(props, from_addr)
                and all(r == "none" for method in ("dmarc", "spf", "dkim") for r, _ in results[method])):
            return True, "authenticated submission matches From"
    return False, "no aligned sender authentication pass"
