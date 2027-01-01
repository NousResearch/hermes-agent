"""Sender authentication for the email gateway."""

import re
import string
from email.message import Message
from typing import Optional

# Sender addresses fold ASCII case only: str.lower() maps U+212A KELVIN SIGN to "k", so a non-ASCII local part could
# fold onto an allowlisted address while authentication only proves the domain.
_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
# Authentication-Results clause head (``dmarc=pass``), matched only at the start of a clause.
_AUTH_METHOD_RE = re.compile(r"\s*(dmarc|dkim|spf)\s*=\s*([a-z]+)(?=\s|$)", re.IGNORECASE | re.ASCII)
_NO_AUTH_RESULTS_REASON = "no Authentication-Results header"
_UNTRUSTED_AUTHSERV_REASON = "no Authentication-Results from trusted authserv-id"
_MISSING_AUTHSERV_REASON = "authserv-id is not configured; refusing to trust Authentication-Results"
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
_MAX_PINS = 1024
_MAX_PIN_LENGTH = 1024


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
    if len(names) > _MAX_PINS:
        return frozenset()
    for item in names:
        if not isinstance(item, str):
            return frozenset()
        name = item.strip()
        if len(name) > _MAX_PIN_LENGTH:
            return frozenset()
        if versioned := _VERSIONED_RECEIVER.fullmatch(name):
            name = f"{versioned[1]} {versioned[2]}"
        if not name.isascii() or not name.isprintable() or name == '""':
            return frozenset()
        if not _RECEIVER.fullmatch(name):
            return frozenset()
        pins.add(name.lower())
    return frozenset(pins)


def _parse_stamp(raw: str) -> list[str] | None:
    # Unfold continuation lines without merging distinct spaces inside quoted IDs.
    stamp = re.sub(r"\r?\n(?=[ \t])", "", raw).strip()
    clauses = _ar_clauses(stamp)
    if not clauses or not clauses[0].isascii():
        return None
    # Match the original spelling up to the version, then check the whole
    # comment-free ID. Trailing comments are fine, quoted spaces stay exact.
    if (versioned := _VERSIONED_RECEIVER.match(stamp)) and versioned[0] == clauses[0].strip():
        clauses[0] = f"{versioned[1]} {versioned[2]}".lower()
    else:
        clauses[0] = clauses[0].strip().lower()
    return clauses


def _verify_sender_authentication(
    msg: Message, from_addr: str, *, authserv_id: str | frozenset[str],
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
    head = _parse_stamp(str(top))
    if not head:
        return False, "invalid or unsupported Authentication-Results"
    receiver, *clauses = head
    if receiver not in pins:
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
    return False, "no aligned sender authentication pass"
