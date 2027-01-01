"""Sender authentication for the email gateway."""

import re
import string
from email.message import Message
from typing import Optional

# Sender addresses fold ASCII case only: str.lower() maps U+212A KELVIN SIGN to "k", so a non-ASCII local part could
# fold onto an allowlisted address while authentication only proves the domain.
_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
# Authentication-Results clause head (``dmarc=pass``), matched only at the start of a clause.
_AUTH_METHOD_RE = re.compile(r"\s*(dmarc|dkim|spf)\s*=\s*([a-z]+)", re.IGNORECASE)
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


def _verify_sender_authentication(msg: Message, from_addr: str, *, authserv_id: str) -> tuple[bool, str]:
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
