"""Doctor output primitives shared by every ``hermes_cli.doctor_*`` module."""

from __future__ import annotations

import functools
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterable
from urllib.parse import quote

from hermes_cli.colors import Colors, color
from hermes_cli.debug_redaction import redact_debug_support_text


# httpx says "Illegal", Python's http.client (boto3) "Invalid"; both then quote the header value as bytes.
_REFUSED_HEADER_RE = re.compile(r"Illegal header value |Invalid header value b['\"]")


def credential_parts(value: str) -> list[str]:
    """*value* and its words: a server can repeat the token of ``Bearer <token>``, ``session=<token>``
    or ``--key=<token>`` on its own."""
    return [value, *re.split(r"[\s=;,]+", value)]


def _secret_pattern(value: str) -> str:
    """Match *value* as written, as a URL carries it (any character percent-encoded; ``+`` is a space in a
    query, so a server can repeat either one for the other), or as JSON escapes it."""
    def char(c: str) -> str:
        if c.isascii() and c.isalnum():
            return c
        encoded = quote(c, safe="", errors="replace")
        if c in "+ ":
            forms = [r"[+ ]", r"%2[Bb]", r"%20"]
        elif encoded == c:  # "-", ".", "_", "~": two equal alternatives would double the attempts per character
            forms = [re.escape(c)]
        else:
            forms = [re.escape(c), f"(?i:{re.escape(encoded)})"]
        if c in '/"\\':
            forms.append(re.escape(f"\\{c}"))
        if ord(c) <= 0xFFFF:
            forms.append(rf"(?i:\\u{ord(c):04x})")
        return f"(?:{'|'.join(forms)})"
    return "".join(map(char, value))


# ``postgres``, ``db_password``, ``--api-key``, ``oauth2_token``: plain words, unlike the ``q7ZP3mN8`` of a token.
# Atomic: the last letter of a word fits two places, so a long name that does not match would be tried 2^words times.
_NAME_WORD = r"(?>\d{0,4}[A-Za-z]{1,19}\d{0,4}[A-Za-z]?)"
_NAME_RE = re.compile(rf"-{{0,2}}{_NAME_WORD}(?:[_.\-]{_NAME_WORD})*")
# How the names end that the redactors know a secret by.
_LABELS = ("key", "token", "secret", "password", "passwd", "pass", "passphrase", "pwd", "pw", "credential", "credentials", "auth",
           "authorization", "cookie", "session", "signature", "sig", "jwt", "code", "bearer", "basic", "digest")
_LABEL_END_RE = re.compile(rf"(?:{'|'.join(_LABELS)})\Z", re.IGNORECASE)
# A value that is no plain word can still be a name in the text, or the start of one: ``app2024x9_password=...``.
_NOT_A_NAME_HERE = (rf"(?!(?i:[\w.\-]{{0,60}}(?:{'|'.join(_LABELS)})\b"
                    rf"|(?:{'|'.join(f'(?<={label})' for label in _LABELS)})[\"'\\]*\s*[=:,]))")


def may_name_a_secret(value: str) -> bool:
    """Whether a redactor may need *value* to recognize the secret after it: a plain word or name, or a text
    that ends in a label (``Authorization: Bearer``, ``https://host/?access_token=``, ``https://user:``)."""
    text = value.rstrip("\"'\\ ")
    *before, last = re.split(r"(?:[\s=:;,?&#\"'\\]|//)+", text.rstrip("=:,\"'\\ _.-"))
    if _LABEL_END_RE.search(last) and (before or not value[-1:].isalnum()):
        return True
    return bool(_NAME_RE.fullmatch(last)) and (not before or text[-1] in "=:,")


def _known_values(secrets: Iterable[str | None]) -> set[str]:
    # Exceptions may interpolate the value or its repr.
    # Shorter values are placeholders ("none", "x"): replacing them would only garble the message.
    stripped = {secret.strip() for secret in secrets if secret}
    return {value for secret in stripped if len(secret) >= 8 for value in (secret, repr(secret)[1:-1])}


def _replace_values(message: str, values: Iterable[str], unless: str = "") -> str:
    # Replace longer forms first so an overlapping credential cannot leave a suffix of another one visible.
    pattern = "|".join(map(_secret_pattern, sorted(values, key=len, reverse=True)))
    return re.sub(f"(?:{pattern}){unless}", "[REDACTED]", message) if pattern else message


def mask_credentials(message: str, *secrets: str | None) -> str:
    """Replace each of *secrets* in *message*, in every form an error may quote it, before a redactor reads it.

    Names stay: without ``password`` the redactor no longer recognizes the secret in ``password=...``, which
    need not be one of *secrets*. ``format_probe_error`` replaces them after the redactor."""
    return _replace_values(message, (v for v in _known_values(secrets) if not may_name_a_secret(v)), _NOT_A_NAME_HERE)


def format_probe_error(error: Exception | str, *secrets: str | None) -> str:
    """Scrub known probe credentials before applying the shared support redactor."""
    message = str(error)
    # httpx includes the entire rejected header as a bytes repr, without its name.
    # Opaque API keys therefore cannot reliably be recognized by a text redactor.
    # Matched on the text, not the type: the MCP client uses httpx2, whose class is a different one.
    if _REFUSED_HEADER_RE.search(message):
        return "Invalid HTTP header value; check configured credentials for line breaks or other invalid characters"
    redacted = redact_debug_support_text(mask_credentials(message, *secrets))
    return _replace_values(redacted, _known_values(secrets)) or type(error).__name__


def _mark(glyph: str, col: str):
    return lambda text, detail="": print(f"  {color(glyph, col)} {text}" + (f" {color(detail, Colors.DIM)}" if detail else ""))


check_ok, check_warn, check_fail = _mark("✓", Colors.GREEN), _mark("⚠", Colors.YELLOW), _mark("✗", Colors.RED)


def check_info(text: str):
    print(f"    {color('→', Colors.CYAN)} {text}")


def check_bool(cond, ok, bad, *, fail: bool = False):
    """``check_ok(*ok)`` when *cond* else ``check_warn(*bad)`` (``check_fail`` with fail=True); returns bool(cond).
    *ok* / *bad* are a text string or a ``(text, detail)`` tuple."""
    args = ok if cond else bad
    (check_ok if cond else (check_fail if fail else check_warn))(*((args,) if isinstance(args, str) else args))
    return bool(cond)


def _section(title: str) -> None:
    """Print a doctor section banner: blank line + bold cyan ◆ title."""
    print()
    print(color(f"◆ {title}", Colors.CYAN, Colors.BOLD))


def _fail_and_issue(text: str, detail: str, fix: str, issues: list[str]) -> None:
    """Emit a check_fail and append the corresponding fix instruction."""
    check_fail(text, detail)
    issues.append(fix)


@contextmanager
def warn_on_error(text: str, detail: str = "({e})", report=check_warn):
    """Best-effort block: an exception prints ``report(text.format(e=e), detail.format(e=e))`` (nothing when
    *text* is ``""``) instead of propagating. ``{e}`` in either string is the exception."""
    try:
        yield
    except Exception as e:
        if text:
            report(text.format(e=e), detail.format(e=e))


@dataclass
class Finding:
    """What one doctor check contributed: auto-fixable issues, manual-only issues, fixes applied."""

    issues: list = field(default_factory=list)
    manual_issues: list = field(default_factory=list)
    fixed: int = 0

    def merge(self, other: Finding) -> None:
        self.issues.extend(other.issues)
        self.manual_issues.extend(other.manual_issues)
        self.fixed += other.fixed


def doctor_check(on_error: str | None = None, detail: str = ""):
    """Turn ``fn(should_fix, f: Finding)`` into a ``(should_fix) -> Finding`` doctor check.

    *on_error* None: exceptions propagate (as they always did for that check). Otherwise the check is
    best-effort via :func:`warn_on_error` (``""`` = silent) and the partial Finding is still returned,
    so issues recorded before the crash survive."""
    def deco(fn):
        @functools.wraps(fn)
        def check(should_fix: bool) -> Finding:
            f = Finding()
            if on_error is None:
                fn(should_fix, f)
            else:
                with warn_on_error(on_error, detail):
                    fn(should_fix, f)
            return f
        return check
    return deco


def ensure_dir(f: Finding, should_fix: bool, path, exists_msg: str, created_msg: str, missing_msg: str) -> None:
    """ok when *path* exists; with --fix create it (counts as fixed); else warn "(will be created on first use)"."""
    if path.exists():
        check_ok(exists_msg)
    elif should_fix:
        path.mkdir(parents=True, exist_ok=True)
        check_ok(created_msg)
        f.fixed += 1
    else:
        check_warn(missing_msg, "(will be created on first use)")
