"""Doctor output primitives shared by every ``hermes_cli.doctor_*`` module."""

from __future__ import annotations

import functools
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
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
    """Match *value* as written or as a URL carries it: any character may be percent-encoded, and ``+`` is a
    space in a query, so a server can repeat either one for the other."""
    return "".join(c if c.isascii() and c.isalnum() else r"(?:[+ ]|%2[Bb]|%20)" if c in "+ " else
                   f"(?:{re.escape(c)}|(?i:{re.escape(quote(c, safe='', errors='replace'))}))" for c in value)


def mask_credentials(message: str, *secrets: str | None) -> str:
    """Replace each of *secrets* in *message*, in every form an error may quote it."""
    # Exceptions may interpolate the value or its repr. Replace longer forms first
    # so an overlapping credential cannot leave a suffix of another one visible.
    # Shorter values are placeholders ("none", "x"): replacing them would only garble the message.
    stripped = {secret.strip() for secret in secrets if secret}
    values = {value for secret in stripped if len(secret) >= 8 for value in (secret, repr(secret)[1:-1])}
    if not values:
        return message
    return re.sub("|".join(map(_secret_pattern, sorted(values, key=len, reverse=True))), "[REDACTED]", message)


def format_probe_error(error: Exception | str, *secrets: str | None) -> str:
    """Scrub known probe credentials before applying the shared support redactor."""
    message = str(error)
    # httpx includes the entire rejected header as a bytes repr, without its name.
    # Opaque API keys therefore cannot reliably be recognized by a text redactor.
    # Matched on the text, not the type: the MCP client uses httpx2, whose class is a different one.
    if _REFUSED_HEADER_RE.search(message):
        return "Invalid HTTP header value; check configured credentials for line breaks or other invalid characters"
    return redact_debug_support_text(mask_credentials(message, *secrets)) or type(error).__name__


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
