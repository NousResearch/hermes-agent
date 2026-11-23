"""F4: double-confirmation with nonce for irreversible deletes (ported idea
from fix-storage's double-press confirm, govijr/fix-storage @ c5911bb, MIT).

When trash-before-delete is DISABLED (F3 off), a file-tool delete is
irreversible, so ``ShellFileOperations.delete_file`` refuses the first
attempt and issues a single-use nonce bound to that exact path (TTL 120s).
The caller resends the same delete carrying the nonce
(``*** Delete File: <path>  # confirm=<nonce>``) to proceed.

Nonce store is in-memory (the agent process owns delete_file); a fresh
process starts with an empty store, which fails closed (old nonces die).
"""

import hmac
import re
import secrets
import time

NONCE_TTL_SECONDS = 120

# Trailing `` # confirm=<hex>`` on a V4A ``*** Delete File:`` header.
DELETE_CONFIRM_RE = re.compile(r"^(.*?)\s+#\s*confirm=([0-9a-fA-F]{8,64})\s*$")

# path -> (nonce, expiry_monotonic)
_PENDING: dict[str, tuple[str, float]] = {}


def split_delete_confirm(raw: str) -> tuple[str, str | None]:
    """Split a Delete header path into ``(path, confirm_nonce|None)``."""
    m = DELETE_CONFIRM_RE.match(raw.strip())
    if m:
        return m.group(1).strip(), m.group(2).lower()
    return raw.strip(), None


def _prune(now: float) -> None:
    for p in [p for p, (_, exp) in _PENDING.items() if exp <= now]:
        _PENDING.pop(p, None)


def issue_nonce(path: str) -> str:
    """Issue (or re-issue) a confirmation nonce for *path*."""
    now = time.monotonic()
    _prune(now)
    nonce = secrets.token_hex(8)
    _PENDING[path] = (nonce, now + NONCE_TTL_SECONDS)
    return nonce


def consume_nonce(path: str, token: str | None) -> bool:
    """True (and consumes) iff *token* is the live nonce for *path*."""
    if not token:
        return False
    now = time.monotonic()
    _prune(now)
    entry = _PENDING.get(path)
    if not entry:
        return False
    nonce, _exp = entry
    if hmac.compare_digest(nonce, token.strip().lower()):
        _PENDING.pop(path, None)
        return True
    return False


def request_confirmation(path: str) -> str:
    """Error message for the first (unconfirmed) irreversible delete attempt;
    embeds the fresh nonce the caller must echo back."""
    nonce = issue_nonce(path)
    return (
        f"IRREVERSIBLE DELETE of {path} (trash_on_delete is off) requires a "
        f"second confirmation: resend the same '*** Delete File: {path}' with "
        f"' # confirm={nonce}' appended (nonce expires in {NONCE_TTL_SECONDS}s). "
        f"Nothing was deleted."
    )
