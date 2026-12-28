"""Exact-value redaction of secrets that transited a server-side vault fill (browser_vault).

Re-exported by ``agent.redact``; moved out of it unchanged.
"""

from __future__ import annotations

import re
import threading

# ---------------------------------------------------------------------------
# Vault-value redaction registry (profile-scoped, bounded)
# ---------------------------------------------------------------------------
# Exact secret values that transited a server-side vault fill (browser_vault). Generic
# credential-shaped regexes cannot catch an arbitrary user password, so the fill path registers
# the exact bytes and every browser_* tool result (including browser_cdp Runtime.evaluate
# passthrough) is scrubbed against them before it can reach the model. Memory only: never
# persisted or logged. Keyed by profile home so a multiplex gateway never scrubs profile B's
# output with profile A's passwords (which would also confirm to B that the bytes exist), and
# bounded per profile: a fill-heavy session evicts its oldest entries rather than growing forever.
_VAULT_REDACTION_MAX_PER_PROFILE = 64
REDACTED_VAULT_VALUE = "«redacted-vault-secret»"
_VAULT_REDACTION_VALUES: dict = {}  # profile home → ordered {value: None}
_VAULT_REDACTION_LOCK = threading.Lock()

# Every registered value is scrubbed out of EVERY later tool result for the profile, so a value that
# occurs naturally in ordinary text corrupts all of it: a card's ``exp_month == "2"`` once rewrote
# "December 21" as "December «redacted-vault-secret»1". Two guards keep the registry to real secrets:
#
# * Floor of 3 characters (after trimming whitespace). Nothing worth hiding is shorter: a password,
#   PAN, token or OTP is longer, and the shortest real secret that transits a fill is a 3-digit CVC.
#   A 1-2 character value matches nearly any text and is never registered.
# * Values shorter than 6 characters (a CVC/CID, a 4-5 digit SMS code, a short password) are scrubbed
#   only as a standalone token, never out of the middle of a longer number or word: CVC "202" is
#   hidden in "cvc=202" but leaves "2026" and "12020" alone. 6+ character values (OTPs, PANs,
#   passwords) keep the plain substring scrub, since they are distinctive enough not to collide.
_VAULT_REDACTION_MIN_LEN = 3
_VAULT_REDACTION_TOKEN_ONLY_BELOW = 6
_TOKEN_EDGE = "A-Za-z0-9"


def vault_scope() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home())


def register_vault_redaction_value(value) -> None:
    """Register an exact vault secret value for model-facing redaction.

    Called by the vault fill path BEFORE the injection happens, so no later browser tool result
    can echo the value back into model context. Also registers the form a text input normalizes
    it to (CR/LF stripped), since that is what the page holds. A value shorter than
    ``_VAULT_REDACTION_MIN_LEN`` (trimmed) is ignored: it is not a secret and would match everywhere.
    """
    if not isinstance(value, str) or len(value.strip()) < _VAULT_REDACTION_MIN_LEN:
        return
    normalized = value.replace("\r", "").replace("\n", "")
    with _VAULT_REDACTION_LOCK:
        bucket = _VAULT_REDACTION_VALUES.setdefault(vault_scope(), {})
        for v in (value, normalized):
            if len(v.strip()) >= _VAULT_REDACTION_MIN_LEN:
                bucket.pop(v, None)  # re-registering refreshes recency
                bucket[v] = None
        while len(bucket) > _VAULT_REDACTION_MAX_PER_PROFILE:
            del bucket[next(iter(bucket))]


def clear_vault_redaction_values() -> None:
    """Drop the current profile's registered values (profile teardown / explicit lock)."""
    with _VAULT_REDACTION_LOCK:
        _VAULT_REDACTION_VALUES.pop(vault_scope(), None)


def vault_values(scope: str) -> tuple[str, ...]:
    """The vault values registered for the profile home *scope*, longest first (a substring never
    shadows its superstring)."""
    with _VAULT_REDACTION_LOCK:
        bucket = _VAULT_REDACTION_VALUES.get(scope)
        return tuple(sorted(bucket, key=len, reverse=True)) if bucket else ()


def redact_registered_vault_values(text: str) -> str:
    """Scrub every vault secret value registered for the current profile: an exact substring for a
    value of ``_VAULT_REDACTION_TOKEN_ONLY_BELOW`` characters or more, a standalone token below that."""
    if not _VAULT_REDACTION_VALUES or not isinstance(text, str) or not text:
        return text
    for value in vault_values(vault_scope()):
        if value not in text:
            continue
        if len(value) >= _VAULT_REDACTION_TOKEN_ONLY_BELOW:
            text = text.replace(value, REDACTED_VAULT_VALUE)
        else:
            text = re.sub(f"(?<![{_TOKEN_EDGE}]){re.escape(value)}(?![{_TOKEN_EDGE}])",
                          REDACTED_VAULT_VALUE, text)
    return text
