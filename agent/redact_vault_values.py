"""Exact-value redaction of secrets that transited a server-side vault fill (browser_vault).

Re-exported by ``agent.redact``; moved out of it unchanged.
"""

from __future__ import annotations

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

# Exact-match redaction of a very short all-digit value is never worth it: a 1-2 digit string
# (a card expiry month is the classic case) collides constantly with ambient times, prices,
# percentages and dates, silently replacing ordinary numbers across all model-facing output.
# Such a value is not a secret worth protecting; the registry refuses it outright.
_VAULT_REDACTION_MIN_DIGIT_LEN = 3


def _is_short_all_digit(value: str) -> bool:
    stripped = value.strip()
    return stripped.isdigit() and len(stripped) < _VAULT_REDACTION_MIN_DIGIT_LEN


def vault_scope() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home())


def register_vault_redaction_value(value) -> None:
    """Register an exact vault secret value for model-facing redaction.

    Called by the vault fill path BEFORE the injection happens, so no later browser tool result
    can echo the value back into model context. Also registers the form a text input normalizes
    it to (CR/LF stripped), since that is what the page holds.
    """
    if not isinstance(value, str) or not value.strip():  # " " would scrub every space
        return
    normalized = value.replace("\r", "").replace("\n", "")
    if _is_short_all_digit(normalized):
        # 1-2 digit strings (payment expiry months, split-OTP boxes, single digits)
        # collide with ambient numbers so often that exact-matching them corrupts
        # ordinary output — times, prices, percentages, dates — far more than it
        # ever protects anything.
        return
    with _VAULT_REDACTION_LOCK:
        bucket = _VAULT_REDACTION_VALUES.setdefault(vault_scope(), {})
        for v in (value, normalized):
            if v:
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
    """Exact-substring scrub of every vault secret value registered for the current profile."""
    if not _VAULT_REDACTION_VALUES or not isinstance(text, str) or not text:
        return text
    for value in vault_values(vault_scope()):
        if value in text:
            text = text.replace(value, REDACTED_VAULT_VALUE)
    return text
