"""Exact-value redaction of secrets that transited a server-side vault fill (browser_vault).

Re-exported by ``agent.redact``; moved out of it unchanged.
"""

from __future__ import annotations

import functools
import re
import threading
from collections.abc import Sequence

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
# Values below these lengths (one-time codes, CVCs, select labels/values, short PINs) mask only as
# standalone tokens, never inside a longer word, number or URL: a 3-digit value would otherwise
# corrupt every permalink and order number that contains it. Digits-only values stop being "short"
# at the shortest PAN, which is distinctive enough to mask anywhere.
_SHORT_VALUE_MAX = 8
_SHORT_DIGITS_MAX = 13
REDACTED_VAULT_VALUE = "«redacted-vault-secret»"
_VAULT_REDACTION_VALUES: dict = {}  # profile home → ordered {value: None}
_VAULT_REDACTION_LOCK = threading.Lock()


def vault_scope() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home())


def register_vault_redaction_value(value) -> None:
    """Register an exact vault secret value for model-facing redaction.

    Called by the vault fill path BEFORE the injection happens, so no later browser tool result
    can echo the value back into model context. Also registers the form a text input normalizes
    it to (CR/LF stripped), since that is what the page holds.
    """
    if not isinstance(value, str) or not value:
        return
    normalized = value.replace("\r", "").replace("\n", "")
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


def is_short_value(value: str) -> bool:
    if value.isascii() and value.isdigit():
        return len(value) < _SHORT_DIGITS_MAX
    return len(value) < _SHORT_VALUE_MAX


@functools.lru_cache(maxsize=32)
def _short_values_pattern(values: tuple[str, ...]) -> re.Pattern[str]:
    """One pass over *values* (longest first), each matched only as a standalone token: an
    alphanumeric neighbour on a side where the value itself is alphanumeric means it is part of a
    longer word or number and is left alone. The mask is its own alternative so the pass never
    rewrites its placeholder."""
    alternatives = []
    for value in values:
        head = r"(?<![^\W_])" if value[0].isalnum() else ""
        tail = r"(?![^\W_])" if value[-1].isalnum() else ""
        alternatives.append(f"{head}{re.escape(value)}{tail}")
    return re.compile("|".join([re.escape(REDACTED_VAULT_VALUE), *alternatives]))


def mask_short_values(text: str, values: Sequence[str]) -> str:
    """Mask each of *values* (longest first, all short) in *text* as a standalone token only."""
    return _short_values_pattern(tuple(values)).sub(REDACTED_VAULT_VALUE, text) if values else text


def redact_registered_vault_values(text: str) -> str:
    """Scrub every vault secret value registered for the current profile.

    Long values (passwords, API tokens, PANs) are replaced wherever they occur; short ones only
    as standalone tokens."""
    if not _VAULT_REDACTION_VALUES or not isinstance(text, str) or not text:
        return text
    short = []
    for value in vault_values(vault_scope()):
        if is_short_value(value):
            short.append(value)
        elif value in text:
            text = text.replace(value, REDACTED_VAULT_VALUE)
    return mask_short_values(text, short)
