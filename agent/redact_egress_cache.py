"""Results of ``redact_for_egress``, least recently used first, emptied when a secret registry changes.

A transcript re-sent every turn (memory sync) is then redacted only for its new strings, and a secret
registered mid-session is applied to the old ones on the next call.
"""

from __future__ import annotations

from agent import redact_secret_sources as _sources, redact_vault_values as _vault

_MAX_ENTRIES = 8192
_CACHE: dict = {}  # (text, urls, keep_phone_numbers, prefix matcher, home key) -> redacted text


def _scoped(key: tuple) -> tuple:
    from hermes_constants import hermes_home_key

    return (*key, hermes_home_key())


def get(key: tuple) -> str | None:
    if _vault.changed or _sources.changed:
        _vault.changed = _sources.changed = False
        _CACHE.clear()
    if (hit := _CACHE.pop(_scoped(key), None)) is not None:
        _CACHE[_scoped(key)] = hit  # most recently used last
    return hit


def put(key: tuple, text: str) -> str:
    if len(_CACHE) >= _MAX_ENTRIES:
        _CACHE.pop(next(iter(_CACHE)), None)
    _CACHE[_scoped(key)] = text
    return text
