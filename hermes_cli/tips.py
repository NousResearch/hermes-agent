"""Random tips shown at CLI session start to help users discover features.

The tip text lives in the i18n catalog (``locales/<lang>.yaml`` under ``tips.tNNN`` and
``tips.placeholder.pNN``), so language packs translate it like every other user-facing string.
The English catalog is the source of truth for HOW MANY tips exist (key parity is enforced by
tests/agent/test_i18n.py); the pickers resolve each key through ``t()`` for the active language.
"""

from __future__ import annotations

import random
import re
import threading

from agent.i18n import DEFAULT_LANGUAGE, t

TIP_KEY_PREFIX = "tips.t"
PLACEHOLDER_KEY_PREFIX = "tips.placeholder.p"
_TIP_KEY_WIDTH = 3
_PLACEHOLDER_KEY_WIDTH = 2
# Hard stop for the contiguous-key probe so a pathological catalog can never spin.
_MAX_KEYS = 10_000
# Command tokens stay untranslated, so one scan of the English catalog covers every language.
_SLASH_TOKEN_RE = re.compile(r"/([A-Za-z][\w-]*)")

_keys_lock = threading.Lock()
_keys_cache: dict[str, tuple[str, ...]] = {}
_unsafe_lock = threading.Lock()
_unsafe_cache: tuple[str, ...] | None = None



def _catalog_keys(prefix: str, width: int) -> tuple[str, ...]:
    """Contiguous ``<prefix><NN…>`` keys present in the English catalog, cached per prefix.

    Counted against English (the parity baseline) so a partial translation never shrinks the
    pool: a missing translated key falls back to English inside ``t()``. The count only changes
    when the bundled catalog changes, i.e. on a code change, so a process-lifetime cache is safe.
    """
    with _keys_lock:
        cached = _keys_cache.get(prefix)
    if cached is not None:
        return cached
    keys: list[str] = []
    for index in range(1, _MAX_KEYS):
        key = f"{prefix}{index:0{width}d}"
        if t(key, lang=DEFAULT_LANGUAGE) == key:  # bare-key echo == not in the catalog
            break
        keys.append(key)
    found = tuple(keys)
    with _keys_lock:
        _keys_cache[prefix] = found
    return found


def reset_tips_cache() -> None:
    """Forget the probed key lists and the gateway filter (tests that swap the locales dir call this)."""
    global _unsafe_cache
    with _keys_lock:
        _keys_cache.clear()
    with _unsafe_lock:
        _unsafe_cache = None


def tip_keys() -> tuple[str, ...]:
    """Catalog keys of every startup tip, in catalog order."""
    return _catalog_keys(TIP_KEY_PREFIX, _TIP_KEY_WIDTH)


def composer_placeholder_keys() -> tuple[str, ...]:
    """Catalog keys of every empty-composer example prompt, in catalog order."""
    return _catalog_keys(PLACEHOLDER_KEY_PREFIX, _PLACEHOLDER_KEY_WIDTH)


def _gateway_unsafe_tip_keys() -> tuple[str, ...]:
    """Tip keys whose text names a command the messaging gateway rejects.

    ``cli_only`` commands without a ``gateway_config_gate`` are unknown to the gateway, and the
    ``/new`` reply used to recommend one (``/statusbar``) that then failed as unknown (#162603).
    Each tip is scanned for ``/command`` tokens and resolved through the same registry the
    gateway dispatches from, so a new tip cannot drift into the unsafe pool unnoticed.
    """
    global _unsafe_cache
    with _unsafe_lock:
        if _unsafe_cache is not None:
            return _unsafe_cache
    from hermes_cli.commands import COMMAND_REGISTRY, resolve_command

    gateway_unknown = frozenset(
        c.name for c in COMMAND_REGISTRY if c.cli_only and not c.gateway_config_gate)
    unsafe: list[str] = []
    for key in tip_keys():
        for token in _SLASH_TOKEN_RE.findall(t(key, lang=DEFAULT_LANGUAGE)):
            command = resolve_command(token)
            if (command.name if command else token) in gateway_unknown:
                unsafe.append(key)
                break
    with _unsafe_lock:
        _unsafe_cache = tuple(unsafe)
    return _unsafe_cache


def get_random_tip(exclude_recent: int = 0, *, gateway_safe: bool = False) -> str:
    """Return a random tip string in the active language ("" if the catalog has none).

    ``gateway_safe`` drops tips that recommend a command the messaging gateway rejects
    (``/new`` on a messaging platform, #162603)."""
    keys = tip_keys()
    if gateway_safe and keys:
        unsafe = set(_gateway_unsafe_tip_keys())
        keys = tuple(k for k in keys if k not in unsafe)
    return t(random.choice(keys)) if keys else ""


def get_random_composer_placeholder() -> str:
    """Return a rotating task-oriented placeholder for the empty composer, in the active language.

    Kept generic — Hermes is not a coding-only agent, so the prompts must fit any project or none.
    """
    keys = composer_placeholder_keys()
    return t(random.choice(keys)) if keys else ""
