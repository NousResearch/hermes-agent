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
_SLASH_COMMAND_RE = re.compile(
    r"(?<![\w/])/([A-Za-z][A-Za-z0-9_-]*(?:/[A-Za-z][A-Za-z0-9_-]*)*)"
)
_TIP_SURFACES = frozenset({"cli", "gateway"})
SAFE_FALLBACK_TIP = "Describe your goal and ask Hermes for help getting started."

# Tip keys are stable, language-independent identifiers. Keep interface metadata here instead of
# trying to recognize translated prose: these catalog entries describe terminal keybindings,
# shell commands, or other local-CLI interactions that a gateway user cannot perform. Slash
# command availability is resolved separately from the command registry below.
_CLI_ONLY_TIP_KEY_RANGES = (
    (7, 7),
    (32, 83),
    (85, 89),
    (91, 91),
    (99, 99),
    (104, 104),
    (128, 129),
    (133, 135),
    (142, 142),
    (147, 147),
    (154, 154),
    (158, 158),
    (181, 181),
    (184, 186),
    (189, 189),
    (195, 196),
    (199, 200),
    (205, 208),
    (212, 212),
    (215, 215),
    (244, 244),
    (247, 249),
    (252, 253),
    (267, 270),
    (275, 279),
    (280, 280),
    (303, 306),
    (311, 319),
    (333, 333),
    (347, 358),
    (376, 377),
)
_CLI_ONLY_TIP_KEYS = frozenset(
    f"{TIP_KEY_PREFIX}{index:0{_TIP_KEY_WIDTH}d}"
    for first, last in _CLI_ONLY_TIP_KEY_RANGES
    for index in range(first, last + 1)
)

# Slash-looking text that is intentionally not a command invocation. Keys and identifiers come
# from the English source catalog, so translations never affect classification. Keep exceptions
# explicit: unknown command references still fail closed by default.
_NON_COMMAND_SLASH_REFS: dict[str, frozenset[str]] = {
    f"{TIP_KEY_PREFIX}277": frozenset({"command"}),
    f"{TIP_KEY_PREFIX}375": frozenset({"models", "v1"}),
    f"{TIP_KEY_PREFIX}376": frozenset({"dashboard-plugins"}),
}

_keys_lock = threading.Lock()
_keys_cache: dict[str, tuple[str, ...]] = {}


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
    """Forget the probed key lists (tests that swap the locales dir call this)."""
    with _keys_lock:
        _keys_cache.clear()


def tip_keys() -> tuple[str, ...]:
    """Catalog keys of every startup tip, in catalog order."""
    return _catalog_keys(TIP_KEY_PREFIX, _TIP_KEY_WIDTH)


def composer_placeholder_keys() -> tuple[str, ...]:
    """Catalog keys of every empty-composer example prompt, in catalog order."""
    return _catalog_keys(PLACEHOLDER_KEY_PREFIX, _PLACEHOLDER_KEY_WIDTH)


def _tip_command_refs(tip: str) -> set[str]:
    """Return slash-command-looking identifiers referenced by ``tip``."""
    return {
        command
        for match in _SLASH_COMMAND_RE.findall(tip)
        for command in match.split("/")
    }


def _resolve_cli_command_ref(name: str):
    """Resolve a bundled command reference with the CLI's unique-prefix rules.

    Tips cannot advertise runtime quick/plugin/skill commands. The shortest unique candidate rule
    mirrors ``HermesCLI._expand_slash_prefix`` for the built-in registry.
    """
    from hermes_cli.commands import (
        COMMAND_REGISTRY,
        normalize_command_name,
        resolve_command,
        unique_command_prefix_matches,
    )

    exact = resolve_command(name)
    if exact is not None:
        return None if exact.gateway_only else exact

    typed = f"/{normalize_command_name(name)}"
    known = {
        f"/{normalize_command_name(candidate)}": command
        for command in COMMAND_REGISTRY
        if not command.gateway_only
        for candidate in (command.name, *command.aliases)
    }
    matches = unique_command_prefix_matches(known, typed)
    return known[matches[0]] if len(matches) == 1 else None


def _tip_command_refs_for_key(key: str) -> set[str]:
    """Command references declared by one English source tip, minus stable non-command metadata."""
    refs = _tip_command_refs(t(key, lang=DEFAULT_LANGUAGE))
    refs -= _NON_COMMAND_SLASH_REFS.get(key, frozenset())
    return refs


def _tip_keys_for_surface(surface: str | None) -> list[str]:
    """Catalog keys whose referenced interactions are available on ``surface``."""
    keys = list(tip_keys())
    if surface not in _TIP_SURFACES:
        return keys

    from hermes_cli.commands import (
        _is_gateway_available,
        _resolve_config_gates,
        resolve_command,
    )

    gateway_overrides = _resolve_config_gates() if surface == "gateway" else set()
    eligible: list[str] = []
    for key in keys:
        if surface == "gateway" and key in _CLI_ONLY_TIP_KEYS:
            continue
        commands = [
            resolve_command(name) if surface == "gateway" else _resolve_cli_command_ref(name)
            for name in _tip_command_refs_for_key(key)
        ]
        if surface == "gateway":
            available = all(
                command is not None
                and _is_gateway_available(command, gateway_overrides)
                for command in commands
            )
        else:
            available = all(
                command is not None and not command.gateway_only
                for command in commands
            )
        if available:
            eligible.append(key)
    return eligible


def _tips_for_surface(surface: str | None) -> list[str]:
    """Resolve localized catalog tips available on ``surface``."""
    return [t(key) for key in _tip_keys_for_surface(surface)]


def get_random_tip(exclude_recent: int = 0, surface: str | None = None) -> str:
    """Return a random localized tip, optionally filtered for a UI surface."""
    tips = _tips_for_surface(surface)
    if tips:
        return random.choice(tips)
    return SAFE_FALLBACK_TIP if surface in _TIP_SURFACES else ""


def get_random_composer_placeholder() -> str:
    """Return a rotating task-oriented placeholder for the empty composer, in the active language.

    Kept generic — Hermes is not a coding-only agent, so the prompts must fit any project or none.
    """
    keys = composer_placeholder_keys()
    return t(random.choice(keys)) if keys else ""
