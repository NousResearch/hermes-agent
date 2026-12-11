"""Which phrase wakes which agent (the sherpa engine's open-vocabulary routing).

Every wake read here goes through ONE reader, :func:`read_wake_agent`: a profile's LOADED config
(defaults + its file + the managed overlay, ``${VAR}`` expanded, read in that profile's scope), with
"set by the agent" decided from the keys its own layer (its config file or the managed overlay)
actually writes, and on/off decided by one truthiness rule (:func:`_wake_on`).
"""

from __future__ import annotations

import logging
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger("speech.wake_word.listener")

_ON_WORDS = frozenset({"1", "true", "yes", "on"})


def wake_phrase_key(phrase: str) -> str:
    """The form a phrase is spotted and routed by: NFKC (what sentencepiece applies: fullwidth
    letters, compatibility forms), casefolded, invisible format characters (zero-width space)
    and every whitespace run collapsed to one space."""
    text = unicodedata.normalize("NFKC", str(phrase)).casefold()
    text = "".join(" " if unicodedata.category(ch) == "Cf" else ch for ch in unicodedata.normalize("NFKC", text))
    return " ".join(text.split())


def wake_display_key(phrase: str) -> str:
    """The keyword name the sherpa engine registers for a phrase (no spaces allowed there). Two keys
    can still share it ("ılkay" and "ilkay" both uppercase to ILKAY), so routes are unique by it."""
    return wake_phrase_key(phrase).upper().replace(" ", "_")


def _wake_on(value: Any) -> bool:
    """The one on/off rule for ``wake_word.enabled``: booleans as they are, numbers by non-zero,
    strings only for 1/true/yes/on (an unexpanded or junk value is off)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return isinstance(value, str) and value.strip().casefold() in _ON_WORDS


def _default_phrase(name: str) -> str:
    """An agent's phrase when it sets none: "hey hermes" for the default agent (Desktop shows it as
    Hermes), "hey <name>" for a named agent."""
    return "hey hermes" if name == "default" else f"hey {name}"


@dataclass(frozen=True)
class WakeAgent:
    """One agent's wake settings, as its loaded config has them."""

    name: str
    phrase: str
    enabled: bool
    #: Its own layer sets ``enabled`` to a value read as off: an explicit opt-out (unset is not).
    opted_out: bool


def active_profile_name() -> str:
    with suppress(Exception):
        from hermes_cli.profiles import get_active_profile_name
        return get_active_profile_name() or "default"
    return "default"


def _loaded_wake_section(home: Path) -> dict[str, Any]:
    """``wake_word`` from *home*'s loaded config, read in its profile scope (the current one needs no
    binding)."""
    from hermes_cli.config import load_config_readonly
    from hermes_constants import get_hermes_home
    if home.resolve() == get_hermes_home().resolve():
        section = load_config_readonly().get("wake_word")
    else:
        from agent.runtime_scope import bind_profile_scope
        with bind_profile_scope(home, hydrate_secrets=False):
            section = load_config_readonly().get("wake_word")
    return dict(section) if isinstance(section, dict) else {}


def _own_layer_keys(home: Path) -> set[str]:
    """The ``wake_word`` keys *home*'s own layers write: its config file and the managed overlay.
    Only WHICH keys are set is taken from them; every value comes from the loaded config."""
    from hermes_cli import managed_scope
    from hermes_cli.config import read_user_config_raw
    keys: set[str] = set()
    for layer in (read_user_config_raw(home / "config.yaml"), managed_scope.load_managed_config()):
        section = (layer or {}).get("wake_word") if isinstance(layer, dict) else None
        if isinstance(section, dict):
            keys.update(section)
    return keys


def read_wake_agent(name: str, home: Path) -> WakeAgent | None:
    """The reader every wake read goes through. ``None`` when the profile cannot be read."""
    try:
        loaded = _loaded_wake_section(home)
        own = _own_layer_keys(home)
    except Exception:  # health: allow BLE001 -- an unreadable or refused profile is not enrolled
        logger.debug("wake word: profile %s at %s not readable", name, home, exc_info=True)
        return None
    phrase = str(loaded.get("phrase") or "").strip() if "phrase" in own else ""
    enabled = _wake_on(loaded.get("enabled"))
    return WakeAgent(name=name, phrase=phrase or _default_phrase(name), enabled=enabled,
                     opted_out="enabled" in own and not enabled)


def _profile_homes() -> list[tuple[str, Path]]:
    homes: list[tuple[str, Path]] = []
    with suppress(Exception):
        from hermes_cli.profiles import get_profile_dir, list_profiles
        for info in list_profiles():
            name = getattr(info, "name", None) or str(info)
            homes.append((name, Path(get_profile_dir(name))))
    return homes


def enrolled_profile_phrases() -> dict[str, str]:
    """Map ``profile name -> wake phrase`` for every wake-enabled profile."""
    agents = (read_wake_agent(name, home) for name, home in _profile_homes())
    return {agent.name: agent.phrase for agent in agents if agent and agent.enabled}


def _unique_routes(claims: Iterable[tuple[str, str]]) -> dict[str, str]:
    """``(phrase, profile)`` claims in precedence order -> ``wake_phrase_key -> profile``, one route
    per engine keyword: a later claim on a taken keyword is dropped."""
    routes: dict[str, str] = {}
    taken: set[str] = set()
    for phrase, profile in claims:
        key, display = wake_phrase_key(phrase), wake_display_key(phrase)
        if key and display not in taken:
            taken.add(display)
            routes[key] = profile
    return routes


def wake_phrase_routes(cfg: dict[str, Any]) -> dict[str, str]:
    """``wake_phrase_key(phrase) -> profile``: what the listener spots and which agent each phrase
    wakes. The listener answers to its own agent's phrase. With profile routing on, every other
    wake-enabled agent answers to its own phrase too, wherever the listener was armed (Desktop arms
    one listener under whichever agent is on screen), and the default agent (Hermes) answers to its
    phrase unless its own layer sets ``enabled`` off: unset (the wake word was only ever turned on
    with another agent on screen) still reaches Hermes. Precedence on a keyword two agents claim:
    the other enrolled agents in profile order, then Hermes, then the listener's own agent."""
    from hermes_constants import get_hermes_home
    from hermes_cli.profiles import get_profile_dir
    own_home = get_hermes_home()
    own_name = active_profile_name()
    own = read_wake_agent(own_name, own_home) or WakeAgent(own_name, _default_phrase(own_name), False, False)
    if not bool(cfg.get("profile_routing", True)):
        return _unique_routes([(own.phrase, own.name)])
    claims: list[tuple[str, str]] = []
    for name, home in _profile_homes():
        if home.resolve() == own_home.resolve():
            continue  # the listener's own agent claims last, under its own name
        agent = read_wake_agent(name, home)
        if agent and agent.enabled:
            claims.append((agent.phrase, agent.name))
    hermes_home = Path(get_profile_dir("default"))
    hermes = own if hermes_home.resolve() == own_home.resolve() else read_wake_agent("default", hermes_home)
    if hermes and not hermes.opted_out:
        claims.append((hermes.phrase, "default"))
    claims.append((own.phrase, own.name))
    return _unique_routes(claims)
