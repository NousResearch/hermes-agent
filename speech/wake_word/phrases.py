"""Which phrase wakes which agent (the sherpa engine's open-vocabulary routing).

Every wake read here goes through ONE reader, :func:`read_wake_agent`: a profile's own config layer
as ``load_user_config_effective`` reads it (its file + the managed overlay, ``${VAR}`` expanded in
that profile's scope, no defaults merged, so "set by the agent" is key presence in the same read),
with on/off decided by one truthiness rule (:func:`_wake_on`).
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
    #: Its own layer sets the phrase (else it is the default "hey <name>" / "hey hermes").
    phrase_set: bool = False


@dataclass(frozen=True)
class UnheardPhrase:
    """An agent's phrase the listener will not answer to, and why: ``cannot_spell`` (the keyword
    model has no pieces for it) or ``taken_by`` (another agent's claim on the same keyword won)."""

    phrase: str
    profile: str
    reason: str
    taken_by: str | None = None

    def wire(self) -> dict[str, str]:
        out = {"phrase": self.phrase, "profile": self.profile, "reason": self.reason}
        return {**out, "taken_by": self.taken_by} if self.taken_by else out


class NoHearablePhrase(RuntimeError):
    """The engine can answer to none of the phrases it was given; ``unheard`` says why for each."""

    def __init__(self, unheard: Iterable[UnheardPhrase]):
        self.unheard = tuple(unheard)
        super().__init__("no wake phrase the keyword model can spell")


@dataclass(frozen=True)
class WakeRoutes:
    """What one listener spots: ``routes`` maps ``wake_phrase_key -> profile``; ``taken`` lists the
    claims a contested keyword's winner pushed out."""

    routes: dict[str, str]
    taken: tuple[UnheardPhrase, ...] = ()


def active_profile_name() -> str:
    with suppress(Exception):
        from hermes_cli.profiles import get_active_profile_name
        return get_active_profile_name() or "default"
    return "default"


def _own_wake_layer(home: Path) -> dict[str, Any]:
    """``wake_word`` as *home*'s own layer sets it: its config file plus the managed overlay,
    ``${VAR}`` expanded, no defaults merged (a key the agent never set is absent). Read in its
    profile scope, so a ``${VAR}`` expands from that agent's ``.env``."""
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_constants import get_hermes_home
    path = home / "config.yaml"
    if home.resolve() == get_hermes_home().resolve():
        section = load_user_config_effective(path, backup=False).get("wake_word")
    else:
        from agent.runtime_scope import bind_profile_scope
        with bind_profile_scope(home, hydrate_secrets=False):
            section = load_user_config_effective(path, backup=False).get("wake_word")
    return dict(section) if isinstance(section, dict) else {}


def read_wake_agent(name: str, home: Path) -> WakeAgent | None:
    """The reader every wake read goes through. ``None`` when the profile cannot be read."""
    try:
        own = _own_wake_layer(home)
    except Exception:  # health: allow BLE001 -- an unreadable or refused profile is not enrolled
        logger.debug("wake word: profile %s at %s not readable", name, home, exc_info=True)
        return None
    phrase = str(own.get("phrase") or "").strip()
    enabled = _wake_on(own.get("enabled"))  # unset is off, as in the config defaults
    return WakeAgent(name=name, phrase=phrase or _default_phrase(name), enabled=enabled,
                     opted_out="enabled" in own and not enabled, phrase_set=bool(phrase))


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


def _unique_routes(claims: Iterable[WakeAgent], profile_order: list[str]) -> WakeRoutes:
    """One route per engine keyword. A contested keyword goes to the same agent whichever listener
    builds the routes: a phrase the agent set beats a defaulted one, then profile order with the
    default agent first. Every loser is reported (and logged) as taken by the winner."""
    def rank(agent: WakeAgent) -> tuple[int, int]:
        place = 0 if agent.name == "default" else 1 + (
            profile_order.index(agent.name) if agent.name in profile_order else len(profile_order))
        return (0 if agent.phrase_set else 1, place)

    routes: dict[str, str] = {}
    winners: dict[str, str] = {}
    taken: list[UnheardPhrase] = []
    for agent in sorted(claims, key=rank):
        key, display = wake_phrase_key(agent.phrase), wake_display_key(agent.phrase)
        if not key:
            continue
        if display in winners:
            logger.warning("wake word: phrase %r for agent %r is also set for %r, which keeps it",
                           agent.phrase, agent.name, winners[display])
            taken.append(UnheardPhrase(key, agent.name, "taken_by", winners[display]))
            continue
        winners[display] = agent.name
        routes[key] = agent.name
    return WakeRoutes(routes, tuple(taken))


def _own_agent() -> WakeAgent:
    """The agent this process (the listener) runs as, read from its real home."""
    from hermes_constants import get_hermes_home
    name = active_profile_name()
    return read_wake_agent(name, get_hermes_home()) or WakeAgent(name, _default_phrase(name), False, False)


def own_wake_phrase() -> str:
    """The phrase the listener's own agent answers to: what its wake switch tells the user to say."""
    return _own_agent().phrase


def wake_phrase_routes(cfg: dict[str, Any]) -> WakeRoutes:
    """What the listener spots and which agent each phrase wakes. The listener answers to its own
    agent's phrase. With profile routing on, every other wake-enabled agent answers to its own
    phrase too, wherever the listener was armed (Desktop arms one listener under whichever agent is
    on screen), and the default agent (Hermes) answers to its phrase unless its own layer sets
    ``enabled`` off: unset (the wake word was only ever turned on with another agent on screen)
    still reaches Hermes. A keyword two agents claim is settled by :func:`_unique_routes`, never
    by which agent armed the listener."""
    from hermes_constants import get_hermes_home
    from hermes_cli.profiles import get_profile_dir
    own_home = get_hermes_home()
    own = _own_agent()
    homes = _profile_homes()
    order = [name for name, _ in homes]
    if not bool(cfg.get("profile_routing", True)):
        return _unique_routes([own], order)
    claims: dict[str, WakeAgent] = {own.name: own}
    for name, home in homes:
        if home.resolve() == own_home.resolve():
            continue  # read once, from the listener's real home
        agent = read_wake_agent(name, home)
        if agent and agent.enabled:
            claims.setdefault(agent.name, agent)
    hermes_home = Path(get_profile_dir("default"))
    hermes = own if hermes_home.resolve() == own_home.resolve() else read_wake_agent("default", hermes_home)
    if hermes and not hermes.opted_out:
        claims.setdefault("default", hermes)
    return _unique_routes(claims.values(), order)
