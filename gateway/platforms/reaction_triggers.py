"""Select agent turns for reactions. Adapters resolve message ownership, routing and sender authorization."""

from __future__ import annotations

import re
from typing import Literal


def parse_reaction_triggers(raw: object, *, slack_compat: bool = False) -> set[str] | None:
    """None disables routing; an empty set means all emoji; a nonempty set selects emoji.

    Slack historically accepts colon names, CSV/env aliases and empty lists as all.
    Other adapters require a YAML boolean or a nonempty list of strings.
    """
    if isinstance(raw, bool):
        return set() if raw else None
    if isinstance(raw, list) and not slack_compat:
        return {name.strip() for name in raw if isinstance(name, str) and name.strip()} or None
    if not slack_compat:
        return None
    if isinstance(raw, (list, tuple, set)):
        return {str(p).strip().strip(":") for p in raw if str(p).strip().strip(":")}
    text = str(raw or "").strip()
    if not text or text.lower() in {"false", "0", "no", "off"}:
        return None
    if text.lower() in {"true", "1", "yes", "on", "all", "*"}:
        return set()
    return {p.strip().strip(":") for p in re.split(r"[,\s]+", text) if p.strip().strip(":")}


def reaction_target(triggers: set[str] | None, emoji: str, *, allowlist_on_any: bool = False) -> Literal["own", "any"] | None:
    """Required target scope for an eligible emoji, or None to ignore it before fetching the message."""
    if triggers is None or (triggers and emoji not in triggers):
        return None
    return "any" if triggers and allowlist_on_any else "own"
