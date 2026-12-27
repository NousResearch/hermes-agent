"""Which of a server's tools may be registered when several of them claim one name."""

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tools.mcp.handlers import _Candidate

logger = logging.getLogger("tools.mcp.client")


def resolve_name_collisions(name: str, candidates: "list[_Candidate]") -> "list[_Candidate]":
    """Survivors, in order. Identical repeats collapse to one; a utility normalizing onto a native
    tool's name is shadowed (native wins); any other collision, including one tool listed with
    different declarations, skips every colliding entry (fail closed)."""
    by_name: dict[str, dict[str, _Candidate]] = {}
    conflicting: set[str] = set()
    for c in candidates:
        first = by_name.setdefault(c.registry_name, {}).setdefault(c.origin, c)
        # A call carries only the name and the server picks the command, so advertising one of two
        # different declarations can describe a command other than the one that runs.
        if first.schema != c.schema:
            conflicting.add(c.registry_name)
    survivors: list[_Candidate] = []
    for registry_name, by_origin in by_name.items():
        native = [c for c in by_origin.values() if not c.is_utility]
        utilities = [c for c in by_origin.values() if c.is_utility]
        if registry_name in conflicting:
            logger.warning("MCP server '%s' lists '%s' more than once with different declarations; skipping it instead "
                           "of advertising one (a call sends only the name, so the server picks which command runs)",
                           name, registry_name)
        elif len(native) == 1 and utilities:
            logger.info(
                "MCP server '%s': generated utility %s normalizes onto server-native %s — keeping the native tool "
                "and dropping the utility (the utility only applies when the server has no such tool of its own)",
                name, ", ".join(sorted(c.origin for c in utilities)), native[0].origin)
            survivors.append(native[0])
        elif len(by_origin) > 1:
            logger.error("MCP server '%s': name normalization collision for '%s' from %s; skipping every colliding "
                         "entry instead of choosing an arbitrary handler", name, registry_name,
                         ", ".join(sorted(by_origin)))
        else:
            survivors.extend(by_origin.values())
    return survivors
