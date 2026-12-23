"""Who owns ``hermes <name>`` when a plugin command's alias spells a name something else uses."""

import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from hermes_cli.subcommands._registry import BUILTIN_SUBCOMMANDS

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext
    from hermes_cli.plugins_ledger import PluginRegistration

logger = logging.getLogger(__name__)

# ``hermes pm`` runs before any parser exists.
_RESERVED = BUILTIN_SUBCOMMANDS | {"pm"}


def register_with_aliases(ctx: "PluginContext", name: str, root: Mapping[str, Any] | None,
                          register: Callable[[str], "PluginRegistration"]) -> "PluginRegistration":
    """Register command *name*, then each alias its *root* action declares that nothing else uses."""
    commands = ctx._manager._cli_commands
    held = commands.get(name, {})
    if "alias_of" in held and held["plugin_key"] != ctx.plugin_id:
        logger.warning("hermes %s now runs plugin %s; it was an alias of hermes %s from plugin %s",
                       name, ctx.plugin_id, held["alias_of"], held["plugin_key"])
    registration = register(name)
    for alias in root.get("aliases", ()) if root is not None else ():
        if owner := _other_owner(ctx, alias):
            logger.warning("Plugin %s: skipped alias %s of hermes %s; the name belongs to %s",
                           ctx.plugin_id, alias, name, owner)
            continue
        register(alias)
        commands[alias]["alias_of"] = name
    return registration


def _other_owner(ctx: "PluginContext", name: str) -> str | None:
    """Who else answers ``hermes <name>``. An entry of this same plugin is an earlier load of it."""
    if name in _RESERVED:
        return "Hermes"
    held = ctx._manager._cli_commands.get(name)
    return f"plugin {held['plugin_key']}" if held and held["plugin_key"] != ctx.plugin_id else None
