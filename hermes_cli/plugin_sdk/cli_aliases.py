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
    """Register command *name*, then each alias its *root* action declares that nothing else uses.

    Disposing the returned handle releases the aliases with the command.
    """
    commands = ctx._manager._cli_commands
    held = commands.get(name, {})
    if "alias_of" in held and held["plugin_key"] != ctx.plugin_id:
        logger.warning("hermes %s now runs plugin %s; it was an alias of hermes %s from plugin %s",
                       name, ctx.plugin_id, held["alias_of"], held["plugin_key"])
    registration = register(name)
    aliases: list[PluginRegistration] = []
    for alias in root.get("aliases", ()) if root is not None else ():
        if owner := _other_owner(ctx, alias, name):
            logger.warning("Plugin %s: skipped alias %s of hermes %s; the name belongs to %s",
                           ctx.plugin_id, alias, name, owner)
            continue
        aliases.append(register(alias))
        commands[alias]["alias_of"] = name
    release_command = registration.release

    def release() -> None:
        try:
            for alias in reversed(aliases):  # one an unload already released stays released
                alias.dispose()
        finally:
            release_command()

    registration.release = release
    return registration


def _other_owner(ctx: "PluginContext", alias: str, command: str) -> str | None:
    """What else ``hermes <alias>`` runs. Registering *command* again may replace its own earlier alias."""
    if alias in _RESERVED:
        return "Hermes"
    held = ctx._manager._cli_commands.get(alias)
    if held is None:
        return None
    if held["plugin_key"] != ctx.plugin_id:
        return f"plugin {held['plugin_key']}"
    runs = held.get("alias_of", alias)
    return None if "alias_of" in held and runs == command else f"this plugin's command {runs}"
