"""The names one plugin package carries, read without running any plugin code.

- ``aliases``: the old names a manifest or a catalog entry declares, and which plugin such a name means
- ``desktop_id``: the ``id`` a Desktop entry (``plugin.js``) exports, from its source text

PM's isolated runtime imports this package, so every module here needs the standard library only.
"""

from hermes_cli.plugin_naming.aliases import (
    DESKTOP_ID_RE, IDENTIFIER_RE, MAX_ALIASES, NO_ALIASES, OLD_NAME_RE, AliasUse, Finding, NamedPackage, ParsedAliases,
    PluginAliases, alias_use, find_by_alias, parse_catalog_aliases, parse_native_aliases, parse_portable_aliases,
)
from hermes_cli.plugin_naming.desktop_id import DesktopId, Unresolved, read_desktop_id

__all__ = [
    "DESKTOP_ID_RE", "IDENTIFIER_RE", "MAX_ALIASES", "NO_ALIASES", "OLD_NAME_RE", "AliasUse", "DesktopId", "Finding",
    "NamedPackage", "ParsedAliases", "PluginAliases", "Unresolved", "alias_use", "find_by_alias",
    "parse_catalog_aliases", "parse_native_aliases", "parse_portable_aliases", "read_desktop_id",
]
