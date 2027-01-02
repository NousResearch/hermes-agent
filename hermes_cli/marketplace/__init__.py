"""Agents Marketplace on this machine: add a catalog agent, set it up, update it, act on a recall.

- ``install``: resolves a listing to its reviewed package, stages it and adds it as a new profile.
- ``ownership``: the receipt of what the package shipped, so an update never reclaims a user's change.
- ``lifecycle``: the three-way merge behind an update or rollback of one installed profile.
- ``updates``: the review of a newer catalog release, and applying the reviewed one.
- ``dependencies``: which plugins an agent needs and what each still needs; it installs nothing.
- ``setup``: the interactive CLI review of those plugins.
- ``recall``: what happens to an installed agent once the catalog lists it as removed.
"""

from hermes_cli.marketplace.install import (
    ProviderUnavailable,
    UnknownRecipe,
    granted_toolsets,
    install_agent,
    installed_agents,
    resolve_market_entry,
    stage_market_entry,
)

__all__ = [
    "ProviderUnavailable",
    "UnknownRecipe",
    "granted_toolsets",
    "install_agent",
    "installed_agents",
    "resolve_market_entry",
    "stage_market_entry",
]
