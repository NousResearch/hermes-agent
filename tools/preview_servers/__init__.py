"""Preview servers: each checkout's own dev-server port, plus user-approved launch recipes.

Two checkouts of one stack (a lane worktree beside the main one) both default to the same port, so
the second server dies with "address already in use". This package gives every checkout a local
service namespace and runs only the launch commands the user approved, bound to the checkout that
started them. It is a convenience, not a sandbox: the servers run as the user, on the host.

- ``namespace``: the checkout's root, its stable lane name, a free loopback port (the preferred one is
  derived from the checkout path, an occupied one is skipped) and the env exported to its servers.
- ``recipes``: launch commands discovered from project files (never run on discovery) and the
  approval store, kept in the Hermes home and never in the repository.
- ``servers``: start an approved recipe in its checkout, probe readiness, keep its log, restart it,
  and stop only the processes this module started for that checkout.
"""

from tools.preview_servers.namespace import LaneNamespace, checkout_root, lane_namespace
from tools.preview_servers.recipes import Recipe, discover_recipes, trust_recipe, trusted_recipe_ids
from tools.preview_servers.servers import restart_server, snapshot, start_server, stop_servers

__all__ = [
    "LaneNamespace", "Recipe", "checkout_root", "discover_recipes", "lane_namespace", "restart_server",
    "snapshot", "start_server", "stop_servers", "trust_recipe", "trusted_recipe_ids",
]
