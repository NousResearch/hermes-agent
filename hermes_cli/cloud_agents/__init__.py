"""Hermes Cloud machines held by this gateway: this install's Nous login, its machine listing, the
auto-saved connection rows, and the machine passes the Webapp relay dials Cloud rows with.

Native Desktop and the Webapp render the same Machines view over the ``/api/cloud/*`` routes
(``hermes_cli/web_routers/cloud.py``); the gateway is the only writer of auto-saved Cloud rows.

- ``portal``: Nous Portal's agent API for one bearer (list, start, the RFC 8693
  machine-pass exchange) and :class:`CloudAgentsError`.
- ``accounts``: the install account (this install's Nous login) and the per-profile record of
  which account each profile's install login was last.
- ``state``: single thread-safe owner of per-account listings, access verdicts, passes and re-lists.
- ``machines``: the Machines snapshot, re-list coordination and reconnect flow.
- ``sync``: folds a successful listing into the shared gateway-connections store.
- ``self_id``: which listed machine this gateway is (never saved, never relayed to).
- ``passes``: machine passes for relayed requests to Cloud rows.
- ``agents``: the ``/api/cloud/agents*`` operations.
- ``transfer``: move this Hermes into a cloud agent (backup, chunked copy, restore, undo) and
  create one for it.
- ``cli``: ``hermes cloud list|transfer|undo`` over ``transfer``.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hermes_cli.cloud_agents.agents import connect_agent, discover, mint_agent_token, start_agent
    from hermes_cli.cloud_agents.portal import PORTAL_SIGNIN_STATUS, CloudAgentsError, checked_agent_id

#: Facade name -> the module that defines it. Resolved on first use (PEP 562): ``agents`` (through
#: ``accounts``) imports the gateway-connections store, whose own imports must not reach back here.
_SURFACE = {
    **dict.fromkeys(("connect_agent", "discover", "mint_agent_token", "start_agent"), "hermes_cli.cloud_agents.agents"),
    **dict.fromkeys(("PORTAL_SIGNIN_STATUS", "CloudAgentsError", "checked_agent_id"), "hermes_cli.cloud_agents.portal"),
}


def __getattr__(name: str) -> Any:
    module = _SURFACE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


__all__ = [
    "PORTAL_SIGNIN_STATUS",
    "CloudAgentsError",
    "checked_agent_id",
    "connect_agent",
    "discover",
    "mint_agent_token",
    "start_agent",
]
