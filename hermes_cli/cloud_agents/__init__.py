"""Hermes Cloud machines held by this gateway: the Nous accounts, their machine listings, the
auto-saved connection rows, and the machine passes the Webapp relay dials Cloud rows with.

Native Desktop and the Webapp render the same Machines view over the ``/api/cloud/*`` routes
(``hermes_cli/web_routers/cloud.py``); the gateway is the one holder of accounts and the only writer
of auto-saved Cloud rows.

- ``portal``: Nous Portal's agent API for one bearer (list, one agent, eligibility, create, start,
  the RFC 8693 machine-pass exchange) and :class:`CloudAgentsError`.
- ``accounts``: the install account (this install's Nous login) and the added device-code accounts
  kept at the root home (``cloud_accounts.json``), with single-flight refresh.
- ``owner``: which dashboard principal an added account belongs to (behind dashboard auth it is
  served to that principal only).
- ``signin``: the device-code sign-in that adds an account, driven over REST.
- ``machines``: cached listings per account, the Machines snapshot, the background re-list.
- ``sync``: folds a successful listing into the shared gateway-connections store.
- ``self_id``: which listed machine this gateway is (never saved, never relayed to).
- ``passes``: machine passes for relayed requests to Cloud rows.
- ``agents``: the account-aware ``/api/cloud/agents*`` operations and account removal.
"""

from hermes_cli.cloud_agents.agents import (
    create_agent,
    discover,
    eligibility,
    get_agent,
    mint_agent_token,
    remove_account,
    start_agent,
)
from hermes_cli.cloud_agents.portal import (
    PORTAL_SIGNIN_STATUS,
    CloudAgentsError,
    CreateRequest,
    checked_agent_id,
    checked_idempotency_key,
)

__all__ = [
    "PORTAL_SIGNIN_STATUS",
    "CloudAgentsError",
    "CreateRequest",
    "checked_agent_id",
    "checked_idempotency_key",
    "create_agent",
    "discover",
    "eligibility",
    "get_agent",
    "mint_agent_token",
    "remove_account",
    "start_agent",
]
