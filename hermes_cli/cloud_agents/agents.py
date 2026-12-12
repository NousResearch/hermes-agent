"""The ``/api/cloud/agents*`` operations, on the install account.

Each takes ``account`` (the account id from the Machines snapshot or a row; None = the install
account; any other id is 404 ``unknown_account``), resolves the install bearer
(:func:`accounts.session_for`) and calls the portal with it.
"""

from __future__ import annotations

from typing import Any, Optional

from hermes_cli.cloud_agents import accounts, machines, passes, portal
from hermes_cli.cloud_agents.portal import CloudAgentsError
from hermes_cli.cloud_agents.self_id import SelfIdentity, own_identity


def discover(org: Optional[str] = None, account: Optional[str] = None) -> dict[str, Any]:
    return portal.discover(accounts.session_for(account)[1], org)


def start_agent(agent_id: str, account: Optional[str] = None,
                is_self: Optional[SelfIdentity] = None) -> tuple[int, dict[str, Any]]:
    """Start a machine, then re-list its account so the relay dials it again once it is awake. The
    re-list knows this gateway as the request saw it (*is_self*, else :func:`own_identity`)."""
    owner, session = accounts.session_for(account)
    try:
        started = portal.start_agent(session, agent_id)
    except CloudAgentsError as exc:
        machines.note_refusal(owner.id, exc)
        raise
    machines.relist(owner, session, is_self or own_identity())
    return started


def connect_agent(agent_id: str, account: Optional[str] = None,
                  is_self: Optional[SelfIdentity] = None) -> dict[str, Any]:
    """Reconnect a previously disconnected machine: clear suppression and re-save its connection."""
    owner, session = accounts.session_for(account)
    return machines.reconnect(owner, session, agent_id, is_self or own_identity())


def mint_agent_token(agent_id: str, account: Optional[str] = None, rejected: str = "",
                     actor_token: str = "") -> dict[str, Any]:
    """The machine pass through the relay's cache (:func:`passes.machine_pass`): repeat calls reuse
    one pass until ~60 s before it expires; *rejected* (a pass the machine refused) is re-minted.
    *actor_token*: the viewer it is minted for, on a Hermes Cloud machine (:func:`passes.actor_of`)."""
    owner, session = accounts.session_for(account)
    return passes.machine_pass(owner, session, agent_id, rejected, actor_token)
