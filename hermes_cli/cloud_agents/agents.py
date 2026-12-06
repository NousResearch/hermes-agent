"""The account-aware ``/api/cloud/agents*`` operations and account removal.

Each takes ``account`` (an account id from the Machines snapshot; None = the install account),
resolves that account's bearer (:func:`accounts.session_for`) and calls the portal with it. A
create re-lists and syncs that account so the new machine's row appears once it has a dashboard.
"""

from __future__ import annotations

from typing import Any, Optional

from hermes_cli.cloud_agents import accounts, machines, passes, portal, sync
from hermes_cli.cloud_agents.portal import CloudAgentsError, CreateRequest
from hermes_cli.cloud_agents.self_id import own_identity


def discover(org: Optional[str] = None, account: Optional[str] = None) -> dict[str, Any]:
    return portal.discover(accounts.session_for(account)[1], org)


def eligibility(account: Optional[str] = None) -> dict[str, Any]:
    return portal.eligibility(accounts.session_for(account)[1])


def get_agent(agent_id: str, account: Optional[str] = None) -> dict[str, Any]:
    return portal.get_agent(accounts.session_for(account)[1], agent_id)


def start_agent(agent_id: str, account: Optional[str] = None) -> tuple[int, dict[str, Any]]:
    """Start a machine, then re-list its account so the relay dials it again once it is awake."""
    owner, session = accounts.session_for(account)
    started = portal.start_agent(session, agent_id)
    machines.relist(owner, session, own_identity())
    return started


def create_agent(request: CreateRequest, account: Optional[str] = None) -> dict[str, Any]:
    owner, session = accounts.session_for(account)
    created = portal.create_agent(session, request)
    machines.relist(owner, session, own_identity())
    return created


def mint_agent_token(agent_id: str, account: Optional[str] = None) -> dict[str, Any]:
    owner, session = accounts.session_for(account)
    try:
        return portal.mint_agent_token(session, agent_id)
    except CloudAgentsError as exc:
        if exc.code == "exchange_unsupported":
            machines.no_exchange.add(owner.id)
        raise


def remove_account(account_id: str) -> None:
    """Forget an added account and remove the rows the gateway auto-saved for it (hand-saved rows
    it adopted only lose the ids). The install account is 409 ``install_account``."""
    install = accounts.install_session()
    if install is not None and install[0].id == account_id:
        raise CloudAgentsError("This is the install's own Nous sign-in; sign out with `hermes auth logout nous`.",
                               409, "install_account")
    if accounts.forget_added(account_id) is None:
        raise CloudAgentsError("No such Nous account here.", 404, "unknown_account")
    sync.detach_account(account_id)
    machines.forget(account_id)
    passes.forget(account_id)
