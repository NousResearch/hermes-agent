"""Machine passes: the agent-audience token a relayed request to a Cloud row carries.

A saved ``cloud`` row with ``cloudAccountId`` / ``cloudMachineId`` naming an account this gateway
holds is dialled with a pass minted for that account (RFC 8693, ``audience=agent:<machine id>``).
The audience comes only from the account's own listing: the row's machine id must be in that
account's latest listing (re-listed once when it is not), and the row must still name the listed
dashboard URL, so a pass is never handed to an address the row alone claims. A machine the listing
calls sleeping (or not RUNNING) is never dialled: any request would wake it, and background polls
(roster, sockets) must not; a listing older than ``machines.STALE_AFTER_S`` is re-listed before it
is trusted to say a machine is awake. Only the user wakes one: Use machine on a sleeping row starts it
through the portal first (``POST /api/cloud/agents/{id}/start``), which re-lists, so it is dialled. An added
account another dashboard principal added is not this request's to use (``accounts.session_for``
does not find it), and the row reads as one no account here owns; that person's own auto rows never
reach here (``gateway_connections_reach`` finds only rows the request may see,
:mod:`hermes_cli.cloud_agents.owner`). A pass is cached until
~60 s before expiry; the one a remote just rejected (401) is re-minted. The machine this gateway IS
is never relayed to.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

from hermes_cli import gateway_connections as store
from hermes_cli.cloud_agents import accounts, machines, portal, sync
from hermes_cli.cloud_agents.portal import CloudAgentsError
from hermes_cli.cloud_agents.self_id import own_identity

_EARLY_S = 60.0
_DEFAULT_TTL_S = 300.0


@dataclass(frozen=True)
class _Pass:
    token: str
    expires_at: float


_passes: dict[tuple[str, str], _Pass] = {}
_lock = threading.Lock()


class PassRefused(store.ConnectionStoreError):
    """The row cannot be dialled with a machine pass (not in the listing, moved, or this gateway)."""


def _find(account_id: str, machine_id: str) -> Optional[dict]:
    return next((m for m in machines.listing(account_id).machines if m["id"] == machine_id), None)


def _listed(account: accounts.Account, session: portal.Session, machine_id: str) -> Optional[dict]:
    """The machine as a listing no older than ``STALE_AFTER_S`` names it (re-listed once if needed):
    a machine that fell asleep after an older listing must not be dialled awake."""
    found = _find(account.id, machine_id)
    listed_at = machines.listing(account.id).listed_at
    if found is None or listed_at is None or time.time() - listed_at > machines.STALE_AFTER_S:
        machines.relist_now(account, session, own_identity())
        found = _find(account.id, machine_id)
    return found


def _mint(session: portal.Session, account_id: str, machine_id: str, rejected: str) -> str:
    key = (account_id, machine_id)
    with _lock:
        held = _passes.get(key)
    if held and held.token != rejected and held.expires_at - _EARLY_S > time.time():
        return held.token
    try:
        minted = portal.mint_agent_token(session, machine_id)
    except CloudAgentsError as exc:
        machines.note_refusal(account_id, exc)
        raise PassRefused(str(exc)) from None
    ttl = minted.get("expires_in")
    with _lock:
        _passes[key] = _Pass(minted["access_token"],
                             time.time() + (float(ttl) if isinstance(ttl, (int, float)) else _DEFAULT_TTL_S))
    return minted["access_token"]


def _account(account_id: str) -> Optional[tuple[accounts.Account, portal.Session]]:
    try:
        return accounts.session_for(account_id)
    except CloudAgentsError as exc:
        if exc.code == "unknown_account":
            return None
        raise PassRefused(str(exc)) from None


def target(entry: dict, rejected_token: str = "") -> Optional[tuple[str, dict[str, str]]]:
    """``(base_url, headers)`` dialling *entry* with a machine pass; None for a row no account
    here owns (it signs in on its own)."""
    account_id, machine_id = entry.get("cloudAccountId"), entry.get("cloudMachineId")
    if entry.get("kind") != "cloud" or not account_id or not machine_id:
        return None
    held = _account(account_id)
    if held is None:
        return None
    account, session = held
    if own_identity().machine_id == machine_id:
        raise PassRefused(f'"{entry.get("label")}" is this gateway itself; it is not relayed.')
    machine = _listed(account, session, machine_id)
    if machine is None:
        raise PassRefused(f'"{entry.get("label")}" is not in {account.label or account.id}\'s machines any more.')
    if machine.get("isSleeping") is True or machine.get("status") != "RUNNING":
        raise PassRefused(f'"{entry.get("label")}" is sleeping; choose Use machine in Machines to wake it.')
    url = sync.url_key(machine.get("dashboardUrl"))
    if url is None or url != sync.url_key(entry.get("url")):
        raise PassRefused(f'"{entry.get("label")}" moved; refresh Cloud machines and try again.')
    headers = store.connection_secret(entry["id"])["headers"]
    return url, {**headers, "Authorization": f"Bearer {_mint(session, account.id, machine_id, rejected_token)}"}


def forget(account_id: str) -> None:
    with _lock:
        for key in [k for k in _passes if k[0] == account_id]:
            del _passes[key]
