"""Machine passes: the agent-audience token a relayed request to a Cloud row carries.

A saved row with the machine link (``cloudAccountId`` / ``cloudMachineId``, :func:`sync.machine_link`)
naming this install's account is dialled, whatever its kind (an adopted hand-saved ``remote`` row
too), with a pass minted for that account (RFC 8693, ``audience=agent:<machine id>``). The
audience comes only from the account's own listing: the row's machine id must be in that account's
latest listing (re-listed once when it is not), and the row must still name the listed dashboard
URL, so a pass is never handed to an address the row alone claims. A machine the listing calls
sleeping (or not RUNNING) is never dialled: any request would wake it, and background polls
(roster, sockets) must not; a listing older than ``machines.STALE_AFTER_S`` is re-listed before it
is trusted to say a machine is awake. Only the user wakes one: Use machine on a sleeping row starts
it through the portal first (``POST /api/cloud/agents/{id}/start``), which re-lists, so it is
dialled. A row whose account is not this install's (a previous login) reads as one no account here
owns. A pass is cached until ~60 s before expiry; the one a remote just rejected (401) is
re-minted; ``POST /api/cloud/agents/{id}/token`` reads the same cache (:func:`machine_pass`), so a
looping caller cannot spend the account's exchange budget. The machine this gateway IS (by id, or by the row's or the listing's URL being one of
this gateway's own public URLs) is never relayed to.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

from hermes_cli import gateway_connections as store
from hermes_cli.cloud_agents import accounts, machines, portal, sync
from hermes_cli.cloud_agents.portal import CloudAgentsError
from hermes_cli.cloud_agents.self_id import SelfIdentity, own_identity

_EARLY_S = 60.0
_DEFAULT_TTL_S = 300.0


@dataclass(frozen=True)
class _Pass:
    token: str
    expires_at: float
    scope: str = ""


_passes: dict[tuple[str, str], _Pass] = {}
_lock = threading.Lock()


class PassRefused(store.ConnectionStoreError):
    """The row cannot be dialled with a machine pass (not in the listing, moved, or this gateway)."""


def _find(account_id: str, machine_id: str) -> Optional[dict]:
    return next((m for m in machines.listing(account_id).machines if m["id"] == machine_id), None)


def url_key_in(url: object, is_self: SelfIdentity) -> bool:
    key = sync.url_key(url)
    return bool(key) and key in is_self.urls


def _listed(account: accounts.Account, session: portal.Session, machine_id: str,
            is_self: SelfIdentity) -> Optional[dict]:
    """The machine as a listing no older than ``STALE_AFTER_S`` names it (re-listed once if needed):
    a machine that fell asleep after an older listing must not be dialled awake."""
    found = _find(account.id, machine_id)
    listed_at = machines.listing(account.id).listed_at
    if found is None or listed_at is None or time.time() - listed_at > machines.STALE_AFTER_S:
        machines.relist_now(account, session, is_self)
        found = _find(account.id, machine_id)
    return found


def _cached(session: portal.Session, account_id: str, machine_id: str, rejected: str) -> _Pass:
    """The held pass for the machine unless it is near expiry or *rejected*; else one portal mint.
    Raises :class:`CloudAgentsError` (the refusal noted on the account's listing)."""
    key = (account_id, machine_id)
    with _lock:
        held = _passes.get(key)
    if held and held.token != rejected and held.expires_at - _EARLY_S > time.time():
        return held
    try:
        minted = portal.mint_agent_token(session, machine_id)
    except CloudAgentsError as exc:
        machines.note_refusal(account_id, exc)
        raise
    ttl = minted.get("expires_in")
    fresh = _Pass(minted["access_token"], time.time() + (float(ttl) if isinstance(ttl, (int, float)) else _DEFAULT_TTL_S),
                  str(minted.get("scope") or ""))
    with _lock:
        _passes[key] = fresh
    return fresh


def _mint(session: portal.Session, account_id: str, machine_id: str, rejected: str) -> str:
    try:
        return _cached(session, account_id, machine_id, rejected).token
    except CloudAgentsError as exc:
        raise PassRefused(str(exc)) from None


def machine_pass(account: accounts.Account, session: portal.Session, machine_id: str) -> dict:
    """The route's ``{access_token, expires_in, scope, token_type}`` from the relay's cache."""
    held = _cached(session, account.id, machine_id, "")
    return {"access_token": held.token, "expires_in": max(0, round(held.expires_at - time.time())),
            "scope": held.scope, "token_type": "Bearer"}


def _account(account_id: str) -> Optional[tuple[accounts.Account, portal.Session]]:
    try:
        return accounts.session_for(account_id)
    except CloudAgentsError as exc:
        if exc.code == "unknown_account":
            return None
        raise PassRefused(str(exc)) from None


def target(entry: dict, rejected_token: str = "") -> Optional[tuple[str, dict[str, str]]]:
    """``(base_url, headers)`` dialling *entry* with a machine pass; None for a row no account
    here owns (it signs in on its own). The account is the default profile's, whichever profile
    the relayed request is bound to (:func:`accounts.default_scope`)."""
    with accounts.default_scope():
        return _target(entry, rejected_token)


def _target(entry: dict, rejected_token: str) -> Optional[tuple[str, dict[str, str]]]:
    link = sync.machine_link(entry)
    if link is None:
        return None
    account_id, machine_id = link
    held = _account(account_id)
    if held is None:
        return None
    account, session = held
    is_self = own_identity()
    if is_self.machine_id == machine_id or url_key_in(entry.get("url"), is_self):
        raise PassRefused(f'"{entry.get("label")}" is this gateway itself; it is not relayed.')
    machine = _listed(account, session, machine_id, is_self)
    if machine is None:
        raise PassRefused(f'"{entry.get("label")}" is not in {account.label or account.id}\'s machines any more.')
    if is_self.matches(machine):
        raise PassRefused(f'"{entry.get("label")}" is this gateway itself; it is not relayed.')
    if machine.get("isSleeping") is True or machine.get("status") != "RUNNING":
        raise PassRefused(f'"{entry.get("label")}" is sleeping; choose Use machine in Machines to wake it.')
    url = sync.url_key(machine.get("dashboardUrl"))
    if url is None or url != sync.url_key(entry.get("url")):
        raise PassRefused(f'"{entry.get("label")}" moved; refresh Cloud machines and try again.')
    headers = store.connection_secret(entry["id"])["headers"]
    return url, {**headers, "Authorization": f"Bearer {_mint(session, account.id, machine_id, rejected_token)}"}
