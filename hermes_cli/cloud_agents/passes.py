"""Machine passes: the agent-audience token a relayed request to a Cloud row carries.

A saved row with the machine link (``cloudAccountId`` / ``cloudMachineId``, :func:`sync.machine_link`)
naming this install's account is dialled, whatever its kind (an adopted hand-saved ``remote`` row
too), with a pass minted for that account (RFC 8693, ``audience=agent:<machine id>``). The
audience comes only from the account's own listing: the row's machine id must be in that account's
latest listing (re-listed once when it is not), and the row must still name the listed dashboard
URL, so a pass is never handed to an address the row alone claims. A machine the listing calls
asleep (or not RUNNING) is dialled for every request the user made, exactly as a hand-saved Cloud
row is (the request itself wakes a scale-to-zero machine; a stopped one fails as it does on main);
only a BACKGROUND request (``background``: the Webapp's roster, keeper and sync reads, marked
``X-Hermes-Background: 1``) is refused (:class:`MachineAsleep`), so polls never wake a machine. A
listing older than ``machines.STALE_AFTER_S`` is re-listed before it is trusted to say a machine
is awake. A row whose account is not this install's (a previous login) reads as one no account here
owns. A pass is cached until ~60 s before expiry; the one a remote just rejected (401) is
re-minted, for the relay and for ``POST /api/cloud/agents/{id}/token`` alike: both read one cache
(:func:`machine_pass`), so a looping caller cannot spend the account's exchange budget, and a caller
that names the pass a machine just refused (``rejectedToken``) never gets that pass back. Every row
with the machine link is checked the same way whatever it signs in with: a hand-saved token row
the sync adopted keeps its session token (:func:`check_dialable`). The machine this gateway IS (by id, or by the row's or the listing's URL being one of
this gateway's own public URLs) is never relayed to.

On a Hermes Cloud machine the account is the machine's own bootstrap login, which everyone at its
Webapp drives, so every mint names the viewer (``actor_token``: their Portal sign-in to this
Webapp, :func:`actor_of`) and the portal mints only for the owner. Passes minted for a viewer are
cached for that viewer alone (:func:`_slot`).
"""

from __future__ import annotations

import time
from typing import Optional

from hermes_cli import gateway_connections as store
from hermes_cli.cloud_agents import accounts, machines, portal, state, sync
from hermes_cli.cloud_agents.portal import CloudAgentsError
from hermes_cli.cloud_agents.self_id import SelfIdentity, own_identity
from hermes_cli.cloud_agents.state import MachinePass

_EARLY_S = 60.0
_DEFAULT_TTL_S = 300.0


#: The dashboard-auth provider whose sessions hold a Portal sign-in (``plugins/dashboard_auth/nous``).
_PORTAL_PROVIDER = "nous"


def actor_of(session: object) -> str:
    """The viewer's Portal sign-in to send as ``actor_token``, on a Hermes Cloud machine only: there
    the pass is minted with the machine's own login, so the portal must learn who it is for.
    *session* is the request's verified dashboard session (``request.state.session``), or None.
    Only a Portal sign-in is forwarded: another provider's token (a deployment session token) is
    a secret of this machine, and the portal would refuse it anyway."""
    from hermes_cli.hosting import on_hermes_cloud_machine

    token = getattr(session, "access_token", "")
    if getattr(session, "provider", "") != _PORTAL_PROVIDER or not isinstance(token, str):
        return ""
    return token if token and on_hermes_cloud_machine() else ""


def _slot(machine_id: str, actor_token: str) -> str:
    """The pass cache's key for *machine_id*: per viewer when one is named, so one viewer is never
    handed a pass the portal minted for another (the actor's ``sub``, stable across its refreshes)."""
    if not actor_token:
        return machine_id
    import jwt  # lazy, as dashboard_auth reads claims

    try:
        sub = jwt.decode(actor_token, options={"verify_signature": False}).get("sub")
    except jwt.InvalidTokenError:
        sub = None
    return f"{machine_id}#{sub if isinstance(sub, str) and sub else actor_token[-16:]}"


class PassRefused(store.ConnectionStoreError):
    """The row cannot be dialled with a machine pass (not in the listing, moved, or this gateway).
    *code* is the portal's refusal code when the portal refused (``insufficient_scope``...)."""

    def __init__(self, message: str, code: str = ""):
        super().__init__(message)
        self.code = code


class MachineAsleep(PassRefused):
    """A BACKGROUND request (roster poll, keeper) to a machine that is not awake: it would wake it.
    A request the user made is never refused for this: the request itself wakes the machine."""


def _find(account_id: str, machine_id: str) -> Optional[dict]:
    return next((m for m in machines.listing(account_id).machines if m["id"] == machine_id), None)


def url_key_in(url: object, is_self: SelfIdentity) -> bool:
    key = sync.url_key(url)
    return bool(key) and key in is_self.urls


def _listed(account: accounts.Account, session: portal.Session, machine_id: str,
            is_self: SelfIdentity) -> Optional[dict]:
    """The machine as a listing no older than ``STALE_AFTER_S`` names it (re-listed once if needed):
    a machine that fell asleep after an older listing must not be polled awake."""
    found = _find(accounts.listed_id(account), machine_id)
    listed_at = machines.listing(accounts.listed_id(account)).listed_at
    if found is None or listed_at is None or time.time() - listed_at > machines.STALE_AFTER_S:
        machines.relist_now(account, session, is_self)
        found = _find(accounts.listed_id(account), machine_id)
    return found


def _cached(session: portal.Session, account_id: str, machine_id: str, rejected: str,
            actor_token: str = "") -> MachinePass:
    """The held pass for the machine (for *actor_token*'s viewer, when named) unless it is near
    expiry or *rejected*; else one portal mint. Short-circuits without calling the portal once this
    login grant has been refused for missing Cloud scope
    (:func:`state.CloudAccountStore.pass_refused`). Raises :class:`CloudAgentsError`."""
    slot = _slot(machine_id, actor_token)
    flight = state.store.mint_lock(account_id, slot)
    with flight:
        if state.store.pass_refused(account_id, session):
            raise CloudAgentsError(state.SCOPE_MESSAGE, 403, state.SCOPE_REFUSED)
        held = state.store.get_pass(account_id, slot)
        if held and held.token != rejected and held.expires_at - _EARLY_S > time.time():
            return held
        return _mint_into(session, account_id, machine_id, actor_token)


def _mint_into(session: portal.Session, account_id: str, machine_id: str, actor_token: str = "") -> MachinePass:
    epoch = state.store.mint_epoch(account_id)
    try:
        minted = portal.mint_agent_token(session, machine_id, actor_token)
    except CloudAgentsError as exc:
        state.store.note_refusal(account_id, exc, session, epoch=epoch)
        raise
    ttl = minted.get("expires_in")
    fresh = MachinePass(
        minted["access_token"],
        time.time() + (float(ttl) if isinstance(ttl, (int, float)) else _DEFAULT_TTL_S),
        str(minted.get("scope") or ""),
    )
    state.store.store_pass(account_id, _slot(machine_id, actor_token), fresh, epoch=epoch)
    return fresh


def forget_machine(account_id: str, machine_id: str) -> None:
    """Evict any cached machine pass for *(account_id, machine_id)* after disconnect."""
    state.store.forget_machine(account_id, machine_id)


def _mint(session: portal.Session, account_id: str, machine_id: str, rejected: str, actor_token: str = "") -> str:
    try:
        return _cached(session, account_id, machine_id, rejected, actor_token).token
    except CloudAgentsError as exc:
        raise PassRefused(str(exc), exc.code) from None


def machine_pass(account: accounts.Account, session: portal.Session, machine_id: str, rejected: str = "",
                 actor_token: str = "") -> dict:
    """The route's ``{access_token, expires_in, scope, token_type}`` from the relay's cache; never
    the *rejected* pass (the one the machine just answered 401 to). Only for a machine the account's
    listing names (re-listed once if needed), as the relay requires: 404 ``invalid_target`` else."""
    if _listed(account, session, machine_id, own_identity()) is None:
        failed = machines.listing(accounts.listed_id(account))
        if failed.error:  # the re-list failed: an outage proves nothing about the machine
            raise CloudAgentsError(failed.error, 502, failed.error_code or "portal_error")
        raise CloudAgentsError(f"{machine_id} is not in {account.label or account.id}'s machines any more.",
                               404, "invalid_target")
    # Keyed by the id the listing just settled (an org-less login's team), as the snapshot reads it.
    held = _cached(session, accounts.listed_id(account), machine_id, rejected, actor_token)
    return {"access_token": held.token, "expires_in": max(0, round(held.expires_at - time.time())),
            "scope": held.scope, "token_type": "Bearer"}


def _account(account_id: str) -> Optional[tuple[accounts.Account, portal.Session]]:
    try:
        return accounts.session_for(account_id)
    except CloudAgentsError as exc:
        if exc.code == "unknown_account":
            return None
        raise PassRefused(str(exc), exc.code) from None


def target(entry: dict, rejected_token: str = "", background: bool = False,
           actor_token: str = "") -> Optional[tuple[str, dict[str, str]]]:
    """``(base_url, headers)`` dialling *entry* with a machine pass; None for a row no account
    here owns (it signs in on its own). The account is the default profile's, whichever profile
    the relayed request is bound to (:func:`accounts.default_scope`). *background* (no user asked
    for this request) refuses a sleeping machine (:class:`MachineAsleep`). *actor_token*: the
    viewer the pass is minted for (:func:`actor_of`)."""
    with accounts.default_scope():
        checked = _checked(entry, background)
        if checked is None:
            return None
        account, session, machine_id, url = checked
        # Headers from one read of the row as it is now, and only if it still names this machine at
        # this address: the checks above may have waited on a listing while the user moved it.
        snap = store.dial_snapshot(entry["id"])
        if snap["url"] != url or sync.machine_link(snap["entry"]) != sync.machine_link(entry):
            raise store.ConnectionStoreError(f'"{entry.get("label")}" changed while connecting; try again.')
        token = _mint(session, accounts.listed_id(account), machine_id, rejected_token, actor_token)
        return url, {**snap["headers"], "Authorization": f"Bearer {token}"}


def check_dialable(entry: dict, background: bool = False) -> None:
    """The same checks as :func:`target` for a row with the machine link that signs in on its own
    (a hand-saved token row the sync adopted); a row no account here owns passes."""
    with accounts.default_scope():
        _checked(entry, background)


def _checked(entry: dict, background: bool) -> Optional[tuple[accounts.Account, portal.Session, str, str]]:
    """``(account, session, machine id, listed URL)`` for a row of an account here that may be
    dialled now; None for a row no account here owns. Raises :class:`PassRefused`.

    One rule for *background*: it proceeds only when a current listing (no older than
    ``STALE_AFTER_S``) names the machine awake. Anything unknown (no account here resolves the row's
    yet, no listing, a failed re-list) refuses it (:class:`MachineAsleep`); a user's request is never
    refused for that."""
    link = sync.machine_link(entry)
    if link is None:
        return None
    account_id, machine_id = link
    held = _account(account_id)
    if held is None:
        if background:
            raise MachineAsleep(f'"{entry.get("label")}" could not be confirmed awake; open it to wake it.')
        return None
    account, session = held
    is_self = own_identity()
    if is_self.machine_id == machine_id or url_key_in(entry.get("url"), is_self):
        raise PassRefused(f'"{entry.get("label")}" is this gateway itself; it is not relayed.')
    machine = _listed(account, session, machine_id, is_self)
    if machine is None:
        failed = machines.listing(accounts.listed_id(account))
        if failed.error:
            if background:
                raise MachineAsleep(f'"{entry.get("label")}" could not be confirmed awake; open it to wake it.')
            raise PassRefused(failed.error, failed.error_code or "portal_error")
        raise PassRefused(f'"{entry.get("label")}" is not in {account.label or account.id}\'s machines any more.')
    if is_self.matches(machine):
        raise PassRefused(f'"{entry.get("label")}" is this gateway itself; it is not relayed.')
    listed_at = machines.listing(accounts.listed_id(account)).listed_at
    if background and (listed_at is None or time.time() - listed_at > machines.STALE_AFTER_S):
        # The re-list failed: a background read never wakes a machine it cannot confirm is awake.
        raise MachineAsleep(f'"{entry.get("label")}" could not be confirmed awake; open it to wake it.')
    if background and (machine.get("isSleeping") is True or machine.get("status") != "RUNNING"):
        raise MachineAsleep(f'"{entry.get("label")}" is asleep; it wakes when you open it.')
    url = sync.url_key(machine.get("dashboardUrl"))
    if url is None or url != sync.url_key(entry.get("url")):
        raise PassRefused(f'"{entry.get("label")}" moved; refresh Cloud machines and try again.')
    return account, session, machine_id, url
