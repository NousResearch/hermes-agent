"""Machine listings per account, the Machines snapshot, and the re-list that feeds the sync.

Listings are cached in this process by account id. ``GET /api/cloud/machines`` reads the cache and
starts a background re-list for any account listed more than 60 s ago (waiting at most 1 s for it);
``POST /api/cloud/machines/refresh`` re-lists before answering. Every successful listing runs
:func:`hermes_cli.cloud_agents.sync.reconcile`; a failed one keeps the last good machines and changes
no row. The re-list thread runs with the caller's context copied (profile scope bound): it reads
only the install bearer it was handed, the root accounts file and the root connections store.

An install account that disappears (``accounts.settle_install``: the profile signed out, or its login
is now another person or team) is detached like a removed added account (``sync.detach_account``):
its auto rows go and rows it adopted lose the ids, so the next account that lists the same machine
adopts them again. Every read of the snapshot and every install listing settles it.

A create is followed by its account's ONE follower (:func:`follow`, a bounded table keyed by
account): it holds the machine ids still starting, re-lists through the same single-flight path the
snapshot uses, lets go of a machine once it is ready or failed (``ERROR`` / ``FAILED``), and ends
when none is left, the account is signed out, or 15 minutes pass after the latest create.
"""

from __future__ import annotations

import contextvars
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Optional

from hermes_cli import gateway_connections as store
from hermes_cli.cloud_agents import accounts, owner, portal, sync
from hermes_cli.cloud_agents.accounts import Account
from hermes_cli.cloud_agents.bounded import Table
from hermes_cli.cloud_agents.portal import CloudAgentsError, Session
from hermes_cli.cloud_agents.self_id import SelfIdentity

STALE_AFTER_S = 60.0
SNAPSHOT_WAIT_S = 1.0
#: The longest a caller waits on a re-list it needs the answer of (one portal listing).
RELIST_WAIT_S = 20.0
#: A created machine is re-listed this often, for at most this long, until it is ready.
FOLLOW_INTERVAL_S = 10.0
FOLLOW_FOR_S = 900.0
#: Machine states a create ends in without becoming ready (the create dialog's failures too).
FAILED_STATES = frozenset({"ERROR", "FAILED"})


@dataclass(frozen=True)
class AccountListing:
    machines: tuple[dict, ...] = ()
    org: Optional[dict] = None
    listed_at: Optional[float] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    loading: bool = False


_listings: dict[str, AccountListing] = {}
_relisting: dict[str, threading.Thread] = {}
_lock = threading.Lock()
#: Accounts whose portal refused the machine-pass exchange (``exchange_unsupported``).
no_exchange: set[str] = set()
#: Accounts whose token lacks ``cloud_agents:manage`` (the portal's 403 ``insufficient_scope``; a
#: login made before the scope existed), with when the portal said so. The account shows
#: ``errorCode: cloud_scope_required`` (``canConnect``/``canCreate`` false) and re-lists on the normal
#: schedule, not on every snapshot, until a listing succeeds. The portal adds the scope only at a
#: consented sign-in, never on refresh: the Machines-page sign-in to the same account (its bearer then
#: carries the install account, ``accounts.session_for``) or ``hermes auth login nous`` clears it.
no_scope: dict[str, float] = {}
SCOPE_REFUSED = "insufficient_scope"
SCOPE_REQUIRED = "cloud_scope_required"
_SCOPE_MESSAGE = "Sign in again to open and create machines from this account."


def note_refusal(account_id: str, exc: CloudAgentsError) -> None:
    """Remember what a portal refusal says about *account_id* (no exchange, or no Cloud scope)."""
    if exc.code == "exchange_unsupported":
        no_exchange.add(account_id)
    elif exc.code == SCOPE_REFUSED:
        no_scope[account_id] = time.time()


def listing(account_id: str) -> AccountListing:
    with _lock:
        return _listings.get(account_id, AccountListing())


def _store(account_id: str, value: AccountListing) -> None:
    with _lock:
        _listings[account_id] = value


def _rekeyed(account: Account, org: Optional[dict]) -> Account:
    """The install account once its listing names its team (its token may carry no org claim)."""
    if account.source != "install" or not org:
        return account
    accounts.remember_install_org(account.user_id, org)
    return replace(account, id=accounts.account_key(account.user_id, org["id"]), org=org)


def _settle_install(install: Optional[Account]) -> None:
    gone = accounts.settle_install(install)
    if gone is not None:
        sync.detach_account(gone)
        forget(gone)


def ingest(account: Account, body: dict[str, Any], is_self: SelfIdentity) -> Account:
    """Record one successful ``discover`` answer and sync its machines; the (re-keyed) account."""
    account = _rekeyed(account, body.get("org"))
    if account.source == "install":
        _settle_install(account)  # the account this login replaces lets go of its rows first
    machines = tuple(body.get("agents") or ())
    team = ((body.get("org") or account.org or {}).get("name")) or ""
    # Signed out while this listing was in flight: its answer saves no row and no listing.
    sync.reconcile(sync.Listing(account.id, team, machines, account.owner), is_self.matches,
                   lambda: accounts.is_held(account))
    if accounts.is_held(account):
        no_scope.pop(account.id, None)
        _store(account.id, AccountListing(machines=machines, org=body.get("org") or account.org, listed_at=time.time()))
    return account


def _session(account: Account, session: Optional[Session]) -> Session:
    return session if session is not None else accounts.added_session(account.id)


def relist(account: Account, session: Optional[Session], is_self: SelfIdentity) -> Account:
    """List *account*'s machines now. A failure is recorded on its listing, never raised."""
    previous = listing(account.id)
    _store(account.id, replace(previous, loading=True))
    try:
        body = portal.discover(_session(account, session))
        if body.get("needsOrgSelection"):
            raise CloudAgentsError("This sign-in is not pinned to one team. Sign in again.", 409,
                                   "org_selection_required")
        return ingest(account, body, is_self)
    except CloudAgentsError as exc:
        note_refusal(account.id, exc)
        scope = exc.code == SCOPE_REFUSED
        if accounts.is_held(account):
            _store(account.id, replace(previous, loading=False, error=_SCOPE_MESSAGE if scope else str(exc),
                                       error_code=SCOPE_REQUIRED if scope else exc.code))
        return account
    except (store.ConnectionStoreError, store.ConnectionStoreBusy) as exc:
        _store(account.id, replace(previous, loading=False, error=str(exc), error_code=None))
        return account


def _start_relist(account: Account, session: Optional[Session], is_self: SelfIdentity) -> Optional[threading.Thread]:
    with _lock:
        running = _relisting.get(account.id)
        if running is not None and running.is_alive():
            return running
        thread = threading.Thread(target=contextvars.copy_context().run, args=(relist, account, session, is_self),
                                  name=f"cloud-relist-{account.id}", daemon=True)
        _relisting[account.id] = thread
    thread.start()
    return thread


def relist_now(account: Account, session: Optional[Session], is_self: SelfIdentity) -> None:
    """Re-list *account* and wait for it, joining a re-list already running for it."""
    thread = _start_relist(account, session, is_self)
    if thread is not None:
        thread.join(RELIST_WAIT_S)


@dataclass(frozen=True)
class _Following:
    """One account's create follower: the machines it still waits on, until *deadline*."""
    account: Account
    pending: frozenset[str]
    is_self: SelfIdentity
    deadline: float


#: Create followers by account id: at most one per account (one thread, one re-list per interval).
_followers: Table[_Following] = Table()


def _settled(account_id: str, machine_id: str) -> bool:
    """A created machine is done being followed once it is ready (its row is saved) or it failed."""
    found = next((m for m in listing(account_id).machines if m["id"] == machine_id), None)
    if found is None:
        return False
    return found.get("status") in FAILED_STATES or (found.get("status") == "RUNNING" and sync.connectable(found))


def _still_following(account_id: str) -> Optional[_Following]:
    """The follower's work left after the latest listing; None (and the follower dropped) when
    every machine settled, the deadline passed or the account was signed out."""
    with _followers.lock:
        following = _followers.get(account_id)
        if following is None:
            return None
        pending = frozenset(m for m in following.pending if not _settled(account_id, m))
        if not pending or time.monotonic() >= following.deadline or not accounts.is_held(following.account):
            _followers.pop(account_id)
            return None
        following = replace(following, pending=pending)
        _followers.replace(account_id, following)
        return following


def _follow(account_id: str, interval_s: float) -> None:
    while (following := _still_following(account_id)) is not None:
        time.sleep(interval_s)
        try:
            session = accounts.session_for(account_id)[1]
        except CloudAgentsError:
            _followers.pop(account_id)
            return
        thread = _start_relist(following.account, session, following.is_self)
        if thread is not None:
            thread.join(RELIST_WAIT_S)


def follow(account: Account, machine_id: str, is_self: SelfIdentity, interval_s: float = FOLLOW_INTERVAL_S,
           for_s: float = FOLLOW_FOR_S) -> Optional[threading.Thread]:
    """Re-list *account* (the shared :func:`_start_relist` path) until a machine it just created is
    ready or failed, the account is signed out, or *for_s* passes; whether or not any app window
    still shows the create. Every create of one account joins that account's one follower; the
    thread it started, or None when one was already following."""
    deadline = time.monotonic() + for_s

    def join(current: Optional[_Following]) -> _Following:
        if current is None:
            return _Following(account, frozenset({machine_id}), is_self, deadline)
        return replace(current, pending=current.pending | {machine_id}, deadline=max(current.deadline, deadline))

    with _followers.lock:
        fresh = account.id not in _followers
        _followers.update(account.id, join, deadline)
    if not fresh:
        return None
    thread = threading.Thread(target=contextvars.copy_context().run, args=(_follow, account.id, interval_s),
                              name=f"cloud-follow-{account.id}", daemon=True)
    thread.start()
    return thread


def _stale(account_id: str, now: float) -> bool:
    refused = no_scope.get(account_id)
    if refused is not None and now - refused <= STALE_AFTER_S:
        return False
    listed = listing(account_id).listed_at
    return listed is None or now - listed > STALE_AFTER_S


def snapshot(is_self: SelfIdentity) -> dict[str, Any]:
    """Cached listings; stale ones re-list in the background (this waits for them at most 1 s)."""
    pairs = accounts.sessions()
    now = time.time()
    threads = [t for a, s in pairs if _stale(a.id, now) and (t := _start_relist(a, s, is_self))]
    deadline = time.monotonic() + SNAPSHOT_WAIT_S
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return build(is_self)


def refresh(account_id: Optional[str], is_self: SelfIdentity) -> dict[str, Any]:
    for account, session in accounts.sessions():
        if account_id in (None, "", account.id):
            relist(account, session, is_self)
    return build(is_self)


def _connection_id(rows: list[dict], account_id: str, machine: dict) -> Optional[str]:
    url = sync.url_key(machine.get("dashboardUrl"))
    own = next((c for c in rows if c.get("cloudAccountId") == account_id and c.get("cloudMachineId") == machine["id"]),
               None) or next((c for c in rows if url and sync.url_key(c.get("url")) == url), None)
    return own["id"] if own else None


def _machine(machine: dict, account_id: str, rows: list[dict], is_self: SelfIdentity) -> dict[str, Any]:
    mine = is_self.matches(machine)
    return {**machine, "accountId": account_id, "connectionId": None if mine else _connection_id(rows, account_id, machine),
            "missing": False, "self": mine,
            "asleep": machine.get("isSleeping") is True or machine.get("status") != "RUNNING"}


def _missing(row: dict, account_id: str) -> dict[str, Any]:
    return {"id": row["cloudMachineId"], "name": row.get("name") or row["label"], "status": "UNKNOWN",
            "dashboardUrl": row.get("url"), "dashboardGatewayState": "unknown", "isSleeping": None,
            "health": "UNKNOWN", "accountId": account_id, "connectionId": row["id"], "missing": True,
            "self": False, "asleep": True}


def _state(entry: AccountListing) -> str:
    if entry.loading:
        return "loading"
    if entry.error:
        return "error"
    return "ready" if entry.listed_at is not None else "idle"


def _account_snapshot(account: Account, rows: list[dict], is_self: SelfIdentity) -> dict[str, Any]:
    entry = listing(account.id)
    machines = [_machine(m, account.id, rows, is_self) for m in entry.machines]
    if entry.listed_at is not None:
        machines += [_missing(r, account.id) for r in sync.missing_rows({"connections": rows}, account.id,
                                                                        (m["id"] for m in entry.machines))]
    scoped = account.id not in no_scope
    return {"account": {**account.public(), "org": entry.org or account.org, "canCreate": scoped,
                        "canConnect": scoped and account.id not in no_exchange},
            "machines": machines, "state": _state(entry), "error": entry.error, "errorCode": entry.error_code,
            "listedAt": int(entry.listed_at * 1000) if entry.listed_at else None}


def build(is_self: SelfIdentity) -> dict[str, Any]:
    pairs = accounts.sessions()
    install = next((a for a, _s in pairs if a.source == "install"), None)
    if install is not None or accounts.install_signed_out():
        _settle_install(install)
    rows = owner.visible_registry(store.read_registry())["connections"]
    return {"portalBaseUrl": accounts.portal_base_url(),
            "accounts": [_account_snapshot(a, rows, is_self) for a, _s in pairs],
            "self": {"machineId": is_self.machine_id}}


def forget(account_id: str) -> None:
    with _lock:
        _listings.pop(account_id, None)
    _followers.pop(account_id)
    no_exchange.discard(account_id)
    no_scope.pop(account_id, None)
