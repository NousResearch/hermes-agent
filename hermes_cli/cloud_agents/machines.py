"""The install account's machine listing, the Machines snapshot, and the re-list that feeds the sync.

Listings are cached in this process by account id. ``GET /api/cloud/machines`` reads the cache and
starts a background re-list when the account was listed more than 60 s ago (waiting at most 1 s for
it); ``POST /api/cloud/machines/refresh`` re-lists before answering, through the same single-flight
re-list (concurrent refreshes of one account share one portal listing). A Nous sign-in completed on this gateway lists
on its own (:func:`list_in_background`), so its machines appear without the Machines page open. Every successful listing runs
:func:`hermes_cli.cloud_agents.sync.reconcile`; a failed one keeps the last good machines and changes
no row. The re-list thread runs with the caller's context copied (profile scope bound): it reads
only the install bearer it was handed and the root connections store.

Every caller (snapshot, refresh, start, the relay) lists through :func:`relist`, and listings are
ordered by when they STARTED: a listing lands (rows, cached machines, error) only while no listing
that started after it has landed for the account, checked under the registry lock its rows are
written under. An older listing that finishes last changes nothing.

An install account that disappears (``accounts.settle_install``: the profile signed out, or its login
is now another person or team) is detached (``sync.detach_account``): its auto rows go and rows it
adopted lose the ids, so the next account that lists the same machine adopts them again. Every read
of the snapshot and every install listing settles it.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from dataclasses import replace
from typing import Any, Optional

from agent.memory_provider import spawn_context_thread
from hermes_cli import gateway_connections as store
from hermes_cli.cloud_agents import accounts, portal, state, sync
from hermes_cli.cloud_agents.accounts import Account
from hermes_cli.cloud_agents.portal import CloudAgentsError, Session
from hermes_cli.cloud_agents.self_id import SelfIdentity, own_identity
from hermes_cli.cloud_agents.state import AccountListing, SCOPE_MESSAGE, SCOPE_REFUSED, SCOPE_REQUIRED

logger = logging.getLogger(__name__)

STALE_AFTER_S = 60.0
SNAPSHOT_WAIT_S = 1.0
#: The longest a caller waits on a re-list it needs the answer of (one portal listing).
RELIST_WAIT_S = 20.0
_SCOPE_MESSAGE = SCOPE_MESSAGE
#: The first-read discovery running for the saved-connections store (one at a time; a concurrent
#: read joins it instead of starting a second login resolution).
_discovery_lock = threading.Lock()
_discovery: Optional[threading.Thread] = None


def note_refusal(account_id: str, exc: CloudAgentsError, session: Optional[Session] = None) -> None:
    """Remember what a portal refusal says about *account_id* (no exchange, or no Cloud scope).
    With *session* (a refused machine-pass exchange), the refused login is remembered too."""
    state.store.note_refusal(account_id, exc, session)


def pass_refused(account_id: str, session: Session) -> bool:
    """The portal refused a machine pass to this login grant (it lacks the Cloud scope)."""
    return state.store.pass_refused(account_id, session)


def listing(account_id: str) -> AccountListing:
    return state.store.listing(account_id)


def _rekeyed(account: Account, org: Optional[dict]) -> Account:
    """The install account once its listing names its team (its token may carry no org claim)."""
    if not org:
        return account
    accounts.remember_install_org(account.user_id, org)
    return replace(account, id=accounts.account_key(account.user_id, org["id"]), org=org)


def _settle_install(install: Optional[Account]) -> None:
    gone = accounts.settle_install(install)
    if gone is not None:
        sync.detach_account(gone)
        forget(gone)


def ingest(account: Account, body: dict[str, Any], is_self: SelfIdentity, seq: int) -> Account:
    """Record successful ``discover`` answer *seq* and sync its machines; the (re-keyed) account."""
    account = _rekeyed(account, body.get("org"))
    _settle_install(account)  # the account this login replaces lets go of its rows first
    machines = tuple(body.get("agents") or ())
    team = ((body.get("org") or account.org or {}).get("name")) or ""
    # Signed out while this listing was in flight, or a newer listing landed first: its answer
    # saves no row and no listing.
    sync.reconcile(sync.Listing(account.id, team, machines), is_self.matches,
                   lambda: accounts.is_held(account) and state.store.claim_seq(account.id, seq), complete=True)
    if accounts.is_held(account):
        state.store.store_listing_if_newest(
            account.id,
            seq,
            AccountListing(machines=machines, org=body.get("org") or account.org, listed_at=time.time(), seq=seq),
            clear_listing_scope_refusal=True,
        )
    return account


def relist(account: Account, session: Session, is_self: SelfIdentity) -> Account:
    """List *account*'s machines now. A failure is recorded on its listing, never raised; a listing
    that a later-started one has overtaken changes nothing."""
    seq = state.store.next_seq()
    state.store.set_listing(account.id, replace(listing(account.id), loading=True))
    try:
        body = portal.discover(session)
        if body.get("needsOrgSelection"):
            raise CloudAgentsError("This sign-in is not pinned to one team. Sign in again.", 409,
                                   "org_selection_required")
        return ingest(account, body, is_self, seq)
    except CloudAgentsError as exc:
        note_refusal(account.id, exc)
        scope = exc.code == SCOPE_REFUSED
        if accounts.is_held(account):
            state.store.store_listing_if_newest(account.id, seq, replace(
                listing(account.id), loading=False, error=_SCOPE_MESSAGE if scope else str(exc),
                error_code=SCOPE_REQUIRED if scope else exc.code))
        return account
    except (store.ConnectionStoreError, store.ConnectionStoreBusy) as exc:
        state.store.store_listing_if_newest(
            account.id, seq, replace(listing(account.id), loading=False, error=str(exc), error_code=None)
        )
        return account


def _start_relist(account: Account, session: Session, is_self: SelfIdentity) -> concurrent.futures.Future[Any]:
    return state.store.submit_relist(account.id, lambda: relist(account, session, is_self))


def relist_now(account: Account, session: Session, is_self: SelfIdentity) -> None:
    """Re-list *account* and wait for it, joining a re-list already running for it."""
    future = _start_relist(account, session, is_self)
    concurrent.futures.wait([future], timeout=RELIST_WAIT_S)


def start_discovery(name: str) -> None:
    """Boot, sign-in and pool claim must not wait for a login refresh or depend on Portal."""
    def discover() -> None:
        try:
            list_in_background()
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("Hermes Cloud machines were not listed (%s)", type(exc).__name__)

    try:
        spawn_context_thread(discover, name=name).start()
    except RuntimeError:
        logger.warning("Could not start Cloud machine discovery")


def list_in_background(is_self: Optional[SelfIdentity] = None) -> None:
    """Resolve the install login under the default profile and queue its listing.

    Resolving the login can block on a refresh. Use start_discovery on a request or event loop.
    """
    with accounts.default_scope():
        # Resolving a fresh token takes the auth store lock, even on a read-only install.
        if accounts.install_signed_out():
            return
        for account, session in accounts.sessions(fresh=True):
            _start_relist(account, session, is_self or own_identity())


def list_if_stale(app_state: Any = None) -> None:
    """Reconcile the Cloud machines into the saved-connections store on a first or stale read.

    The Webapp's ``GET /api/gateway-connections`` calls this, so a host the user lands on lists
    the install's machines without Settings ▸ Machines ever being open and converges to the same
    rows every other host has. Signed out (or in a test with no Nous login) it makes no portal
    call and lets go of stale rows. Listings are single-flight per account; only a never-listed
    account waits for its answer (:data:`SNAPSHOT_WAIT_S`) — a stale one refreshes in the
    background. *app_state* is the serving app's state (its public URL is part of self identity).

    The whole discovery — the login refresh that resolves the bearer included — runs behind one
    :data:`SNAPSHOT_WAIT_S` deadline: an expired token's refresh can take the auth request's full
    timeout, and that must not hold the saved connections already on disk.
    """
    # A Webapp read can be the first caller: sign-out detaches at once, since it makes no portal
    # call, and the rest of the discovery runs behind the deadline below.
    global _discovery
    with accounts.default_scope():
        if accounts.install_signed_out():
            _settle_install(None)  # sign-out detaches stale rows and restores "This device"
            return
    with _discovery_lock:
        worker = _discovery
        if worker is None or not worker.is_alive():
            worker = spawn_context_thread(lambda: _reconcile(app_state), name="cloud-machines-first-read")
            _discovery = worker
            worker.start()
    worker.join(SNAPSHOT_WAIT_S)  # past the deadline the discovery finishes in the background


def _reconcile(app_state: Any) -> None:
    """One read's discovery off the request thread: a failure is logged, never raised."""
    try:
        _discover(app_state)
    except Exception:  # a Cloud refresh never breaks the saved connections it feeds
        logger.warning("Hermes Cloud machines were not reconciled for the connections read",
                       exc_info=True)


def _discover(app_state: Any) -> None:
    """Resolve the install login, then start (waiting at most :data:`SNAPSHOT_WAIT_S` for a
    never-listed account) the re-list that feeds the store."""
    with accounts.default_scope():
        if accounts.install_signed_out():
            _settle_install(None)  # signed out while this discovery waited to run
            return
        pending: list[tuple[Account, Session, bool]] = []
        for account, session in accounts.sessions():
            if not state.store.is_stale(account.id, time.time(), STALE_AFTER_S):
                _settle_install(account)
                continue
            pending.append((account, session, listing(account.id).listed_at is None))
        if not pending:
            return
        identity = own_identity(app_state)  # under the default scope: the default profile's URLs
        futures = [(_start_relist(account, session, identity), never_listed)
                   for account, session, never_listed in pending]
        first = [future for future, never_listed in futures if never_listed]
        if first:
            concurrent.futures.wait(first, timeout=SNAPSHOT_WAIT_S)


def snapshot(is_self: SelfIdentity) -> dict[str, Any]:
    """Cached listings; stale ones re-list in the background (this waits for them at most 1 s)."""
    pairs = accounts.sessions()
    now = time.time()
    futures = [_start_relist(a, s, is_self) for a, s in pairs if state.store.is_stale(a.id, now, STALE_AFTER_S)]
    if futures:
        concurrent.futures.wait(futures, timeout=SNAPSHOT_WAIT_S)
    return build(is_self)


def refresh(account_id: Optional[str], is_self: SelfIdentity) -> dict[str, Any]:
    """Re-list (single-flight: joins a re-list already running for the account), then the snapshot."""
    for account, session in accounts.sessions():
        if account_id in (None, "", account.id):
            relist_now(account, session, is_self)
    return build(is_self)


def _connection_id(rows: list[dict], account_id: str, machine: dict) -> Optional[str]:
    url = sync.url_key(machine.get("dashboardUrl"))
    own = next((c for c in rows if c.get("cloudAccountId") == account_id and c.get("cloudMachineId") == machine["id"]),
               None) or next((c for c in rows if url and sync.url_key(c.get("url")) == url), None)
    return own["id"] if own else None


def _machine(machine: dict, account_id: str, rows: list[dict], disconnected: set[tuple[str, str]],
             is_self: SelfIdentity) -> dict[str, Any]:
    mine = is_self.matches(machine)
    conn_id = None if mine else _connection_id(rows, account_id, machine)
    return {**machine, "accountId": account_id, "connectionId": conn_id,
            "missing": False, "self": mine,
            "disconnected": (not mine) and conn_id is None and (account_id, machine["id"]) in disconnected,
            "asleep": machine.get("isSleeping") is True or machine.get("status") != "RUNNING"}


def _missing(row: dict, account_id: str) -> dict[str, Any]:
    return {"id": row["cloudMachineId"], "name": row.get("name") or row["label"], "status": "UNKNOWN",
            "dashboardUrl": row.get("url"), "dashboardGatewayState": "unknown", "isSleeping": None,
            "health": "UNKNOWN", "accountId": account_id, "connectionId": row["id"], "missing": True,
            "self": False, "disconnected": False, "asleep": True}


def _state(entry: AccountListing) -> str:
    if entry.loading:
        return "loading"
    if entry.error:
        return "error"
    return "ready" if entry.listed_at is not None else "idle"


def _account_snapshot(account: Account, session: Session, rows: list[dict],
                      disconnected: set[tuple[str, str]], is_self: SelfIdentity) -> dict[str, Any]:
    account_id = accounts.listed_id(account)
    entry = listing(account_id)
    can_create, can_connect, refused = state.store.capabilities(account_id, session)
    if entry.error_code is None and refused:
        # Listed fine, but this login cannot open them: the card asks for a new sign-in.
        entry = replace(entry, error_code=SCOPE_REQUIRED)
    machines = [_machine(m, account_id, rows, disconnected, is_self) for m in entry.machines]
    if entry.listed_at is not None:
        machines += [_missing(r, account_id) for r in sync.missing_rows({"connections": rows}, account_id,
                                                                        (m["id"] for m in entry.machines))]
    return {"account": {**account.public(), "org": entry.org or account.org, "canCreate": can_create,
                        "canConnect": can_connect},
            "machines": machines, "state": _state(entry), "error": entry.error, "errorCode": entry.error_code,
            "listedAt": int(entry.listed_at * 1000) if entry.listed_at else None}


def build(is_self: SelfIdentity) -> dict[str, Any]:
    pairs = accounts.sessions()
    install = pairs[0][0] if pairs else None
    if install is not None or accounts.install_signed_out():
        _settle_install(install)
    reg = store.read_registry()
    rows = reg["connections"]
    disconnected = sync.disconnected_links(reg)
    return {"portalBaseUrl": accounts.portal_base_url(),
            "accounts": [_account_snapshot(a, s, rows, disconnected, is_self) for a, s in pairs],
            "canDisconnect": True,
            "self": {"machineId": is_self.machine_id}}


def _apply_reconnect(account: Account, owner_id: str, entry: AccountListing, target: dict,
                     machine_id: str, is_self: SelfIdentity) -> bool:
    team = ((entry.org or account.org or {}).get("name")) or ""
    applied = False

    def _still_fresh() -> bool:
        nonlocal applied
        applied = accounts.is_held(account) and state.store.claim_seq(owner_id, entry.seq)
        return applied

    sync.reconcile(
        sync.Listing(owner_id, team, (target,)),
        is_self.matches,
        _still_fresh,
        unblock=((account.id, owner_id), machine_id),
    )
    return applied


def _require_connectable_target(entry: AccountListing, machine_id: str, is_self: SelfIdentity) -> dict:
    if entry.error:
        raise CloudAgentsError(entry.error, 502, entry.error_code or "portal_error")
    target = next((m for m in entry.machines if m.get("id") == machine_id), None)
    if target is None:
        raise CloudAgentsError("That machine is no longer in this team.", 404, "agent_not_found")
    if is_self.matches(target) or not sync.connectable(target):
        raise CloudAgentsError("This machine is not ready to connect yet.", 409, "not_connectable")
    return target


def reconnect(account: Account, session: Session, machine_id: str, is_self: SelfIdentity) -> dict[str, Any]:
    """Clear disconnect suppression and re-save *machine_id* atomically; never wakes an asleep machine."""
    owner_id = accounts.listed_id(account)
    entry = listing(owner_id)
    target = next((m for m in entry.machines if m.get("id") == machine_id), None)
    if entry.listed_at is None or entry.error or target is None or not sync.connectable(target):
        relist_now(account, session, is_self)
        owner_id = accounts.listed_id(account)
        entry = listing(owner_id)
    target = _require_connectable_target(entry, machine_id, is_self)

    if not _apply_reconnect(account, owner_id, entry, target, machine_id, is_self):
        # A newer listing overtook entry.seq before we took the registry lock; retry once with the fresh cache.
        owner_id = accounts.listed_id(account)
        entry = listing(owner_id)
        if entry.listed_at is None or entry.error:
            relist_now(account, session, is_self)
            owner_id = accounts.listed_id(account)
            entry = listing(owner_id)
        target = _require_connectable_target(entry, machine_id, is_self)
        if not _apply_reconnect(account, owner_id, entry, target, machine_id, is_self):
            if not accounts.is_held(account):
                raise CloudAgentsError("Sign in to Nous Portal first.", 409, "portal_signin_required")
            raise CloudAgentsError("Your machine list just updated — try reconnecting again.", 409, "busy")

    return build(is_self)


def forget(account_id: str) -> None:
    state.store.forget_account(account_id)
