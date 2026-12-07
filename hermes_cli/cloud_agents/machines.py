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

import contextvars
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Optional

from hermes_cli import gateway_connections as store
from hermes_cli.cloud_agents import accounts, portal, sync
from hermes_cli.cloud_agents.accounts import Account
from hermes_cli.cloud_agents.portal import CloudAgentsError, Session
from hermes_cli.cloud_agents.self_id import SelfIdentity, own_identity

STALE_AFTER_S = 60.0
SNAPSHOT_WAIT_S = 1.0
#: The longest a caller waits on a re-list it needs the answer of (one portal listing).
RELIST_WAIT_S = 20.0


@dataclass(frozen=True)
class AccountListing:
    machines: tuple[dict, ...] = ()
    org: Optional[dict] = None
    listed_at: Optional[float] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    loading: bool = False
    seq: int = 0


_listings: dict[str, AccountListing] = {}
_relisting: dict[str, threading.Thread] = {}
_lock = threading.Lock()
#: Listings are numbered as they start (one counter for every account: an install account's id
#: may change once its listing names its team); the newest number landed per account id.
_started = 0
_landed: dict[str, int] = {}
#: Accounts whose portal refused the machine-pass exchange (``exchange_unsupported``).
no_exchange: set[str] = set()
#: Accounts whose token lacks ``cloud_agents:manage`` (the portal's 403 ``insufficient_scope``; a
#: login made before the scope existed), with when the portal said so. The account shows
#: ``errorCode: cloud_scope_required`` (``canConnect``/``canCreate`` false) and re-lists on the normal
#: schedule, not on every snapshot, until a listing succeeds. The portal adds the scope only at a
#: consented sign-in, never on refresh: ``hermes auth add nous`` (or the Providers page) clears it.
no_scope: dict[str, float] = {}
SCOPE_REFUSED = "insufficient_scope"
SCOPE_REQUIRED = "cloud_scope_required"
_SCOPE_MESSAGE = "Sign in to Nous again to open machines from this account."
#: Accounts whose machine-pass exchange the portal refused for scope, by the login grant it refused
#: (:attr:`Session.grant`): a listing may still succeed with that login (it is not proof of the
#: scope), a refresh keeps the grant (its new token is refused the same), and a new sign-in is a new
#: grant, so the mark clears itself without a sign-in hook.
no_pass: dict[str, str] = {}


def note_refusal(account_id: str, exc: CloudAgentsError, session: Optional[Session] = None) -> None:
    """Remember what a portal refusal says about *account_id* (no exchange, or no Cloud scope).
    With *session* (a refused machine-pass exchange), the refused login is remembered too."""
    if exc.code == "exchange_unsupported":
        no_exchange.add(account_id)
    elif exc.code == SCOPE_REFUSED:
        no_scope[account_id] = time.time()
        if session is not None:
            no_pass[account_id] = session.grant


def pass_refused(account_id: str, session: Session) -> bool:
    """The portal refused a machine pass to this login grant (it lacks the Cloud scope)."""
    return no_pass.get(account_id) == session.grant


def listing(account_id: str) -> AccountListing:
    with _lock:
        return _listings.get(account_id, AccountListing())


def _store(account_id: str, value: AccountListing) -> None:
    with _lock:
        _listings[account_id] = value


def _next_listing() -> int:
    global _started
    with _lock:
        _started += 1
        return _started


def _land(account_id: str, seq: int) -> bool:
    """Claim *account_id* for listing *seq*: False when a listing that started later has landed."""
    with _lock:
        if _landed.get(account_id, 0) > seq:
            return False
        _landed[account_id] = seq
        return True


def _store_if_newest(account_id: str, seq: int, value: AccountListing) -> None:
    with _lock:
        if _landed.get(account_id, 0) <= seq:
            _landed[account_id] = seq
            _listings[account_id] = value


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
                   lambda: accounts.is_held(account) and _land(account.id, seq))
    if accounts.is_held(account):
        no_scope.pop(account.id, None)
        _store_if_newest(account.id, seq, AccountListing(machines=machines, org=body.get("org") or account.org,
                                                         listed_at=time.time(), seq=seq))
    return account


def relist(account: Account, session: Session, is_self: SelfIdentity) -> Account:
    """List *account*'s machines now. A failure is recorded on its listing, never raised; a listing
    that a later-started one has overtaken changes nothing."""
    seq = _next_listing()
    _store(account.id, replace(listing(account.id), loading=True))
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
            _store_if_newest(account.id, seq, replace(
                listing(account.id), loading=False, error=_SCOPE_MESSAGE if scope else str(exc),
                error_code=SCOPE_REQUIRED if scope else exc.code))
        return account
    except (store.ConnectionStoreError, store.ConnectionStoreBusy) as exc:
        _store_if_newest(account.id, seq, replace(listing(account.id), loading=False, error=str(exc), error_code=None))
        return account


def _start_relist(account: Account, session: Session, is_self: SelfIdentity) -> Optional[threading.Thread]:
    with _lock:
        running = _relisting.get(account.id)
        if running is not None and running.is_alive():
            return running
        thread = threading.Thread(target=contextvars.copy_context().run, args=(relist, account, session, is_self),
                                  name=f"cloud-relist-{account.id}", daemon=True)
        _relisting[account.id] = thread
        # Started under the lock: until start() returns the thread is not alive, and a caller that
        # saw it registered but not alive would start a second listing beside it.
        thread.start()
    return thread


def relist_now(account: Account, session: Session, is_self: SelfIdentity) -> None:
    """Re-list *account* and wait for it, joining a re-list already running for it."""
    thread = _start_relist(account, session, is_self)
    if thread is not None:
        thread.join(RELIST_WAIT_S)


def list_in_background(is_self: Optional[SelfIdentity] = None) -> None:
    """Start the install account's listing without waiting (a Nous sign-in just completed), under
    the default profile's scope, so its machines are saved with no Machines page open."""
    with accounts.default_scope():
        for account, session in accounts.sessions(fresh=True):
            _start_relist(account, session, is_self or own_identity())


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
    refused = pass_refused(account_id, session)
    if entry.error_code is None and refused:
        # Listed fine, but this login cannot open them: the card asks for a new sign-in.
        entry = replace(entry, error_code=SCOPE_REQUIRED)
    machines = [_machine(m, account_id, rows, disconnected, is_self) for m in entry.machines]
    if entry.listed_at is not None:
        machines += [_missing(r, account_id) for r in sync.missing_rows({"connections": rows}, account_id,
                                                                        (m["id"] for m in entry.machines))]
    scoped = account_id not in no_scope and not refused
    return {"account": {**account.public(), "org": entry.org or account.org, "canCreate": scoped,
                        "canConnect": scoped and account_id not in no_exchange},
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
        applied = accounts.is_held(account) and _land(owner_id, entry.seq)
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
    with _lock:
        _listings.pop(account_id, None)
        _landed.pop(account_id, None)
    no_exchange.discard(account_id)
    no_scope.pop(account_id, None)
    no_pass.pop(account_id, None)
