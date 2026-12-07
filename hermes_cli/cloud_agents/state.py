"""Single in-process state owner for Hermes Cloud accounts, listings, refusals and machine passes.

Every Cloud account's cached listing, listing sequence, portal access state, cached machine passes,
and in-flight re-list future live inside one :class:`CloudAccountStore` behind one lock. Splitting
those across module globals allowed contradictory states (a cleared ``no_scope`` alongside a held
``no_pass``, a pass cache that ignored refusals, or a sign-out that left passes behind).
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from hermes_cli.cloud_agents.portal import CloudAgentsError, Session

SCOPE_REFUSED = "insufficient_scope"
SCOPE_REQUIRED = "cloud_scope_required"
EXCHANGE_UNSUPPORTED = "exchange_unsupported"
SCOPE_MESSAGE = "Sign in to Nous again to open machines from this account."
#: Refusal codes that ask the user to sign in to Nous again (shared by the Webapp relay target).
SIGN_IN_REFUSAL_CODES = frozenset({
    SCOPE_REFUSED,
    SCOPE_REQUIRED,
    "portal_signin_required",
    "org_selection_required",
})


@dataclass(frozen=True)
class AccountListing:
    machines: tuple[dict, ...] = ()
    org: Optional[dict] = None
    listed_at: Optional[float] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    loading: bool = False
    seq: int = 0


@dataclass(frozen=True)
class MachinePass:
    token: str
    expires_at: float
    scope: str = ""


@dataclass(frozen=True)
class AccessReady:
    """Portal has not refused Cloud scope or machine-pass exchange for this account."""


@dataclass(frozen=True)
class ListingScopeRefused:
    """``GET /api/agents`` returned 403 ``insufficient_scope`` at *refused_at*."""

    refused_at: float


@dataclass(frozen=True)
class PassScopeRefused:
    """``POST /api/oauth/token`` refused *grant* with 403 ``insufficient_scope``."""

    grant: str
    refused_at: float


@dataclass(frozen=True)
class ExchangeUnsupported:
    """Portal answered ``unauthorized_client`` (409 ``exchange_unsupported``)."""


AccessState = AccessReady | ListingScopeRefused | PassScopeRefused | ExchangeUnsupported


@dataclass
class _AccountRecord:
    listing: AccountListing = field(default_factory=AccountListing)
    landed_seq: int = 0
    access: AccessState = field(default_factory=AccessReady)
    passes: dict[str, MachinePass] = field(default_factory=dict)
    relist_future: Optional[Future[Any]] = None


class CloudAccountStore:
    """Thread-safe owner of per-account Hermes Cloud listings, access verdicts and machine passes."""

    def __init__(self, *, max_relist_workers: int = 4) -> None:
        self._lock = threading.Lock()
        self._accounts: dict[str, _AccountRecord] = {}
        self._mint_locks: dict[tuple[str, str], threading.Lock] = {}
        self._seq = 0
        self._executor = ThreadPoolExecutor(max_workers=max_relist_workers, thread_name_prefix="cloud-relist")

    def _entry(self, account_id: str) -> _AccountRecord:
        record = self._accounts.get(account_id)
        if record is None:
            record = _AccountRecord()
            self._accounts[account_id] = record
        return record

    def listing(self, account_id: str) -> AccountListing:
        with self._lock:
            record = self._accounts.get(account_id)
            return record.listing if record is not None else AccountListing()

    def set_listing(self, account_id: str, value: AccountListing) -> None:
        with self._lock:
            self._entry(account_id).listing = value

    def next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def claim_seq(self, account_id: str, seq: int) -> bool:
        """Claim *account_id* for listing *seq*; False once a newer-started listing has landed."""
        with self._lock:
            record = self._entry(account_id)
            if record.landed_seq > seq:
                return False
            record.landed_seq = seq
            return True

    def store_listing_if_newest(
        self,
        account_id: str,
        seq: int,
        value: AccountListing,
        *,
        clear_listing_scope_refusal: bool = False,
    ) -> bool:
        with self._lock:
            record = self._entry(account_id)
            if record.landed_seq > seq:
                return False
            record.landed_seq = seq
            record.listing = value
            if clear_listing_scope_refusal and isinstance(record.access, ListingScopeRefused):
                record.access = AccessReady()
            return True

    def note_refusal(
        self,
        account_id: str,
        exc: CloudAgentsError,
        session: Optional[Session] = None,
        *,
        now: Optional[float] = None,
    ) -> None:
        """Record a portal refusal on *account_id*; a refused pass also evicts held passes."""
        ts = time.time() if now is None else now
        with self._lock:
            record = self._entry(account_id)
            if exc.code == EXCHANGE_UNSUPPORTED:
                record.access = ExchangeUnsupported()
            elif exc.code == SCOPE_REFUSED:
                if session is not None:
                    record.access = PassScopeRefused(grant=session.grant, refused_at=ts)
                    record.passes.clear()
                elif isinstance(record.access, PassScopeRefused):
                    record.access = PassScopeRefused(grant=record.access.grant, refused_at=ts)
                else:
                    record.access = ListingScopeRefused(refused_at=ts)

    def access(self, account_id: str) -> AccessState:
        with self._lock:
            record = self._accounts.get(account_id)
            return record.access if record is not None else AccessReady()

    def pass_refused(self, account_id: str, session: Session) -> bool:
        """True when the portal refused a machine pass for *session.grant*."""
        acc = self.access(account_id)
        return isinstance(acc, PassScopeRefused) and acc.grant == session.grant

    def capabilities(self, account_id: str, session: Session) -> tuple[bool, bool, bool]:
        """``(can_create, can_connect, pass_refused)`` for *account_id* under *session*."""
        acc = self.access(account_id)
        if isinstance(acc, ListingScopeRefused):
            return False, False, False
        if isinstance(acc, PassScopeRefused):
            refused = acc.grant == session.grant
            return (not refused), (not refused), refused
        if isinstance(acc, ExchangeUnsupported):
            return True, False, False
        return True, True, False

    def is_stale(self, account_id: str, now: float, stale_after_s: float) -> bool:
        with self._lock:
            record = self._accounts.get(account_id)
            if record is None:
                return True
            acc = record.access
            if isinstance(acc, (ListingScopeRefused, PassScopeRefused)) and now - acc.refused_at <= stale_after_s:
                return False
            listed = record.listing.listed_at
            return listed is None or now - listed > stale_after_s

    def mint_lock(self, account_id: str, machine_id: str) -> threading.Lock:
        with self._lock:
            return self._mint_locks.setdefault((account_id, machine_id), threading.Lock())

    def get_pass(self, account_id: str, machine_id: str) -> Optional[MachinePass]:
        with self._lock:
            record = self._accounts.get(account_id)
            return record.passes.get(machine_id) if record is not None else None

    def store_pass(self, account_id: str, machine_id: str, machine_pass: MachinePass) -> None:
        with self._lock:
            record = self._entry(account_id)
            record.passes[machine_id] = machine_pass
            if isinstance(record.access, (ListingScopeRefused, PassScopeRefused)):
                record.access = AccessReady()

    def forget_machine(self, account_id: str, machine_id: str) -> None:
        with self._lock:
            record = self._accounts.get(account_id)
            if record is not None:
                record.passes.pop(machine_id, None)

    def forget_account(self, account_id: str) -> None:
        """Drop every cached listing, refusal, sequence and machine pass for *account_id*."""
        with self._lock:
            self._accounts.pop(account_id, None)
            for key in [k for k in self._mint_locks if k[0] == account_id]:
                self._mint_locks.pop(key, None)

    def submit_relist(self, account_id: str, fn: Callable[[], Any]) -> Future[Any]:
        """Single-flight background re-list for *account_id* with the caller's ContextVars copied."""
        ctx = contextvars.copy_context()
        with self._lock:
            record = self._entry(account_id)
            running = record.relist_future
            if running is not None and not running.done():
                return running
            future = self._executor.submit(ctx.run, fn)
            record.relist_future = future
            return future

    def wait_relists(self, timeout: float = 10.0) -> None:
        with self._lock:
            futures = [r.relist_future for r in self._accounts.values() if r.relist_future is not None]
        if futures:
            concurrent.futures.wait(futures, timeout=timeout)

    def clear_listings(self) -> None:
        """Drop cached listings and sequences while keeping account records intact."""
        with self._lock:
            for record in self._accounts.values():
                record.listing = AccountListing()
                record.landed_seq = 0

    def reset(self) -> None:
        """Reset all in-process Cloud account state (for isolated test runs)."""
        with self._lock:
            self._accounts.clear()
            self._mint_locks.clear()
            self._seq = 0


store = CloudAccountStore()


def reset() -> None:
    """Reset the process-wide Cloud account store and install-account caches."""
    from hermes_cli.cloud_agents import accounts

    store.reset()
    accounts.reset()
