"""What ``model.options`` knows about subscription usage without waiting on the network.

Usage windows come from a provider API (:func:`agent.account_usage.fetch_account_usage`), so a
picker reads this cache and asks for a background refresh instead of fetching inline. Every fetch
lands here, including the one ``session.usage`` runs after each turn, so a picker is at most one
turn or one refresh interval behind.

Slots are keyed per profile home AND per account: one process may serve many profiles, and a
provider may have a pool of credentials whose usage must not contaminate each other. A fetcher
that can identify its account (a decoded Codex JWT principal) dedupes several credentials of one
account onto a single slot; fetchers that cannot get one slot per credential, never a
provider-wide singleton. The legacy provider slot (``identity_id=None``) remains the single-account
gauge: a per-turn or ``/usage`` fetch still lands there, so non-pooled chips are unchanged.
"""

from __future__ import annotations

import threading
import time
from contextvars import copy_context
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Iterable, Literal, Optional

if TYPE_CHECKING:
    from agent.account_usage import AccountUsageSnapshot

# A picker opened again within this long reuses what it has; usage windows move in minutes, not seconds.
REFRESH_AFTER_S = 120.0
# A snapshot older than this renders as state ``unknown`` instead of a confident gauge: a benched
# credential's windows stop updating, and reporting stale numbers as live would mislabel an
# account that may have recovered (or worsened) in the meantime.
SNAPSHOT_STALE_AFTER_S = 15 * 60.0
# After a failed or throttled refresh, the last good reading of the single-account slot is still
# shown as a dated reference (never as a live gauge) for at most this long after it was fetched.
LAST_KNOWN_MAX_AGE_S = 6 * 3600.0

_lock = threading.Lock()
# slot key (home, provider, identity_id, base_url) → snapshot
_snapshots: dict[tuple[str, str, str, str], AccountUsageSnapshot] = {}
# slot key → monotonic time the stored snapshot's fetch STARTED (late-fetch guard)
_started: dict[tuple[str, str, str, str], float] = {}
# slot key → monotonic time of the last refresh try (success or failure)
_last_try: dict[tuple[str, str, str, str], float] = {}
# slot key → monotonic deadline before which the provider must not be re-polled:
# a 429's ``retry-after`` outlives the normal refresh interval, and every re-poll
# inside it restarts the provider-side penalty clock (#160978).
_rate_limited_until: dict[tuple[str, str, str, str], float] = {}
_inflight: set[tuple[str, str, str, str]] = set()
# legacy slot key → monotonic start of the latest background refresh that failed (raised, or got
# no windows); cleared once a fetch that started later lands windows in that slot
_failed: dict[tuple[str, str, str, str], float] = {}
# legacy slot key → the login it was fetched under (``_login_id``): a reading never outlives a
# switch to another account
_logins: dict[tuple[str, str, str, str], Optional[str]] = {}
# Real IDs are prefixed. None is meaningful: the fetch started without a unique login.
_UNCAPTURED = ""


def _key(provider: str, identity_id: Optional[str] = None, base_url: Optional[str] = None) -> tuple[str, str, str, str]:
    from hermes_constants import hermes_home_key

    return (
        hermes_home_key(),
        str(provider or "").strip().lower(),
        str(identity_id or "").strip(),
        str(base_url or "").strip().rstrip("/"),
    )


def has_account_usage(provider: str) -> bool:
    """Whether *provider* can report usage windows at all (a built-in fetcher or a plugin hook)."""
    from agent.account_usage import _USAGE_FETCHERS
    from providers import get_provider_profile
    from providers.base import ProviderProfile

    slug = str(provider or "").strip().lower()
    if slug in _USAGE_FETCHERS:
        return True
    profile = get_provider_profile(slug) if slug else None
    return profile is not None and type(profile).fetch_account_usage is not ProviderProfile.fetch_account_usage


def _identity_id_for(provider: str, entry: Any) -> str:
    """Stable non-secret account id of one pool entry, for slot keys and wire ``accounts[].id``.

    A trusted decoded identity (Codex JWT principal) wins: several credentials of one account
    share a slot, so the account is counted once. Without one, the entry's token fingerprint
    stands in — same token ⇒ same account, and a replaced token never reuses the old quota.
    A metadata-only row (no token) falls back to the entry id: nothing better is knowable.
    """
    token = str(getattr(entry, "runtime_api_key", "") or "").strip()
    if not token:
        return f"entry:{getattr(entry, 'id', '')}"
    return _token_identity(provider, token)


def _token_identity(provider: str, token: str) -> str:
    if provider == "openai-codex":
        from agent.credential_pool import _codex_principal_identity

        principal = _codex_principal_identity(token)
        if principal:
            return f"codex:{principal[0]}:{principal[1]}"
    import hashlib

    return f"fp:{hashlib.sha256(token.encode('utf-8')).hexdigest()[:16]}"


def _login_id(provider: str) -> Optional[str]:
    """The non-secret identity of the provider's current single login (``_identity_id_for`` of
    its one pool entry), or None when it has none. Read from the auth store each time, so a login
    written by another process (``hermes auth``) is seen too."""
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import read_credential_pool

    try:
        # This runs on catalog reads too: do not seed, heal or rewrite the pool.
        entries = read_credential_pool(provider)
        if len(entries) != 1:
            return None
        return _identity_id_for(provider, PooledCredential.from_dict(provider, entries[0]))
    except Exception:  # health: allow BLE001 -- an unreadable pool binds the reading to no login
        return None


def remember_account_usage(
    provider: Optional[str], snapshot: Optional[AccountUsageSnapshot],
    *, identity_id: Optional[str] = None, base_url: Optional[str] = None,
    started_monotonic: Optional[float] = None, login_id: Optional[str] = _UNCAPTURED,
) -> None:
    """Land one fetch result.

    ``identity_id`` given (per-credential fetch): the snapshot is stored under that account's
    slot only — one pool entry's usage must never pose as the provider-wide gauge. The snapshot's
    own trusted ``identity`` (decoded from the very token it was fetched with) wins over the
    caller's id, so a replaced credential cannot repopulate its old account's slot.

    ``identity_id`` absent (per-turn / ``/usage`` fetch): stored in the provider's legacy slot —
    the single-account gauge — and additionally in the account's identity slot when the fetcher
    identified it, so a pooled picker sees per-turn data without waiting on its own refresh.

    A snapshot without windows is never stored: a failed or empty fetch must not erase a fresher
    snapshot. A fetch that STARTED before the freshest stored one cannot replace it either
    (``started_monotonic``), however late its response arrives. ``login_id`` is the login the
    fetch ran under (read now when the caller did not capture it); the legacy slot keeps it so a
    reading is only ever read back for that login.
    """
    if not provider or snapshot is None or not snapshot.available or not snapshot.windows:
        return
    started = time.monotonic() if started_monotonic is None else started_monotonic
    if identity_id is None and login_id == _UNCAPTURED:
        login_id = _login_id(provider)
    with _lock:
        targets = []
        snapshot_identity = getattr(snapshot, "identity", None)
        if identity_id is None:
            targets.append(_key(provider, None, base_url))
            if snapshot_identity:
                targets.append(_key(provider, snapshot_identity, None))
        else:
            targets.append(_key(provider, snapshot_identity or identity_id, None))
        for key in targets:
            if key in _started and _started[key] > started:
                continue  # a fresher fetch already landed; this late result must not replace it
            _snapshots[key] = snapshot
            _started[key] = started
            if key[2] == "":
                _logins[key] = login_id
            if _failed.get(key, float("inf")) <= started:
                del _failed[key]


def cached_account_usage(
    provider: str, *, identity_id: Optional[str] = None, base_url: Optional[str] = None,
) -> Optional[AccountUsageSnapshot]:
    """The slot's snapshot. The single-account (legacy) slot answers only while the login it was
    fetched under is still the provider's login: another account signing in drops the old reading
    at once instead of letting it pose as the new account's until a fetch lands."""
    key = _key(provider, identity_id, base_url)
    with _lock:
        if identity_id is not None and key in _failed:
            # Pool rows have no dated-reading slot. Never advertise a throttled reading as live.
            return None
        if key not in _snapshots or identity_id is not None:
            return _snapshots.get(key)
        fetched_under = _logins.get(key)
    current = _login_id(provider)
    with _lock:
        if _logins.get(key) == current:
            return _snapshots.get(key)
        if _logins.get(key) == fetched_under:
            for table in (_snapshots, _started, _failed, _logins):
                table.pop(key, None)
    return None


@dataclass(frozen=True)
class LastKnownUsage:
    """The single-account slot's last good reading after its latest refresh failed: a dated
    reference for display only (inventory never routes on usage)."""

    snapshot: AccountUsageSnapshot
    reason: Literal["throttled", "failed"]
    # Wall clock of the next background refresh the cache will allow (rate-limit deadline included).
    retry_at: datetime


def last_known_account_usage(provider: str, snapshot: Optional[AccountUsageSnapshot]) -> Optional[LastKnownUsage]:
    """*snapshot* (the slot's current-login reading) as a last-known reference when a refresh
    that started after it failed, and it is no older than ``LAST_KNOWN_MAX_AGE_S``; else None."""
    if snapshot is None:
        return None
    key = _key(provider)
    with _lock:
        failed = _failed.get(key)
        if failed is None or failed <= _started.get(key, float("-inf")):
            return None
        claim = _key(provider, _logins.get(key))
        limited_until = _rate_limited_until.get(claim, float("-inf"))
        retry_mono = max(_last_try.get(claim, float("-inf")) + REFRESH_AFTER_S, limited_until)
    try:
        age = time.time() - snapshot.fetched_at.timestamp()
    except (AttributeError, TypeError, ValueError, OSError, OverflowError):
        return None
    if age < 0 or age > LAST_KNOWN_MAX_AGE_S:
        return None
    retry_at = datetime.now(UTC) + timedelta(seconds=max(0.0, retry_mono - time.monotonic()))
    return LastKnownUsage(snapshot, "throttled" if limited_until >= failed else "failed", retry_at)


def account_usage_refresh_failed(provider: str) -> bool:
    """Whether *provider*'s latest background refresh failed after the cached snapshot's fetch
    started, within the staleness bound: a persistent display then says unavailable instead of
    showing older numbers. The cached snapshot itself is left untouched."""
    key = _key(provider)
    with _lock:
        failed = _failed.get(key)
        return (failed is not None and time.monotonic() - failed <= SNAPSHOT_STALE_AFTER_S
                and failed > _started.get(key, float("-inf")))


def snapshot_is_stale(snapshot: Optional[AccountUsageSnapshot]) -> bool:
    """True when the snapshot is too old to render as a live gauge (the picker shows state
    ``unknown`` instead of trusting its percentages)."""
    from agent.account_usage import AccountUsageSnapshot as _Snapshot

    if not isinstance(snapshot, _Snapshot):
        return True
    try:
        age = time.time() - snapshot.fetched_at.timestamp()
    except (AttributeError, TypeError, ValueError, OSError, OverflowError):
        return True
    return age < 0 or age > SNAPSHOT_STALE_AFTER_S


def _claim_refresh(key: tuple[str, str, str, str], now: float) -> bool:
    """Take the refresh right for *key* unless one is inflight or tried too recently.

    A failed or empty fetch still counts as a try, so a dead credential (or a provider with no
    usage API) isn't re-asked on every picker open. A recorded rate-limit deadline outlives
    the normal interval: re-polling inside it would restart the provider's penalty clock.
    """
    with _lock:
        if key in _inflight or now - _last_try.get(key, float("-inf")) < REFRESH_AFTER_S:
            return False
        if now < _rate_limited_until.get(key, float("-inf")):
            return False
        _inflight.add(key)
        _last_try[key] = now
        return True


def note_rate_limited(provider: str, retry_after_s: float, *, identity_id: Optional[str] = None,
                      started_monotonic: Optional[float] = None) -> None:
    """Record that *provider* answered 429: do not re-poll the slot before ``retry_after_s``.

    The deadline is keyed exactly like ``_claim_refresh``'s keys (no base URL), so the next
    background claim sees it. With an ``identity_id`` (per-credential refresh) it lands on that
    account's slot and on the provider-wide legacy slot, since both paths poll the same endpoint.
    """
    now = time.monotonic()
    deadline = now + max(0.0, float(retry_after_s))
    started = now if started_monotonic is None else started_monotonic
    legacy, account = _key(provider), _key(provider, identity_id)
    with _lock:
        for key in {legacy, account}:
            _rate_limited_until[key] = max(_rate_limited_until.get(key, 0.0), deadline)
        # Direct /usage and per-turn reads can fail outside _refresh_legacy. A sibling's
        # failure must never make the current login's good reading look stale.
        if _logins.get(legacy) == identity_id:
            _failed[legacy] = max(_failed.get(legacy, 0.0), started)
        if identity_id is not None and started > _started.get(account, 0.0):
            _failed[account] = max(_failed.get(account, 0.0), started)


def _release_refresh(key: tuple[str, str, str, str]) -> None:
    with _lock:
        _inflight.discard(key)


def refresh_account_usage_async(providers: Iterable[str]) -> list[threading.Thread]:
    """Background-refresh the provider-wide (legacy) slot for each provider not tried within
    ``REFRESH_AFTER_S``. Returns the started threads (daemon; callers never join them)."""
    started: list[threading.Thread] = []
    now = time.monotonic()
    for provider in dict.fromkeys(providers):
        # Share the account's claim across pool expansion and contraction. An unrelated
        # login must not inherit either the last attempt or the other login's Retry-After.
        key = _key(provider, _login_id(provider))
        if not _claim_refresh(key, now):
            continue
        thread = threading.Thread(
            target=copy_context().run, args=(_refresh_legacy, provider, key),
            name="hermes-account-usage-refresh", daemon=True)
        thread.start()
        started.append(thread)
    return started


def _refresh_legacy(provider: str, key: tuple[str, str, str, str]) -> None:
    from agent.account_usage import fetch_account_usage

    started, ok = time.monotonic(), False
    try:
        snapshot = fetch_account_usage(provider)  # remembers its own result
        ok = snapshot is not None and snapshot.available and bool(snapshot.windows)
    finally:
        legacy = _key(provider)
        with _lock:
            if not ok and (_logins.get(legacy) or "") == key[2]:
                _failed[legacy] = max(_failed.get(legacy, 0.0), started)
            _inflight.discard(key)


def refresh_account_usage_entries_async(requests: Iterable[dict]) -> list[threading.Thread]:
    """Background-refresh per-credential usage slots. *requests* entries are
    ``{"provider", "identity_id", "base_url", "api_key"}`` — the live credentials to read.

    One worker thread fetches all due entries serially (no thread storm for a 10-credential
    pool), read-only: a 401 or any other failure is reported, never repaired by rotating or
    refreshing the credential. Throttled per account slot, failures included."""
    due: list[dict] = []
    now = time.monotonic()
    for request in requests:
        provider = str(request.get("provider") or "").strip().lower()
        identity_id = str(request.get("identity_id") or "").strip()
        if not provider or not identity_id or not str(request.get("api_key") or "").strip():
            continue
        if not _claim_refresh(_key(provider, identity_id), now):
            continue
        due.append(request)
    if not due:
        return []
    thread = threading.Thread(
        target=copy_context().run, args=(_refresh_entries, list(due)),
        name="hermes-account-usage-refresh", daemon=True)
    thread.start()
    return [thread]


def _refresh_entries(requests: list[dict]) -> None:
    from agent.account_usage import fetch_account_usage

    try:
        for request in requests:
            fetch_account_usage(
                request["provider"], base_url=request.get("base_url"), api_key=request.get("api_key"),
                read_only=True, identity_id=request["identity_id"],
            )
    finally:
        # All accounts were claimed before starting this worker, including any not reached.
        for request in requests:
            _release_refresh(_key(request["provider"], request["identity_id"]))
