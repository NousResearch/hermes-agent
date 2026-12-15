"""What ``model.options`` knows about subscription usage without waiting on the network.

Usage windows come from a provider API (:func:`agent.account_usage.fetch_account_usage`), so a
picker reads this cache and asks for a background refresh instead of fetching inline. Every fetch
lands here, including the one ``session.usage`` runs after each turn, so a picker is at most one
turn or one refresh interval behind.

Slots are keyed per profile home AND per account: one process may serve many profiles, and a
provider may have a pool of credentials whose usage must not contaminate each other. A fetcher
that can identify its account (a decoded Codex JWT principal) dedupes several credentials of one
account onto a single slot; fetchers that cannot get one slot per credential, never a
provider-wide singleton. Single and pooled reads of a known login use the SAME account slot:
changing the pool size must not resurrect a previous reading. The provider slot remains for
providers without a discoverable credential (e.g. a self-managed plugin).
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
# slot key → monotonic start of the latest background refresh that failed (raised, or got
# no windows); cleared once a fetch that started later lands windows in that slot
_failed: dict[tuple[str, str, str, str], float] = {}
# The resolver positively found conflicting or unreadable sources, not an anonymous provider.
_AMBIGUOUS = "ambiguous"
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


def _anthropic_saved_login(entry: Any) -> Optional[str]:
    """Project the pool's singleton sources onto a private list, never load or persist a pool."""
    from agent.anthropic_credentials import _anthropic_pool_token_from_entries, read_hermes_oauth_credentials
    from agent.credential_pool import _Seeder, _prune_stale_seeded_entries, _seed_anthropic_singletons
    from agent.credential_pool_selection import borrowed_pool_root, eligible_pool_entries

    owned = (read_hermes_oauth_credentials() or {}).get("accessToken")
    if not entry or entry.source == "claude_code":
        return _token_identity("anthropic", owned) if owned else None
    if owned and entry.source != "hermes_pkce" and entry.runtime_api_key.strip() != owned:
        return _AMBIGUOUS
    # A second seeded login affects the sole-credential TTL even when skipped by the
    # OAuth picker. Use the runtime seeder's rotation and suppression rules, in memory only.
    rows = [entry]
    seed = _Seeder("anthropic", rows)
    _seed_anthropic_singletons(seed)
    if borrowed_pool_root("anthropic") is None:
        _prune_stale_seeded_entries(rows, seed.active_sources, prune_env_sources=False)
    selected = _anthropic_pool_token_from_entries(eligible_pool_entries(rows), skip_borrowed=True)
    return _token_identity("anthropic", selected) if selected else None


def _anthropic_login(entry: Any) -> Optional[str]:
    """Mirror resolve_anthropic_token precedence without loading a pool or refreshing a grant."""
    from agent.anthropic_credentials import (
        _first_env, _is_oauth_token, is_claude_code_token_valid, read_claude_code_credentials,
        claude_code_credentials_path, is_rotation_consumed_uncommitted,
    )

    setup = _first_env("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")
    if not setup:
        token = _first_env("ANTHROPIC_API_KEY")
        if token:
            return _token_identity("anthropic", token)
        saved = _anthropic_saved_login(entry)
        if saved:
            return saved
    # A refreshable Claude Code login takes precedence over a static setup token.
    # Never attempt the refresh here: we cannot predict its resulting credential.
    creds = read_claude_code_credentials() if not setup or _is_oauth_token(setup) else None
    if creds and (not setup or creds.get("refreshToken")):
        if (not is_claude_code_token_valid(creds) or not creds.get("accessToken")
                or is_rotation_consumed_uncommitted(creds["accessToken"], source_path=claude_code_credentials_path())):
            return _AMBIGUOUS
        return _token_identity("anthropic", creds["accessToken"])
    if setup:
        return _token_identity("anthropic", setup)
    # A saved but unusable login is not an anonymous provider. Never reuse a legacy slot.
    return _AMBIGUOUS if entry else None


def _login_id(provider: str) -> Optional[str]:
    """Non-secret single-login identity, re-read after env reloads and external sign-ins.

    Inspect persisted entries and profile-scoped secrets only. A runtime resolver could seed,
    rotate or heal a pool as a side effect of opening the picker.
    """
    from agent.credential_pool import PooledCredential, get_env_prefer_dotenv
    from hermes_cli.auth import get_provider_auth_state, read_credential_pool
    from providers import get_provider_profile

    try:
        entries = read_credential_pool().get(provider, [])
        if len(entries) > 1:
            return _AMBIGUOUS
        entry = PooledCredential.from_dict(provider, entries[0]) if entries else None
        if provider == "anthropic":
            return _anthropic_login(entry)
        if entry:
            # Env-backed rows deliberately store a reference, not the token. Resolve it the
            # same way as the pool seeder, without mutating the entry or using its old hash.
            if entry.source.startswith("env:"):
                token = get_env_prefer_dotenv(entry.source.removeprefix("env:"))
                return _token_identity(provider, token) if token else _AMBIGUOUS
            return _identity_id_for(provider, entry) if entry.runtime_api_key.strip() else _AMBIGUOUS
        if provider == "openai-codex":
            state = get_provider_auth_state(provider) or {}
            token = (state.get("tokens") or {}).get("access_token")
        else:
            names = getattr(get_provider_profile(provider), "env_vars", ()) or ()
            token = next((value for name in names if (value := get_env_prefer_dotenv(name))), None)
        return _token_identity(provider, token) if token else None
    except Exception:  # health: allow BLE001 -- a broken credential source cannot authorize a cached reading
        return _AMBIGUOUS


def remember_account_usage(
    provider: Optional[str], snapshot: Optional[AccountUsageSnapshot],
    *, identity_id: Optional[str] = None, base_url: Optional[str] = None,
    started_monotonic: Optional[float] = None, login_id: Optional[str] = _UNCAPTURED,
) -> None:
    """Land the result under the fetched credential, never another login selected mid-fetch.

    A trusted identity from the response wins. Otherwise the caller supplies the account or
    the login captured at fetch start. An ambiguous fetch must not populate a shared gauge.
    """
    if not provider or snapshot is None or not snapshot.available or not snapshot.windows:
        return
    started = time.monotonic() if started_monotonic is None else started_monotonic
    if identity_id is None and login_id == _UNCAPTURED:
        login_id = _login_id(provider)
    account = snapshot.identity or identity_id or login_id
    if account == _AMBIGUOUS:
        return
    key = _key(provider, account, None if account else base_url)
    with _lock:
        if _started.get(key, float("-inf")) > started:
            return  # a later fetch already landed
        _snapshots[key] = snapshot
        _started[key] = started
        if _failed.get(key, float("inf")) <= started:
            del _failed[key]


def cached_account_usage(
    provider: str, *, identity_id: Optional[str] = None, base_url: Optional[str] = None,
) -> Optional[AccountUsageSnapshot]:
    """Use the same account slot whether the login is alone or one member of a pool."""
    account = identity_id or _login_id(provider)
    if account == _AMBIGUOUS:
        return None
    key = _key(provider, account, None if account else base_url)
    with _lock:
        if identity_id is not None and key in _failed:
            # Pool rows have no dated-reading slot. Never advertise a throttled reading as live.
            return None
        return _snapshots.get(key)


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
    key = _key(provider, _login_id(provider))
    with _lock:
        failed = _failed.get(key)
        if failed is None or failed <= _started.get(key, float("-inf")):
            return None
        limited_until = _rate_limited_until.get(key, float("-inf"))
        retry_mono = max(_last_try.get(key, float("-inf")) + REFRESH_AFTER_S, limited_until)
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
    key = _key(provider, _login_id(provider))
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
        # Direct /usage and per-turn reads can fail outside _refresh_legacy.
        if started > _started.get(account, 0.0):
            _failed[account] = max(_failed.get(account, 0.0), started)


def _release_refresh(key: tuple[str, str, str, str]) -> None:
    with _lock:
        _inflight.discard(key)


def refresh_account_usage_async(providers: Iterable[str]) -> list[threading.Thread]:
    """Background-refresh the current login for each provider not tried within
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
    try:
        _refresh_claimed(provider, key)
    finally:
        _release_refresh(key)


def _refresh_claimed(provider: str, key: tuple[str, str, str, str], **kwargs: Any) -> None:
    """A credential may rotate before the first request or on a 401 retry, even on failure."""
    from agent.account_usage import _UsageAttempt, fetch_account_usage

    attempt = _UsageAttempt()
    started, ok = time.monotonic(), False
    try:
        snapshot = fetch_account_usage(provider, _attempt=attempt, **kwargs)  # remembers its own result
        ok = snapshot is not None and snapshot.available and bool(snapshot.windows)
    finally:
        with _lock:
            if attempt.identity and not kwargs.get("identity_id") and attempt.identity != key[2]:
                # Preserve the claimed profile, but pace the account we actually polled.
                key = (key[0], key[1], attempt.identity, key[3])
                _last_try[key] = max(_last_try.get(key, 0.0), started)
            if not ok and started > _started.get(key, 0.0):
                _failed[key] = max(_failed.get(key, 0.0), started)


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
    try:
        for request in requests:
            _refresh_claimed(
                request["provider"], _key(request["provider"], request["identity_id"]),
                base_url=request.get("base_url"), api_key=request.get("api_key"),
                read_only=True, identity_id=request["identity_id"],
            )
    finally:
        # All accounts were claimed before starting this worker, including any not reached.
        for request in requests:
            _release_refresh(_key(request["provider"], request["identity_id"]))