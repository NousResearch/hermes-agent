"""CredentialPool: live rows, persistence, refresh, rotation and leases."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import hermes_cli.auth as auth_mod
from agent.credential_persistence import is_borrowed_credential_source
from agent.credential_pool.entries import (
    _CLEAR_STATUS,
    _MARK_OK,
    _NOUS_EXTRA_STATE_KEYS,
    _TERMINAL_AUTH_REASONS,
    AUTH_TYPE_API_KEY,
    AUTH_TYPE_OAUTH,
    CREDENTIAL_PERSIST_FAILED_REASON,
    DEAD_MANUAL_PRUNE_TTL_SECONDS,
    EXPLICIT_SIGN_OUT,
    NO_AVAILABLE_ENTRIES_LOG_THROTTLE_SECONDS,
    STATUS_DEAD,
    STATUS_EXHAUSTED,
    STATUS_OK,
    PooledCredential,
    _codex_entry_tracks_singleton,
    _exhausted_until,
    _prunable_manual_login,
    _signed_out_on_request,
)
from agent.credential_pool.providers import get_pool_strategy
from agent.credential_pool_admin import CredentialPoolAdminMixin
from agent.credential_pool_errors import (
    _normalize_error_context,
    bench_fields,
    redact_error_text,
)
from agent.credential_pool_model_cooldowns import (
    CredentialPoolModelCooldownMixin,
    model_cooldown_until,
    model_hold_is_local,
)
from agent.credential_pool_refresh_failure import REFRESH_UNAVAILABLE_REASON, mark_refresh_failed
from agent.credential_pool_plugin import (
    apply_plugin_refresh_result,
    call_refresh_hook,
    plugin_row_is_expiring,
    recover_failed_plugin_refresh,
    stored_sign_out,
)
from agent.credential_pool_selection import (
    CredentialPoolSelectionMixin,
    _endpoint_scope,
    _serving,
    active_exhaustion,
    borrowed_pool_root,
    eligible_pool_entries,
    persisted_row,
    sole_credential,
)
from agent.credential_pool_timestamps import (
    _parse_absolute_timestamp,
    singleton_predates_entry,
)
from agent.credential_sources import claude_code_row_off
from hermes_cli.auth import (
    CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS,
    _auth_store_lock,
    _codex_access_token_is_expiring,
    _global_auth_file_path,
    _load_auth_store,
    _load_provider_state,
    _load_provider_state_with_source,
    _same_path,
    _save_auth_store,
    _save_provider_state,
    _store_provider_state,
    read_credential_pool,
    write_credential_pool,
)
from hermes_cli.auth_codex import _record_codex_quota_exhausted
from hermes_cli.auth_plugin_providers import plugin_refresh_hook

logger = logging.getLogger("agent.credential_pool")


DEFAULT_MAX_CONCURRENT_PER_CREDENTIAL = 1


# --- Multi-profile root write-through ---


def _guarded_global_root(global_path: Optional[Path]) -> Optional[Path]:
    """Apply the pytest seat belt to a resolved global-root auth.json path.

    ``None`` means classic mode (profile == root) or "refuse": under pytest,
    never write the real user's ``~/.hermes/auth.json`` even when HERMES_HOME
    points at a profile path (mirrors the read-side guard in
    ``_load_global_auth_store``). Uses the unmodified HOME env, not
    ``Path.home()`` which fixtures may monkeypatch.
    """
    if global_path is None:
        return None
    if os.environ.get("PYTEST_CURRENT_TEST"):
        real_home_env = os.environ.get("HOME", "")
        if real_home_env:
            real_root = Path(real_home_env) / ".hermes" / "auth.json"
            try:
                # Comparing the guard path must not probe the real auth store.
                if os.path.normcase(os.path.abspath(global_path)) == os.path.normcase(os.path.abspath(real_root)):
                    return None
            except Exception:
                return None
    return global_path


def _write_through_provider_state_to_global_root(
    provider_id: str, state: dict[str, Any]
) -> None:
    """Persist a rotated OAuth ``state`` into the global-root auth.json.

    Best-effort write-through for the multi-profile rotation hazard: nous,
    openai-codex, and xai-oauth rotate the refresh_token on refresh, so when
    a profile pool refresh rotates a grant it resolved from the root fallback,
    the rotated chain must land back in root. Otherwise root keeps a revoked
    refresh token and every other profile dies with ``refresh_token_reused``
    / ``invalid_grant`` once its access token expires.

    Only updates ``providers.<provider_id>`` in the root store; never touches
    the profile store (the caller already saved that). Swallows all errors —
    a failed write-through degrades to root-stale and must never break the
    profile's own successful save. Mirrors
    ``hermes_cli.auth._write_through_xai_oauth_to_global_root``.

    See #48415.
    """
    try:
        global_path = _guarded_global_root(auth_mod._global_auth_file_path())
    except Exception:
        return
    if global_path is None:
        return
    try:
        auth_mod._persist_provider_state_to_store(provider_id, state, global_path, set_active=False)
    except Exception as exc:  # pragma: no cover - best effort
        logger.debug("%s pool refresh: write-through to global root failed: %s", provider_id, exc)


def _singleton_target_for_entry(pool: CredentialPool, entry: PooledCredential) -> Optional[Path]:
    """Root ``.anthropic_oauth.json`` when *entry* is a borrowed hermes_pkce row, else None."""
    if entry.source != "hermes_pkce" or entry.id not in getattr(pool, "_borrowed_root_ids", ()):
        return None
    try:
        from agent.anthropic_credentials import _root_hermes_oauth_file
        return _root_hermes_oauth_file()
    except Exception:
        return None


def _store_owns_pool_provider(auth_store: dict[str, Any], provider: str) -> bool:
    """True when an already-loaded *auth_store* has its own rows for *provider*."""
    pool = auth_store.get("credential_pool")
    entries = pool.get(provider) if isinstance(pool, dict) else None
    return isinstance(entries, list) and bool(entries)


def _profile_owns_pool_provider(provider: str) -> bool:
    """True when the ACTIVE auth.json has its own rows for *provider*.

    Named profiles with no local rows read the provider through the
    ``read_credential_pool`` global-root fallback ("borrowing").
    """
    # Classic mode (profile == root) has no root fallback, so the answer is always "owns";
    # skip the per-call auth.json re-read on this hot load_pool path.
    if auth_mod._global_auth_file_path() is None:
        return True
    try:
        auth_store = _load_auth_store()
    except Exception:
        return True  # unreadable store: assume ownership, keep legacy path
    return _store_owns_pool_provider(auth_store, provider)


def _borrowed_single_use_pool_root() -> Optional[Path]:
    """Global-root auth.json when persisting a BORROWED single-use pool, else None.

    ``None`` means "persist to the active store as usual": classic mode
    (profile == root), or the profile owns its own rows for this provider.
    """
    try:
        return _guarded_global_root(_global_auth_file_path())
    except Exception:
        return None


def _pool_owner_lock(provider: str, timeout_seconds: float):
    """Root's store lock when a profile borrows root's single-use rows, taken INSIDE the active store's lock.

    A profile's own lock serializes only its own pools; the grant and its write-back live in root (#100339), so two
    borrowing profiles would each re-read the row unrotated and both spend its refresh token.
    """
    root = borrowed_pool_root(provider)
    return _auth_store_lock(timeout_seconds=timeout_seconds, target_path=root) if root else contextlib.nullcontext()


def _order_with_unseen_rows(rows: list[dict[str, Any]], incoming_by_id: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Row id -> priority when a borrower that sees only some of the root's *rows* saves its order: the rows it
    sees trade places among themselves, the ones it does not see (removed in that profile) stay where they are."""
    def rank(row: dict[str, Any]) -> int:
        return row["priority"] if isinstance(row.get("priority"), int) else 0

    on_disk = sorted(rows, key=rank)
    reordered = iter(sorted((r for r in on_disk if r["id"] in incoming_by_id), key=lambda r: rank(incoming_by_id[r["id"]])))
    return {(next(reordered) if row["id"] in incoming_by_id else row)["id"]: place for place, row in enumerate(on_disk)}


def _update_root_pool_rows(
    provider: str, payloads: list[dict[str, Any]], global_path: Path,
    *, status_cleared_ids: Optional[Iterable[str]] = None,
    token_bases: Optional[dict[str, tuple[Any, Any]]] = None, preserve_disk_order: bool = False,
) -> list[dict[str, Any]]:
    """UPDATE-ONLY merge of *payloads* into the root store's rows for *provider*.

    A borrower may refresh the root's rows (rotation, cooldown state) but
    never add or delete them — the root owns their lifecycle. In particular a
    profile's singleton-prune (it has no ``.anthropic_oauth.json`` of its own)
    must not delete the root grant, so ``removed_ids`` is ignored by callers.
    """
    with _auth_store_lock(target_path=global_path):
        store = _load_auth_store(global_path)
        pool = store.get("credential_pool")
        if not isinstance(pool, dict):
            pool = {}
            store["credential_pool"] = pool
        existing = pool.get(provider)
        existing_list = existing if isinstance(existing, list) else []
        incoming_by_id = auth_mod._entry_ids(payloads)
        cleared = {cid for cid in (status_cleared_ids or ()) if cid}
        bases = token_bases or {}
        merged: list[dict[str, Any]] = []
        changed = False
        by_id = auth_mod._entry_ids(existing_list)
        partial = not preserve_disk_order and not by_id.keys() <= incoming_by_id.keys()
        order = _order_with_unseen_rows(list(by_id.values()), incoming_by_id) if partial else {}
        for disk_entry in existing_list:
            did = disk_entry.get("id") if isinstance(disk_entry, dict) else None
            incoming = incoming_by_id.get(did) if did else None
            if incoming is None:
                if did in order and order[did] != disk_entry.get("priority"):
                    disk_entry, changed = {**disk_entry, "priority": order[did]}, True
                merged.append(disk_entry)
                continue
            updated = auth_mod._merge_pool_row_generation(
                incoming, disk_entry, provider, base_pair=bases.get(did), status_cleared=did in cleared)
            if preserve_disk_order and "priority" in disk_entry:  # a runtime write keeps the root's newer order
                updated = {**updated, "priority": disk_entry["priority"]}
            elif did in order:
                updated = {**updated, "priority": order[did]}
            if updated != disk_entry:
                changed = True
            merged.append(updated)
        if changed:
            pool[provider] = merged
            _save_auth_store(store, target_path=global_path)
        return merged


def persist_pool_entries(
    provider: str,
    payloads: list[dict[str, Any]],
    *,
    removed_ids: Optional[Iterable[str]] = None,
    status_cleared_ids: Optional[Iterable[str]] = None,
    token_bases: Optional[dict[str, tuple[Any, Any]]] = None, preserve_disk_order: bool = False,
) -> Optional[list[dict[str, Any]]]:
    """Persist a provider's pool rows to the store that OWNS them.

    A named profile that sees a single-use-refresh provider (see
    ``SINGLE_USE_REFRESH_POOL_PROVIDERS``) only through the global-root fallback must not
    materialize a local ``credential_pool.<provider>`` copy: that copy forks
    the single-use refresh token, the first profile to rotate commits the new
    pair only to its own file, and root plus every sibling die with
    ``invalid_grant`` (#100339). Such rows are written back to the root store
    (under the root lock); everything else goes to the active store.
    """
    global_path = borrowed_pool_root(provider)
    if global_path is not None:
        try:
            return _update_root_pool_rows(
                provider, payloads, global_path, status_cleared_ids=status_cleared_ids,
                token_bases=token_bases, preserve_disk_order=preserve_disk_order)
        except Exception as exc:
            # Fail closed on the FORK, not on the save: never fall back to writing a local copy (that IS the bug).
            # The in-memory pool still holds the rotated pair for this process.
            logger.warning(
                "%s pool: write-through of borrowed root grant failed (%s); "
                "not materializing a profile-local copy",
                provider, exc,
            )
        return None
    return write_credential_pool(  # owned rows: the caller takes the store's order under its lock before writing
        provider, payloads, removed_ids=removed_ids, status_cleared_ids=status_cleared_ids, token_bases=token_bases)


# --- Per-provider singleton refresh plumbing -------------------------------
#
# Providers whose OAuth singleton lives in auth.json ``providers.<id>.tokens`` (Codex, xAI): log names (sync-message
# form, "<name> OAuth" form), ``hermes_cli.auth`` refresh function and terminal-error predicate (looked up at call time
# so tests can patch them).
_TOKENS_SINGLETON_PROVIDERS: dict[str, tuple[str, str, str, str]] = {
    "openai-codex": ("Codex", "Codex", "refresh_codex_oauth_pure", "_is_terminal_codex_oauth_refresh_error"),
    "xai-oauth": ("xAI OAuth", "xAI", "refresh_xai_oauth_pure", "_is_terminal_xai_oauth_refresh_error"),
}
# Built-in providers whose pool rows are re-read under the store lock before a refresh (log name).
_POOL_ROW_SYNC_DISPLAY = {"anthropic": "Anthropic", "openai-codex": "Codex", "xai-oauth": "xAI"}

# Built-in providers whose pooled OAuth entries ``_refresh_entry_impl`` can actually refresh. Plugin
# providers are refreshable when their profile ships ``refresh_credential`` (see
# ``hermes_cli.auth_plugin_providers.is_refreshable_oauth_provider``); any other provider is returned
# unchanged by that path, so callers must not report a refresh for them.
REFRESHABLE_OAUTH_PROVIDERS = frozenset({"anthropic", "nous", *_TOKENS_SINGLETON_PROVIDERS})

# Providers whose refresh tokens are single-use: the sync -> POST -> write-back
# sequence must be serialized across processes under the auth-store flock.
# ``nous`` is deliberately absent even though it is in SINGLE_USE_REFRESH_POOL_PROVIDERS:
# its refresh path serializes on its own auth-store lock (``_refresh_entry_impl`` nous branch).
_SINGLE_USE_REFRESH_PROVIDERS = ("openai-codex", "xai-oauth", "anthropic")

# Lock-free window between consecutive auth-store holds in a deferred refresh sweep (_refresh_pending_entries): a waiter
# with a shorter timeout (Desktop assistant start, AUTH_LOCK_TIMEOUT_SECONDS = 15s) can acquire between two entries'
# holds instead of starving behind the whole chain of single-use refreshes (#124533).
_REFRESH_SWEEP_SPACING_SECONDS = 0.5


def oauth_entry_needs_refresh(provider: str, entry: PooledCredential) -> bool:
    """Whether a pick refreshes *entry* before handing it out (read-only: decodes or compares expiry, no I/O)."""
    if entry.auth_type != AUTH_TYPE_OAUTH:
        return False
    if provider == "anthropic" or plugin_refresh_hook(provider) is not None:
        return plugin_row_is_expiring(entry)  # expiry-stamped rows: rotate 2 min ahead of expires_at_ms
    if provider == "openai-codex":
        return _codex_access_token_is_expiring(entry.access_token, CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS)
    if provider == "xai-oauth":
        return auth_mod._xai_access_token_is_expiring(
            entry.access_token, auth_mod._xai_proactive_refresh_skew_seconds(entry.access_token),
        )
    # Nous refresh can require network access and happens when runtime
    # credentials are actually resolved, not on enumeration/selection.
    return False


def pick_skips_unrefreshable(provider: str, entry: PooledCredential) -> bool:
    """A due login a pick passes over without a network call: ``_refresh_entry`` returns None with no refresh token."""
    return not entry.refresh_token and oauth_entry_needs_refresh(provider, entry)

_REFRESH_TIMEOUT_ENV_VARS = {
    "openai-codex": "HERMES_CODEX_REFRESH_TIMEOUT_SECONDS",
    "xai-oauth": "HERMES_XAI_REFRESH_TIMEOUT_SECONDS",
}

# Singleton-seeded source whose exhausted/DEAD pool row may be revived by a
# re-auth another process wrote to the provider's store.
_RESYNC_SOURCE = {
    "anthropic": "claude_code",
    "nous": "device_code",
    "openai-codex": "device_code",
    "xai-oauth": "device_code",
}


class _RefreshDone(Exception):
    """Raised inside a provider refresher to short-circuit ``_refresh_entry_impl`` with ``result``."""

    def __init__(self, result: Optional[PooledCredential]):
        super().__init__()
        self.result = result


class CredentialPool(CredentialPoolSelectionMixin, CredentialPoolAdminMixin, CredentialPoolModelCooldownMixin):
    def __init__(self, provider: str, entries: list[PooledCredential]):
        self.provider = provider
        self._entries = sorted(entries, key=lambda entry: entry.priority)
        self._current_id: Optional[str] = None
        # Ids of rows read via the global-root fallback (single-use OAuth
        # providers only); set by load_pool(), consumed by add_entry().
        self._borrowed_root_ids: set[str] = set()
        self._persisted_token_pairs: dict[str, tuple[Any, Any]] = {}
        self._strategy = get_pool_strategy(provider)
        # RLock: _replace_entry/_persist self-acquire it so the DEFERRED single-use-token refresh path (network I/O
        # outside the lock by design) still serializes its pool mutations; in-lock callers re-acquire reentrantly.
        self._lock = threading.RLock()
        self._active_leases: dict[str, int] = {}
        self._max_concurrent = DEFAULT_MAX_CONCURRENT_PER_CREDENTIAL
        # Monotonic timestamp of the last "no available entries" log (see NO_AVAILABLE_ENTRIES_LOG_THROTTLE_SECONDS).
        # Re-armed to None on every successful selection so a recover->re-exhaust transition logs promptly.
        self._last_no_entries_log_at: Optional[float] = None
        # #70401: consecutive mark_exhausted_and_rotate() calls whose supplied credential identity matched no pool
        # entry. These mark nothing exhausted, so without a cap the pool never converges to "no available entries" and
        # the caller's 401 retry loop runs unbounded. Reset when a real entry is identified or an escape path returns
        # None.
        self._unmatched_rotation_streak: int = 0

    # ---- read accessors ---------------------------------------------------

    def has_credentials(self) -> bool:
        with self._lock:
            return bool(self._candidates())

    def has_available(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None) -> bool:
        """True if at least one entry is not currently in exhaustion cooldown (with ``endpoint_url``: one serving it).

        ``endpoint_url`` strictly filters, matching ``select()``: an endpoint no entry serves is not
        available, never "every entry". ``_available_entries`` is not read-only (it prunes aged-out
        DEAD manual entries and persists), so it must run under ``self._lock`` like every other
        caller or a probe can race a concurrent rotation.
        """
        with self._lock:
            available, _pending = self._available_entries(model=model, new_selection=True)
            return bool(_serving(available, endpoint_url))

    def has_available_now(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None) -> bool:
        """Read-only ``has_available``: the selector's predicate on hydrated rows, never pruning or persisting.

        ``endpoint_url`` strictly filters (no all-endpoints fallback), for callers that must not
        mutate the pool — a worker receipt's route check.
        """
        with self._lock:
            available = eligible_pool_entries(self._candidates(), model=model)
            return any(not claude_code_row_off(self.provider, entry)
                       for entry in _serving(available, endpoint_url))

    def lift_reopened_cooldowns(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None) -> bool:
        """Clear cooldowns that have elapsed or (Codex) reopened early, then report availability (with ``endpoint_url``:
        of the entries serving it, if one does). The lift ``select()`` performs, without leasing an entry. ``has_available``
        and ``next_available_at`` never run the early-reopen probe."""
        with self._lock:
            endpoint_url = _endpoint_scope(self._candidates(), endpoint_url)
            available, pending = self._available_entries(clear_expired=True, model=model)
        if (renew := _serving(pending, endpoint_url)) and not _serving(available, endpoint_url):  # a cooling row whose expired token the probe needs rotated first
            self._refresh_pending_entries(renew)
            with self._lock:
                available, _pending = self._available_entries(clear_expired=True, model=model)
        return bool(_serving(available, endpoint_url))

    def next_available_at(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None,
                          recorded_only: bool = False) -> Optional[float]:
        """Earliest epoch time (seconds) any entry (with ``endpoint_url``: any entry serving it, if one does) re-enters rotation.

        ``None`` when an entry is available now, or when no exhausted entry carries a usable recovery time (empty pool,
        or only ``STATUS_DEAD`` entries). Callers must treat ``None`` as "no wait information".
        ``recorded_only`` is a read-only snapshot for a specific route: no resync, endpoint fallback
        or local retry time. A local retry time is reported as ``None``: see
        :meth:`next_available_deadline` to tell it apart from no data at all.
        """
        first, local = self._next_available(
            model=model, endpoint_url=endpoint_url, read_only=recorded_only)
        return None if recorded_only and local else first

    def next_available_deadline(self, *, model: Optional[str] = None,
                                endpoint_url: Optional[str] = None) -> tuple[Optional[float], bool]:
        """``(deadline, is_local)`` for a durable receipt: the earliest epoch a route entry re-enters
        rotation, and whether it is a local retry estimate rather than a recorded provider reset.

        Route-scoped and read-only like ``next_available_at(recorded_only=True)``, but a local retry
        time is returned instead of hidden so a receipt can tell it from "no pool information".
        ``(None, False)`` when an entry is available now or no entry carries a deadline.
        """
        return self._next_available(model=model, endpoint_url=endpoint_url, read_only=True)

    def _next_available(self, *, model: Optional[str], endpoint_url: Optional[str],
                        read_only: bool) -> tuple[Optional[float], bool]:
        with self._lock:
            if not read_only:
                endpoint_url = _endpoint_scope(self._candidates(), endpoint_url)
                available, _pending = self._available_entries(model=model, new_selection=True)
                if _serving(available, endpoint_url):
                    return None, False
            rows = self._candidates()
            # Mirror _available_entries: a sole credential's transient throttle cools down in seconds, and the fallback
            # restore gate must not wait an hour for a 60s cooldown.
            sole = sole_credential(rows)
            now = time.time()
            candidates = []
            for entry in _serving(rows, endpoint_url):
                if entry.last_status == STATUS_DEAD or claude_code_row_off(self.provider, entry):
                    continue
                if entry.auth_type == AUTH_TYPE_API_KEY and not entry.runtime_api_key:
                    continue
                if entry.auth_type == AUTH_TYPE_OAUTH and not (entry.access_token or '').strip():
                    continue
                # Every hold on one credential must elapse before it serves: its own later account
                # and model deadline, then the earliest such deadline across the route's entries.
                account = _exhausted_until(entry, sole_credential=sole) or 0
                scoped = model_cooldown_until(entry, model) or 0
                until = max(account, scoped)
                if until <= now:
                    return None, False
                # Rank before filtering: a local timer winning the race doesn't justify
                # waiting until some other credential's later window.
                if account >= scoped:
                    # ``mark_refresh_failed`` records a synthetic 30s timer as a reset time; it is
                    # this process's retry, not a credential the provider reported.
                    local = (until != _parse_absolute_timestamp(entry.last_error_reset_at)
                             or entry.last_error_reason == REFRESH_UNAVAILABLE_REASON)
                elif model:
                    local = not (entry.model_cooldown_provider_dated or {}).get(model, False)
                else:
                    local = model_hold_is_local(entry, until)
                candidates.append((until, local))
            if not candidates:
                return None, False
            return min(candidates)

    def entries(self) -> list[PooledCredential]:
        with self._lock:
            return list(self._usable_rows())

    def _is_sole_credential(self) -> bool:
        return sole_credential(self._candidates())

    def _find(self, predicate: Callable[[PooledCredential], bool]) -> Optional[PooledCredential]:
        return next((e for e in self._usable_rows() if predicate(e)), None)

    def _current_unlocked(self) -> Optional[PooledCredential]:
        if not self._current_id:
            return None
        return self._find(lambda e: e.id == self._current_id)

    def current(self) -> Optional[PooledCredential]:
        with self._lock:
            return self._current_unlocked()

    def entry_id_for_api_key(self, api_key_hint: Any = None) -> Optional[str]:
        """Stable id for the runtime credential in use.

        Prefer the current selection when it still supplies ``api_key_hint``;
        if the cursor was cleared, fall back to an unambiguous key match.
        """
        with self._lock:
            current = self._current_unlocked()
            if current is not None and (api_key_hint is None or current.runtime_api_key == api_key_hint):
                return current.id
            if api_key_hint is None:
                return None
            matches = [e for e in self._usable_rows() if e.runtime_api_key == api_key_hint]
            return matches[0].id if len(matches) == 1 else None

    # ---- mutation primitives (self-locking) --------------------------------

    def _replace_entry(self, old: PooledCredential, new: PooledCredential) -> None:
        """Swap an entry in-place by id, preserving sort order.

        Self-locking (RLock) so the deferred refresh path — which runs outside
        the pool lock — cannot tear ``self._entries`` against a concurrent
        select()/rotation.
        """
        with self._lock:
            for idx, entry in enumerate(self._entries):
                if entry.id == old.id:
                    self._entries[idx] = new
                    return

    def _persist(
        self,
        *,
        removed_ids: Optional[list[str]] = None,
        status_cleared_ids: Optional[list[str]] = None, preserve_disk_order: bool = True,
    ) -> None:
        # Self-locking: snapshotting self._entries must not race a rotation; the store's own changes since this pool's
        # last look (removals, benches) are taken first, and its order unless this write is a deliberate reorder.
        with self._lock, self._store_synced(counters=preserve_disk_order):
            rows = self._savable_rows()
            if self._entries and not rows and not removed_ids:
                return
            written = persist_pool_entries(
                self.provider, [entry.to_dict() for entry in rows], removed_ids=removed_ids,
                status_cleared_ids=status_cleared_ids, token_bases=self._persisted_token_pairs,
                preserve_disk_order=preserve_disk_order)
            if written is not None:
                self._adopt_written_rows(written)

    def _adopt(self, entry: PooledCredential, *, persist: bool = True, **updates: Any) -> PooledCredential:
        """``replace(entry, **updates)``, swap it into the pool, optionally persist."""
        updated = replace(entry, **updates)
        self._replace_entry(entry, updated)
        if persist:
            self._persist()
            # _persist may have swapped in a peer's newer token generation; hand callers
            # the live entry so they don't rebind the client to the stale pair.
            return self._find(lambda e: e.id == updated.id) or updated
        return updated

    def _quarantine_sources(self, entry: PooledCredential, sources: set[str]) -> None:
        """Drop every entry seeded from *sources* and persist the removal.

        Atomic read-modify-write of ``self._entries``: this runs on the DEFERRED refresh path (outside the pool
        lock), so take the RLock here; still-locked callers re-enter safely.
        """
        with self._lock:
            removed_ids = [item.id for item in self._entries if item.source in sources]
            self._entries = [item for item in self._entries if item.source not in sources]
            if self._current_id == entry.id:
                self._current_id = None
            self._persist(removed_ids=removed_ids)

    # ---- exhaustion --------------------------------------------------------

    def _is_terminal_auth_failure(
        self,
        status_code: Optional[int],
        normalized_error: dict[str, Any],
    ) -> bool:
        """Detect upstream-permanent OAuth failures that won't recover on TTL.

        Only 401s whose reason is a known terminal OAuth state count;
        token_expired (refreshable) and reason-less 401s (possible glitch)
        stay transient, as do 429/402. The one status-independent case is
        ``CREDENTIAL_PERSIST_FAILED_REASON``: no upstream response is involved,
        the rotated pair never became durable and only a re-auth recovers it.
        """
        raw_reason = normalized_error.get("reason")
        reason = raw_reason.strip().lower() if isinstance(raw_reason, str) else ""
        if reason == CREDENTIAL_PERSIST_FAILED_REASON:
            return True
        return status_code == 401 and reason in _TERMINAL_AUTH_REASONS

    def _mark_exhausted(
        self,
        entry: PooledCredential,
        status_code: Optional[int],
        error_context: Optional[dict[str, Any]] = None,
        *,
        persist: bool = True,
        failure_reason: Optional[str] = None, bench: bool = False,
    ) -> PooledCredential:
        entry = self._unless_reinstated(entry)
        normalized_error = _normalize_error_context(error_context, (entry.access_token, entry.refresh_token, entry.agent_key))
        # Permanent OAuth failures become STATUS_DEAD, not STATUS_EXHAUSTED: otherwise a revoked credential re-enters
        # rotation every hour and fails immediately until the user removes it (#32849); a row whose refresh grant just
        # went DEAD stays DEAD on the 401 that follows. A ``bench`` (refresh-cap) verdict skips the terminal check:
        # its reason (Codex ``token_invalidated``) names the access token, not the grant.
        rejected = not bench and self._is_terminal_auth_failure(status_code, normalized_error)
        terminal = entry.last_status == STATUS_DEAD or rejected
        if _signed_out_on_request(entry) and not rejected:
            failure_reason = EXPLICIT_SIGN_OUT  # a request already under way hit a limit: the grant did not fail
        _kind, reset_at, updated_extra = bench_fields(entry.extra, status_code, normalized_error, failure_reason)
        return self._adopt(
            entry,
            persist=persist,
            last_status=STATUS_DEAD if terminal else STATUS_EXHAUSTED,
            last_status_at=time.time(),
            last_error_code=status_code,
            last_error_reason=normalized_error.get("reason"),
            last_error_message=normalized_error.get("message"),
            last_error_reset_at=reset_at,
            extra=updated_extra,
        )

    # ---- cross-process token resync ---------------------------------------
    #
    # OAuth refresh tokens are single-use. When another process (CLI, another profile, a concurrent cron) rotates a
    # pair, our in-memory entry holds a consumed refresh token; replaying it yields ``refresh_token_reused`` /
    # ``invalid_grant``. These helpers adopt the fresher pair from wherever the provider's token authority lives,
    # clearing stale exhaustion state.

    def _adopt_claude_login(self, entry: PooledCredential, creds: dict[str, Any]) -> Optional[PooledCredential]:
        """Take a complete login, never a mixture of the new bearer and the dead grant."""
        from agent.anthropic_credentials import claude_owner_fingerprint, usable_claude_code_login
        changed_owner = entry.claude_owner != creds.get("_owner")
        if (not creds.get("_owner") or creds.get("accessToken") == entry.access_token
                or auth_mod.is_source_suppressed("anthropic", "claude_code")
                or not usable_claude_code_login(creds, allow_expired_with_refresh=changed_owner)):
            return None
        # On an owner change the caller retires the old id and persists both changes
        # together. Requests for the old id must never follow the new account.
        fp = claude_owner_fingerprint(creds["_owner"])
        extra = {**entry.extra, "claude_owner_fp": fp} if fp else dict(entry.extra)
        new_id = entry.id
        if changed_owner:
            peer_id = next(
                (r.get("id") for r in auth_mod.read_credential_pool(self.provider)
                 if r.get("source") == "claude_code" and r.get("id") and r.get("id") != entry.id
                 and fp and r.get("claude_owner_fp") == fp),
                None,
            )
            new_id = str(peer_id) if peer_id else uuid.uuid4().hex[:6]
        return self._adopt(
            entry, persist=not changed_owner, id=new_id,
            claude_owner=creds["_owner"], extra=extra,
            access_token=creds["accessToken"], refresh_token=creds.get("refreshToken") or None,
            expires_at_ms=creds["expiresAt"], model_cooldowns=None, model_cooldown_kinds=None,
            model_cooldown_provider_dated=None, **_CLEAR_STATUS,
        )

    def _sync_anthropic_entry_from_credentials_file(
        self, entry: PooledCredential, creds=None, *, new_selection: bool = False,
    ) -> Optional[PooledCredential]:
        """Follow rotations of the selected login. None stops a bound refresh on an owner change."""
        if self.provider != "anthropic" or entry.source != "claude_code":
            return entry
        try:
            from agent.anthropic_credentials import claude_code_owner_matches, read_claude_code_credentials
            creds = read_claude_code_credentials() if creds is None else creds
            if not creds:
                return entry
            if not claude_code_owner_matches(
                entry.claude_owner, entry.access_token or "", entry.refresh_token or "", creds
            ):
                return self._adopt_claude_login(entry, creds) if new_selection else None
            if entry.claude_owner is None and creds.get("_owner") is not None:
                entry = self._adopt(entry, persist=False, claude_owner=creds["_owner"])
            file_refresh = creds.get("refreshToken", "")
            if entry.last_status == STATUS_DEAD and not file_refresh:
                return self._adopt_claude_login(entry, creds)
            file_access = creds.get("accessToken", "")
            # Access tokens can be re-issued without a new refresh token, so checking only refresh_token leaves a stale
            # access_token in the pool -> 401 on every request until the exhausted TTL expires.
            if (file_access or file_refresh) and (
                (file_access and file_access != (entry.access_token or ""))
                or (file_refresh and file_refresh != (entry.refresh_token or ""))
            ):
                logger.debug("Pool entry %s: syncing tokens from credentials file (tokens changed)", entry.id)
                return self._adopt(
                    entry,
                    access_token=file_access or entry.access_token,
                    refresh_token=file_refresh or entry.refresh_token,
                    expires_at_ms=creds.get("expiresAt", 0) if file_access else entry.expires_at_ms,
                    **_CLEAR_STATUS,
                )
        except Exception as exc:
            logger.debug("Failed to sync from credentials file: %s", exc)
        return entry

    def _sync_entry_from_pool_store(self, entry: PooledCredential) -> PooledCredential:
        """Adopt a token pair rotated by another pool instance (anthropic, openai-codex, xai-oauth).

        Re-reads the exact persisted row while the shared cross-process auth-store lock is held: direct
        integrations load a fresh ``CredentialPool`` per request, so in-memory locks cannot protect a single-use
        refresh token across pool instances or processes. For Codex ``manual:device_code`` rows this is the only
        channel, since they never write back to the singleton (#39236, #139727).

        Anthropic borrowed rows (``claude_code``) are excluded: their secrets are stripped before reaching auth.json,
        so re-reading would adopt empty tokens and blank a usable credential; a token-less row is refused likewise.
        """
        if self.provider not in _POOL_ROW_SYNC_DISPLAY and plugin_refresh_hook(self.provider) is None:
            return entry
        is_anthropic = self.provider == "anthropic"
        is_xai = self.provider == "xai-oauth"
        display = _POOL_ROW_SYNC_DISPLAY.get(self.provider, self.provider)
        if is_anthropic and is_borrowed_credential_source(entry.source, self.provider):
            return entry
        try:
            persisted = persisted_row(read_credential_pool(self.provider), entry.id)
            if not persisted:
                return entry
            disk_pair = auth_mod._credential_token_pair(persisted)
            live = self._find(lambda e: e.id == entry.id) or entry  # ``entry`` may predate a sibling thread's save
            # Disk still holds the generation we last saw persisted while the live row moved on: our own save failed,
            # so the disk pair is the one already spent, not a peer's rotation.
            if self._persisted_token_pairs.get(entry.id) == disk_pair != (live.access_token, live.refresh_token):
                return live
            # Same base policy as _persist/load_pool: a token-less disk row is a known (blank) generation, recorded
            # before the no-token-material bail-out below.
            self._persisted_token_pairs[entry.id] = disk_pair
            stored = PooledCredential.from_dict(self.provider, persisted)
            # No token material at all is never a "rotation" (anthropic borrowed rows, a plugin row a
            # peer blanked mid-write): adopting it would replace a usable credential with nothing.
            if not is_xai and not (stored.access_token or "").strip() and not (stored.refresh_token or "").strip():
                return entry
            tokens_changed = (stored.access_token, stored.refresh_token) != (entry.access_token, entry.refresh_token)
            if tokens_changed or (entry.last_status != STATUS_DEAD  # a status-only sync keeps our DEAD verdict
                                  and stored.last_status in {STATUS_DEAD, STATUS_EXHAUSTED} - {entry.last_status}):
                logger.debug(
                    "Pool entry %s: adopting the %s row %s by another pool instance",
                    entry.id, display, "rotated" if tokens_changed else f"marked {stored.last_status}",
                )
                self._replace_entry(entry, stored)
                return stored
        except Exception as exc:
            logger.debug("Failed to sync %s OAuth entry from credential pool: %s", display, exc)
        return entry

    _sync_anthropic_entry_from_pool_store = _sync_entry_from_pool_store

    def _sync_entry_from_auth_store(self, entry: PooledCredential) -> PooledCredential:
        """Sync a Codex / xAI device_code entry from auth.json ``providers.<id>.tokens``.

        A fresh ``hermes model`` / ``hermes auth`` login writes new tokens
        under ``_auth_store_lock`` while the pool entry may sit frozen behind
        a ``last_error_reset_at`` hours in the future; without this sync every
        request fails with "no available entries" despite fresh credentials on
        disk. Only singleton-seeded entries apply — env/API-key rows have no
        auth.json shadow.
        """
        spec = _TOKENS_SINGLETON_PROVIDERS.get(self.provider)
        if spec is None:
            return entry
        display = spec[0]
        is_codex = self.provider == "openai-codex"
        sources = ("device_code", "manual:device_code") if is_codex else ("device_code",)
        if entry.source not in sources:
            return entry
        try:
            with _auth_store_lock():
                state = _load_provider_state(_load_auth_store(), self.provider)
                persisted = persisted_row(read_credential_pool(self.provider), entry.id)
            tokens = state.get("tokens") if isinstance(state, dict) else None
            if not isinstance(tokens, dict):
                return entry
            if is_codex and not _codex_entry_tracks_singleton(entry, tokens):
                return entry
            store_access = tokens.get("access_token", "")
            store_refresh = tokens.get("refresh_token", "")
            entry_refresh = entry.refresh_token or ""
            # Adopt when either side differs: a fresh refresh_token from
            # another process means our pair is consumed/stale.
            should_adopt = bool(store_access) and (
                store_access != (entry.access_token or "")
                or (store_refresh and store_refresh != entry_refresh)
            )
            if not should_adopt and is_codex and store_refresh and store_refresh != entry_refresh and not store_access:
                # Store has only a refresh_token — another process rotated the pair and the access_token was consumed.
                # Adopt the refresh_token so we don't replay the consumed one.
                logger.info(
                    "Pool entry %s: auth.json has newer refresh_token "
                    "but no access_token; adopting refresh_token to "
                    "avoid replaying consumed token",
                    entry.id,
                )
                should_adopt = True
            if should_adopt and singleton_predates_entry(state, entry):
                # #106705: manual:* entries never write back to the singleton (#39236), so after a pool-side rotation
                # the singleton sits one chain behind. Adopting it would replay the consumed refresh token.
                # ``last_refresh`` is stamped on every successful rotation on both sides; when either side lacks a
                # parseable stamp this falls through to the historical adopt-on-difference above (#70111).
                logger.info(
                    "Pool entry %s: auth.json singleton predates this entry's "
                    "rotation (last_refresh %s < %s); keeping pool chain to "
                    "avoid replaying the consumed refresh token",
                    entry.id,
                    state.get("last_refresh") if isinstance(state, dict) else None,
                    entry.last_refresh,
                )
                should_adopt = False
            if should_adopt:
                logger.debug(
                    "Pool entry %s: syncing %s tokens from auth.json (refreshed by another process)",
                    entry.id, display,
                )
                # A peer's renewal commits the same pair to this row and the singleton under its own verdict (a quota
                # probe keeps the 429 cooldown), so adopt that verdict; a pair the row never held is a re-login.
                peer_rotation = auth_mod._credential_token_pair(persisted) == (store_access, store_refresh)
                field_updates: dict[str, Any] = {
                    "access_token": store_access or entry.access_token,
                    "refresh_token": store_refresh or entry.refresh_token,
                    **({key: persisted.get(key) for key in _CLEAR_STATUS} if peer_rotation else _CLEAR_STATUS),
                }
                if isinstance(state, dict) and state.get("last_refresh"):
                    field_updates["last_refresh"] = state["last_refresh"]
                return self._adopt(entry, **field_updates)
        except Exception as exc:
            logger.debug("Failed to sync %s entry from auth.json: %s", display, exc)
        return entry

    def _sync_nous_entry_from_auth_store(self, entry: PooledCredential) -> PooledCredential:
        """Sync a Nous device_code entry from auth.json ``providers.nous`` if state differs.

        Another process refreshing via ``resolve_nous_runtime_credentials``
        writes fresh tokens under ``_auth_store_lock``; adopting them avoids a
        "refresh token reuse" revocation on the Nous Portal.
        """
        if self.provider != "nous" or entry.source != "device_code":
            return entry
        try:
            with _auth_store_lock():
                state = _load_provider_state(_load_auth_store(), "nous")
            if not state:
                return entry
            comparable = {
                key: state.get(key)
                for key in (
                    "access_token", "refresh_token", "expires_at",
                    "agent_key", "agent_key_expires_at", "inference_base_url",
                )
            }
            if not any(v not in (None, "") and getattr(entry, k, None) != v for k, v in comparable.items()):
                return entry
            logger.debug("Pool entry %s: syncing Nous state from auth.json", entry.id)
            field_updates: dict[str, Any] = dict(_CLEAR_STATUS)
            field_updates.update({k: v for k, v in comparable.items() if v})
            extra_updates = dict(entry.extra)
            extra_updates.update(
                {k: state[k] for k in _NOUS_EXTRA_STATE_KEYS if state.get(k) is not None}
            )
            return self._adopt(entry, extra=extra_updates, **field_updates)
        except Exception as exc:
            logger.debug("Failed to sync Nous entry from auth.json: %s", exc)
        return entry

    def _sync_device_code_entry_to_auth_store(self, entry: PooledCredential, *, spent: Optional[str] = None) -> bool:
        """Write refreshed pool entry tokens back to auth.json ``providers.<id>``; False when ``spent`` refused it.

        Otherwise the next ``load_pool()`` re-seeds the stale singleton state over the fresh entry — potentially a
        consumed single-use refresh token. Applies to Nous, OpenAI Codex and xAI OAuth singletons. ``set_active=False``
        everywhere: a sync-back is a token-rotation side effect, not the user choosing a provider.

        #74339: decide the root write-through on WHERE the state resolved from (``_load_provider_state_with_source``),
        not on whether the profile has a ``providers.<id>`` key — ``_store_provider_state`` creates that key
        unconditionally, which self-sealed the check after the first refresh. A grant from the global root is written
        back to root ONLY, so the profile never accrues a shadowing key that blocks the fallback and the write-through.

        ``spent`` (the refresh token this rotation consumed) makes it a compare-and-swap: a singleton holding any other
        refresh token that is not provably older was rotated past ours by a peer while the store locks were dropped.
        Only singleton-seeded entries sync back; ``manual:*`` entries are independent credentials.
        """
        if entry.source != "device_code" or self.provider not in ("nous", *_TOKENS_SINGLETON_PROVIDERS):
            return True
        try:
            with _auth_store_lock():
                auth_store = _load_auth_store()
                state, source_path = _load_provider_state_with_source(auth_store, self.provider)
                if not isinstance(state, dict):
                    return True
                stored = str(((state.get("tokens") or {}).get("refresh_token")) or "")
                if spent is not None and stored not in ("", spent, entry.refresh_token) and not (
                        singleton_predates_entry(state, entry)):
                    return False
                global_root = _global_auth_file_path()
                is_from_root = bool(
                    source_path is not None and global_root is not None and _same_path(source_path, global_root)
                )
                if not self._apply_entry_to_singleton_state(entry, state):
                    return True
                if is_from_root:
                    _write_through_provider_state_to_global_root(self.provider, state)
                else:
                    _store_provider_state(auth_store, self.provider, state, set_active=False)
                    _save_auth_store(auth_store)
        except Exception as exc:
            logger.debug("Failed to sync %s pool entry back to auth store: %s", self.provider, exc)
        return True

    def _apply_entry_to_singleton_state(self, entry: PooledCredential, state: dict[str, Any]) -> bool:
        """Copy *entry*'s tokens into the provider's auth.json ``state`` in place."""
        if self.provider == "nous":
            state["access_token"] = entry.access_token
            for key in ("refresh_token", "expires_at", "agent_key", "agent_key_expires_at"):
                if getattr(entry, key):
                    state[key] = getattr(entry, key)
            for extra_key in _NOUS_EXTRA_STATE_KEYS:
                val = entry.extra.get(extra_key)
                if val is not None:
                    state[extra_key] = val
            if entry.inference_base_url:
                state["inference_base_url"] = entry.inference_base_url
            return True
        tokens = state.get("tokens")
        if not isinstance(tokens, dict):
            return False
        tokens["access_token"] = entry.access_token
        if entry.refresh_token:
            tokens["refresh_token"] = entry.refresh_token
        if entry.last_refresh:
            state["last_refresh"] = entry.last_refresh
        return True

    # ---- refresh -----------------------------------------------------------

    def _refresh_entry(self, entry: PooledCredential, *, force: bool, failed_key: Optional[str] = None,
                       allow_post: bool = True,
                       recheck: Optional[Callable[[PooledCredential], Optional[PooledCredential]]] = None):
        if entry.auth_type != AUTH_TYPE_OAUTH or not entry.refresh_token or claude_code_row_off(self.provider, entry) or (
                entry.id in self._lent_ids and self._lending_ended()):
            if force:
                self._mark_exhausted(entry, None)
            return None
        # Plugin providers with a ``refresh_credential`` hook are treated as single-use by default:
        # the pool cannot know their grant semantics, and a needless in-lock re-read is cheaper than
        # a ``refresh_token_reused`` login loss. Eligibility comes from the hook, never a name set.
        if self.provider not in _SINGLE_USE_REFRESH_PROVIDERS and plugin_refresh_hook(self.provider) is None:
            return self._refresh_entry_impl(entry, force=force, failed_key=failed_key) if allow_post else None

        # Single-use refresh tokens: sync -> POST -> write-back must be atomic across Hermes processes, or two
        # processes adopt the same on-disk token, both POST it, and the loser gets ``refresh_token_reused`` /
        # ``invalid_grant`` (for Anthropic sources other than claude_code there was no recovery path at all).
        # Serialize through the shared cross-process auth-store flock, then re-sync: a changed stored row is adopted
        # on the rules below; an unchanged one lets a late 401 take the bearer a sibling already rotated in memory.
        with self._refresh_locked(self._single_use_refresh_lock_timeout()):
            if self.provider == "openai-codex":
                synced = self._sync_entry_from_pool_store(self._sync_entry_from_auth_store(entry))
                if synced is not entry and not force and not self._entry_needs_refresh(synced):
                    return synced
                return self._refresh_entry_impl(synced, force=force) if allow_post else None
            entry = self._unless_reinstated(entry)
            synced = self._sync_entry_from_pool_store(entry)
            # claude_code grants live in one ~/.claude/.credentials.json (or Keychain) every profile reads: take its
            # lock (inner, per ``_auth_store_lock``'s order) and re-read it; a POST a CLI rotation fails is retried once.
            claude_code = self.provider == "anthropic" and synced.source == "claude_code"
            with self._claude_code_credentials_lock() if claude_code else contextlib.nullcontext():
                # A peer may have removed or benched the bound row while we waited for the locks.
                if recheck is not None:
                    synced = recheck(synced)
                elif claude_code:
                    synced = self._sync_anthropic_entry_from_credentials_file(synced)
                if synced is None or _signed_out_on_request(synced):
                    return None
                if failed_key and synced is entry:  # no newer row was read (unchanged, unreadable, or borrowed)
                    adopt = self._replaces_failed_key(entry, failed_key)
                else:  # claude_code: only a new grant counts; a pool-owned row also counts a new bearer
                    adopt = synced.refresh_token != entry.refresh_token or (
                        not claude_code and synced.access_token != entry.access_token)
                if adopt:
                    # A different grant alone cannot repair a rejected bearer.
                    if claude_code and force and synced.access_token == (failed_key or entry.access_token):
                        return None
                    return synced
                if not allow_post:
                    return None
                # Claude Code can renew just the bearer before the locked sync. The
                # synced row then holds the replacement, not the key that failed.
                previous_key = (failed_key or entry.access_token) if claude_code else None
                return self._refresh_entry_impl(synced, force=force, failed_key=previous_key)

    def _replaces_failed_key(self, synced: PooledCredential, failed_key: str) -> bool:
        """``synced`` holds a bearer other than the failed one that is not DEAD/EXHAUSTED, due, or a spent rotation."""
        from agent.anthropic_credentials import entry_rotation_is_spent
        return (synced.runtime_api_key not in ("", failed_key) and synced.last_status not in (STATUS_DEAD, STATUS_EXHAUSTED)
                and not self._entry_needs_refresh(synced) and not plugin_row_is_expiring(synced, unreadable=True)
                and not (self.provider == "anthropic" and entry_rotation_is_spent(synced)))

    def _claude_code_credentials_lock(self):
        """Cross-process lock keyed to the shared claude_code credentials file.

        Unlike the per-profile ``_auth_store_lock()`` this serializes every
        profile and process that might refresh a ``claude_code`` entry.
        """
        from agent.anthropic_credentials import claude_code_credentials_path

        return _auth_store_lock(
            timeout_seconds=self._single_use_refresh_lock_timeout(),
            target_path=claude_code_credentials_path(),
        )

    def _fail_closed_unpersisted_rotation(
        self,
        entry: PooledCredential,
        exc: BaseException,
        *,
        store: str,
    ) -> None:
        """Quarantine an entry whose rotated pair never reached its store.

        For ``claude_code`` / ``hermes_pkce`` the singleton file — not
        auth.json — is authoritative: ``_seed_from_singletons()`` re-reads it
        on every ``load_pool()``. When the refresh POST succeeded but the
        singleton write failed, the replacement pair exists only in memory
        while the consumed pair survives on disk and would be re-seeded over
        any row we persisted; the next refresh would replay the spent token.
        So never expose or persist the rotated pair; mark the entry terminally
        so it surfaces as an explicit re-auth requirement.
        """
        logger.error(
            "Anthropic %s refresh rotated the single-use token but could not commit it "
            "to %s (%s) — failing closed and quarantining the credential; "
            "re-authenticate to recover",
            entry.source, store, exc,
        )
        try:
            from agent.anthropic_credentials import (
                mark_rotation_consumed_uncommitted,
                spent_rotation_source_path,
            )

            # The singleton still holds the spent pair and load_pool() re-seeds it, so record the fingerprints —
            # persisted to the shared source's sidecar registry (we hold its path-keyed lock here) so OTHER
            # processes/profiles adopt the terminal verdict instead of leasing the stale pair or re-POSTing the spent
            # refresh token.
            mark_rotation_consumed_uncommitted(
                entry.access_token,
                entry.refresh_token,
                source_path=spent_rotation_source_path(entry.source),
            )
        except Exception:  # pragma: no cover - never block the quarantine
            logger.debug("Failed to record consumed rotation fingerprints", exc_info=True)
        self._mark_exhausted(
            entry,
            None,
            {
                "reason": CREDENTIAL_PERSIST_FAILED_REASON,
                "message": f"rotated credential was not durably written to {store}: {exc}",
            },
        )

    def _single_use_refresh_lock_timeout(self) -> float:
        """Configured refresh POST timeout plus margin, so a slow token endpoint cannot starve the flock."""
        env_var = _REFRESH_TIMEOUT_ENV_VARS.get(self.provider, "HERMES_ANTHROPIC_REFRESH_TIMEOUT_SECONDS")
        refresh_timeout_seconds = auth_mod.env_float(env_var, 20)
        return max(float(auth_mod.AUTH_LOCK_TIMEOUT_SECONDS), float(refresh_timeout_seconds) + 5.0)

    def _commit_anthropic_rotation(
        self, entry: PooledCredential, refreshed: dict[str, Any]
    ) -> None:
        """Write a rotated Anthropic pair to its authoritative singleton, or fail closed.

        claude_code -> ~/.claude/.credentials.json (so the fallback resolver
        and other profiles see it). hermes_pkce -> ~/.hermes/.anthropic_oauth.json
        (``_seed_from_singletons`` re-seeds it every load; a borrowed row commits
        to the ROOT's file, never a new profile-local copy, #100339). Not
        ``endswith``: manual:hermes_pkce is pool-owned and a singleton for it
        would be a second authority for the same refresh-token family.
        """
        if entry.source == "claude_code":
            store = "~/.claude/.credentials.json"
        elif entry.source == "hermes_pkce":
            store = "~/.hermes/.anthropic_oauth.json"
        else:
            return
        try:
            from agent import anthropic_credentials as ac
            args = (refreshed["access_token"], refreshed["refresh_token"], refreshed["expires_at_ms"])
            if entry.source == "claude_code":
                ac._write_claude_code_credentials(*args, spent_refresh_token=entry.refresh_token or "", **ac.granted_scopes_kwargs(refreshed))
            else:
                ac._write_hermes_oauth_credentials(*args, target=_singleton_target_for_entry(self, entry))
        except Exception as wexc:
            # Authoritative commit failed: do not mark, persist or return the rotation as successful, and bypass the
            # re-POST recovery path — there is nothing left to retry with.
            raise _RefreshDone(self._fail_closed_unpersisted_rotation(entry, wexc, store=store))

    def _refresh_anthropic(self, entry: PooledCredential, *, failed_key: Optional[str] = None) -> PooledCredential:
        """POST the Anthropic refresh, commit to the singleton, return the rotated (unpersisted) entry."""
        from agent.anthropic_credentials import (
            ClaudeCodeKeychainTooLarge, entry_rotation_is_spent, refresh_anthropic_oauth_pure,
            renewed_claude_code_login, spent_rotation_source_path,
        )

        # Never POST a refresh token another process already spent: the
        # durable sidecar verdict is what a fresh interpreter sees here.
        source_path = spent_rotation_source_path(entry.source)
        if entry_rotation_is_spent(entry):
            raise _RefreshDone(self._fail_closed_unpersisted_rotation(
                entry,
                RuntimeError(
                    "credential pair was rotated by another process but the "
                    "rotation never committed (spent-rotation sidecar verdict)"
                ),
                store=str(source_path or "credential store"),
            ))
        refresh_token = entry.refresh_token or ""
        try:
            refreshed = refresh_anthropic_oauth_pure(refresh_token, use_json=entry.source.endswith("hermes_pkce"))
        except ClaudeCodeKeychainTooLarge as blocked:
            # No POST took place. Never retry a fresh grant or bench a local size refusal.
            from agent.anthropic_credentials import record_claude_code_refusal
            if entry.source != "claude_code" or blocked.owner != entry.claude_owner:
                record_claude_code_refusal()
                raise _RefreshDone(None) from None
            if renewed := renewed_claude_code_login(blocked, failed_key or entry.access_token):
                # The owner already committed the renewal. Never pair a bearer-only
                # replacement with the old grant or write it back to either store.
                synced = self._adopt(entry, persist=False, access_token=renewed["accessToken"],
                                     refresh_token=renewed["refreshToken"] or None,
                                     expires_at_ms=renewed["expiresAt"], **_CLEAR_STATUS)
                raise _RefreshDone(synced) from None
            record_claude_code_refusal()
            raise _RefreshDone(None) from None
        updated = replace(
            entry,
            access_token=refreshed["access_token"],
            refresh_token=refreshed["refresh_token"],
            expires_at_ms=refreshed["expires_at_ms"],
        )
        self._commit_anthropic_rotation(entry, refreshed)
        return updated

    def _post_tokens_refresh(self, entry: PooledCredential) -> PooledCredential:
        """Codex / xAI: POST the refresh and return the rotated (unpersisted) entry."""
        refresh_fn_name = _TOKENS_SINGLETON_PROVIDERS[self.provider][2]

        def post() -> PooledCredential:
            refreshed = getattr(auth_mod, refresh_fn_name)(entry.access_token, entry.refresh_token)
            return replace(entry, access_token=refreshed["access_token"], refresh_token=refreshed["refresh_token"],
                           last_refresh=refreshed.get("last_refresh"))
        return self._post_outside_pool_lock(entry, post)

    def _refresh_entry_impl(self, entry: PooledCredential, *, force: bool, failed_key: Optional[str] = None):
        if not self._store_can_save_rotation(entry):  # a spent single-use token must be saveable (#162931)
            return None
        # Single-use-token providers adopt fresher tokens from their store BEFORE spending the refresh_token; ``entry``
        # is rebound to the synced row so the failure path below recovers against the pair we POSTed.
        try:
            if self.provider == "anthropic":
                updated = self._refresh_anthropic(entry, failed_key=failed_key)
            elif self.provider in _TOKENS_SINGLETON_PROVIDERS:
                entry = self._sync_entry_from_auth_store(entry)
                updated = self._post_tokens_refresh(entry)
            elif (plugin_refresh := plugin_refresh_hook(self.provider)) is not None:
                rotated = call_refresh_hook(plugin_refresh, entry)
                if not rotated:
                    # ``None``/empty = the plugin could not rotate: bench like a failed refresh POST, never
                    # report the stale row as refreshed (the loop would replay the dead bearer).
                    raise RuntimeError("provider refresh_credential returned no rotated fields")
                if (signed_out := stored_sign_out(self, entry)) is not None:  # keep the new pair, not the login
                    self._commit_rotation(entry, apply_plugin_refresh_result(signed_out, rotated), clear_status=False)
                    return None
                updated = apply_plugin_refresh_result(entry, rotated)
            elif self.provider == "nous":
                # The bearer the request SENT, not this row's (maybe older) copy: adopting it replays the 401.
                stale_key = failed_key or entry.runtime_api_key or entry.agent_key or entry.access_token
                synced = self._sync_nous_entry_from_auth_store(entry)
                if synced is not entry:
                    entry = synced
                    # A peer persisted a DIFFERENT usable key: adopt it without re-spending the refresh token.
                    if force and entry.runtime_api_key and entry.runtime_api_key != stale_key:
                        logger.debug("Nous entry %s: adopting peer-rotated token, skipping refresh", entry.id)
                        return entry
                auth_mod.resolve_nous_runtime_credentials(force_refresh=force, stale_access_token=stale_key or None)
                updated = self._sync_nous_entry_from_auth_store(entry)
            else:
                return entry
        except _RefreshDone as done:
            return done.result
        except Exception as exc:
            logger.debug("Credential refresh failed for %s/%s: %s", self.provider, entry.id, exc)
            return self._recover_failed_refresh(entry, exc, failed_key=failed_key)

        return self._commit_rotation(entry, updated)

    def _commit_rotation(self, entry: PooledCredential, updated: PooledCredential, *,
                         clear_status: bool = True) -> PooledCredential:
        """Save the pair ``updated`` rotated from ``entry`` and return the live row; ``clear_status`` lifts its status."""
        if clear_status:
            updated = replace(updated, **_MARK_OK)
        self._replace_entry(entry, updated)
        # Declare the cleared id: a borrowed row carries no access_token on disk, so the merge's token-change bypass
        # cannot apply and a plain persist would copy the still-binding cooldown back over this success.
        self._persist(status_cleared_ids=[updated.id] if clear_status else None)
        # The live row: the persist keeps a peer's newer pair. Sync it back (compare-and-swap) so the next load_pool()
        # re-seeds fresh state, not consumed tokens; when a peer already rotated the singleton past ours, adopt it.
        live = self._find(lambda e: e.id == updated.id) or updated
        if not self._sync_device_code_entry_to_auth_store(live, spent=entry.refresh_token):
            live = self._sync_entry_from_auth_store(live)
        return live

    def _recover_anthropic_refresh(
        self, entry: PooledCredential, exc: Exception, failed_key: Optional[str],
    ) -> Optional[PooledCredential]:
        """Check the relevant store before attributing a refresh failure to a grant."""
        from agent.anthropic_credentials import is_terminal_anthropic_refresh_error

        if entry.source == "claude_code":
            synced = self._sync_anthropic_entry_from_credentials_file(entry)
            if synced is None:
                return None
            if synced.refresh_token != entry.refresh_token:
                rejected = failed_key or entry.access_token
                if synced.claude_owner and synced.expires_at_ms and self._replaces_failed_key(synced, rejected):
                    return synced  # Already committed by Claude Code. Do not spend the new grant.
                try:
                    updated = self._refresh_anthropic(synced, failed_key=rejected)
                except _RefreshDone as done:
                    return done.result
                except Exception as retry_exc:
                    logger.debug("Claude Code refresh retry failed", exc_info=True)
                    # Only a failure of the replacement can quarantine it.
                    entry, exc = synced, retry_exc
                else:
                    return self._commit_rotation(synced, updated)
            elif not plugin_row_is_expiring(synced, unreadable=True):  # claude_code rows are always OAuth
                logger.debug("Credentials file has valid token, using without refresh")
                return synced
        else:
            # Backstop for pool-owned sources (hermes_pkce, manual:dashboard_pkce):
            # the winner may have persisted between our pre-check and our POST.
            synced = self._sync_entry_from_pool_store(entry)
            if synced.refresh_token != entry.refresh_token:
                logger.debug("Anthropic OAuth refresh failed but pool store has newer tokens — adopting")
                return self._adopt(synced, **_MARK_OK)
        if is_terminal_anthropic_refresh_error(exc):
            # A dead grant is not "exhausted": benching it for a TTL replays the dead token every
            # hour at DEBUG, so the lost login left no trace (#113023). Never touch the external
            # CLI's credentials file here — only Hermes' own row goes DEAD.
            logger.warning(
                "Anthropic OAuth refresh token for %s is terminally invalid (%s); the credential "
                "leaves rotation. Re-run 'hermes auth add anthropic' to sign in again.",
                entry.label or entry.id[:8], exc)
            self._mark_dead_refresh_grant(entry, exc)
            return None
        return mark_refresh_failed(self, entry, exc)  # benches the row; always None

    def _recover_failed_refresh(self, entry: PooledCredential, exc: Exception, *,
                                failed_key: Optional[str] = None) -> Optional[PooledCredential]:
        """After a failed refresh POST: adopt a peer's rotation, quarantine a dead grant, or bench.

        Another process may have consumed the refresh token between our
        pre-POST sync and the HTTP call; re-read the provider's token
        authority once more and adopt fresher tokens before giving up.
        """
        if self.provider == "anthropic":
            return self._recover_anthropic_refresh(entry, exc, failed_key)
        elif self.provider in _TOKENS_SINGLETON_PROVIDERS:
            _, display, _, terminal_fn_name = _TOKENS_SINGLETON_PROVIDERS[self.provider]
            # The pool row too: a peer instance's rotation of a manual row never reaches the singleton (#139727).
            synced = self._sync_entry_from_pool_store(self._sync_entry_from_auth_store(entry))
            if synced.refresh_token != entry.refresh_token:
                logger.debug("%s OAuth refresh failed but the auth store has newer tokens — adopting", display)
                return self._adopt(synced, **_MARK_OK)
            # Terminal error with no newer tokens: the stored refresh_token is dead. Clear it from auth.json so the
            # next session does not re-seed it, and drop singleton-seeded rows (mirrors the Nous quarantine path).
            if getattr(auth_mod, terminal_fn_name)(exc):
                # WARNING, not debug: this is the moment a login is lost. At the default log level a
                # silent quarantine looked like "I logged in once and Hermes keeps failing" (#113023).
                logger.warning(
                    "%s OAuth refresh token is terminally invalid (%s); clearing local token state. "
                    "Re-run 'hermes auth add %s' to sign in again.", display, exc, self.provider)
                # A source label is not a grant (#120741): drop the singleton-seeded rows only when the singleton
                # held this rejected grant; an independent ``manual:device_code`` login leaves them alone.
                if self._clear_terminal_tokens_state(entry, exc):
                    self._quarantine_sources(entry, {"device_code"})
                self._mark_dead_refresh_grant(entry, exc)
                return None
        elif self.provider == "nous":
            synced = self._sync_nous_entry_from_auth_store(entry)
            if synced.refresh_token != entry.refresh_token:
                logger.debug("Nous refresh failed but auth.json has newer tokens — adopting")
                updated = self._adopt(synced, **_MARK_OK)
                self._sync_device_code_entry_to_auth_store(updated)
                return updated
            if isinstance(exc, TimeoutError):
                # Lost the auth-store lock race under heavy fan-out: that says nothing about the credential — benching
                # it here emptied the pool for ~120 sessions. The caller's retry re-syncs once the winner persisted.
                logger.debug("Nous refresh skipped: auth store lock busy; not benching entry")
                return entry
            if auth_mod._is_terminal_nous_refresh_error(exc):
                logger.warning(
                    "Nous refresh token is terminally invalid (%s); clearing local token state. "
                    "Re-run 'hermes auth add nous' to sign in again.", exc)
                self._clear_terminal_nous_state(entry, exc)
                self._quarantine_sources(
                    entry,
                    {auth_mod.NOUS_DEVICE_CODE_SOURCE, f"manual:{auth_mod.NOUS_DEVICE_CODE_SOURCE}"},
                )
                self._mark_dead_refresh_grant(entry, exc)
                return None
        elif plugin_refresh_hook(self.provider) is not None:
            handled, result = recover_failed_plugin_refresh(self, entry, exc)
            if handled:
                return result
        return mark_refresh_failed(self, entry, exc)  # benches the row; always None

    def _mark_dead_refresh_grant(self, entry: PooledCredential, exc: Exception) -> None:
        """Mark a row whose refresh token was terminally rejected DEAD, if the quarantine kept it.

        ``_quarantine_sources`` drops only singleton-seeded rows; an independent ``manual:*`` login (``hermes auth
        add``) survives, and an unmarked survivor re-enters rotation and re-fires the terminal WARNING on every
        later refresh. DEAD leaves rotation until a write-side re-auth sync clears it (never via TTL).
        """
        with self._lock:
            current = next((item for item in self._entries if item.id == entry.id), None)
            if current is None or current.last_status == STATUS_DEAD:
                return
            self._adopt(
                current,
                last_status=STATUS_DEAD,
                last_status_at=time.time(),
                last_error_code=None,
                last_error_reason=str(getattr(exc, "code", None) or "invalid_grant"),
                last_error_message=redact_error_text(str(exc), (current.access_token, current.refresh_token, current.agent_key)),
            )

    def _clear_terminal_tokens_state(self, entry: PooledCredential, exc: Exception) -> bool:
        """Clear a proven-dead Codex/xAI singleton and report whether it matched the failed grant."""
        display = _TOKENS_SINGLETON_PROVIDERS[self.provider][1]
        try:
            with _auth_store_lock():
                auth_store = _load_auth_store()
                state = _load_provider_state(auth_store, self.provider) or {}
                tokens = (state.get("tokens") or {}) if isinstance(state, dict) else None
                if isinstance(tokens, dict):
                    store_refresh = str(tokens.get("refresh_token") or "").strip()
                    store_access = str(tokens.get("access_token") or "").strip()
                    # An access-only singleton is cleared only by the exact bearer that supplied it.
                    if (store_refresh == str(entry.refresh_token or "").strip() if store_refresh
                            else bool(store_access) and store_access == str(entry.access_token or "").strip()):
                        tokens.pop("access_token", None)
                        tokens.pop("refresh_token", None)
                        state["tokens"] = tokens
                        state["last_auth_error"] = {
                            "provider": self.provider,
                            "code": getattr(exc, "code", "unknown"),
                            "message": str(exc),
                            "reason": "credential_pool_refresh_failure",
                            "relogin_required": True,
                            "at": datetime.now(UTC).isoformat(),
                        }
                        _save_provider_state(auth_store, self.provider, state)
                        _save_auth_store(auth_store)
                        return True
        except Exception as clear_exc:
            logger.debug("Failed to clear terminal %s OAuth state: %s", display, clear_exc)
        return False

    def _clear_terminal_nous_state(self, entry: PooledCredential, exc: Exception) -> None:
        try:
            with _auth_store_lock():
                auth_store = _load_auth_store()
                state = _load_provider_state(auth_store, "nous") or {
                    "client_id": entry.client_id,
                    "portal_base_url": entry.portal_base_url,
                    "inference_base_url": entry.inference_base_url,
                    "token_type": entry.token_type,
                    "scope": entry.scope,
                    "tls": entry.tls,
                }
                store_refresh = str(state.get("refresh_token") or "").strip()
                if not store_refresh or store_refresh == str(entry.refresh_token or "").strip():
                    auth_mod._quarantine_nous_oauth_state(state, exc, reason="credential_pool_refresh_failure")
                    auth_mod._quarantine_nous_pool_entries(auth_store, exc, reason="credential_pool_refresh_failure")
                    _save_provider_state(auth_store, "nous", state)
                    _save_auth_store(auth_store)
        except Exception as clear_exc:
            logger.debug("Failed to clear terminal Nous OAuth state: %s", clear_exc)

    def _entry_needs_refresh(self, entry: PooledCredential) -> bool:
        return oauth_entry_needs_refresh(self.provider, entry)

    # ---- selection ---------------------------------------------------------

    def _refresh_pending_entries(self, pending: list[PooledCredential]) -> None:
        """Refresh deferred single-use-token entries OUTSIDE the pool lock.

        Each refresh takes the cross-process ``_auth_store_lock`` (20+ s
        possible) and merges into the pool through the self-locking mutation
        primitives; failures are silently skipped.

        Entries are refreshed one at a time with a lock-free spacing window
        between consecutive holds: ``_refresh_entry`` legitimately keeps the
        store lock across its POST (single-use-token safety — sync -> POST ->
        write-back must be atomic across processes), so a back-to-back chain
        of N holds can starve a waiter on the same profile's auth.json whose
        timeout is shorter (a Desktop assistant start, AUTH_LOCK_TIMEOUT_SECONDS
        = 15s, vs the holder's max(15s, refresh_timeout + 5s)) for the whole
        sweep (#124533). A short window between holds lets the waiter's
        50ms poll cadence interleave; the chain still finishes promptly.
        """
        for index, entry in enumerate(pending):
            if index:
                time.sleep(_REFRESH_SWEEP_SPACING_SECONDS)
            if entry.last_status == STATUS_EXHAUSTED:  # only the quota probe defers a cooling row
                self._refresh_cooling_codex_grant(entry)
            else:
                self._refresh_entry(entry, force=False)

    def _reset_cleared_after(self, entry: PooledCredential) -> Optional[dict[str, Any]]:
        """The health a ``hermes auth reset`` persisted by another process AFTER *entry*'s status left (its marker
        and the model cooldowns it kept), else None. The two come as one: a marker adopted without them makes a
        later reconcile read the reset as already seen and keep the model cooldowns it cleared (#148937)."""
        try:
            row = persisted_row(read_credential_pool(self.provider), entry.id)
            cleared = _parse_absolute_timestamp(row.get("status_cleared_at"))
        except Exception as exc:
            logger.debug("Pool entry %s: could not read reset marker: %s", entry.id, exc)
            return None
        if not cleared or cleared <= (entry.last_status_at or 0.0):
            return None
        return {"status_cleared_at": cleared, **{f: row.get(f) or None for f in (
            "model_cooldowns", "model_cooldown_kinds", "model_cooldown_provider_dated")}}

    def _resync_stale_entry(self, entry: PooledCredential, *, new_selection: bool = False) -> PooledCredential:
        """Re-read an exhausted/DEAD singleton-seeded entry from its token authority.

        The user may have re-authed (``hermes model`` / ``hermes auth``, the
        Claude Code CLI, another profile) leaving fresh tokens on disk while
        the pool entry is frozen behind ``last_error_reset_at``. A ``hermes auth
        reset`` run from another process while this pool is live is honoured the
        same way (#89415): the in-memory cooldown would otherwise outlive it.
        """
        if entry.last_status not in {STATUS_EXHAUSTED, STATUS_DEAD}:
            if new_selection and self.provider == "anthropic" and entry.source == "claude_code":
                return self._sync_anthropic_entry_from_credentials_file(entry, new_selection=True) or entry
            return entry
        reset = self._reset_cleared_after(entry)
        if reset is not None:
            extra = {k: v for k, v in entry.extra.items() if k != "failure_reason"}  # as the reset itself does
            return self._adopt(entry, persist=False, extra=extra, **_MARK_OK, **reset)
        if entry.source != _RESYNC_SOURCE.get(self.provider):
            return entry
        if self.provider == "anthropic":
            return self._sync_anthropic_entry_from_credentials_file(entry, new_selection=new_selection) or entry
        if self.provider == "nous":
            return self._sync_nous_entry_from_auth_store(entry)
        return self._sync_entry_from_auth_store(entry)

    def _unless_reinstated(self, entry: PooledCredential) -> PooledCredential:
        """*entry*, without a sign-out its owner took back after this pool saw it."""
        return self._resync_stale_entry(entry) if _signed_out_on_request(entry) else entry

    def _maybe_hydrate_claude_code_row(self, new_selection: bool) -> None:
        if not (new_selection and self.provider == "anthropic" and self._store_seen is not None):
            return
        if any(e.source == "claude_code" for e in self._entries):
            return
        from agent.credential_sources import adopt_claude_code_login_enabled
        if not adopt_claude_code_login_enabled() or auth_mod.is_source_suppressed("anthropic", "claude_code"):
            return
        disk_rows = auth_mod._entry_ids(auth_mod.read_credential_pool("anthropic"))
        self._hydrate_replacement_claude_code_row(disk_rows, self._entries)

    def _available_entries(
        self, *, clear_expired: bool = False, refresh: bool = False, model: Optional[str] = None,
        new_selection: bool = False,
    ) -> tuple[list[PooledCredential], list[PooledCredential]]:
        """Return (available, pending_refresh) for entries not in cooldown.

        *clear_expired* resets elapsed cooldowns to STATUS_OK and persists.
        *refresh* refreshes entries needing a token refresh (skipped on
        failure) — except single-use-token providers (openai-codex,
        xai-oauth), which are returned as *pending_refresh* so the caller
        refreshes them outside the lock instead of stalling every pool
        consumer during cross-process flock acquisition + OAuth network I/O.
        """
        now = time.time()
        cleared_any = False
        entries_to_prune: list[str] = []
        available: list[PooledCredential] = []
        pending_refresh: list[PooledCredential] = []
        sole_credential = self._is_sole_credential()
        self._maybe_hydrate_claude_code_row(new_selection)
        for entry in self._candidates():
            # Borrowed credentials persist as metadata-only references and are
            # hydrated from their live source on load; never lease an
            # unhydrated duplicate as an empty key.
            if (entry.auth_type == AUTH_TYPE_API_KEY and not entry.runtime_api_key) or claude_code_row_off(self.provider, entry):
                continue
            synced = self._resync_stale_entry(entry, new_selection=new_selection)
            if synced is not entry:
                if synced.id != entry.id:
                    entries_to_prune.append(entry.id)
                entry = synced
                cleared_any = True
            if entry.last_status == STATUS_DEAD:
                # Manual DEAD credentials are pruned after a 24h quiet window;
                # singleton-seeded ones stay (audit trail, and the seeder would
                # re-create them anyway). DEAD never re-enters via TTL — only a
                # write-side re-auth sync clears it. Agent-CLI logins stay: an emptied pool reads as
                # "none configured" and the CLI would quietly run on its default login.
                if _prunable_manual_login(entry):
                    dead_at = entry.last_status_at or 0
                    if dead_at and now - dead_at > DEAD_MANUAL_PRUNE_TTL_SECONDS:
                        logger.warning(
                            "credential pool: pruning DEAD manual entry %s "
                            "(reason=%s, age=%.1fh) — re-add via `hermes auth add %s`",
                            entry.label or entry.id[:8],
                            entry.last_error_reason or "unknown",
                            (now - dead_at) / 3600.0,
                            self.provider,
                        )
                        entries_to_prune.append(entry.id)  # can't mutate while iterating
                        cleared_any = True
                continue
            if model_cooldown_until(entry, model) is not None:
                continue
            if entry.last_status == STATUS_EXHAUSTED:
                reopened_early = active_exhaustion(entry, now=now, sole=sole_credential)
                if reopened_early:
                    # Codex quota windows can reopen EARLY; a throttled live probe lifts a stale cooldown (#43747).
                    # An expired token is rotated outside the lock first, and the caller's re-select probes with it.
                    if clear_expired and self._codex_probe_needs_grant(entry):
                        pending_refresh.append(entry)
                        continue
                    if not (clear_expired and self._codex_quota_restored_upstream(entry, pending_refresh)):
                        continue
                if clear_expired:
                    # The probe may have rotated this row's single-use token pair: clear the
                    # cooldown on the live row, not on this pre-probe copy.
                    entry = self._find(lambda e, i=entry.id: e.id == i) or entry
                    # Stamp a confirmed reopen so the disk merge sees it as newer than the old 429.
                    healthy = {**_MARK_OK, "last_status_at": now} if reopened_early else _MARK_OK
                    entry = self._adopt(entry, persist=False, **healthy)
                    cleared_any = True
            if refresh and self._entry_needs_refresh(entry):
                if self.provider in _TOKENS_SINGLETON_PROVIDERS:
                    pending_refresh.append(entry)
                    continue
                refreshed = self._refresh_entry(entry, force=False)
                if refreshed is None:
                    continue
                entry = refreshed
            if entry.auth_type == AUTH_TYPE_OAUTH and not (entry.access_token or "").strip():
                # A borrowed OAuth row that failed to hydrate (or a sanitized
                # row read straight off disk); leasing it would send an empty
                # bearer. The API-key guard above does not cover it.
                continue
            available.append(entry)
        if entries_to_prune:
            pruned_ids = set(entries_to_prune)
            self._entries = [e for e in self._entries if e.id not in pruned_ids]
        if cleared_any:
            self._persist(removed_ids=entries_to_prune)
            available = self._still_available({e.id for e in available}, model)  # the write may adopt newer rows
        return available, pending_refresh

    def _log_no_available_entries(self) -> None:
        """Emit the empty-pool INFO line at most once per throttle window."""
        now = time.monotonic()
        last = self._last_no_entries_log_at
        if last is not None and (now - last) < NO_AVAILABLE_ENTRIES_LOG_THROTTLE_SECONDS:
            return
        self._last_no_entries_log_at = now
        logger.info("credential pool %s: no available entries (all exhausted or empty)", self.provider)

    # ---- rotation ----------------------------------------------------------

    def _identify_failed_entry(
        self, credential_id: Optional[str], api_key_hint: Optional[str],
    ) -> Optional[PooledCredential]:
        """Resolve the entry that issued a failed request from its supplied identity."""
        entry = None
        if credential_id:
            entry = self._find(lambda e: e.id == credential_id)
            # #79156: when both identities disagree, trust the key that made
            # the request. A stale ``_credential_pool_entry_id`` (per-turn env
            # refresh rewrote ``api_key`` without rebinding the id) would
            # otherwise quarantine a healthy fallback for days.
            if entry is not None and api_key_hint and entry.runtime_api_key != api_key_hint:
                hint_entry = self._find(lambda e: e.runtime_api_key == api_key_hint)
                if hint_entry is not None:
                    logger.info(
                        "credential pool: credential_id %s runtime key "
                        "does not match api_key_hint; attributing failure "
                        "to key-matched entry %s instead (#79156)",
                        (entry.label or entry.id[:8]),
                        (hint_entry.label or hint_entry.id[:8]),
                    )
                # Otherwise the id is stale and the request key is not in the
                # pool — drop the id so we do not mark the wrong entry.
                entry = hint_entry
        if entry is None and api_key_hint:
            # Prefer the entry whose key actually failed: on a pool freshly
            # loaded from disk current() is None and _select_unlocked() would
            # return the NEXT key — the wrong one.
            entry = self._find(lambda e: e.runtime_api_key == api_key_hint)
        return entry

    def mark_exhausted_and_rotate(self, **failure: Any) -> Optional[PooledCredential]:
        """Mark the entry that failed (``_mark_failed_entry``) and rotate to the next usable one; the replacement's
        token refresh runs outside the pool lock."""
        with self._lock:
            plan = self._mark_failed_entry(**failure)
        return None if plan is None else self._rotate_to(*plan)

    def _mark_failed_entry(
        self,
        *,
        status_code: Optional[int],
        error_context: Optional[dict[str, Any]] = None,
        api_key_hint: Optional[str] = None,
        credential_id: Optional[str] = None,
        failure_reason: Optional[str] = None,
        model: Optional[str] = None, bench: bool = False,
    ) -> Optional[tuple[frozenset, Optional[str]]]:
        """``(entry ids the rotation must skip, model)``, or None when there is nothing to rotate to."""
        identity_supplied = bool(credential_id or api_key_hint)
        entry = self._identify_failed_entry(credential_id, api_key_hint)
        if entry is None and identity_supplied:
            return self._rotate_unmatched()
        # A real entry was identified — any prior unmatched streak is stale.
        self._unmatched_rotation_streak = 0
        if entry is None:
            entry = self._current_unlocked() or self._select_unlocked(refresh=False)[0]
        if entry is None:
            return None
        if (error_context or {}).get("credit_hold"):
            status_code = 429  # OpenRouter's in-flight 402: a throttle until its Retry-After, not an empty account
        _label = entry.label or entry.id[:8]
        if self._is_model_scoped_failure(status_code, model, failure_reason, error_context):
            # A generic Anthropic 429 (per-model rate limit) or a Codex account model
            # entitlement rejection: bench this model only, the credential stays
            # available for its siblings. The store first: a reset run elsewhere must
            # not come back with this pool's older cooldowns.
            with self._store_synced():
                self._cool_down_model(entry, model, error_context, failure_reason=failure_reason)
            logger.info("credential pool: %s unavailable for model %s; other models stay available", _label, model)
            self._current_id = None
            return frozenset(), model
        self._mark_exhausted(entry, status_code, error_context, failure_reason=failure_reason, bench=bench)
        # A 402/429/401 is a key-level failure, and the same key can back
        # several entries (an explicit entry plus a ``model_config`` row
        # auto-seeded from ``model.api_key``). Marking only the first
        # leaves siblings OK, ``_select_unlocked()`` keeps handing back
        # the depleted key, and rotation never converges (~2.5 min hang).
        # Mark every entry sharing the failed key.
        failed_runtime_key = entry.runtime_api_key
        siblings: list[PooledCredential] = []
        if identity_supplied and failed_runtime_key:
            siblings = [
                s for s in self._entries if s.id != entry.id and s.runtime_api_key == failed_runtime_key
            ]
            for sibling in siblings:
                self._mark_exhausted(
                    sibling, status_code, error_context, persist=False, failure_reason=failure_reason, bench=bench,
                )
            if siblings:
                self._persist()
        # Re-read the updated entry to log the correct terminal state.
        updated_entry = self._find(lambda e: e.id == entry.id) or entry
        if updated_entry.last_status == STATUS_DEAD:
            logger.warning(
                "credential pool: marking %s DEAD (status=%s, reason=%s) — "
                "permanently failed, will NOT re-enter rotation until re-auth",
                _label, status_code, updated_entry.last_error_reason or "unknown",
            )
        else:
            logger.info("credential pool: marking %s exhausted (status=%s), rotating", _label, status_code)
            if self.provider == "openai-codex":  # a live 429 outranks a cached early-reopen verdict (#134327)
                _record_codex_quota_exhausted(updated_entry)
        self._current_id = None
        # Never re-admit the just-marked entries (#97315): a token sync or a stale quota probe can lift their
        # bench mid-selection; returning one retries the same failure, giving up strands a healthy sibling.
        return frozenset({entry.id, *(s.id for s in siblings)}), None

    # ---- leases ------------------------------------------------------------

    def acquire_lease(self, credential_id: Optional[str] = None) -> Optional[str]:
        """Acquire a soft lease on a credential.

        With *credential_id*, lease that entry directly. Otherwise prefer the
        least-leased available credential (priority as tie-breaker); when
        every credential is at the soft cap, still return the least-leased
        one instead of blocking.
        """
        chosen_id, pending_refresh = self._acquire_lease_under_lock(credential_id)
        if pending_refresh:
            self._refresh_pending_entries(pending_refresh)
            # Mirror select(): a pool whose entries all needed a deferred
            # refresh must retry once they are back in rotation, or the caller
            # sees "no credentials available" after a successful refresh.
            if chosen_id is None:
                chosen_id, _ = self._acquire_lease_under_lock(credential_id)
        return chosen_id

    def _acquire_lease_under_lock(
        self, credential_id: Optional[str],
    ) -> tuple[Optional[str], list[PooledCredential]]:
        with self._lock:
            if credential_id:
                if credential_id in self._lent_ids and self._lending_ended():
                    return None, []
                if (row := self._find(lambda e: e.id == credential_id)) and row not in self._candidates():
                    return None, []
                self._active_leases[credential_id] = self._active_leases.get(credential_id, 0) + 1
                self._current_id = credential_id
                return credential_id, []

            available, pending_refresh = self._available_entries(clear_expired=True, refresh=True, new_selection=True)
            if not available:
                return None, pending_refresh

            below_cap = [e for e in available if self._active_leases.get(e.id, 0) < self._max_concurrent]
            chosen = min(
                below_cap or available,
                key=lambda entry: (self._active_leases.get(entry.id, 0), entry.priority),
            )
            self._active_leases[chosen.id] = self._active_leases.get(chosen.id, 0) + 1
            self._current_id = chosen.id
            return chosen.id, pending_refresh

    def release_lease(self, credential_id: str) -> None:
        with self._lock:
            count = self._active_leases.get(credential_id, 0)
            if count <= 1:
                self._active_leases.pop(credential_id, None)
            else:
                self._active_leases[credential_id] = count - 1

    # ---- explicit refresh / admin ------------------------------------------

    def try_refresh_current(self) -> Optional[PooledCredential]:
        with self._lock:
            return self._try_refresh_current_unlocked()

    def try_refresh_matching(
        self,
        api_key_hint: Optional[str] = None,
        credential_id: Optional[str] = None, allow_post: bool = True,
    ) -> Optional[PooledCredential]:
        """Force-refresh the entry that supplied the failed request.

        Direct integrations may reload the pool after a request failed, so
        ``current_id`` cannot identify the issuing credential. With no hint,
        select WITHOUT the normal proactive refresh: the forced refresh below
        must consume a rotating refresh token exactly once.
        """
        with self._lock:
            entry = self._find(lambda e: e.id == credential_id) if credential_id else None
            if entry is None:
                if api_key_hint:
                    entry = self._find(lambda e: e.runtime_api_key == api_key_hint)
                elif credential_id and self.provider == "anthropic":
                    return None  # A new Claude Code login may have retired the requested row.
                else:
                    entry = self._current_unlocked() or self._select_unlocked(refresh=False, count=False)[0]
            if entry is None:
                return None
            self._current_id = entry.id
            return self._try_refresh_current_unlocked(failed_key=api_key_hint, allow_post=allow_post)

    def _try_refresh_current_unlocked(self, failed_key: Optional[str] = None, allow_post: bool = True):
        entry = self._current_unlocked()
        if entry is None:
            return None
        refreshed = self._refresh_entry(entry, force=True, failed_key=failed_key, allow_post=allow_post)
        if refreshed is not None:
            self._current_id = refreshed.id
        return refreshed
