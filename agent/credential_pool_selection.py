"""Credential selection for ``CredentialPool``: ``select`` (rotates and counts), ``choose`` plus
``commit`` (the same choice, recorded only once the key is used), ``peek`` (reads only),
the Codex early-reopen quota probe, and refresh transactions that revalidate a selection
against its owning store."""
from __future__ import annotations

import contextlib
import importlib
import logging
import random
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, TYPE_CHECKING, TypeVar

from agent.credential_pool_timestamps import singleton_predates_entry
from hermes_cli.auth_oauth_grants import (
    identify_borrowed_pool_rows, read_credential_pool_slice, root_supplies_pool_grant)
from hermes_constants import get_hermes_home


def _unavailable_probe_atomic_write(_path: str | Path, _size: int = 0) -> None:
    """Fail closed: defer single-use refresh rotation when cached utils.files lacks probe_atomic_write."""
    raise OSError("atomic-write preflight unavailable until restart")


# v0.23.6 processes cache utils.files at boot before probe_atomic_write existed.
probe_atomic_write = getattr(
    importlib.import_module("utils.files"),
    "probe_atomic_write",
    _unavailable_probe_atomic_write,
)

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

# The pool's own logger: rotation lines read as one subsystem in the log.
logger = logging.getLogger("agent.credential_pool")
# A refresh POST's result: the rotated entry, or None when the POST rotated nothing (the quota probe's refresh).
_Rotated = TypeVar("_Rotated", "PooledCredential", "Optional[PooledCredential]")

# Maps a row's stored base URL to the URL a client built from it calls (MiniMax rows store
# ``/anthropic``; a chat-completions client calls the ``/v1`` sibling).
AsCalled = Optional[Callable[[str], str]]
_POOL_ROW_SYNC_DISPLAY = {"anthropic": "Anthropic", "openai-codex": "Codex", "xai-oauth": "xAI"}


def _serving(entries: list, endpoint_url: Optional[str], as_called: AsCalled = None) -> list:
    """``entries`` that serve ``endpoint_url`` (all of them when it is None); see ``AsCalled``."""
    from agent.credential_pool import credential_pool_entry_serves_endpoint as serves
    if endpoint_url is None:
        return entries
    if as_called is None:
        return [e for e in entries if serves(e, endpoint_url)]
    from hermes_cli.route_identity import normalize_route_base_url as norm
    target = norm(as_called(endpoint_url))
    return [e for e in entries
            if not (url := getattr(e, "runtime_base_url", None) or getattr(e, "base_url", None)) or norm(as_called(url)) == target]


def _endpoint_scope(entries: list, endpoint_url: Optional[str]) -> Optional[str]:
    """``endpoint_url`` when an entry serves it, else None (every entry): a session on a configured ``model.base_url``
    over rows that record the canonical URL (``runtime_provider._pool_entry_mode_and_url``) has no serving row."""
    return endpoint_url if _serving(entries, endpoint_url) else None


def sole_credential(entries: list[PooledCredential]) -> bool:
    """DEAD entries never re-enter rotation; at most one other row leaves nothing to rotate to."""
    from agent.credential_pool import STATUS_DEAD

    return sum(1 for e in entries if e.last_status != STATUS_DEAD) <= 1


def active_exhaustion(entry: PooledCredential, *, now: float, sole: bool) -> bool:
    """Use the runtime's absolute reset or status-specific TTL without clearing it."""
    from agent.credential_pool import _exhausted_until

    until = _exhausted_until(entry, sole_credential=sole)
    return until is not None and now < until


def eligible_pool_entries(entries: list[PooledCredential], *, model: Optional[str] = None,
                          ids: Optional[set[str]] = None) -> list[PooledCredential]:
    """Read-only selection from hydrated rows. Never prune, clear a cooldown or refresh a grant."""
    from agent.credential_pool import (
        AUTH_TYPE_API_KEY, AUTH_TYPE_OAUTH, STATUS_DEAD, model_cooldown_until)
    now, sole = time.time(), sole_credential(entries)

    def fit(entry: PooledCredential) -> bool:
        if entry.last_status == STATUS_DEAD or model_cooldown_until(entry, model) is not None:
            return False
        if active_exhaustion(entry, now=now, sole=sole):
            return False
        if entry.auth_type == AUTH_TYPE_API_KEY:
            return bool(entry.runtime_api_key)
        return entry.auth_type != AUTH_TYPE_OAUTH or bool((entry.access_token or "").strip())
    return [e for e in entries if (ids is None or e.id in ids) and fit(e)]


def pick_pool_entry(available: list[PooledCredential], strategy: str) -> PooledCredential:
    from agent.credential_pool import STRATEGY_LEAST_USED, STRATEGY_RANDOM
    if strategy == STRATEGY_RANDOM:
        return random.choice(available)
    if strategy == STRATEGY_LEAST_USED and len(available) > 1:
        return min(available, key=lambda e: e.request_count)
    return available[0]


def borrowed_pool_root(provider: str) -> Optional[Path]:
    """Root auth.json that owns *provider*'s rows when this profile borrows a single-use pool, else None (active store)."""
    from agent.credential_pool import _borrowed_single_use_pool_root, _profile_owns_pool_provider
    from hermes_cli.auth_oauth_grants import uses_single_use_refresh_grants
    if uses_single_use_refresh_grants(provider) and not _profile_owns_pool_provider(provider):
        return _borrowed_single_use_pool_root()
    return None


class CredentialPoolSelectionMixin:
    if TYPE_CHECKING:
        provider: str
        _entries: list[PooledCredential]
        _current_id: Optional[str]
        _persisted_token_pairs: dict[str, tuple[Any, Any]]

        def _find(self, predicate: Callable[[PooledCredential], bool]) -> Optional[PooledCredential]: ...
        def _replace_entry(self, old: PooledCredential, new: PooledCredential) -> None: ...

    # The store's view of each row this pool owns, as last read or written (id -> health stamp), or None while it holds
    # rows it does not own (a profile reading the root's pool through the fallback), whose membership it never decides.
    _store_seen: Optional[dict] = None

    @contextlib.contextmanager
    def _store_synced(self, *, counters: bool = False) -> Iterator[None]:
        """Hold the auth-store lock with this pool's rows brought in line with the store (no-op for a pool it doesn't own).

        A chat holds its pool for hours while other processes change the store. A row this pool saw there and that is
        gone was removed (`hermes auth remove`): it leaves memory, so the next write cannot bring it back. A row whose
        health another process changed since this pool's last look (a session benched it, `hermes auth reset` cleared
        it) takes the newer observation, so a retry never picks a login benched elsewhere; this pool's own decisions
        (a lifted cooldown, a reset) stand. Use counts take the larger value, so a write never puts back older ones;
        ``counters`` also takes the store's order, which other runtimes advance between this pool's loads, and the
        caller's pick and write then happen under the same lock.
        """
        from hermes_cli.auth import _auth_store_lock, _entry_ids, read_credential_pool
        if self._store_seen is None:
            yield
            return
        with _auth_store_lock():
            self._adopt_store_rows(_entry_ids(read_credential_pool(self.provider)), counters=counters)
            yield

    @contextlib.contextmanager
    def _refresh_locked(self, timeout_seconds: float) -> Iterator[None]:
        """Hold the store locks a single-use refresh keeps across sync -> POST -> write-back, and the pool lock.

        One order for the two: the pool lock outer, the store locks inner (``_persist``, ``_store_synced``, the 401
        path's refresh). A deferred refresh (``select``'s pending entries, a rotation's replacement) comes in without
        the pool lock and must never block on it while holding the store locks: the holder may be waiting for them,
        and the two stalled until that waiter's flock timed out. So it waits for the store locks holding nothing (another
        process's POST never stalls this pool), then only tries the pool lock. On a miss, or when this pool's own
        traffic keeps the store locks busy, it takes the ordered path, the pool lock and then the store locks, instead
        of retrying (that starved it); the caller re-reads the row inside, so a peer's rotation in between is adopted.
        ``_post_outside_pool_lock`` keeps the same rule across the POST.
        """
        state = self.__dict__.setdefault("_refresh_tl", threading.local())
        outer = getattr(state, "stores", None)
        try:  # a short first wait: back-to-back pool-lock holders out-poll the flock and starved it for as long
            stores = self._enter_store_locks(1.0)  # as their traffic lasted
        except TimeoutError:
            stores = None
            if self._lock.acquire(blocking=False):  # an idle pool: another process holds the store, so wait for it
                self._lock.release()                # holding nothing
                stores = self._enter_store_locks(timeout_seconds)
        if stores is None or not self._lock.acquire(blocking=False):
            if stores is not None:
                stores.close()
            self._lock.acquire()
            try:
                stores = self._enter_store_locks(timeout_seconds)
            except BaseException:
                self._lock.release()
                raise
        state.stores, state.timeout = stores, timeout_seconds
        try:
            yield
        finally:
            self._lock.release()
            state.stores.close()  # the stack ``_regain_pool_lock`` may have replaced
            state.stores = outer

    def _store_can_save_rotation(self, entry: PooledCredential) -> bool:
        """False when the store this row's rotation is saved to cannot take the save (#162931, #151973).

        A single-use refresh POST spends the stored token; if the save then fails, every reader replays the spent one
        and the provider revokes the login. Probe every file the save targets (root's for a borrowed row, plus the
        ``.anthropic_oauth.json`` a hermes_pkce rotation also commits: root's when borrowed, this home's otherwise) first.
        claude_code commits to the external CLI's file and Nous refreshes through its own store path: not probed.
        """
        from agent.credential_pool import _singleton_target_for_entry
        from hermes_cli import auth as auth_mod
        from hermes_cli.auth_oauth_grants import uses_single_use_refresh_grants
        if self.provider == "nous" or entry.source == "claude_code" or not uses_single_use_refresh_grants(self.provider):
            return True
        root = borrowed_pool_root(self.provider)
        singleton = _singleton_target_for_entry(self, entry)
        if singleton is None and self.provider == "anthropic" and entry.source == "hermes_pkce":
            from agent.anthropic_credentials import _get_hermes_oauth_file
            singleton = _get_hermes_oauth_file()  # where _write_hermes_oauth_credentials writes with no target
        for target in (root or auth_mod._auth_file_path(), *([singleton] if singleton is not None else [])):
            try:
                probe_atomic_write(target, 4096)  # room for the rotated pair, too
            except OSError as exc:
                login = f"hermes -p {get_hermes_home().name} auth add {self.provider}"
                hint = f", or give this profile its own login with '{login}'" if root else ""
                logger.warning(
                    "%s: not refreshing OAuth credential %s: its refresh token is single-use and the rotated one could "
                    "not be saved to %s (%s). Make %s writable%s.",
                    self.provider, entry.label or entry.id[:8], target, exc, target.parent, hint)
                return False
        return True

    def _enter_store_locks(self, timeout_seconds: float) -> contextlib.ExitStack:
        """The active store's lock, then root's when this profile borrows root's single-use rows."""
        from agent.credential_pool import _pool_owner_lock
        from hermes_cli.auth import _auth_store_lock
        stores = contextlib.ExitStack()
        try:
            stores.enter_context(_auth_store_lock(timeout_seconds=timeout_seconds))
            stores.enter_context(_pool_owner_lock(self.provider, timeout_seconds))
        except BaseException:
            stores.close()
            raise
        return stores

    def _post_outside_pool_lock(self, entry: PooledCredential, post: Callable[[], _Rotated], *,
                                clear_status: bool = True) -> _Rotated:
        """Run a refresh POST (``post`` returns the rotated entry, None for no rotation) without the pool lock it took.

        Pool consumers keep working during the POST. Afterwards the pool lock is only tried: if a holder is waiting for
        the store locks, the new pair is saved without the pool lock first (the spent token must never be the one on
        disk once the store locks drop), then the locks are retaken in order. A failed save is not fatal: the caller
        keeps the rotated pair in memory and writes it again holding both locks. A caller that already held the pool
        lock (the 401 path) keeps it throughout.
        """
        state = self.__dict__.get("_refresh_tl")
        if state is None or getattr(state, "stores", None) is None:
            return post()
        self._lock.release()
        try:
            rotated = post()
        except BaseException:
            self._regain_pool_lock(state)
            raise
        if not self._lock.acquire(blocking=False):
            if rotated is not None:
                self._save_rotation_unlocked(entry, rotated, clear_status=clear_status)
            self._regain_pool_lock(state)
        return rotated

    def _save_rotation_unlocked(self, entry: PooledCredential, rotated: PooledCredential, *,
                                clear_status: bool) -> None:
        """Save a POST's rotated pair before the pool lock is back; ``clear_status`` lifts the row's status too."""
        from agent.credential_pool import _MARK_OK, persist_pool_entries
        from hermes_cli.auth import _entry_ids, read_credential_pool
        saved = replace(rotated, **_MARK_OK) if clear_status else rotated
        try:
            # ``saved`` may predate a reorder (the pre-POST sync takes token pairs, not priorities). The refresh still
            # holds the store locks, so the stored priority read here is the one this write keeps.
            stored = _entry_ids(read_credential_pool(saved.provider)).get(saved.id, {}).get("priority")
            if isinstance(stored, int) and not isinstance(stored, bool):
                saved = replace(saved, priority=stored)
            persist_pool_entries(self.provider, [saved.to_dict()], status_cleared_ids=[saved.id] if clear_status else None,
                                 token_bases={saved.id: (entry.access_token, entry.refresh_token)},
                                 preserve_disk_order=True)
            self._sync_device_code_entry_to_auth_store(saved, spent=entry.refresh_token)
        except OSError as exc:  # disk full, a lock timeout: the caller keeps the pair and saves it again
            logger.warning("%s pool: saving a rotated pair before retaking the pool lock failed: %s",
                           self.provider, exc)

    def _regain_pool_lock(self, state: threading.local) -> None:
        """Retake the pool lock released for a POST: drop the store locks, wait for it holding nothing, retake them."""
        if self._lock.acquire(blocking=False):
            return
        state.stores.close()
        self._lock.acquire()
        state.stores = self._enter_store_locks(state.timeout)

    def _borrowed_root_for_entry(self, entry: PooledCredential) -> Optional[Path]:
        from agent.credential_pool import _borrowed_single_use_pool_root

        return _borrowed_single_use_pool_root() if entry.id in getattr(self, "_borrowed_root_ids", ()) else None

    def _rows_for_entry(self, entry: PooledCredential) -> list[Any]:
        """The store rows that decide *entry*; a cached borrowed row reads the root's slice and sees no rows once
        the profile has its own (a new profile pool shadows the cached root selection)."""
        from agent.credential_pool.pool import read_credential_pool  # the binding the pool itself reads through

        if entry.id not in getattr(self, "_borrowed_root_ids", ()):
            return read_credential_pool(self.provider)
        rows, borrowed = read_credential_pool_slice(self.provider)
        return identify_borrowed_pool_rows(self.provider, rows) if borrowed else []

    def _refresh_selection_is_current(self, entry: PooledCredential) -> bool:
        """Check live membership and revalidate a borrowed grant before the POST."""
        from agent.credential_pool import _TOKENS_SINGLETON_PROVIDERS, _load_auth_store, _store_owns_pool_provider
        from hermes_cli.auth import _provider_state_in

        live = self._find(lambda row: row.id == entry.id)
        if live is None:
            return False  # e.g. add_entry replaced this borrowed pool while a deferred refresh waited
        if entry.id not in getattr(self, "_borrowed_root_ids", ()):
            return True
        store = _load_auth_store()
        tokens = (_provider_state_in(store, self.provider) or {}).get("tokens")
        shadowed = _store_owns_pool_provider(store, self.provider) or (
            entry.source == "device_code" and self.provider in _TOKENS_SINGLETON_PROVIDERS
            and isinstance(tokens, dict) and bool(tokens.get("access_token") and tokens.get("refresh_token"))
        )
        root = self._borrowed_root_for_entry(entry)
        file_backed = self.provider == "anthropic" and entry.source == "claude_code"
        if not shadowed and root is not None and (file_backed or root_supplies_pool_grant(
                root, self.provider, entry.id, entry.source)):
            return True
        # A request counter can rebuild the row without changing its grant. Don't discard
        # a replacement login with a different pair just because it reused the row ID.
        if (live.source, live.access_token, live.refresh_token) == (entry.source, entry.access_token, entry.refresh_token):
            self._entries[:] = [row for row in self._entries if row is not live]
            if self._current_id == entry.id:
                self._current_id = None
        return False

    def _sync_entry_from_pool_store(self, entry: PooledCredential) -> PooledCredential:
        """Adopt a token pair rotated by another pool instance (anthropic, openai-codex, xai-oauth).

        Re-reads the exact persisted row while the shared cross-process auth-store lock is held: direct
        integrations load a fresh pool per request, so their in-memory locks cannot protect a refresh token
        across instances. Manual Codex rows never write back to the singleton (#39236, #139727).
        Anthropic's Claude Code rows keep secrets out of the store; don't adopt their blank pairs.
        """
        from agent.credential_persistence import is_borrowed_credential_source
        from agent.credential_pool import PooledCredential, STATUS_DEAD, STATUS_EXHAUSTED
        from hermes_cli.auth_plugin_providers import plugin_refresh_hook
        from hermes_cli.auth import AuthError, _credential_token_pair

        if self.provider not in _POOL_ROW_SYNC_DISPLAY and plugin_refresh_hook(self.provider) is None:
            return entry
        is_xai = self.provider == "xai-oauth"
        display = _POOL_ROW_SYNC_DISPLAY.get(self.provider, self.provider)
        if self.provider == "anthropic" and is_borrowed_credential_source(entry.source, self.provider):
            return entry
        try:
            persisted = persisted_row(self._rows_for_entry(entry), entry.id)
            if not persisted:
                return entry
            disk_pair = _credential_token_pair(persisted)
            live = self._find(lambda e: e.id == entry.id) or entry
            # Our failed save can leave the spent generation on disk; don't adopt it as a peer's rotation.
            if self._persisted_token_pairs.get(entry.id) == disk_pair != (live.access_token, live.refresh_token):
                return live
            # A blank disk pair is still a known generation, even if we don't adopt it.
            self._persisted_token_pairs[entry.id] = disk_pair
            stored = PooledCredential.from_dict(self.provider, persisted)
            if (self.provider == "openai-codex" and entry.id in getattr(self, "_borrowed_root_ids", ())
                    and singleton_predates_entry(persisted, live)):
                return live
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
        except (AuthError, OSError, TypeError, ValueError) as exc:
            logger.debug("Failed to sync %s OAuth entry from credential pool: %s", display, exc)
        return entry

    _sync_anthropic_entry_from_pool_store = _sync_entry_from_pool_store

    # ---- the Codex early-reopen quota probe (#43747) ----------------------

    def _codex_quota_probe_eligible(self, entry: PooledCredential) -> bool:
        """A Codex row in a 429/quota-shaped cooldown, the only kind the early-reopen probe asks about."""
        from agent.credential_pool import STATUS_EXHAUSTED
        from hermes_cli import auth as auth_mod
        return (self.provider == "openai-codex" and entry.last_status == STATUS_EXHAUSTED
                and auth_mod._is_codex_rate_limit_shaped(
                    entry.last_error_code, entry.last_error_reason, entry.last_error_message, entry.failure_reason))

    def _codex_probe_needs_grant(self, entry: PooledCredential) -> bool:
        """The probe would ask with an expired token: rotate the row's grant first (#89415).

        An exhausted row is skipped by the refresh chain, so its stored token has usually expired by probe time and
        the usage endpoint answers 401 -> None -> cooldown kept. The rotation spends a single-use refresh token, so
        it is deferred to ``_refresh_cooling_codex_grant`` outside the pool lock, never POSTed here.
        """
        from hermes_cli.auth_codex import _codex_probe_refresh_due
        return self._codex_quota_probe_eligible(entry) and _codex_probe_refresh_due(
            entry.access_token, entry.refresh_token)

    def _codex_quota_restored_upstream(
        self, entry: PooledCredential, pending: Optional[list[PooledCredential]] = None,
    ) -> bool:
        """Live-check whether an exhausted Codex entry's quota reset early.

        A Codex 429 persists a ``last_error_reset_at`` that can be days out (weekly windows), but the window can
        reopen before then (redeemed reset, plan upgrade, OpenAI reset). The probe is throttled per token (5 min),
        so it is safe on the hot selection path. It never refreshes: an expired token goes through
        ``_refresh_cooling_codex_grant`` first.
        """
        from hermes_cli import auth as auth_mod
        from hermes_cli.auth_codex import _codex_pool_route_base_url, _ProbeAuth
        if not self._codex_quota_probe_eligible(entry) or not entry.access_token:
            return False
        # The row keeps the canonical URL; a gateway key belongs to its route host (#121486). Both calls absorb
        # their own failures (an unreadable config, a network error) and answer "not restored".
        outcome = auth_mod._probe_codex_quota_restored(
            entry.access_token, base_url=_codex_pool_route_base_url(entry.base_url))
        if outcome is _ProbeAuth.REJECTED and pending is not None and entry.refresh_token:
            pending.append(entry)  # defer the single-use POST until outside the pool lock
        return outcome is True

    def _refresh_cooling_codex_grant(self, entry: PooledCredential) -> None:
        """Rotate a quota-cooling Codex row's expired grant for the probe, keeping its cooldown.

        The ``_refresh_entry`` transaction: store locks, re-read the row, POST outside the pool lock, compare-and-swap
        write-back. Pool instances and processes probing one row then spend its single-use refresh token once; the
        others re-read the rotated pair and skip the POST. A failed POST reserves the probe throttle instead of
        benching the row (``_refresh_expired_codex_probe_token``).
        """
        from agent.credential_pool import STATUS_EXHAUSTED
        from hermes_cli import auth as auth_mod
        from hermes_cli.auth_codex import _codex_probe_refresh_due, _mark_adopted_codex_retry
        try:
            with self._refresh_locked(self._single_use_refresh_lock_timeout()):
                if not self._refresh_selection_is_current(entry):
                    return
                synced = self._sync_entry_from_pool_store(self._sync_entry_from_auth_store(entry))
                adopted = (synced.access_token, synced.refresh_token) != (entry.access_token, entry.refresh_token)
                if adopted and synced.last_status == STATUS_EXHAUSTED:
                    _mark_adopted_codex_retry(synced.access_token or "")
                    return
                if synced.last_status != STATUS_EXHAUSTED or not _codex_probe_refresh_due(
                        synced.access_token, synced.refresh_token):
                    return  # a peer rotated (or lifted) it, or the throttle holds
                if not self._store_can_save_rotation(synced):
                    return  # never spend a single-use token the owning store can't save (#162931)

                def post() -> Optional[PooledCredential]:
                    fresh = auth_mod._refresh_expired_codex_probe_token(synced.access_token, synced.refresh_token)
                    return replace(synced, access_token=fresh["access_token"], refresh_token=fresh["refresh_token"],
                                   last_refresh=fresh.get("last_refresh") or synced.last_refresh) if fresh else None
                rotated = self._post_outside_pool_lock(synced, post, clear_status=False)
                if rotated is not None:
                    # Onto the live row: a failure recorded on it during the POST outranks this pre-POST copy.
                    live = self._find(lambda e: e.id == synced.id) or synced
                    self._commit_rotation(synced, replace(
                        live, access_token=rotated.access_token, refresh_token=rotated.refresh_token,
                        last_refresh=rotated.last_refresh), clear_status=False)
        except (TimeoutError, OSError):  # a busy store or a failed save: the probe is optional, the request is not
            logger.debug("%s pool: renewing a cooling row for the quota probe failed", self.provider, exc_info=True)

    def _adopt_store_rows(self, rows: dict[str, dict[str, Any]], *, counters: bool) -> None:
        seen = self._store_seen or {}
        kept = [_reconciled(e, rows[e.id], counters, health=seen.get(e.id) != _health(rows[e.id])) if e.id in rows else e
                for e in self._entries if e.id in rows or e.id not in seen]
        if self._current_id is not None and self._current_id in seen and self._current_id not in rows:
            self._current_id = None
        self._entries = sorted(kept, key=lambda e: e.priority)
        self._store_seen = seen_in_store(rows.values())

    def _adopt_written_rows(self, written: list[dict[str, Any]]) -> None:
        """After a write: take the rows the store overrode with a peer's newer token pair, and the written order."""
        from agent.credential_pool import PooledCredential
        from hermes_cli import auth as auth_mod
        rows = auth_mod._entry_ids(written)
        read_fingerprints = getattr(self._persisted_token_pairs, "fingerprints", {})
        self._persisted_token_pairs = auth_mod._token_pairs_by_id(written)
        for entry in self._entries:  # the store kept a peer's newer key: this pool still holds the one it read
            if entry.id in read_fingerprints and entry.extra.get("secret_fingerprint") != (
                    self._persisted_token_pairs.fingerprints.get(entry.id)):
                self._persisted_token_pairs.fingerprints[entry.id] = read_fingerprints[entry.id]
        if self._store_seen is not None:
            self._store_seen = seen_in_store(written)
        for entry in self._entries:
            row = rows.get(entry.id)
            pair = self._persisted_token_pairs.get(entry.id, (None, None))
            # Reference-only rows are intentionally secret-free on disk; never dehydrate
            # their live in-memory credential while adopting a concurrent generation.
            if row is None or not any(pair):
                continue
            # Adopt only rows the store overrode with a peer's newer pair; re-hydrating an
            # unchanged row would replace the live object on every ordinary flush.
            if pair != (entry.access_token, entry.refresh_token):
                self._replace_entry(entry, PooledCredential.from_dict(self.provider, row))
        # A write may have kept a newer order on disk: select in that order from now on, not the stale one.
        priorities = {row_id: row.get("priority") for row_id, row in rows.items()}
        self._entries = sorted((
            replace(e, priority=priorities[e.id])
            if isinstance(priorities.get(e.id), int) and priorities[e.id] != e.priority else e
            for e in self._entries), key=lambda e: e.priority)

    def _still_available(self, ids: set[str], model: Optional[str]) -> list[PooledCredential]:
        """The live rows among *ids*, in the pool's order, that are still fit to hand out after a write.

        A write can take the store's newer order and a peer's newer row (a rotated pair, with the status it was given
        there), so rows that passed the availability checks before it are checked again: no refresh, no clearing.
        """
        return eligible_pool_entries(self._entries, model=model, ids=ids)

    def _persist_loaded(self, removed_ids: list[str], *, reordered: bool) -> None:
        """``load_pool``'s write of what loading changed (a new seed, a pruned seeded row, normalized priorities).

        ``reordered``: the order read from the store itself needed normalizing, so this load's order is written. Any
        other load keeps the store's order: it is taken under the store lock first and priorities are made contiguous
        on top of it, so the gap a pruned row leaves never reads as a reason to put back the order this load read.
        A borrowed pool never decides the root's order; its write keeps the root's priorities.
        """
        from agent.credential_pool import _normalize_pool_priorities
        # The pool class supplies the three names ty cannot see from this mixin.
        with self._lock, self._store_synced(counters=not reordered):  # ty: ignore[missing-attribute]
            _normalize_pool_priorities(self.provider, self._entries)  # ty: ignore[missing-attribute]
            self._persist(  # ty: ignore[missing-attribute]
                removed_ids=removed_ids, preserve_disk_order=not reordered and self._store_seen is None)

    def select(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None) -> Optional[PooledCredential]:
        entry, pending_refresh = self._select_under_lock(model=model, endpoint_url=endpoint_url)
        if pending_refresh:
            self._refresh_pending_entries(pending_refresh)
            # Re-select now that the refreshed entries are back in the pool.
            if entry is None:
                entry, _ = self._select_under_lock(model=model, endpoint_url=endpoint_url)
        if entry is not None:
            self._unmatched_rotation_streak = 0
        return entry

    def _select_under_lock(
        self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None,
    ) -> tuple[Optional[PooledCredential], list[PooledCredential]]:
        with self._lock:
            if self._store_seen is None:
                return self._select_unlocked(model=model, endpoint_url=endpoint_url)
            # Refresh due tokens first (network, outside the store lock), then pick and record the pick
            # in one store transaction, so runtimes resolving at once each see the others' uses.
            self._available_entries(clear_expired=True, refresh=True, model=model)
            with self._store_synced(counters=True):
                return self._select_unlocked(model=model, endpoint_url=endpoint_url)

    def _select_unlocked(
        self, *, refresh: bool = True, count: bool = True, model: Optional[str] = None,
        endpoint_url: Optional[str] = None,
    ) -> tuple[Optional[PooledCredential], list[PooledCredential]]:
        """Select the best available entry; returns ``(entry, pending_refresh)``.

        ``count=False`` skips the ``request_count`` bump for selections that are
        not going to serve a request (a forced-refresh target lookup).
        """
        available, pending_refresh = self._available_entries(clear_expired=True, refresh=refresh, model=model)
        available = _serving(available, endpoint_url)
        if not available:
            self._current_id = None
            self._log_no_available_entries()
            return None, pending_refresh

        # The pool recovered; re-arm the throttle so a later re-exhaustion
        # logs immediately.
        self._last_no_entries_log_at = None
        return self._record_pick(self._strategy_pick(available), available, count=count), pending_refresh

    def _rotate_to(
        self, exclude_ids: frozenset = frozenset(), model: Optional[str] = None,
    ) -> Optional[PooledCredential]:
        """The entry a rotation hands out, never one in ``exclude_ids`` (the entries it moves away from).

        A Codex/xAI entry whose access token is expiring is refreshed before it is returned (#142473), or the caller
        retries an expired bearer and gives up; that POST runs outside the pool lock (``_post_outside_pool_lock``),
        and only the entry finally returned is counted as used. An entry whose refresh fails is skipped. Other
        providers' refreshes hold the pool lock across their POST, which would stall every session on this pool, so
        their rows rotate as before and a 401 refreshes them.
        """
        from agent.credential_pool import _TOKENS_SINGLETON_PROVIDERS
        refreshes = self.provider in _TOKENS_SINGLETON_PROVIDERS
        tried, refreshed_ids = set(exclude_ids), set()
        while True:
            # Every pass re-reads the live rows: a row removed or benched during the refresh is never returned.
            with self._lock:
                listed, pending = self._available_entries(clear_expired=True, model=model)
                available = [e for e in listed if e.id not in tried]
                entry = self._strategy_pick(available) if available else None
                # Nothing usable: a cooling Codex row whose expired token the quota probe needs renewed may have
                # reopened, so renew it (outside the lock) and look again.
                renew = [] if entry else [e for e in pending if e.id not in tried and e.id not in refreshed_ids]
                if entry is None and not renew:
                    self._current_id = None
                    self._log_no_available_entries()
                    return None
                if entry is not None and (
                        entry.id in refreshed_ids or not (refreshes and self._entry_needs_refresh(entry))):
                    self._last_no_entries_log_at = None
                    entry = self._record_pick(entry, available)
                    break
            if entry is None:
                self._refresh_pending_entries(renew)
                refreshed_ids.update(e.id for e in renew)
                continue
            if self._refresh_entry(entry, force=False) is None:
                tried.add(entry.id)
            refreshed_ids.add(entry.id)
        logger.info("credential pool: rotated to %s", entry.label or entry.id[:8])
        return entry

    def _rotate_unmatched(self) -> Optional[tuple[frozenset, Optional[str]]]:
        """Plan a rotation that marks nothing when the failed identity matches no entry (None: decline).

        Falling through to current()/_select_unlocked() would bench an innocent healthy key for the full TTL. But
        this must be BOUNDED (#70401): with OAuth-token auth the 401's key hint never matches any
        ``runtime_api_key``, so every retry lands here, nothing is marked, and the caller retries the same dead token
        forever. Cap consecutive no-mark rotations at one lap of the available entries, then surface the error; no
        cooldown is written.
        """
        self._unmatched_rotation_streak += 1
        available_count = len(self._available_entries()[0])
        if self._unmatched_rotation_streak > max(available_count, 1):
            logger.warning(
                "credential pool: failed credential identity matched no %s entry for %d consecutive rotations "
                "(pool size %d) — surfacing the error instead of rotating again",
                self.provider, self._unmatched_rotation_streak, available_count,
            )
            self._unmatched_rotation_streak = 0
            self._current_id = None
            return None
        logger.info(
            "credential pool: failed credential identity matched no %s entry; rotating without marking any "
            "credential exhausted", self.provider,
        )
        self._current_id = None
        if len(self._entries) == 1:
            # A single-entry pool cannot rotate: returning its only entry would report a recovery without changing
            # the credential. Key on pool size, not availability (#127722): with siblings cooling, the one available
            # entry still differs from the unmatched failed identity, and repeats stay bounded by the cap above.
            self._unmatched_rotation_streak = 0
            return None
        return frozenset(), None

    def _strategy_pick(self, available: list[PooledCredential]) -> PooledCredential:
        return pick_pool_entry(available, self._strategy)

    def _record_pick(self, entry: PooledCredential, available: list[PooledCredential], *, count: bool = True) -> PooledCredential:
        from agent.credential_pool import STRATEGY_ROUND_ROBIN
        # Count the selection under every strategy: the counter is ``least_used``'s baseline. A pool
        # that owns its rows saves it now, so the next runtime (a new chat, a one-shot run) starts from
        # it; a borrowed pool keeps it in memory rather than copying the root's rows into the profile.
        if count:
            entry = self._adopt(entry, persist=False, request_count=entry.request_count + 1)
        rotate = self._strategy == STRATEGY_ROUND_ROBIN and len(available) > 1
        if rotate:
            rotated = [candidate for candidate in self._entries if candidate.id != entry.id]
            rotated.append(replace(entry, priority=len(self._entries) - 1))
            self._entries = [replace(candidate, priority=idx) for idx, candidate in enumerate(rotated)]
        if rotate or (count and self._store_seen is not None):
            # A round-robin rotation is a deliberate reorder; a counted pick keeps the order on disk.
            self._persist(preserve_disk_order=not rotate)
            entry = self._find(lambda candidate: candidate.id == entry.id) or entry
        self._current_id = entry.id
        return entry

    def choose(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None,
               as_called: AsCalled = None) -> Optional[PooledCredential]:
        """The entry ``select`` would pick now, without counting it, rotating the pool, refreshing a token
        or saving anything; ``commit`` records it once its key is actually used. Under ``random`` a later
        ``select`` may pick another entry."""
        with self._lock:
            available = _serving(self._available_entries(model=model)[0], endpoint_url, as_called)
            return self._strategy_pick(available) if available else None

    def commit(self, credential_id: str, *, model: Optional[str] = None, endpoint_url: Optional[str] = None,
               as_called: AsCalled = None) -> Optional[PooledCredential]:
        """Record a ``choose`` result as used: its request count and the round-robin order move the way
        ``select`` moves them. None when the entry is no longer available."""
        with self._lock, self._store_synced(counters=True):
            available = _serving(self._available_entries(clear_expired=True, model=model)[0], endpoint_url, as_called)
            entry = next((e for e in available if e.id == credential_id), None)
            if entry is None:
                return None
            self._last_no_entries_log_at = None
            return self._record_pick(entry, available)

    def peek(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None) -> Optional[PooledCredential]:
        from agent.credential_pool import credential_pool_entry_serves_endpoint
        with self._lock:  # the current entry, else the first available; with ``model``: the current one if available
            current = self._current_unlocked()
            if current is not None and model is None and (
                endpoint_url is None or credential_pool_entry_serves_endpoint(current, endpoint_url)
            ):
                return current
            available = _serving(self._available_entries(model=model)[0], endpoint_url)
            return next((e for e in available if current and e.id == current.id), next(iter(available), None))

    def reclaim(self, credential_id: str, *, model: Optional[str] = None) -> Optional[PooledCredential]:
        """Entry *credential_id* once its cooldown has lifted (cleared and token-refreshed the way ``select`` would), else
        ``None``. Never bumps ``request_count`` or round-robin order: a live session asking "may I go back?" every turn is
        not a request. Answered from rows brought in line with the store, like ``select``'s pick, so a login another
        process removed (``hermes auth remove``) or benched since this pool loaded is never handed back."""
        with self._lock:
            pending = self._available_entries(clear_expired=True, refresh=True, model=model)[1]
        if any(e.id == credential_id for e in pending):
            self._refresh_pending_entries([e for e in pending if e.id == credential_id])
        with self._lock, self._store_synced():
            available = self._available_entries(clear_expired=True, refresh=True, model=model)[0]
        return next((e for e in available if e.id == credential_id), None)



def _health(row: dict[str, Any]) -> tuple:
    cooldowns = row.get("model_cooldowns")  # a model-only 429 changes nothing else on the row
    return (row.get("last_status"), row.get("last_status_at"), row.get("status_cleared_at"),
            tuple(sorted(cooldowns.items())) if isinstance(cooldowns, dict) else None)


def persisted_row(rows, entry_id: str) -> dict[str, Any]:
    """The row *entry_id* among stored pool *rows* (``read_credential_pool(provider)``), or ``{}``."""
    return next((row for row in rows if isinstance(row, dict) and row.get("id") == entry_id), {})


class TokenBases(dict):
    """Row id -> token pair a pool last read from the store, plus ``fingerprints``: row id -> the borrowed-secret
    fingerprint it read (those rows store no token), the version its next write is compared against."""

    def __init__(self, pairs: dict[str, tuple[Any, Any]], fingerprints: dict[str, str]) -> None:
        super().__init__(pairs)
        self.fingerprints = fingerprints


def seen_in_store(rows) -> dict[str, tuple]:
    """``_store_seen`` for the store *rows* a pool was loaded from or wrote."""
    return {row["id"]: _health(row) for row in rows if isinstance(row, dict) and row.get("id")}


# Row ``extra`` keys that size a status's cooldown (the verdict, its kind and repeat count): they travel with
# the status, or another process's adopted 30s throttle bench would read as the kindless hour.
POOL_STATUS_EXTRA_FIELDS = ("failure_reason", "cooldown_kind", "transient_strikes", "transient_at")


def with_disk_status(row: dict[str, Any], disk_entry: dict[str, Any]) -> dict[str, Any]:
    """*row* with *disk_entry*'s status and the extra keys sizing it (absent on disk: dropped, not nulled)."""
    from hermes_cli.auth import _POOL_STATUS_FIELDS
    merged = {**row, **{f: disk_entry.get(f) for f in _POOL_STATUS_FIELDS}}
    for field in POOL_STATUS_EXTRA_FIELDS:
        if field in disk_entry:
            merged[field] = disk_entry[field]
        else:
            merged.pop(field, None)
    return merged


def _reconciled(entry: PooledCredential, row: dict[str, Any], counters: bool, *, health: bool) -> PooledCredential:
    """*entry* with the store *row*'s health when another process changed it (``health``) and its observation is the
    newer one, the larger use count, and with ``counters`` its place in the order (a plain write keeps its own
    round-robin move)."""
    from agent.credential_pool_timestamps import _parse_absolute_timestamp
    from hermes_cli.auth import _POOL_STATUS_FIELDS, _merge_disk_cooldown_state
    updates: dict[str, Any] = {}
    if health:
        merged = _merge_disk_cooldown_state(entry.to_dict(), row, entry.provider)
        status = {f: merged.get(f) for f in _POOL_STATUS_FIELDS}
        status["last_status_at"] = _parse_absolute_timestamp(status["last_status_at"])
        if (status["last_status"], status["last_status_at"]) != (entry.last_status, entry.last_status_at):
            sizing = {f: merged[f] for f in POOL_STATUS_EXTRA_FIELDS if f in merged}
            updates = {**status, "extra": {**{k: v for k, v in entry.extra.items() if k not in POOL_STATUS_EXTRA_FIELDS},
                                           **sizing}}
        # Model cooldowns are health too: another pool's model-only 429 benches the model here as well, and a
        # `hermes auth reset` run elsewhere cleared this pool's (#148937), which a later write must not put back.
        cooldowns = merged.get("model_cooldowns") or None
        if cooldowns != (entry.model_cooldowns or None):
            updates["model_cooldowns"] = cooldowns
            updates["model_cooldown_kinds"] = merged.get("model_cooldown_kinds") or None
        cleared = _parse_absolute_timestamp(row.get("status_cleared_at"))
        if cleared and cleared > (entry.status_cleared_at or 0.0):
            updates["status_cleared_at"] = cleared
    if int(row.get("request_count") or 0) > entry.request_count:  # counts only grow: never write older ones back
        updates["request_count"] = int(row["request_count"])
    if counters and int(row.get("priority", entry.priority) or 0) != entry.priority:  # unchanged: keep the live object
        updates["priority"] = int(row.get("priority", entry.priority) or 0)
    return replace(entry, **updates) if updates else entry
