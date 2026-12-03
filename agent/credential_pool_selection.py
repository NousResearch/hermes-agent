"""Credential selection for ``CredentialPool``: ``select`` (rotates and counts), ``choose`` plus
``commit`` (the same choice, recorded only once the key is used) and ``peek`` (reads only)."""
from __future__ import annotations

import contextlib
import logging
import random
import threading
from dataclasses import replace
from typing import Any, Callable, Iterator, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

# The pool's own logger: rotation lines read as one subsystem in the log.
logger = logging.getLogger("agent.credential_pool")

# Maps a row's stored base URL to the URL a client built from it calls (MiniMax rows store
# ``/anthropic``; a chat-completions client calls the ``/v1`` sibling).
AsCalled = Optional[Callable[[str], str]]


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


class CredentialPoolSelectionMixin:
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

    def _post_outside_pool_lock(self, entry: PooledCredential, post: Callable[[], PooledCredential]) -> PooledCredential:
        """Run a refresh POST (``post`` returns the rotated entry) without the pool lock this refresh took.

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
            from agent.credential_pool import _MARK_OK, logger, persist_pool_entries
            saved = replace(rotated, **_MARK_OK)
            try:
                persist_pool_entries(self.provider, [saved.to_dict()], status_cleared_ids=[saved.id],
                                     token_bases={saved.id: (entry.access_token, entry.refresh_token)})
                self._sync_device_code_entry_to_auth_store(saved, spent=entry.refresh_token)
            except OSError as exc:  # disk full, a lock timeout: the caller keeps the pair and saves it again
                logger.warning("%s pool: saving a rotated pair before retaking the pool lock failed: %s",
                               self.provider, exc)
            self._regain_pool_lock(state)
        return rotated

    def _regain_pool_lock(self, state: threading.local) -> None:
        """Retake the pool lock released for a POST: drop the store locks, wait for it holding nothing, retake them."""
        if self._lock.acquire(blocking=False):
            return
        state.stores.close()
        self._lock.acquire()
        state.stores = self._enter_store_locks(state.timeout)

    def _adopt_store_rows(self, rows: dict[str, dict[str, Any]], *, counters: bool) -> None:
        seen = self._store_seen
        kept = [_reconciled(e, rows[e.id], counters, health=seen.get(e.id) != _health(rows[e.id])) if e.id in rows else e
                for e in self._entries if e.id in rows or e.id not in seen]
        if self._current_id is not None and self._current_id in seen and self._current_id not in rows:
            self._current_id = None
        self._entries = sorted(kept, key=lambda e: e.priority)
        self._store_seen = seen_in_store(rows.values())

    def _adopt_written_rows(self, written: list[dict[str, Any]]) -> None:
        """After a write: take the rows the store overrode with a peer's newer token pair."""
        from agent.credential_pool import PooledCredential
        from hermes_cli import auth as auth_mod
        rows = auth_mod._entry_ids(written)
        self._persisted_token_pairs = auth_mod._token_pairs_by_id(written)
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
                available = [e for e in self._available_entries(clear_expired=True, model=model)[0]
                             if e.id not in tried]
                entry = self._strategy_pick(available) if available else None
                if entry is None:
                    self._current_id = None
                    self._log_no_available_entries()
                    return None
                if entry.id in refreshed_ids or not (refreshes and self._entry_needs_refresh(entry)):
                    self._last_no_entries_log_at = None
                    entry = self._record_pick(entry, available)
                    break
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
        from agent.credential_pool import STRATEGY_LEAST_USED, STRATEGY_RANDOM
        if self._strategy == STRATEGY_RANDOM:
            return random.choice(available)
        if self._strategy == STRATEGY_LEAST_USED and len(available) > 1:
            return min(available, key=lambda e: e.request_count)
        return available[0]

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
            self._persist()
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



def _health(row: dict[str, Any]) -> tuple:
    return row.get("last_status"), row.get("last_status_at"), row.get("status_cleared_at")


def seen_in_store(rows) -> dict[str, tuple]:
    """``_store_seen`` for the store *rows* a pool was loaded from or wrote."""
    return {row["id"]: _health(row) for row in rows if isinstance(row, dict) and row.get("id")}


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
            updates = status
    if int(row.get("request_count") or 0) > entry.request_count:  # counts only grow: never write older ones back
        updates["request_count"] = int(row["request_count"])
    if counters:
        updates["priority"] = int(row.get("priority", entry.priority) or 0)
    return replace(entry, **updates) if updates else entry
