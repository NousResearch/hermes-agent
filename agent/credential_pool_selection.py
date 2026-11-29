"""Credential selection for ``CredentialPool``: ``select`` (rotates and counts), ``choose`` plus
``commit`` (the same choice, recorded only once the key is used) and ``peek`` (reads only)."""
from __future__ import annotations

import contextlib
import random
from dataclasses import replace
from typing import Any, Callable, Iterator, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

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

    def _adopt_store_rows(self, rows: dict[str, dict[str, Any]], *, counters: bool) -> None:
        seen = self._store_seen
        kept = [_reconciled(e, rows[e.id], counters, health=seen.get(e.id) != _health(rows[e.id])) if e.id in rows else e
                for e in self._entries if e.id in rows or e.id not in seen]
        if self._current_id is not None and self._current_id in seen and self._current_id not in rows:
            self._current_id = None
        self._entries = sorted(kept, key=lambda e: e.priority)
        self._store_seen = seen_in_store(rows.values())

    def _adopt_written_rows(self, written: list[dict[str, Any]]) -> None:
        """After a write: adopt the rows' use counts, labels and a peer's newer token pair."""
        from agent.credential_pool import PooledCredential
        from hermes_cli import auth as auth_mod
        rows = auth_mod._entry_ids(written)
        self._persisted_token_pairs = auth_mod._token_pairs_by_id(written)
        if self._store_seen is not None:
            self._store_seen = seen_in_store(written)
        for entry in self._entries:
            row = rows.get(entry.id)
            if row is None:
                continue
            updated = replace(
                entry,
                request_count=row.get("request_count", entry.request_count),
                label=row.get("label", entry.label),
            )
            if updated != entry:
                self._replace_entry(entry, updated)
                entry = updated
            pair = self._persisted_token_pairs.get(entry.id, (None, None))
            # Reference-only rows are intentionally secret-free on disk; never dehydrate
            # their live in-memory credential while adopting a concurrent generation.
            if not any(pair):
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
            # #72413: a round-robin rotation is an authoritative reorder; every other
            # write preserves the newer on-disk order instead of rewriting it from
            # stale state.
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
