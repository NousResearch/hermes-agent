"""Caches for ``profiles.list``'s per-profile fields, each keyed on the file(s) it derives from.

The Bots roster polls ``profiles.list`` every 5s PER CONNECTION, and two groups of fields on every
row are recomputed from disk each time even though nothing has changed:

- the **session fields** (``last_session`` / ``worker_session`` / ``canonical_session``) — a
  read-only ``state.db`` open plus a listing query plus the canonical-title lookup, per profile;
- the **ui_meta fields** (``ui_meta`` / ``ui_meta_revisions``) — a second parse of that profile's
  ``profile.yaml``, which the listing body already parsed once for description/display_name.

Both are pure functions of the files they read, so while those files have not moved there is
nothing to recompute: an idle fleet re-derived identical rows every five seconds for every bot.

Signatures carry each file's ``(mtime_ns, size)`` so a write landing inside one mtime tick still
invalidates; ``profile.yaml`` also carries its inode, because the atomic writers rename a temp file
into place. A profile with no store at all is never cached — reading nothing costs nothing, and one
written later must be picked up.

**The recompute floor** (t_6b58ad7b). A store that is being written keeps its mtime inside the
racy window, so its signature can never settle and signature-keyed freshness degrades to
re-reading it on every poll from every connection: on the 2026-12-04 serve box an active gateway
moved every profile's ``state.db`` constantly, every 5s poll recomputed everything, and
``profiles.list`` (≈39% of serve's CPU) starved the 8-worker RPC pool — session resume timed out
and clients retried, multiplying the load. So an untrustworthy signature now reuses the previous
value for up to ``HERMES_ROSTER_MIN_RECOMPUTE_SECONDS`` (default 2.0), and concurrent recomputes of
one profile collapse into one (single-flight: the others wait on the in-flight read instead of
racing it). Freshness is therefore bounded, not immediate: a roster preview can be up to one floor
old. ``invalidate()`` overrides the floor for callers that know better — and since t_bd031f52 production
HAS such callers: :func:`install_preview_invalidation` wraps every session-mutation RPC whose
success means this process just wrote a profile's session store (activation/delete/title/archive,
handoff, create + the three branch methods, undo, compress, foreign import — the audited set is
``_PREVIEW_MUTATING_METHODS``) in the server's dispatch table, so a SUCCESSFUL call drops the
profile's entry on the response path, and the prompt-turn settle drops it separately because its
write lands AFTER ``prompt.submit`` answered. The next poll
therefore reflects THIS process's own writes. Writes made by other processes
(a kanban worker, a CLI run against the profile) stay floor-bound — that bounded staleness is the
design, not an oversight. The whole-roster TTL cache (``hermes_cli/profiles/roster_cache.py``) is
deliberately NOT dropped by these seams: a session write changes no column of the roster walk
(name/path/model/liveness), only this profile's derived fields, so dropping it would re-walk every
profile to update one row.

**Stale-while-revalidate for untrustworthy signatures** (t_defe0b51). The floor alone still paid
the recompute ON the request path once it expired, and on the Dec-11 telemetry window a hot store's
re-read costs 0.7 s warm and tens of seconds cold (multi-GB ``state.db`` + WAL replay under write
churn) — with single-flight waiters piling behind it, ``profiles.list`` mean sat at 11.9 s with p95
pinned at the 30 s histogram ceiling. So when the entry EXISTS but the store's CURRENT signature
is VOLATILE (churning out-of-process, unmatchable to any value), the previous value is served
immediately and the recompute runs on a background thread — at most one per key is ever IN
FLIGHT (every expired read kicks a thread; the losers bounce off the per-key non-blocking
lock, so that is a concurrency bound, not a rate);
that is the same serve-last-known/refresh-off-request shape ``lazy_skill_count`` uses. Freshness for
a churning store is now bounded by one floor PLUS one in-flight recompute instead of requiring a
request to pay for one. A settled (trustworthy) signature that changed still recomputes
synchronously — including the churn-to-settled transition, so a settled store's new data shows on
the very next poll — and a missing entry, including every entry dropped by the invalidation seams,
still computes synchronously, so a write THIS process made is
never hidden behind a background refresh. A floor <= 0 opts OUT of stale serving entirely
(synchronous recompute, immediate freshness) — the same contract ttl <= 0 gives the whole-roster
cache, and what the zero-floor test fixtures rely on.

Only DERIVED values live here. The raw readers keep their uncached contract: ``_read_profile_yaml``
is also used by the ui_meta CAS writer, which reads that document, mutates it and writes it back, and
a stale read there would overwrite a newer file.

This is a module of its own because ``methods_profiles``'s bodies are rebound onto ``server.py``'s
globals (``method_ctx.bind_module``), which COPIES module-level dicts rather than sharing them — a
cache declared there would be written to one copy and read from another.
"""
from __future__ import annotations

import copy
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from tui_gateway._env import env_float
from utils import mtime_is_racy

_log = logging.getLogger(__name__)

# Each keyed by resolved profile path. One entry per profile the roster has painted; a removed
# profile leaves one stale entry, so a cache is dropped whole once it grows past any plausible fleet.
# Entries are ``(signature, fields, monotonic_ts)`` — the ts feeds the recompute floor.
_SESSION_CACHE: dict[str, tuple[tuple, dict, float]] = {}
_UI_META_CACHE: dict[str, tuple[tuple, dict, float]] = {}
# The canonical gateway's rows also depend on who reads them (its owner filter): keyed by
# (profile path, reader).
_READER_SESSION_CACHE: dict[tuple, tuple[tuple, dict, float]] = {}
_MAX_ENTRIES = 512

_STORE_FILES = ("state.db", "state.db-wal")

# Floor: seconds a previous value may serve while the store's signature cannot be trusted (it keeps
# moving). Parsed at import, like the other gateway knobs; tests patch the attribute.
_MIN_RECOMPUTE_SECONDS = env_float("HERMES_ROSTER_MIN_RECOMPUTE_SECONDS", 2.0)

# Sentinel signature for "a store exists but moved inside the racy window": its value is still
# usable for the floor window, but VOLATILE == VOLATILE must never read as "fresh".
VOLATILE = ("volatile",)

# Single-flight: one compute per cache key at a time; the others wait and reuse. Keyed by
# id(cache) — the caches are module-lifetime dicts, so their ids are stable.
_FLIGHT_LOCKS: dict[int, dict] = {}
_FLIGHT_LOCKS_LOCK = threading.Lock()

# Bumped by every invalidate(): a background refresh that STARTED before an invalidation holds
# pre-write data and must not re-cache it over the entry the invalidation just dropped (the t_bd031f52
# seam contract: a write THIS process made is visible on the next poll). Guarding the refresh's
# store — not the sync path's — keeps the pre-existing sync semantics byte-identical.
_INVALIDATION_GEN = 0


def _flight_lock(cache: dict, key) -> threading.Lock:
    with _FLIGHT_LOCKS_LOCK:
        per_cache = _FLIGHT_LOCKS.setdefault(id(cache), {})
        lock = per_cache.get(key)
        if lock is None:
            if len(per_cache) >= _MAX_ENTRIES:
                per_cache.clear()  # a dropped lock only costs a duplicated read
            per_cache[key] = lock = threading.Lock()
        return lock


def _file_parts(path: Path, *, with_inode: bool = False) -> Optional[tuple]:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (path.name, stat.st_mtime_ns, stat.st_size) + ((stat.st_ino,) if with_inode else ())


def _usable(hit, signature, floor: float, now: float) -> bool:
    """May this hit be served instead of recomputing? True on a trustworthy signature match,
    or while the floor hides an untrustworthy (volatile / changed) signature."""
    if hit is None:
        return False
    sig, _fields, at = hit
    if signature != VOLATILE and sig == signature:
        return True
    return floor > 0 and (now - at) < floor


def _refresh_value(cache: dict, key, sig_fn, compute: Callable[[], dict],
                   copier: Callable[[dict], dict], signature, gen: int) -> None:
    """Recompute *key* off the request path (stale-while-revalidate, see module docstring). Shares
    the per-key in-flight lock with the synchronous path: if a request is computing right now, or
    another refresh holds the lock, this one yields — that writer populates the entry anyway. The
    signature is re-probed at refresh time; the caller's snapshot is already stale."""
    lock = _flight_lock(cache, key)
    if not lock.acquire(blocking=False):
        return
    try:
        sig = sig_fn() if sig_fn is not None else signature
        fields = compute()
        if _INVALIDATION_GEN != gen:  # a mutation landed mid-refresh: the next read re-syncs, don't re-cache stale
            return
        if sig is None:  # the store vanished: an entry keyed on nothing must not linger
            cache.pop(key, None)
            return
        if len(cache) >= _MAX_ENTRIES:
            cache.clear()
        entry = (sig, copier(fields), time.monotonic())
        cache[key] = entry
        if _INVALIDATION_GEN != gen and cache.get(key) is entry:
            # The check above and this store are NOT atomic against invalidate() (a different
            # lock): an invalidation landing between them just dropped, as stale, an entry our
            # pre-write copy would silently re-create. Re-check after the store and undo our own
            # write. Identity-guarded: if a fresher compute already replaced the entry, that one
            # is post-write and stays; a spurious pop of OUR entry costs one recompute, keeping
            # it would hide this process's write behind the floor (docstring claim).
            cache.pop(key, None)
    except Exception:  # health: allow BLE001 -- a failed refresh keeps serving the previous value; the next expired read retries
        _log.debug("roster cache background refresh failed for %s", key, exc_info=True)
    finally:
        lock.release()


def _schedule_refresh(cache: dict, key, sig_fn, compute: Callable[[], dict],
                      copier: Callable[[dict], dict], signature) -> None:
    """At most one recompute per key is ever IN FLIGHT (the non-blocking lock inside: every
    expired read kicks a thread, the losers bounce off that lock — a concurrency bound, not a
    rate). Thread-per-kick matches the off-request refresh precedent in ``hermes_cli.profiles``
    (lazy skill counts); spawn_context_thread so the refresh keeps the caller's profile scope
    (ContextVars do not cross a bare Thread) — same seam the tui_gateway off-request threads use.
    A launch that fails (thread/memory pressure) is swallowed here, never raised into the poll
    that kicked it: the caller serves the previous value and the next expired read re-kicks."""
    try:
        from agent.memory_provider import spawn_context_thread  # late import: roster-path boot closure
        spawn_context_thread(_refresh_value, name="roster-cache-refresh",
                             args=(cache, key, sig_fn, compute, copier, signature,
                                   _INVALIDATION_GEN)).start()
    except Exception:  # health: allow BLE001 -- a kick that cannot launch must degrade to serving the previous value; failing the poll would make the refresh path the outage this cache exists to end
        _log.debug("roster cache refresh could not start for %s; serving the previous value "
                   "and re-kicking on the next expired read", key, exc_info=True)


def _cached(cache: dict, key, signature: Optional[tuple], compute: Callable[[], dict],
            copier: Callable[[dict], dict], floor: Optional[float] = None,
            sig_fn: Optional[Callable[[], Optional[tuple]]] = None) -> dict[str, Any]:
    """``compute()``'s fields, reused while *signature* holds or (for a store that keeps
    moving) for up to *floor* seconds. No signature — no store to key on — means no cache:
    the read is nearly free and a store created later must not hide behind the floor.

    Stale-while-revalidate: a VOLATILE signature with an existing entry serves the previous value
    and refreshes in the background (a poll never waits on a churning store); a settled signature
    that changed, or a missing entry, still recomputes on this thread. A floor <= 0 opts OUT of
    stale serving (synchronous recompute, the zero-floor fixtures' immediate-freshness contract) —
    same shape as ttl<=0 disabling the roster cache."""
    if signature is None:
        return compute()
    fl = _MIN_RECOMPUTE_SECONDS if floor is None else floor
    hit = cache.get(key)
    if hit is not None:
        if _usable(hit, signature, fl, time.monotonic()):
            return copier(hit[1])
        if signature == VOLATILE and fl > 0:
            _schedule_refresh(cache, key, sig_fn, compute, copier, signature)
            return copier(hit[1])
    with _flight_lock(cache, key):
        # Double-check: the flight we waited on may have just produced this entry.
        hit = cache.get(key)
        if hit is not None:
            if _usable(hit, signature, fl, time.monotonic()):
                return copier(hit[1])
            if signature == VOLATILE and fl > 0:
                _schedule_refresh(cache, key, sig_fn, compute, copier, signature)
                return copier(hit[1])
        fields = compute()
        if len(cache) >= _MAX_ENTRIES:
            cache.clear()
        cache[key] = (signature, copier(fields), time.monotonic())
        return fields


def store_signature(profile_path: str | Path) -> Optional[tuple]:
    """``(name, mtime_ns, size)`` per session-store file; :data:`VOLATILE` while a file's mtime
    is fresh enough that a same-tick, same-size WAL rewrite could still hide behind it; None
    when the profile has no store at all.

    The pair the change watcher already trusts for ``sessions.changed``. VOLATILE still feeds the
    cache above — with the floor, not with freshness — because a busy gateway keeps a store racy
    forever and freshness alone there means never caching anything.
    """
    base = Path(profile_path)
    parts = [p for p in (_file_parts(base / name) for name in _STORE_FILES) if p is not None]
    # Our own read-only open creates an EMPTY -wal sidecar on a store that never had one; it
    # carries no frames, so it must not read as "the store moved" on the very next poll.
    parts = [p for p in parts if not (p[0].endswith("-wal") and p[2] == 0)]
    if not parts:
        return None
    if any(mtime_is_racy(p[1]) for p in parts):
        return VOLATILE
    return tuple(parts)


def profile_yaml_signature(profile_dir: str | Path) -> Optional[tuple]:
    """``(name, mtime_ns, size, inode)`` of the profile's ``profile.yaml``, or None when absent."""
    return _file_parts(Path(profile_dir) / "profile.yaml", with_inode=True)


def cached_session_fields(profile_path: str | Path, compute: Callable[[], dict],
                          signature: Optional[tuple] = None) -> dict[str, Any]:
    """``compute()``'s fields, reused while the profile's session store has not moved (plus the
    recompute floor for a store that keeps moving). *signature* is a test seam."""
    sig = store_signature(profile_path) if signature is None else signature
    return _cached(_SESSION_CACHE, str(profile_path), sig, compute, dict,
                   sig_fn=lambda: store_signature(profile_path))


def cached_reader_session_fields(profile_path: str | Path, reader: tuple,
                                 compute: Callable[[], dict]) -> dict[str, Any]:
    """``cached_session_fields`` for fields that also depend on *reader*, a hashable principal key."""
    return _cached(_READER_SESSION_CACHE, (str(profile_path), reader), store_signature(profile_path),
                   compute, dict, sig_fn=lambda: store_signature(profile_path))


def cached_ui_meta_fields(profile_dir: str | Path, compute: Callable[[], dict]) -> dict[str, Any]:
    """``compute()``'s fields, reused while the profile's ``profile.yaml`` has not changed.

    Copied deeply: ``ui_meta`` is a nested mapping the caller hands to a client. No floor:
    ``profile.yaml`` signatures are trustworthy (inode-inclusive) and rewrite rarely, so the
    churn this floor exists to damp cannot happen here; single-flight still applies.
    """
    return _cached(_UI_META_CACHE, str(profile_dir), profile_yaml_signature(profile_dir),
                   compute, copy.deepcopy, floor=0.0)


def invalidate(profile_path: str | Path | None = None) -> None:
    """Drop one profile's caches, or all of them. Tests and mutation hooks call this directly;
    production write seams use :func:`invalidate_after_store_write`. Also the override when a
    caller must see the store's current state right now (the floor otherwise bounds staleness).

    A path is dropped under its GIVEN spelling AND its resolved spelling: callers derive the same
    home different ways (roster row path, ``ProfileScope.profile_dir``, ``HERMES_HOME``), and a
    symlinked home must not silently turn targeted invalidation into a no-op."""
    global _INVALIDATION_GEN
    with _FLIGHT_LOCKS_LOCK:
        _INVALIDATION_GEN += 1  # after this, in-flight background refreshes must not re-cache
    if profile_path is None:
        for cache in (_SESSION_CACHE, _UI_META_CACHE):
            cache.clear()
        _READER_SESSION_CACHE.clear()
        return
    spellings = {str(profile_path)}
    try:
        spellings.add(str(Path(profile_path).expanduser().resolve(strict=False)))
    except (OSError, RuntimeError):  # exotic unresolvable path: only the given spelling can hit
        pass
    for cache in (_SESSION_CACHE, _UI_META_CACHE):
        for key in spellings:
            cache.pop(key, None)
    for key in [k for k in _READER_SESSION_CACHE if k[0] in spellings]:
        _READER_SESSION_CACHE.pop(key, None)


def invalidate_after_store_write(profile_path: str | Path) -> None:
    """Production seam: call after THIS process has written a profile's session store (activated,
    saved or mutated a session in it) so the next ``profiles.list`` poll reflects the write instead
    of waiting out the recompute floor — see the module docstring for the wired seams and what
    stays bounded.

    Never raises: preview freshness must not break a turn or an RPC that already succeeded, and a
    miss here degrades exactly to the bounded floor staleness this cache exists to provide."""
    try:
        invalidate(profile_path)
    except Exception:  # health: allow BLE001 -- deliberate never-raises seam; the fallback is the documented floor-bounded staleness
        _log.debug("roster preview invalidation failed for %s", profile_path, exc_info=True)


# Session-mutation RPCs whose SUCCESSFUL response means a profile's session store just moved.
# Adding an RPC that can change last_session / worker_session / canonical_session means adding
# its name here — and the wiring test asserts every name here is actually wrapped in the live
# dispatch table, so a late-registering module that forgets to self-wrap fails the suite.
# Audited against the full registry; the exclusions are deliberate: ``session.activate`` touches
# only the in-memory last_active, ``session.save`` is a read-only export, cwd.set / set_hidden /
# message.react / handoff.fail / spawn_tree.save write columns, reaction rows, coordination rows
# or JSON files that the three preview fields never read, and close/interrupt add no store write
# beyond the turn the prompt-turn settle seam already drops.
_PREVIEW_MUTATING_METHODS = frozenset({
    "session.resume", "session.delete", "session.title", "session.archive", "handoff.request",
    # The create/branch families persist rows IN-CALL: seeded children and remote drafts write at
    # create time (#93959), and _persist_branch writes the branch row + title into the PARENT's
    # profile store before answering.
    "session.create", "session.branch_stored", "session.branch", "session.branch_whole",
    # Rewind commits the row truncation before memory is installed: preview text and message
    # counts of the newest row change on the response.
    "session.undo",
    # Compaction commits its history transaction in-call, and a rotated commit ends the parent
    # row and starts a child — last_session's id flips on the response.
    "session.compress",
    # Opens the profile store as WRITER and imports the browser session's rows before answering.
    # Self-wraps in methods_session_foreign.register: this module registers AFTER methods_profiles
    # in the server's import tail, so the install sweep below cannot see the handler yet.
    "session.foreign.import",
})


def invalidate_for_session_rpc(params: dict, *, method: str = "") -> None:
    """Resolve which profile store a session-mutation RPC just wrote and drop its entries.

    Resolution mirrors the handlers' own store choice: an explicit ``profile`` (registry path),
    else the live session's ``profile_home``, else the launch home. Never raises — same contract
    as :func:`invalidate_after_store_write`."""
    try:
        from tui_gateway.server import _launch_home, _profile_home, _sessions
        home = _profile_home((params.get("profile") or "").strip() or None)
        if home is None:
            session = _sessions.get(str(params.get("session_id") or ""))
            home = (session.get("profile_home") or "") if isinstance(session, dict) else ""
            home = Path(home) if home else _launch_home()
        invalidate_after_store_write(home)
    except Exception:  # health: allow BLE001 -- preview freshness must never break an RPC that already succeeded; a miss degrades to the bounded floor
        _log.debug("roster preview invalidation skipped after %s", method or "session RPC", exc_info=True)


def _wrap_mutation(name: str, handler):
    """Dispatch wrapper: invalidate on a SUCCESSFUL response only. A rejected call wrote
    nothing, and invalidating per-retry would let a 4001 storm recompute a store it never
    touched. Rejections carry ``error``; only successes carry ``result``."""
    def wrapped(rid, params: dict, *args, **kwargs):
        resp = handler(rid, params, *args, **kwargs)
        if isinstance(resp, dict) and "result" in resp and isinstance(params, dict):
            invalidate_for_session_rpc(params, method=name)
        return resp
    wrapped.__name__ = name.replace(".", "_")
    wrapped._previews_invalidated = True  # idempotency marker: re-registering cannot double-wrap
    return wrapped


def wrap_preview_mutating(server, name: str) -> None:
    """Wrap one named handler in ``server._methods`` (idempotent; a name not registered yet is
    skipped — a module that registers AFTER ``methods_profiles`` must call this from its own
    ``register``; ``session.foreign.import`` is the one that does)."""
    handler = server._methods.get(name)
    if handler is not None and not getattr(handler, "_previews_invalidated", False):
        server._methods[name] = _wrap_mutation(name, handler)


def install_preview_invalidation(server) -> None:
    """Wrap the session-mutation RPCs in ``server._methods`` so a successful call drops the
    affected profile's preview entries: the next ``profiles.list`` poll recomputes instead of
    waiting out the recompute floor (t_bd031f52, PR #114 round-1 Defect 2).

    One dispatch choke point rather than call-site sprinkles: ``methods_session.py`` sits
    at its FILE_LINES cap, the frozenset is the whole auditable seam, and internal callers that
    route through ``_methods`` (e.g. onboarding's resume) get the same guarantee. Called from
    ``methods_profiles.register`` — the module that READS this cache; handlers registered after
    that point self-wrap through :func:`wrap_preview_mutating`."""
    for name in _PREVIEW_MUTATING_METHODS:
        wrap_preview_mutating(server, name)
