"""Storage and release for the per-message token-estimate memo (``agent.model_metadata``).

Each entry holds its string values until eviction or release by its inserting agent. The memo is
bounded two ways, both least-recently-used first so a conversation that is still running never pays:

* a retained-bytes budget: pinned string bytes plus the fingerprint structure around them;
* an entry count, the same 4,096 the memo always had.

Both bounds only govern IDLE entries (below), so they are set to hold no more than main's 4,096-entry memo
ever did: what a running conversation needs is protected by the active window, never by the budget.

Neither bound ever evicts an entry looked up in the last ``_ACTIVE_WINDOW_S`` seconds: a conversation larger
than the budget (image-heavy history) overshoots it while it runs instead of missing on every message, and the
overshoot is shed by the first insert after it goes idle. The protected entries pin strings the running
conversations hold anyway, so the overshoot costs only fingerprint structure.

``close()``, compaction and the compressor telemetry also drop entries they know are dead
(``forget_message_token_memo``). Eviction never changes an estimate: a later lookup recomputes the same value.
"""

from __future__ import annotations

import sys
import threading
import time
import weakref
from collections import OrderedDict
from typing import Any

# fingerprint -> (pins, text tokens, image count). Order is recency: a hit moves its entry to the end, and an
# OrderedDict evicts from the front in O(1) where a plain dict rescans its deleted slots on every eviction.
_MSG_TOKENS_CACHE: OrderedDict[Any, tuple[MemoPins, int, int]] = OrderedDict()
_MSG_TOKENS_CACHE_MAX = 4096
_MSG_TOKENS_CACHE_MAX_BYTES = 16 * 1024 * 1024
# Conservative overhead estimate per string leaf (fingerprint tuple + pin slot).
_LEAF_OVERHEAD_BYTES = 120
# An entry looked up this recently is never evicted (see module docstring).
_ACTIVE_WINDOW_S = 60.0
_clock = time.monotonic
_lock = threading.Lock()
_retained_bytes = 0
_retired_owners: weakref.WeakSet[Any] = weakref.WeakSet()


def _current_owner() -> Any:
    """Return the bound turn's agent if ``agent.subagent_lifecycle`` is loaded, else None."""
    lifecycle = sys.modules.get("agent.subagent_lifecycle")
    current = getattr(lifecycle, "get_active_subagent_parent", None)
    return current() if current else None


class MemoPins(list):
    """An entry's pinned strings, stamped with the clock time of the entry's last lookup."""

    __slots__ = ("owner_id", "touched")


# Exact ordered fingerprints: immutable strings compare by value so rebuilding the same
# wire-only prompt or stripped row hits the memo. Python caches each string's hash.
# Pins reference the same strings as the key for retained-byte accounting and release.
# Floats use repr; containers preserve order because str(shadow) depends on it.


def message_fingerprint(value: Any, pins: list) -> Any:
    if value is None or value is True or value is False:
        return value
    t = type(value)
    if t is str:
        pins.append(value)
        return ("s", value)
    if t is int or t is float:  # floats by repr: 0.0 == -0.0 (same hash) yet they render apart
        return ("n", t.__name__, repr(value) if t is float else value)
    if t is dict:
        return ("d", tuple((message_fingerprint(k, pins), message_fingerprint(v, pins)) for k, v in value.items()))
    if t is list or t is tuple:
        return ("l" if t is list else "t", tuple(message_fingerprint(v, pins) for v in value))
    raise ValueError("unfingerprintable message value")


def lookup_message_tokens(key: Any) -> tuple[list, int, int] | None:
    """Return the entry for ``key`` (or None), marking it most recently used.

    The stamp and reorder share eviction's lock: a hit landing between the evictor's idle check of the
    oldest entry and its pop would otherwise move that entry to the end, so the pop took a different,
    active one."""
    with _lock:
        entry = _MSG_TOKENS_CACHE.get(key)
        if entry is not None:
            entry[0].touched = _clock()
            _MSG_TOKENS_CACHE.move_to_end(key)
    return entry


def _entry_bytes(entry: tuple[list, int, int]) -> int:
    pins = entry[0]
    return sum(map(sys.getsizeof, pins)) + _LEAF_OVERHEAD_BYTES * len(pins)


def remember_message_tokens(key: Any, entry: tuple[MemoPins, int, int]) -> None:
    """Insert ``entry`` as most recent, then evict least-recently-used entries past either bound, stopping at
    the first one looked up inside the active window (everything after it is more recent)."""
    global _retained_bytes
    size = _entry_bytes(entry)
    if size > _MSG_TOKENS_CACHE_MAX_BYTES:
        return  # one message larger than the whole budget is recomputed, never allowed to flush the memo
    # Tag with the bound turn's agent by id() (no strong ref; WeakSet tracks retirement without keeping
    # the agent alive). A bound turn always has subagent_lifecycle loaded; skip cold-importing it.
    owner = _current_owner()
    entry[0].owner_id = id(owner) if owner is not None else None
    cache = _MSG_TOKENS_CACHE
    now = _clock()
    entry[0].touched = now
    idle_before = now - _ACTIVE_WINDOW_S
    with _lock:
        if owner is not None and owner in _retired_owners:
            return  # agent retired while this estimate was in flight; never pin stale strings
        if not cache:  # an emptied memo (tests clear it) restarts the count
            _retained_bytes = 0
        previous = cache.pop(key, None)
        if previous is not None:
            _retained_bytes -= _entry_bytes(previous)
        cache[key] = entry
        _retained_bytes += size
        while len(cache) > 1 and (len(cache) > _MSG_TOKENS_CACHE_MAX or _retained_bytes > _MSG_TOKENS_CACHE_MAX_BYTES):
            if next(iter(cache.values()))[0].touched >= idle_before:
                break
            _retained_bytes -= _entry_bytes(cache.popitem(last=False)[1])


def retained_bytes() -> int:
    """Current retained-bytes estimate of the memo (what the budget is compared against)."""
    return _retained_bytes


def _long_strings(messages: Any) -> set[str]:
    strings: set[str] = set()
    stack = [messages]
    while stack:
        value = stack.pop()
        if type(value) is dict:
            stack.extend(value.values())
        elif type(value) is list or type(value) is tuple:
            stack.extend(value)
        elif type(value) is str and len(value) > 64:  # short values ("assistant", tool names) are shared
            strings.add(value)
    return strings


def forget_message_token_memo(messages: Any, *, keep: Any = None, owner: Any = None, retire: bool = True) -> int:
    """Evict memo entries holding any long string value of ``messages`` that ``keep`` does not also hold,
    sparing entries owned by other live agents. When ``owner`` is given with ``retire=True``, also drop
    every entry inserted during ``owner``'s turns and mark ``owner`` retired under the lock so in-flight
    estimates cannot re-pin strings after retirement; with ``retire=False`` (e.g. compaction), evict only
    matching ``messages`` strings owned by ``owner`` or unowned. Return the evicted entry count.

    Eviction never changes an estimate: a later lookup recomputes the same value.
    """
    global _retained_bytes
    owned = _long_strings(messages)
    if owned and keep is not None:
        owned -= _long_strings(keep)
    owner_id = id(owner) if owner is not None else None
    retiring = owner is not None and retire
    active_owner = owner if (owner is not None and not retire) else (_current_owner() if owner is None else None)
    active_id = id(active_owner) if active_owner is not None else None
    if not owned and not retiring:
        return 0
    with _lock:
        if retiring:
            try:
                _retired_owners.add(owner)
            except TypeError:
                pass
        stale = [key for key, (pins, _text, _images) in list(_MSG_TOKENS_CACHE.items())
                 if (retiring and pins.owner_id == owner_id)
                 or (owned and (pins.owner_id is None or (active_id is not None and pins.owner_id == active_id))
                     and any(pin in owned for pin in pins))]
        for key in stale:
            _retained_bytes -= _entry_bytes(_MSG_TOKENS_CACHE.pop(key))
    return len(stale)


# The tools-token cache in ``agent.model_metadata`` is keyed by ``id(tools)`` and pins each list, so
# lookup, eviction, and insertion share one lock; an unlocked eviction raised mid-dict and leaked entries.
_tools_lock = threading.Lock()


def lookup_tools_tokens(cache: dict[int, tuple], key: int, signature: tuple, tools: list) -> int | None:
    """Return the cached estimate only for the same pinned list; serialized with eviction."""
    with _tools_lock:
        cached = cache.get(key)
        if cached is not None and cached[:3] == signature and cached[4] is tools:
            return cached[3]
    return None


def remember_tools_tokens(cache: dict[int, tuple], max_entries: int, key: int, entry: tuple) -> None:
    """Insert ``entry`` and evict the oldest key when at the cap, atomically across callers."""
    with _tools_lock:
        if len(cache) >= max_entries and key not in cache:
            cache.pop(next(iter(cache)), None)
        cache[key] = entry