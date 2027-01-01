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
# Identity fast path for string-content rows (the bulk of a tool-heavy history, and the
# rows the per-request clone shares string leaves with): keyed by the content string's
# identity, verified against the pinned key/value snapshot. The pinned values keep the
# content string alive, so its id cannot be recycled by a different string while the
# entry exists; a replaced field fails verification and falls through to the exact
# fingerprint. Only scalar/str values qualify -- a nested container could mutate in
# place under the same identity, so those rows keep the fingerprint walk. Only strings
# admitted on fingerprint insertion are indexed (never a fresh copy seen on a hit),
# and a snapshot is dropped whenever its fingerprint entry leaves the memo, so the
# identity cache pins nothing the memo's byte budget does not already account for.
_IDENTITY_CACHE: OrderedDict[Any, tuple[tuple, tuple, int, int, Any, bool]] = OrderedDict()
# fingerprint key -> identity keys indexed under it, so dropping a fingerprint entry drops its
# snapshots in O(snapshots) instead of scanning the whole identity cache per evicted entry
# (an idle shed evicts thousands at once; the scan made that quadratic under the lock).
_IDENTITY_KEYS_BY_FINGERPRINT: dict[Any, set] = {}


def _drop_identity(key: Any) -> None:
    """Remove one identity snapshot and its reverse-index entry. Caller holds ``_lock``."""
    entry = _IDENTITY_CACHE.pop(key, None)
    if entry is not None and entry[4] is not None:
        keys = _IDENTITY_KEYS_BY_FINGERPRINT.get(entry[4])
        if keys is not None:
            keys.discard(key)
            if not keys:
                del _IDENTITY_KEYS_BY_FINGERPRINT[entry[4]]


def _drop_identity_for_fingerprint(fingerprint_key: Any) -> None:
    """Remove every identity snapshot indexed under ``fingerprint_key``. Caller holds ``_lock``."""
    for key in _IDENTITY_KEYS_BY_FINGERPRINT.pop(fingerprint_key, ()):
        _IDENTITY_CACHE.pop(key, None)


def _current_owner() -> Any:
    """Return the bound turn's agent if ``agent.subagent_lifecycle`` is loaded, else None."""
    lifecycle = sys.modules.get("agent.subagent_lifecycle")
    current = getattr(lifecycle, "get_active_subagent_parent", None)
    return current() if current else None


class MemoPins(list):
    """An entry's pinned strings, stamped with the clock time of the entry's last lookup."""

    __slots__ = ("owner_id", "pinned_ids", "touched")


# Exact ordered fingerprints: immutable strings compare by value so rebuilding the same
# wire-only prompt or stripped row hits the memo. Python caches each string's hash.
# Pins reference the same strings as the key for retained-byte accounting and release.
# Floats use repr; containers preserve order because str(shadow) depends on it.


# Flat preorder markers. Strings ride as themselves (their hashes are cached); the
# end marker makes nesting unambiguous, so distinct JSON shapes never share a key.
_FP_DICT, _FP_LIST, _FP_TUPLE, _FP_END = 1, 2, 3, 0


def message_fingerprint(value: Any, pins: list | None = None) -> Any:
    """Exact ordered fingerprint as one flat tuple, built iteratively.

    The recursive tree-of-tuples form cost ~10 ms per request at 2,000 messages
    even on memo hits (a generator + tuple per container, a wrapper tuple and a
    pin append per string). ``pins`` is only needed when an entry is inserted,
    so the hit path passes None and pays for neither pins nor wrappers; a miss
    re-walks once with pins. Floats ride by repr: 0.0 == -0.0 (same hash) yet
    they render apart in str(shadow)."""
    out: list = []
    stack = [value]
    while stack:
        v = stack.pop()
        t = type(v)
        if t is dict:
            out.append(_FP_DICT)
            stack.append(_FP_END)
            for k, val in reversed(list(v.items())):
                stack.append(val)
                stack.append(k)
        elif t is list or t is tuple:
            out.append(_FP_LIST if t is list else _FP_TUPLE)
            stack.append(_FP_END)
            stack.extend(reversed(v))
        elif t is str:
            if pins is not None:
                pins.append(v)
            out.append(v)
        elif v is None or v is True or v is False:
            out.append((t.__name__, v))
        elif t is int or t is float:
            out.append((t.__name__, repr(v) if t is float else v))
        else:
            raise ValueError("unfingerprintable message value")
    return tuple(out)


def lookup_message_tokens(key: Any) -> tuple[MemoPins, int, int] | None:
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


def _entry_bytes(entry: tuple[MemoPins, int, int]) -> int:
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
    entry[0].pinned_ids = frozenset(map(id, entry[0]))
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
            evicted_key, evicted = cache.popitem(last=False)
            _retained_bytes -= _entry_bytes(evicted)
            _drop_identity_for_fingerprint(evicted_key)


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
        # Identity snapshots live and die with their fingerprint entry: a request-only
        # prompt is in no history, so matching on owned strings alone would leave its
        # snapshot pinned after the fingerprint entry is retired/evicted here.
        for key in stale:
            _drop_identity_for_fingerprint(key)
        if owned:
            for key in [k for k, e in list(_IDENTITY_CACHE.items())
                        if any(type(v) is str and v in owned for v in e[1])]:
                _drop_identity(key)
    return len(stale)


def _identity_key(scope: Any, msg: Any) -> Any:
    if type(msg) is not dict:
        return None
    content = msg.get("content")
    if type(content) is not str:
        return None
    if msg.get("type") == "reasoning":  # replay tokens ride outside the memo; never shortcut
        return None
    if any(type(v) not in (str, int, float, bool, type(None)) for v in msg.values()):
        return None
    return (scope, id(content), msg.get("role"), len(msg))


def _snapshot_matches(entry: tuple, msg: dict) -> bool:
    """Field-for-field match where 0 != False and 0.0 != -0.0 (they render apart in
    str(shadow), so the exact fingerprint keeps them apart too)."""
    if entry[0] != tuple(msg.keys()):
        return False
    if not entry[5]:  # all str/None values: tuple equality is already exact
        return entry[1] == tuple(msg.values())
    for pinned, current in zip(entry[1], msg.values()):
        if pinned is current:
            continue
        if type(pinned) is not type(current) or pinned != current:
            return False
        if type(pinned) is float and repr(pinned) != repr(current):
            return False
    return True


def lookup_identity_tokens(scope: Any, msg: Any) -> tuple[int, int] | None:
    """(text tokens, image count) for a string-content row whose pinned snapshot still
    matches field-for-field, else None. Values compare with ==, which is identity-fast
    for the shared string leaves of a cloned row."""
    # No scalar scan here: an entry exists only for a row that was scalar-valued when
    # remembered, and a field since replaced by a container fails snapshot equality.
    if type(msg) is not dict or type(msg.get("content")) is not str:
        return None
    key = (scope, id(msg["content"]), msg.get("role"), len(msg))
    with _lock:
        entry = _IDENTITY_CACHE.get(key)
        if entry is not None and entry[4] is not None and entry[4] not in _MSG_TOKENS_CACHE:
            _drop_identity(key)  # fingerprint entry gone: snapshot must not outlive it
            entry = None
        elif entry is not None:
            _IDENTITY_CACHE.move_to_end(key)
    if entry is None or not _snapshot_matches(entry, msg):
        return None
    return entry[2], entry[3]


def remember_identity_tokens(scope: Any, msg: Any, text: int, images: int, fingerprint_key: Any = None,
                             pins: MemoPins | None = None) -> None:
    key = _identity_key(scope, msg)
    if key is None:
        return
    if pins is not None:
        # Fingerprint-hit indexing: only when every long string value is already pinned
        # by the fingerprint entry, so the snapshot pins nothing new. A fresh copy of a
        # rebuilt system prompt fails this and stays unindexed.
        pinned_ids = getattr(pins, "pinned_ids", None)
        if pinned_ids is None or any(type(v) is str and len(v) > 64 and id(v) not in pinned_ids
                                     for v in msg.values()):
            return
    with _lock:
        if fingerprint_key is not None and fingerprint_key not in _MSG_TOKENS_CACHE:
            return  # backing entry retired/evicted since lookup: publishing would re-pin its strings
        _drop_identity(key)  # an overwrite may move the snapshot under a different fingerprint
        _IDENTITY_CACHE[key] = (tuple(msg.keys()), tuple(msg.values()), text, images, fingerprint_key,
                                any(type(v) not in (str, type(None)) for v in msg.values()))
        if fingerprint_key is not None:
            _IDENTITY_KEYS_BY_FINGERPRINT.setdefault(fingerprint_key, set()).add(key)
        while len(_IDENTITY_CACHE) > _MSG_TOKENS_CACHE_MAX:
            _drop_identity(next(iter(_IDENTITY_CACHE)))


def identity_token_weights(scope: Any, messages: list, image_cost: int) -> list:
    """Per-row identity-hit weights under one lock (None = miss, caller prices it).

    The per-row lookup paid a lock, a move_to_end and two function calls per message
    per request; at 2,000 messages that was most of the remaining walk. Eviction is
    insertion-ordered here: an evicted row simply re-remembers on its next
    fingerprint hit, so no recency bookkeeping is needed on the hit path."""
    weights: list = [None] * len(messages)
    with _lock:
        cache = _IDENTITY_CACHE
        for i, msg in enumerate(messages):
            if type(msg) is not dict or type(msg.get("content")) is not str:
                continue
            ikey = (scope, id(msg["content"]), msg.get("role"), len(msg))
            entry = cache.get(ikey)
            if entry is not None and _snapshot_matches(entry, msg):
                # Touch the fingerprint entry so eviction still sees this row as active;
                # an identity entry whose fingerprint entry was evicted is dead weight
                # pinning strings past the byte budget, so drop it and miss.
                fp_entry = _MSG_TOKENS_CACHE.get(entry[4]) if entry[4] is not None else None
                if entry[4] is not None and fp_entry is None:
                    _drop_identity(ikey)
                    continue
                if fp_entry is not None:
                    fp_entry[0].touched = _clock()
                    _MSG_TOKENS_CACHE.move_to_end(entry[4])
                weights[i] = entry[2] + entry[3] * image_cost
    return weights


def cached_estimate(scope: Any, msg: Any, image_cost: int, compute: Any, strip: Any) -> int:
    """Memoized text+image estimate for one row; ``compute()`` prices a miss.

    Persistence-only fields never reach the estimate, so they stay out of the
    key: stamping them neither costs a walk nor misses the memo. Pins are
    collected only on a miss -- the hit path is the per-request walk. On a
    fingerprint hit, index the identity snapshot only when every long string
    value is already pinned by the fingerprint entry (the cloned-history
    shape): indexing a fresh copy of a rebuilt system prompt would pin it
    outside the memo's byte budget, one per request. Strings admitted on
    insertion are always indexed; refused (over-budget) rows stay unmemoized.
    """
    try:
        stripped = strip(msg) if type(msg) is dict else msg
        identity = lookup_identity_tokens(scope, stripped)
        if identity is not None:
            return identity[0] + identity[1] * image_cost
        key = (scope, message_fingerprint(stripped))
        cached = lookup_message_tokens(key)
    except Exception:  # health: allow BLE001 -- deliberate boundary: any memo/key failure recomputes uncached; an estimate must never fail the request
        text, images = compute()
        return text + images * image_cost
    if cached is not None:
        remember_identity_tokens(scope, stripped, cached[1], cached[2], key, pins=cached[0])
        return cached[1] + cached[2] * image_cost
    text, images = compute()
    pins = MemoPins()
    message_fingerprint(stripped, pins)
    remember_message_tokens(key, (pins, text, images))
    if lookup_message_tokens(key) is not None:
        remember_identity_tokens(scope, stripped, text, images, key)
    return text + images * image_cost
