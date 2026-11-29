"""Builder-declared stable prefixes for Anthropic prompt caching.

Skill/webhook/cron builders concatenate a large static scaffold with a small volatile
tail into one user-message string. Only the builder knows where the tail begins, so it
registers the stable prefix here and the cache planner places a breakpoint at that
boundary. Re-parsing marker strings at request time is deliberately avoided: markers
can legitimately appear inside skill bodies, and any delimiter heuristic then shrinks
the cached prefix or absorbs volatile bytes. Process-local by design: any miss falls
back to the whole-message policy.
"""

import hashlib
import threading
from collections import OrderedDict
from typing import Optional

# A couple dozen active scaffolds is generous for one gateway process.
_MAX_ENTRIES = 32
# Entries hold whole expanded skill bodies, so also bound total retained chars.
# The newest entry is always kept so one oversized scaffold still gets a boundary.
_MAX_CHARS = 4 * 1024 * 1024

_lock = threading.Lock()
_prefixes: OrderedDict[str, None] = OrderedDict()


def register_stable_prefix(prefix: str) -> None:
    """Record ``prefix`` as the stable scaffold of a just-built message."""
    if not prefix:
        return
    with _lock:
        _prefixes[prefix] = None
        _prefixes.move_to_end(prefix)
        while len(_prefixes) > _MAX_ENTRIES:
            _prefixes.popitem(last=False)
        while len(_prefixes) > 1 and sum(map(len, _prefixes)) > _MAX_CHARS:
            _prefixes.popitem(last=False)


def find_stable_prefix(content: str) -> Optional[str]:
    """Longest registered *proper* prefix of ``content`` with a non-whitespace tail.

    The tail must be non-whitespace so the split never yields an empty text
    block (Anthropic rejects it with HTTP 400). A hit refreshes the entry's LRU
    position so a scaffold fired every minute by cron is not evicted by a
    burst of one-off skill invocations.
    """
    with _lock:
        best: Optional[str] = None
        for prefix in _prefixes:
            if (
                content.startswith(prefix)
                and content[len(prefix):].strip()
                and (best is None or len(prefix) > len(best))
            ):
                best = prefix
        if best is not None:
            _prefixes.move_to_end(best)  # after the scan: never mutate mid-iteration
        return best


# ── Cache seams declared by a context engine ────────────────────────────────
#
# A context engine that replaces history (select_context) knows which of its content parts
# stays byte-identical across its own rewrites: an append-only summary layer, a frozen
# retrieval block. The planner's rolling markers sit on the last messages, and Anthropic
# writes cache entries only at breakpoints, so without a marker on that part no entry ever
# ends there: when the engine rewrites anything after it, every token after the system
# prompt is written again. A seam is that part's exact text; the planner gives it a
# breakpoint on every request (a read refreshes its TTL), within the 4-marker budget.
# Stored as (length, sha256) so a layer of hundreds of kilobytes costs a few bytes here.

_MAX_SEAMS = 64
_seams: OrderedDict[tuple[int, str], None] = OrderedDict()
_seam_lengths: dict[int, int] = {}


def _seam_key(text: str) -> tuple[int, str]:
    return len(text), hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def register_cache_seam(text: str) -> None:
    """Record ``text`` as a content part whose end is a stable cache seam.

    The engine sends the part as its own text block (list content), not concatenated into
    a string with volatile text: a breakpoint can only sit on a block boundary. Blank text
    is ignored (an empty text block is a 400).
    """
    if not isinstance(text, str) or not text.strip():
        return
    key = _seam_key(text)
    with _lock:
        if key not in _seams:
            _seam_lengths[key[0]] = _seam_lengths.get(key[0], 0) + 1
        _seams[key] = None
        _seams.move_to_end(key)
        while len(_seams) > _MAX_SEAMS:
            (length, _), _ = _seams.popitem(last=False)
            _seam_lengths[length] -= 1
            if not _seam_lengths[length]:
                del _seam_lengths[length]


def is_cache_seam(text: object) -> bool:
    """True when ``text`` is a registered seam (a hit refreshes its LRU slot)."""
    if not isinstance(text, str):
        return False
    with _lock:  # most parts differ in length from every seam: no hash for them
        if len(text) not in _seam_lengths:
            return False
    key = _seam_key(text)
    with _lock:
        if key in _seams:
            _seams.move_to_end(key)
            return True
    return False


def clear_cache_seams() -> None:
    """Forget every seam (tests, and an engine that resets its layer)."""
    with _lock:
        _seams.clear()
        _seam_lengths.clear()
