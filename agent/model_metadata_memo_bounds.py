"""Memory bounds for ``agent.model_metadata``'s per-credential in-process memos.

The memos are keyed by a credential fingerprint, and minted keys (Nous agent keys, OAuth access
tokens) rotate, so each rotation adds a key the process never reads again. Only entries no reader
can use are shed: expired ones, or the oldest past a count far above any real working set.
"""

import threading
import time
from typing import Any

from agent.cache_bounds import drop_expired, drop_expired_pairs, evict_oldest

# Same bound as ``agent.codex_service_tiers._MAX_CATALOGS`` for the same token-fingerprint keys.
CODEX_CACHE_MAX = 128
# Endpoint catalogs are keyed by (base_url, credential fingerprint) too, so the same rotation applies.
ENDPOINT_CACHE_MAX = 128
# Every writer of a paired memo (value + stamp, context + max-context) holds this from sweep to publish:
# a sweep pops two tables, and a refresh landing between the pops would keep half an entry.
MEMO_LOCK = threading.Lock()


def remember_endpoint_models(memo_key: tuple[str, str], cache_value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Publish a ``/models`` catalog: sweep expired ones (the reader refetches those anyway), then make room past the count bound."""
    from agent import model_metadata as mm  # facade seam: tests swap the memo dicts there
    with MEMO_LOCK:
        now = time.time()
        drop_expired(mm._endpoint_model_metadata_cache, mm._endpoint_model_metadata_cache_time, mm._ENDPOINT_MODEL_CACHE_TTL, now)
        cache, stamps = mm._endpoint_model_metadata_cache, mm._endpoint_model_metadata_cache_time
        if memo_key not in cache and len(cache) >= ENDPOINT_CACHE_MAX:
            # Oldest WRITE leaves, not least recently used: the reader never restamps on a hit.
            oldest = min(cache, key=lambda key: stamps.get(key, 0))
            for table in (cache, stamps):
                table.pop(oldest, None)
        cache[memo_key] = cache_value
        stamps[memo_key] = now
    return cache_value


def bound_codex_caches(cache_key: str) -> None:
    """Before storing ``cache_key``, evict the stalest Codex token entry from both context memos.
    Caller holds ``MEMO_LOCK`` through its publish."""
    from agent import model_metadata as mm  # facade seam: tests swap the memo dicts there
    evict_oldest(mm._codex_oauth_context_cache, cache_key, lambda entry: entry[1], CODEX_CACHE_MAX, mm._codex_oauth_max_context_cache)


def remember_local_probe(cache_key: tuple, result: int, now: float) -> None:
    """Publish a local-probe memo entry, shedding expired ones first: a rotated credential adds a
    slot no reader can use again, so a long-lived gateway would otherwise keep every rotation."""
    from agent import model_metadata as mm  # facade seam: tests swap the memo dict there
    drop_expired_pairs(mm._LOCAL_CTX_PROBE_CACHE, mm._LOCAL_CTX_PROBE_TTL_SECONDS, now)
    mm._LOCAL_CTX_PROBE_CACHE[cache_key] = (result, now)
