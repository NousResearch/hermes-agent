"""``context_length_cache.yaml`` writes and their cross-process serialization.

Every agent (CLI, gateway sessions, cron jobs, subagents) persists probed context windows with a
load -> mutate -> write cycle; unserialized, one writer rewrites a stale snapshot and drops the
other's entry (or resurrects an invalidated, too-large length).
"""

import contextlib
import functools
import logging
import re
import threading
from typing import Optional

from utils import atomic_yaml_write

logger = logging.getLogger(__name__)

_CONTEXT_CACHE_LOCK_HOLDER = threading.local()
_CONTEXT_CACHE_LOCK_TIMEOUT_SECONDS = 5.0


def _write_context_cache(
    cache: dict[str, int],
    bedrock_confirmed: dict | None = None,
    provider_confirmed: dict | None = None,
) -> None:
    """Atomic write (a truncating write killed mid-dump leaves a partial file that
    _load_context_cache() swallows as {}, wiping EVERY cached length). Raises on failure."""
    from agent.model_metadata import _get_context_cache_path  # facade seam: tests patch the path there
    document = {"context_lengths": cache}
    if bedrock_confirmed:
        document["bedrock_confirmed_v1"] = bedrock_confirmed
    if provider_confirmed:
        document["provider_confirmed_v1"] = provider_confirmed
    atomic_yaml_write(_get_context_cache_path(), document)


def locked_context_cache(fn):
    """Run ``fn``'s load -> mutate -> write cycle under the cache file's cross-process lock.

    The cache is best-effort: when the lock cannot be taken in time the update is skipped, never raised.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from agent.model_metadata import _get_context_cache_path  # facade seam: tests patch the path there
        from hermes_cli.auth import _file_lock
        path = _get_context_cache_path()
        lock_path = path.with_name(path.name + ".lock")
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(_file_lock(
                    lock_path, _CONTEXT_CACHE_LOCK_HOLDER, _CONTEXT_CACHE_LOCK_TIMEOUT_SECONDS,
                    f"Timed out waiting for the context length cache lock ({lock_path})"))
            except (OSError, TimeoutError):
                logger.debug("Skipping context length cache update", exc_info=True)
                return None
            return fn(*args, **kwargs)
    return wrapper


@locked_context_cache
def drop_context_cache_rows(stale_keys: set[str], label: str) -> None:
    """Remove every key shape of one cached entry (and its confirmed provenance) under the cache lock.

    Only the file update is locked: callers evict their in-process probe caches unconditionally."""
    from agent.model_metadata import _load_context_cache_document  # facade seam: tests patch it there
    document = _load_context_cache_document()
    cache = document.get("context_lengths") or {}
    bedrock_confirmed = document.get("bedrock_confirmed_v1") or {}
    bedrock_confirmed = bedrock_confirmed if isinstance(bedrock_confirmed, dict) else {}
    provider_confirmed = document.get("provider_confirmed_v1") or {}
    provider_confirmed = provider_confirmed if isinstance(provider_confirmed, dict) else {}
    if not any(k in cache or k in bedrock_confirmed or k in provider_confirmed for k in stale_keys):
        return
    for k in stale_keys:
        cache.pop(k, None)
        bedrock_confirmed.pop(k, None)
        provider_confirmed.pop(k, None)
    try:
        _write_context_cache(cache, bedrock_confirmed, provider_confirmed)
    except Exception:
        logger.debug("Failed to invalidate context length cache entry %s", label, exc_info=True)


def parse_context_limit_from_error(error_msg: str) -> Optional[int]:
    """Identify a cacheable context window, not a throughput or output quota (owner:
    :func:`agent.compaction.policy.stated_window`)."""
    from agent.compaction.policy import stated_window

    return stated_window(error_msg)


def validate_cached_context_length(
    model: str, base_url: str, cached: int, *, api_key: str = "", provider: str = ""
) -> Optional[int]:
    """Step 1: reject invalid or stale cached windows before provider-specific handling;
    return a validated persisted value, or None to re-resolve."""
    from agent import model_metadata_http
    from agent.model_metadata import (  # facade seam: tests patch these there
        DEFAULT_CONTEXT_LENGTHS, _cached_context_below_gemini_floor, _infer_provider_from_url,
        _invalidate_cached_context_length, _longest_key_match, _model_name_suggests_stale_32k_underreport,
        _reconcile_local_cached_context_length, _stale_pre_catalog_cache_entry, base_url_host_matches, is_local_endpoint)
    # Drop invalid rows, known 32K underreports, pre-catalog leftovers, xAI's old 2M Grok 4.20,
    # and unconfirmed Gemini entries below the known floor.
    drop_rules = (
        (cached <= 0, logger.warning, "Dropping non-positive cache entry %s@%s -> %s; re-resolving", cached),
        (cached <= 32768 and _model_name_suggests_stale_32k_underreport(model), logger.info,
         "Dropping stale cached context entry %s@%s -> %s (known 32K underreport); re-resolving via hardcoded defaults", f"{cached:,}"),
        (_stale_pre_catalog_cache_entry(model, cached), logger.info,
         "Dropping stale pre-catalog cache entry %s@%s -> %s; re-resolving via hardcoded defaults", f"{cached:,}"),
        (cached == 2_000_000 and base_url_host_matches(base_url, "api.x.ai")
         and _longest_key_match(DEFAULT_CONTEXT_LENGTHS, model.lower()) == ("grok-4.20", 1_000_000),
         logger.info, "Dropping stale native xAI Grok 4.20 cache entry %s@%s -> %s", f"{cached:,}"),
        (_cached_context_below_gemini_floor(model, base_url, cached, provider), logger.info,
         "Dropping stale Gemini cache entry %s@%s -> %s below known floor; re-resolving", f"{cached:,}"),
    )
    for hit, log, msg, shown in drop_rules:
        if hit:
            log(msg, model, base_url, shown)
            _invalidate_cached_context_length(model, base_url)
            return None
    # Nous Portal: /v1/models is authoritative. Bypass (don't drop) the cache so step
    # 5b reconciles OR-seeded entries without touching disk when the portal is down.
    if _infer_provider_from_url(base_url) == "nous" and not model_metadata_http.is_offline():
        logger.debug("Bypassing persistent cache for %s@%s (Nous portal authoritative)", model, base_url)
        return None

    # For local endpoints, run the probe that respects configured Modelfile context values first.
    # _query_local_context_length prefers num_ctx from Modelfile, while _query_ollama_api_show returns the
    # GGUF training max first which can be larger and would create a false-safe window for compression
    # (#63122). Non-local endpoints preserve the existing GGUF-first behavior.
    if is_local_endpoint(base_url):
        return _reconcile_local_cached_context_length(model, base_url, cached, api_key=api_key, provider=provider)
    return cached
