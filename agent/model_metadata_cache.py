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

from agent.model_metadata_http import is_offline
from utils import atomic_yaml_write

logger = logging.getLogger(__name__)

_CONTEXT_CACHE_LOCK_HOLDER = threading.local()
_CONTEXT_CACHE_LOCK_TIMEOUT_SECONDS = 5.0


def _write_context_cache(cache: dict[str, int], bedrock_confirmed: dict | None = None) -> None:
    """Atomic write (a truncating write killed mid-dump leaves a partial file that
    _load_context_cache() swallows as {}, wiping EVERY cached length). Raises on failure."""
    from agent.model_metadata import _get_context_cache_path  # facade seam: tests patch the path there
    document = {"context_lengths": cache}
    if bedrock_confirmed:
        document["bedrock_confirmed_v1"] = bedrock_confirmed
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
    """Remove every key shape of one cached entry (and its Bedrock provenance) under the cache lock.

    Only the file update is locked: callers evict their in-process probe caches unconditionally."""
    from agent.model_metadata import _load_context_cache_document  # facade seam: tests patch it there
    document = _load_context_cache_document()
    cache = document.get("context_lengths") or {}
    confirmed = document.get("bedrock_confirmed_v1") or {}
    confirmed = confirmed if isinstance(confirmed, dict) else {}
    if not any(k in cache or k in confirmed for k in stale_keys):
        return
    for k in stale_keys:
        cache.pop(k, None)
        confirmed.pop(k, None)
    try:
        _write_context_cache(cache, confirmed)
    except Exception:
        logger.debug("Failed to invalidate context length cache entry %s", label, exc_info=True)


def context_cache_key(model: str, base_url: str, api_key: object = "") -> Optional[str]:
    """Canonical ``context_length_cache.yaml`` row for one model+endpoint.

    A local endpoint's window belongs to the credential that asked for it — a gateway may serve the
    same model id with a different window per key — so that row carries the stable credential identity
    the probe memo already uses, ``model@url [slot]``. The keyless identity keeps the bare
    ``model@url`` so existing rows migrate untouched, a hosted endpoint keeps one row per model+URL,
    and an identity no other process can repeat (a ``key_cmd`` source) keeps no row at all (#181569).
    """
    from agent.model_metadata import is_local_endpoint  # facade seam: tests patch these there
    from agent.model_metadata_auth import probe_api_key, probe_memo_key
    from agent.model_metadata_memo_keys import endpoint_disk_slot
    stripped = (base_url or "").rstrip("/")
    if not is_local_endpoint(base_url):  # one row per model+URL, no credential to resolve
        return f"{model}@{stripped}"
    if is_offline():
        # An idle session has no resolved route identity, and looking up even the headers can load (and
        # persist) a credential pool. It answers from its saved route instead (#181569).
        return None
    effective_key = probe_api_key(api_key, base_url)
    if effective_key == "no-key-required":  # the placeholder a keyless local client sends
        effective_key = ""
    row_url = endpoint_disk_slot(probe_memo_key(stripped, effective_key))
    return None if row_url is None else f"{model}@{row_url}"


def context_cache_rows(model: str, base_url: str, api_key: object = "") -> tuple[str, ...]:
    """Every row shape a read or eviction consults. The legacy literal and trailing-slash shapes exist
    only for the unscoped key, so a credential-scoped lookup never falls back to a sibling's row."""
    key = context_cache_key(model, base_url, api_key)
    if key is None:
        return ()
    if key != f"{model}@{(base_url or '').rstrip('/')}":
        return (key,)
    return key, f"{model}@{base_url}", f"{key}/"


def parse_context_limit_from_error(error_msg: str) -> Optional[int]:
    """Identify a cacheable context window, not a throughput or output quota (owner:
    :func:`agent.compaction.policy.stated_window`)."""
    from agent.compaction.policy import stated_window

    return stated_window(error_msg)


def validate_cached_context_length(model: str, base_url: str, cached: int, *, api_key: object = "") -> Optional[int]:
    """Step 1: reject invalid or stale cached windows before provider-specific handling;
    return a validated persisted value, or None to re-resolve."""
    from agent import model_metadata_http
    from agent.model_metadata import (  # facade seam: tests patch these there
        DEFAULT_CONTEXT_LENGTHS, _infer_provider_from_url, _invalidate_cached_context_length, _longest_key_match,
        _model_name_suggests_stale_32k_underreport, _reconcile_local_cached_context_length,
        _stale_pre_catalog_cache_entry, base_url_host_matches, is_local_endpoint)
    # Drop invalid rows, known 32K underreports, pre-catalog leftovers, and xAI's old 2M Grok 4.20.
    drop_rules = (
        (cached <= 0, logger.warning, "Dropping non-positive cache entry %s@%s -> %s; re-resolving", cached),
        (cached <= 32768 and _model_name_suggests_stale_32k_underreport(model), logger.info,
         "Dropping stale cached context entry %s@%s -> %s (known 32K underreport); re-resolving via hardcoded defaults", f"{cached:,}"),
        (_stale_pre_catalog_cache_entry(model, cached), logger.info,
         "Dropping stale pre-catalog cache entry %s@%s -> %s; re-resolving via hardcoded defaults", f"{cached:,}"),
        (cached == 2_000_000 and base_url_host_matches(base_url, "api.x.ai")
         and _longest_key_match(DEFAULT_CONTEXT_LENGTHS, model.lower()) == ("grok-4.20", 1_000_000),
         logger.info, "Dropping stale native xAI Grok 4.20 cache entry %s@%s -> %s", f"{cached:,}"),
    )
    for hit, log, msg, shown in drop_rules:
        if hit:
            log(msg, model, base_url, shown)
            _invalidate_cached_context_length(model, base_url, api_key=api_key)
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
        return _reconcile_local_cached_context_length(model, base_url, cached, api_key=api_key)
    return cached
