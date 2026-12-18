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


def parse_context_limit_from_error(error_msg: str) -> Optional[int]:
    """Identify a cacheable context window, not a throughput or output quota."""
    error_lower = error_msg.lower()
    model_value = r'\s*(?:is\s*)?[:=(]?\s*(\d{4,})'
    if re.search(r"\b(?:output\s+(?:limits?|tokens?)|tokens?\s*(?:per\s+minute|/\s*min(?:ute)?)|tpm)\b", error_lower):
        value = r"\s*(?:(?:is|of)\s*)?[:=]?\s*(\d{4,8})\b"
        maximum = r"\bmax(?:imum)?\s+context(?:\s+(?:length|size|window|limit))?"
        prompt = r"\bprompt\s+(?:is\s+)?too\s+long\s*:\s*\d+\s+tokens?\s*>\s*(\d{4,8})\s+"
        end = r"(?=\s*(?:$|[.;,\n]))"
        patterns = (
            maximum + value, r"\bcontext\s+limit" + value,
            r"(?:^|[.:;,\n])\s*(?:model\s+)?context\s+window" + value,
            prompt + maximum + end, prompt + r"(?P<bare>max(?:imum)?)" + end,
        )
    else:
        patterns = (
            r'(?:max(?:imum)?|limit)\s*(?:context\s*)?(?:length|size|window)?\s*(?:is|of|:)?\s*(\d{4,})',
            r'context\s*(?:length|size|window)\s*(?:is|of|:)?\s*(\d{4,})',
            r'(\d{4,})\s*(?:token)?\s*(?:context|limit)',
            r'>\s*(\d{4,})\s*(?:max|limit|token)',  # "250000 tokens > 200000 maximum"
            r'(\d{4,})\s*(?:max(?:imum)?)\b',  # "200000 maximum"
            r'supports?\s+(?:only\s+)?up\s+to\s+(\d{4,})',
        )
    patterns = ("max_model_len" + model_value, "maximum model length" + model_value) + patterns
    for match in filter(None, (re.search(pattern, error_lower) for pattern in patterns)):
        # A bare prompt maximum can echo the TPM/output cap. Only trust it
        # when its value is distinct from the surrounding quota details.
        if match.lastgroup == "bare":
            surrounding = error_lower[:match.start()] + " " + error_lower[match.end():]
            if re.search(rf"\b{match.group(1)}\b", surrounding):
                continue
        limit = int(match.group(1))
        if 1024 <= limit <= 10_000_000:  # sanity: must be a plausible window
            return limit
    return None


# Measured prompt/input token counts reported in provider context-overflow errors.
# Distinct from output-cap limits and vLLM's derived "at least N input tokens" bound.
_PROMPT_TOKENS_SPLIT_RE = re.compile(
    r"\((\d+)\s+(?:tokens\s+)?in (?:the messages|your prompt|the prompt)\s*[;,]\s*"
    r"\d+\s+(?:tokens\s+)?(?:in|for) the completion\)"
)
_OPENROUTER_INPUT_SPLIT_RE = re.compile(
    r"\((\d+)\s+of text input,\s*(\d+)\s+of tool input,\s*\d+\s+in the output\)"
)
_PROMPT_TOKENS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"""['"]?n_prompt_tokens['"]?\s*[:=]\s*(\d+)"""),
    re.compile(r"\bprompt\s+(?:is\s+)?too\s+long\s*:\s*(\d+)\s+tokens?\b"),
    re.compile(r"\brequest\s*\(\s*(\d+)\s+tokens?\s*\)\s+exceeds\b"),
    re.compile(r"\binput\s+token\s+count\s+(?:is|:)\s*(\d+)\b"),
    re.compile(r"\byour\s+messages\s+resulted\s+in\s+(\d+)\s+tokens?\b"),
    re.compile(r"\b(\d+)\s+tokens?\s+from\s+the\s+input\s+messages\b"),
    re.compile(r"\bprompt\s+contains\s+(\d+)\s+input\s+tokens?\b"),
    re.compile(r"\blength\s+of\s+prompt_tokens\s*\(\s*(\d+)\s*\)"),
)


def parse_prompt_tokens_from_error(error_msg: str) -> Optional[int]:
    """Provider-measured input prompt token count from an overflow error, else None.

    Only unambiguous provider measurements qualify (llama.cpp ``n_prompt_tokens`` / ``request (N
    tokens) exceeds``, Anthropic ``prompt is too long: N tokens``, OpenAI/vLLM/SGLang/OpenRouter/
    Google/SiliconFlow input counts). Derived bounds such as vLLM's ``prompt contains at least N
    input tokens`` are deliberately excluded.
    """
    if not error_msg:
        return None
    error_lower = error_msg.lower()
    if split := _OPENROUTER_INPUT_SPLIT_RE.search(error_lower):
        total = int(split.group(1)) + int(split.group(2))
        return total if total >= 1 else None
    if split := _PROMPT_TOKENS_SPLIT_RE.search(error_lower):
        count = int(split.group(1))
        return count if count >= 1 else None
    for pattern in _PROMPT_TOKENS_PATTERNS:
        if match := pattern.search(error_lower):
            count = int(match.group(1))
            if count >= 1:
                return count
    return None


def validate_cached_context_length(model: str, base_url: str, cached: int, *, api_key: str = "") -> Optional[int]:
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
        return _reconcile_local_cached_context_length(model, base_url, cached, api_key=api_key)
    return cached
