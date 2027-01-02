"""Model-level reasoning facts and the endpoint-advertised effort vocabulary, beside the
``/models`` metadata cache: the predicates the transports gate on, the parser for one entry's
``reasoning.supported_efforts`` publication, and the cache-only reader that keeps the request
clamp and the menus off the HTTP path.
"""

from __future__ import annotations

import contextvars
import os
import re
import threading
import time
from typing import Any, Optional

from agent.model_metadata_memo_bounds import MEMO_LOCK

# xAI Grok models that ACCEPT `reasoning.effort` (verified live against
# /v1/responses). Unlisted Grok models still reason natively but 400 on the
# parameter, so callers must send no `reasoning` key rather than a default `medium`.
# grok-4.5/4.6 accept low/medium/high (default high) but REJECT "none", unlike grok-4.3.
_GROK_EFFORT_CAPABLE_PREFIXES = ("grok-3-mini", "grok-4.20-multi-agent", "grok-4.3", "grok-4.5", "grok-4.6")


def grok_supports_reasoning_effort(model: str) -> bool:
    """Allowlist check (aggregator prefixes like ``x-ai/`` stripped); unknown Grok models get no effort dial."""
    name = (model or "").strip().lower().rsplit("/", 1)[-1]
    return bool(name) and any(name.startswith(prefix) for prefix in _GROK_EFFORT_CAPABLE_PREFIXES)


# OpenAI chat-era families served on api.openai.com that 400 on ANY ``reasoning`` field
# ("Unsupported parameter: 'reasoning.effort' is not supported with this model"): gpt-3.5,
# gpt-4 / gpt-4-turbo / gpt-4o / gpt-4.1 / gpt-4.5 and the chatgpt-* snapshots. A denylist so
# an unknown future OpenAI model keeps its effort dial (fail-open); ``ft:`` fine-tune ids are
# ``ft:<base>:<org>::<id>`` and inherit the base model's contract.
_OPENAI_NON_REASONING_RE = re.compile(r"^(?:ft:)?(?:gpt-3\.5|gpt-4(?![0-9])|chatgpt-)")


def openai_model_rejects_reasoning(model: str) -> bool:
    """True for an OpenAI model id (aggregator ``openai/`` prefix stripped) that rejects the
    Responses ``reasoning`` parameter outright, so callers send no ``reasoning`` key at all."""
    name = (model or "").strip().lower().rsplit("/", 1)[-1]
    return bool(_OPENAI_NON_REASONING_RE.match(name))


def advertised_reasoning_efforts(item: Any) -> Optional[list[str]]:
    """``reasoning.supported_efforts`` from one OpenRouter-shaped ``/v1/models`` entry, or None when
the entry publishes no list — under the same tri-state contract the OpenRouter catalogs use."""
    from hermes_cli.models_reasoning_caps import parse_openrouter_reasoning_capabilities

    caps = parse_openrouter_reasoning_capabilities(item)
    efforts = caps.get("supported_efforts") if isinstance(caps, dict) else None
    return list(efforts) if efforts else None


# One in-flight background fetch per (profile home, endpoint URL) per process (small tuple keys,
# so they need no bound): cold reads queue it; every other answer comes from the memo.
_endpoint_reasoning_warming: set[tuple[str, str]] = set()


def peek_endpoint_models(base_url: str) -> Optional[dict[str, Any]]:
    """The endpoint's own ``/v1/models`` entries by model id, read from
    the process memo only — the account slot, disk mirror and TTL all belong to
    :func:`~agent.model_metadata.fetch_endpoint_model_metadata`, which this reader never blocks
    on. None when nothing is cached. The memo key comes from the in-memory credential resolution
    only (unresolved is not keyless, and one account's catalog never answers another's lookup):
    while the resolution sits expired but its catalog is still fresh, the last positively
    resolved account answers and one queued background fetch re-resolves off-thread, so an
    expired credential never resends an unsupported effort — and a positively new resolution
    always wins. A cold miss likewise queues one background fetch, whose own fresh disk mirror
    re-populates the memo without HTTP."""
    from agent import model_metadata as mm
    from agent.model_metadata_auth import resolved_probe_memo_key
    from hermes_constants import hermes_home_key

    normalized = mm._normalize_base_url(base_url)
    if not normalized:
        return None
    fresh_key = resolved_probe_memo_key(normalized)
    memo_key = fresh_key if fresh_key is not None else resolved_probe_memo_key(normalized, allow_expired=True)
    cache = mm._endpoint_model_metadata_cache.get(memo_key) if memo_key is not None else None
    if cache is not None and time.time() - mm._endpoint_model_metadata_cache_time.get(memo_key, 0) >= mm._ENDPOINT_MODEL_CACHE_TTL:
        cache = None
    if cache is None or fresh_key is None:
        _warm_endpoint_models(mm, hermes_home_key(), normalized)
    return cache if isinstance(cache, dict) else None


def peek_endpoint_reasoning_efforts(
    base_url: str, model_id: str, models: Optional[dict[str, Any]] = None,
) -> Optional[list[str]]:
    """The effort levels :func:`peek_endpoint_models` (*models*, when the caller already read it) holds for *model_id*."""
    models = peek_endpoint_models(base_url) if models is None else models
    entry = (models or {}).get(str(model_id or "").strip())
    efforts = entry.get("reasoning_efforts") if isinstance(entry, dict) else None
    return list(efforts) if isinstance(efforts, list) and efforts else None


def _warm_endpoint_models(mm: Any, home: str, normalized: str) -> None:
    """One background fetch per stale window so the next read answers; the caller never waits for it."""
    guard = (home, normalized)
    with MEMO_LOCK:  # claim the once-per-window guard before the thread starts
        if guard in _endpoint_reasoning_warming or os.environ.get("PYTEST_CURRENT_TEST"):
            return
        _endpoint_reasoning_warming.add(guard)

    def _fetch() -> None:
        try:
            mm.fetch_endpoint_model_metadata(normalized, api_key="")
        finally:
            with MEMO_LOCK:
                _endpoint_reasoning_warming.discard(guard)

    threading.Thread(target=contextvars.copy_context().run, args=(_fetch,), name="endpoint-reasoning-warm", daemon=True).start()
