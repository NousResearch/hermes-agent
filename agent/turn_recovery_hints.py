"""Post-failure retry hints for ``compute_error_backoff``: the rate-limit reset window and the
auto-detect provider ambiguity note. Both are diagnostics that ride the retry path, so they live
together apart from the recovery loop itself."""

from __future__ import annotations

import logging
import time
from typing import Any

from agent.error_classifier import FailoverReason, classify_api_error

logger = logging.getLogger("agent.conversation_loop")

_OPENROUTER_KEY_ENVS = ("OPENROUTER_API_KEY", "OPENAI_API_KEY")


def reset_hint(api_error: Exception) -> str:
    """``"~13m"`` until the ``reset_at`` parsed from *api_error* (epoch s/ms or ISO-8601), else ``""``.

    A bare "Rate limited. Waiting 60s" hides the one fact that decides whether to wait or switch
    models (#26889): a per-minute throttle and a 13-minute plan window look identical without it."""
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.credential_pool import _parse_absolute_timestamp
    from agent.usage_pricing import format_duration_compact
    reset_at = extract_api_error_context(api_error).get("reset_at")
    if reset_at is None:
        return ""
    remaining = (_parse_absolute_timestamp(reset_at) or 0.0) - time.time()
    return f"~{format_duration_compact(remaining)}" if remaining >= 1 else ""


def buffer_provider_ambiguity_hint(agent: Any, api_error: Exception, retry_count: int, base_url: Any = "") -> None:
    """First transport-class retry only: a provider chosen by env-key auto-detect that keeps
    timing out may simply be the wrong route — name the configured alternatives once. Buffered,
    so it replays only if the retries exhaust (#30797)."""
    if retry_count != 1:
        return
    hint = _provider_ambiguity_hint(agent, api_error, base_url)
    if hint:
        agent._buffer_diagnostic_status(f"💡 {hint}")


def _provider_ambiguity_hint(agent: Any, api_error: Exception, base_url: Any = "") -> str:
    """One-shot, provenance-gated mis-route hint for transport failures (#30797).

    When no explicit provider was requested and the first transport retry is backing off, name
    the other auto-detect-eligible providers whose keys are configured. Both facts come from
    provenance, never from a re-derivation: the ROUTE is the agent's own ``provider``, and the
    claim "auto-detected from your keys" is made only when the route's live credential IS one of
    the enumerated key values — a local-endpoint bypass, a pool entry or a rotated key cannot
    match, so the hint stays silent instead of guessing why the route was chosen. An explicitly
    requested provider suppresses it entirely. Empty string whenever any gate misses."""
    try:
        if classify_api_error(api_error, base_url=str(base_url or "")).reason is not FailoverReason.timeout:
            return ""
        requested = (getattr(agent, "requested_provider", None) or "").strip().lower()
        resolved = (getattr(agent, "provider", None) or "").strip().lower()
        route_key = getattr(agent, "api_key", None)
        if requested != "auto" or not resolved or not isinstance(route_key, str) or not route_key:
            return ""
        from hermes_cli.auth_env_candidates import env_key_provider_candidates
        candidates = env_key_provider_candidates()
        source_env = next((env_var for pid, env_var, value in candidates if pid == resolved and value == route_key), "")
        if resolved == "openrouter" and not source_env:
            source_env = _openrouter_source_env(route_key)
        if not source_env:
            return ""
        others = [pid for pid, _, value in candidates if pid != resolved and value != route_key]
        if not others:
            return ""
        return (
            f"No `model.provider` is set; '{resolved}' was auto-detected from your {source_env} "
            f"key, but {', '.join(dict.fromkeys(others))} also have keys configured. If this keeps "
            f"timing out, set `model.provider` in config.yaml to pin the one you meant."
        )
    except Exception:
        # The hint is a best-effort diagnostic on an already-failing call; never let it mask the retry.
        logger.debug("provider ambiguity hint skipped", exc_info=True)
        return ""


def _openrouter_source_env(route_key: str) -> str:
    """OpenRouter sits above the registry rungs: its key is OPENROUTER_API_KEY, or an
    OPENAI_API_KEY that carries the OpenRouter prefix."""
    from hermes_cli.auth import _scoped_key_env_reader, looks_like_openrouter_key
    read = _scoped_key_env_reader()
    for var in _OPENROUTER_KEY_ENVS:
        if read(var) == route_key and (var == "OPENROUTER_API_KEY" or looks_like_openrouter_key(route_key)):
            return var
    return ""
