from __future__ import annotations

import logging
import math
import os
from typing import Any

logger = logging.getLogger(__name__)

# Native Anthropic clients default to a 900s read timeout when none is configured.
DEFAULT_ANTHROPIC_TIMEOUT = 900.0


class FloorTimeout(float):
    """A timeout only a built-in floor chose (no caller or config set it): where a transport honors a
    configured provider/model timeout (Bedrock's read timeout), a longer one still wins over it."""


def _coerce_timeout(raw: object) -> float | None:
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return None
    return timeout if timeout > 0 else None


def _configured_provider_entry(config: object, provider_id: str, requested_provider: str | None) -> dict[str, Any] | None:
    """The provider's config block, resolving a named custom route's own entry first.

    A named custom route runs as provider ``custom`` while the user's entry name travels in
    ``requested_provider`` (``custom:ollama-local``), so ``providers.<runtime id>`` is empty.
    Resolve that named entry in ``providers:`` or the legacy ``custom_providers:`` list before
    falling back to the canonical provider id.
    """
    if not isinstance(config, dict):
        return None
    runtime = (provider_id or "").strip().lower()
    requested = (requested_provider or runtime).strip().lower()
    if requested and requested != "custom" and (runtime in {"custom", ""} or runtime.startswith("custom:")):
        try:
            from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
            path = named_custom_provider_config_path(requested, config)
        except Exception:
            logger.debug("Named custom provider lookup failed for %s", requested, exc_info=True)
            path = None
        if path is not None:
            section, where = path
            entries = config.get(section)
            if isinstance(entries, dict):
                entry = entries.get(where)
            elif isinstance(entries, list) and isinstance(where, int) and 0 <= where < len(entries):
                entry = entries[where]
            else:
                entry = None
            if isinstance(entry, dict):
                return entry
        # A tuning-only block has no endpoint, so the runtime resolver skips it; match its key/name directly.
        name = requested.split(":", 1)[1] if requested.startswith("custom:") else requested
        providers = config.get("providers")
        if isinstance(providers, dict):
            for key, entry in providers.items():
                if not isinstance(entry, dict):
                    continue
                if str(key).strip().lower() == name or (
                        str(entry.get("name") or "").strip().lower().replace(" ", "-") == name):
                    return entry
        return None
    providers = config.get("providers")
    provider_config = providers.get(provider_id, {}) if isinstance(providers, dict) else {}
    return provider_config if isinstance(provider_config, dict) else None


def _configured_timeout(provider_id: str, model: str | None, model_key: str, provider_key: str, *,
                         requested_provider: str | None = None) -> float | None:
    """Per-model ``providers.<id>.models.<model>.<model_key>`` wins over ``providers.<id>.<provider_key>``."""
    if not provider_id:
        return None
    try:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    except Exception:
        return None
    provider_config = _configured_provider_entry(config, provider_id, requested_provider)
    if provider_config is None:
        return None
    model_config = _get_model_config(provider_config, model)
    if model_config is not None:
        timeout = _coerce_timeout(model_config.get(model_key))
        if timeout is not None:
            return timeout
    return _coerce_timeout(provider_config.get(provider_key))


def _declared_timeout(provider_id: str, field: str) -> float | None:
    """The default *field* the provider's own profile declares."""
    if not provider_id:
        return None
    try:
        from providers import get_provider_profile
        profile = get_provider_profile(provider_id)
    except (AttributeError, ImportError, LookupError, OSError, RuntimeError, TypeError, ValueError):
        logger.debug("Provider profile lookup failed; no default timeout for %s", provider_id, exc_info=True)
        return None  # a default is optional: a broken provider plugin must not stop the call
    timeout = _coerce_timeout(getattr(profile, field, None))
    return timeout if timeout is not None and math.isfinite(timeout) else None


def get_provider_request_timeout(provider_id: str, model: str | None = None, *, streaming: bool = False,
                                  requested_provider: str | None = None) -> float | None:
    """The provider request timeout in seconds, if any: the configured one, else the provider profile's default.
    A timeout the user set by environment variable outranks that default, so the caller gets None and reads it.
    Pass *streaming* only when the caller reads HERMES_STREAM_READ_TIMEOUT; for any other it changes nothing.
    *requested_provider* names the entry of a named custom route (runtime provider ``custom``)."""
    configured = _configured_timeout(provider_id, model, "timeout_seconds", "request_timeout_seconds",
                                      requested_provider=requested_provider)
    if (configured is not None or "HERMES_API_TIMEOUT" in os.environ
            or (streaming and "HERMES_STREAM_READ_TIMEOUT" in os.environ)):
        return configured
    return _declared_timeout(provider_id, "request_timeout_seconds")


def get_provider_header_timeout(provider_id: str, model: str | None = None, *,
                                 requested_provider: str | None = None) -> float | None:
    """The response header timeout in seconds, if any: how long to wait for a provider's response
    headers before the request fails. Per-model ``header_timeout_seconds`` wins over the provider's
    own. A named custom route resolves its own entry through *requested_provider*."""
    return _configured_timeout(provider_id, model, "header_timeout_seconds", "header_timeout_seconds",
                                requested_provider=requested_provider)


def get_stream_read_timeout(provider_id: str, model: str | None, request_timeout: float, *, stale: float | None,
                              local: bool, requested_provider: str | None = None) -> float:
    """The socket read timeout of a stream whose :func:`get_provider_request_timeout` is *request_timeout*.
    The user's own is used as is. The profile's default never ends a stream before the *stale* deadline does,
    nor before a *local* server's 1800s to read the prompt."""
    if _configured_timeout(provider_id, model, "timeout_seconds", "request_timeout_seconds",
                            requested_provider=requested_provider) is not None:
        return request_timeout
    return max(request_timeout, stale if stale is not None and math.isfinite(stale) else 0.0, 1800.0 if local else 0.0)


def get_provider_stale_timeout(provider_id: str, model: str | None = None, *,
                                requested_provider: str | None = None) -> float | None:
    """Return a configured non-stream stale timeout in seconds, if any."""
    return _configured_timeout(provider_id, model, "stale_timeout_seconds", "stale_timeout_seconds",
                                requested_provider=requested_provider)


def get_provider_default_stale_timeout(provider_id: str, *, local: bool = False) -> float | None:
    """The stale timeout the provider's profile declares, if any. It stands in for Hermes' implicit default, so it
    is separate from :func:`get_provider_stale_timeout`, whose answer is the user's own and escapes the run budget.
    With *local*, None when the user or the managed config set the local-endpoint ceiling."""
    declared = _declared_timeout(provider_id, "stale_timeout_seconds")
    if declared is None or not local:
        return declared
    from hermes_cli.config_effective import load_user_config_effective  # with the managed layer, without defaults
    agent = load_user_config_effective().get("agent")
    chosen = isinstance(agent, dict) and "local_stream_stale_timeout" in agent
    return None if chosen or "HERMES_LOCAL_STREAM_STALE_TIMEOUT" in os.environ else declared


def _get_model_config(provider_config: dict[str, object], model: str | None) -> dict[str, object] | None:
    if not model:
        return None
    models = provider_config.get("models", {})
    model_config = models.get(model, {}) if isinstance(models, dict) else {}
    return model_config if isinstance(model_config, dict) else None


def timeout_with_header_cap(overall: float, header_timeout: float):
    """An ``httpx.Timeout`` whose read deadline is *header_timeout* (the wait for the response
    headers) and whose write/pool deadlines are the resolved *overall* request timeout."""
    from httpx import Timeout
    return Timeout(timeout=float(overall), connect=10.0, read=float(header_timeout))


def restore_body_read_timeout(response: Any, read_timeout: float) -> None:
    """Give *response* the normal body-read budget once its headers arrived.

    A configured ``header_timeout_seconds`` is applied as the request read timeout until the
    response head is in; from then on the body read budget applies again, so a reasoning model
    pausing between chunks is not cut off by a short header deadline. The request carries the
    timeout dict the HTTP transport reads its per-read deadline from.
    """
    request = getattr(response, "request", None)
    extensions = getattr(request, "extensions", None)
    timeout = extensions.get("timeout") if isinstance(extensions, dict) else None
    if isinstance(timeout, dict):
        timeout["read"] = float(read_timeout)


def build_provider_timeout(provider_id: str, model: str | None = None, *, requested_provider: str | None = None):
    """The OpenAI-wire client timeout for *provider_id*: an ``httpx.Timeout`` whose read timeout is the
    configured ``header_timeout_seconds`` when set, else the numeric request timeout (or None)."""
    request_timeout = get_provider_request_timeout(provider_id, model, requested_provider=requested_provider)
    header_timeout = get_provider_header_timeout(provider_id, model, requested_provider=requested_provider)
    if header_timeout is None:
        return request_timeout
    overall = request_timeout if (request_timeout is not None and request_timeout > 0) else 900.0
    return timeout_with_header_cap(overall, header_timeout)


def build_request_timeout(provider_id: str, model: str | None = None, *, overall: float,
                            requested_provider: str | None = None):
    """The per-request OpenAI-wire ``timeout``: an ``httpx.Timeout`` whose read timeout is the configured
    ``header_timeout_seconds`` when set, else the numeric *overall* request timeout."""
    header_timeout = get_provider_header_timeout(provider_id, model, requested_provider=requested_provider)
    if header_timeout is None:
        return overall
    return timeout_with_header_cap(overall, header_timeout)
