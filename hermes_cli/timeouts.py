from __future__ import annotations

import math
import os


def _coerce_timeout(raw: object) -> float | None:
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return None
    return timeout if timeout > 0 else None


def _configured_timeout(provider_id: str, model: str | None, model_key: str, provider_key: str) -> float | None:
    """Per-model ``providers.<id>.models.<model>.<model_key>`` wins over ``providers.<id>.<provider_key>``."""
    if not provider_id:
        return None
    try:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    except Exception:
        return None
    providers = config.get("providers", {}) if isinstance(config, dict) else {}
    provider_config = providers.get(provider_id, {}) if isinstance(providers, dict) else {}
    if not isinstance(provider_config, dict):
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
    from providers import get_provider_profile
    timeout = _coerce_timeout(getattr(get_provider_profile(provider_id), field, None))
    return timeout if timeout is not None and math.isfinite(timeout) else None


def get_provider_request_timeout(provider_id: str, model: str | None = None) -> float | None:
    """The provider request timeout in seconds, if any: the configured one, else the provider profile's default.
    A timeout the user set by environment variable outranks that default, so the caller gets None and reads it."""
    configured = _configured_timeout(provider_id, model, "timeout_seconds", "request_timeout_seconds")
    if configured is not None or "HERMES_API_TIMEOUT" in os.environ or "HERMES_STREAM_READ_TIMEOUT" in os.environ:
        return configured
    return _declared_timeout(provider_id, "request_timeout_seconds")


def get_provider_stale_timeout(provider_id: str, model: str | None = None) -> float | None:
    """Return a configured non-stream stale timeout in seconds, if any."""
    return _configured_timeout(provider_id, model, "stale_timeout_seconds", "stale_timeout_seconds")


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
