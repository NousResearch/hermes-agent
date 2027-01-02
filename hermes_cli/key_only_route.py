"""What an install with an API key and no chosen model runs on: the key's provider and its default model."""
from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)


def detected_key_route() -> tuple[str, str]:
    """``(provider, built-in default model)`` for the API key auto-detection would use, ``("", "")``
    without one. ``HERMES_INFERENCE_PROVIDER`` picks between several keys, as it does for a chat. The
    model is ``""`` for a provider that only publishes a live list. No network."""
    from hermes_cli.auth import (
        PROVIDER_REGISTRY, AuthError, _env_key_auto_detected, _openrouter_auto_detected, _scoped_key_env_reader,
        has_usable_secret, resolve_provider)
    from hermes_cli.models import get_default_model_for_provider
    from hermes_cli.runtime_provider import resolve_requested_provider

    read = _scoped_key_env_reader()
    requested = resolve_requested_provider()
    if requested == "auto":
        provider = "openrouter" if _openrouter_auto_detected(read) else _env_key_auto_detected(read, None)
    else:
        try:
            provider = resolve_provider(requested)
        except AuthError:
            return "", ""
        row = PROVIDER_REGISTRY.get(provider)
        if not (_openrouter_auto_detected(read) if provider == "openrouter" else row and row.auth_type == "api_key"
                and any(has_usable_secret(read(name)) for name in row.api_key_env_vars)):
            return "", ""
    return (provider, get_default_model_for_provider(provider)) if provider else ("", "")


def detected_key_model() -> tuple[str, str]:
    """:func:`detected_key_route`, asking a provider with no built-in default (Fireworks, DeepInfra, …)
    for its list: its profile's first suggestion there, else the cost-safe pick. ``("", "")`` when
    no model can be named."""
    from hermes_cli.models import cached_provider_model_ids, pick_silent_default_model
    from providers import get_provider_profile

    provider, model = detected_key_route()
    if provider and not model:
        listed = cached_provider_model_ids(provider)
        profile = get_provider_profile(provider)
        suggested = profile.fallback_models if profile is not None else ()
        model = next((mid for mid in suggested if mid in listed), "") or pick_silent_default_model(listed, provider)
    return (provider, model) if model else ("", "")


def model_chosen(config: dict) -> bool:
    model = config.get("model")
    return bool(model.get("default") or model.get("model") if isinstance(model, dict) else model)


def model_route_configured(config: dict) -> bool:
    """A model is chosen and something can serve it: a detected key, a named provider, or an endpoint or
    key of its own. The old starter config (``auto`` at OpenRouter's address) with no key is not that."""
    if not model_chosen(config):
        return False
    model = config.get("model")
    model = model if isinstance(model, dict) else {}
    endpoint = str(model.get("base_url") or "").rstrip("/")
    return bool(model.get("provider") not in (None, "", "auto") or model.get("api_key")
                or endpoint not in ("", "https://openrouter.ai/api/v1") or detected_key_route()[0])


def set_model(config: dict, provider: str, model: str) -> None:
    """Save the detected key's route without another route's endpoint: a leftover ``base_url`` would
    send this provider's key to that address."""
    from hermes_cli.config import clear_model_endpoint_credentials
    current = config.get("model")
    section = dict(current) if isinstance(current, dict) else {}
    clear_model_endpoint_credentials(section, clear_base_url=True)
    config["model"] = {**section, "provider": provider, "default": model}


def unset_model_route(config: dict) -> tuple[str, str]:
    """``(provider, model)`` a new chat uses when *config* names neither, for screens that show the
    model; ``("", "")`` when the config does name one (or an endpoint), or no key is set."""
    model = config.get("model")
    if model_chosen(config) or (isinstance(model, dict) and (
            model.get("base_url") or model.get("provider") not in (None, "", "auto"))):
        return "", ""
    return detected_key_route()


def unpicked_model(config: dict, pinned_provider: str = "", pinned_url: str = "") -> str:
    """The model to run when nobody chose one: the claimed welcome trial's, else the set API key's default.
    ``""`` for a job pinned to an endpoint, or to another provider than that key's: it may not serve it."""
    from hermes_cli.anon_auth import trial_model
    if trial := trial_model():
        return trial
    provider, model = unset_model_route(config)
    if pinned_url or (pinned_provider and pinned_provider != provider):
        return ""
    return model or (detected_key_model()[1] if provider else "")


def adopt_key_only_model() -> str:
    """Record the provider and model of an install that has only an API key, as ``hermes setup`` would.
    Called when a person starts Hermes in a terminal, never by a background process: a config write
    nobody sees can race another one. A no-op once a model is chosen or ``HERMES_INFERENCE_PROVIDER``
    picks the provider. Returns the line to tell the user, or ``""``. Never raises: an install with
    nothing recorded keeps resolving the key per turn."""
    try:
        from agent.secret_scope import get_secret_str
        from hermes_cli.config import is_managed, load_config, save_config, supports_file_tooling, user_config_ignored
        from hermes_cli.models import provider_label
        from hermes_cli.runtime_provider import resolve_requested_provider

        if is_managed() or user_config_ignored() or not supports_file_tooling():
            return ""
        if not unset_model_route(load_config())[0] or resolve_requested_provider() != "auto":
            return ""
        if any(get_secret_str(name).strip() for name in ("HERMES_MODEL", "HERMES_INFERENCE_MODEL")):
            return ""  # chosen there; cron would prefer the saved one
        provider, model = detected_key_model()  # may ask the provider for its list
        config = load_config()
        if not model or not unset_model_route(config)[0]:  # chosen meanwhile, from another window
            return ""
        set_model(config, provider, model)
        save_config(config)
        return f"Using your {provider_label(provider)} key with {model}. Change it any time with: hermes model"
    except Exception:
        logger.warning("could not record the model for the API key that is set", exc_info=True)
        return ""


def adopt_and_tell(args) -> None:
    """:func:`adopt_key_only_model` for a terminal launch, unless its flags name a route: those are for
    that launch only, and may be for another key than the one auto-detection would save."""
    if any(getattr(args, name, None) for name in ("model", "provider", "base_url", "api_key")):
        return
    if line := adopt_key_only_model():
        print(line, file=sys.stderr)
