"""What an install with an API key and no chosen model runs on: the key's provider and its default model."""
from __future__ import annotations

import sys


def detected_key_route() -> tuple[str, str]:
    """``(provider, built-in default model)`` for the API key auto-detection would use, ``("", "")``
    without one. The model is ``""`` for a provider that only publishes a live list. No network."""
    from hermes_cli.auth import _env_key_auto_detected, _openrouter_auto_detected, _scoped_key_env_reader
    from hermes_cli.models import get_default_model_for_provider

    read = _scoped_key_env_reader()
    provider = "openrouter" if _openrouter_auto_detected(read) else _env_key_auto_detected(read, None)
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


def set_model(config: dict, provider: str, model: str) -> None:
    current = config.get("model")
    config["model"] = {**(current if isinstance(current, dict) else {}), "provider": provider, "default": model}


def unset_model_route(config: dict) -> tuple[str, str]:
    """``(provider, model)`` a new chat uses when *config* names neither, for screens that show the
    model; ``("", "")`` when the config does name one (or an endpoint), or no key is set."""
    model = config.get("model")
    if model_chosen(config) or (isinstance(model, dict) and (
            model.get("base_url") or model.get("provider") not in (None, "", "auto"))):
        return "", ""
    return detected_key_route()


def adopt_key_only_model(args) -> None:
    """A launch with only an API key set, for a provider with no built-in default model: pick one from
    its list and save it, instead of sending requests that name no model."""
    from hermes_cli.config import is_managed, load_config, save_config
    from hermes_cli.models import provider_label

    if getattr(args, "model", None) or getattr(args, "provider", None) or is_managed():
        return
    config = load_config()
    provider, model = unset_model_route(config)
    if not provider or model:
        return
    provider, model = detected_key_model()
    if model:
        set_model(config, provider, model)
        save_config(config)
        print(f"Using your {provider_label(provider)} key with {model}. Change it any time with: hermes model",
              file=sys.stderr)
