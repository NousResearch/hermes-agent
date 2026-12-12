"""``hermes logout`` subcommand parser."""

from __future__ import annotations

import os
from typing import Callable


def build_logout_parser(subparsers, *, cmd_logout: Callable) -> None:
    """Attach the ``logout`` subcommand to ``subparsers``."""
    logout_parser = subparsers.add_parser(
        "logout", help="Clear authentication for an inference provider",
        description="Remove stored credentials and reset provider config")
    logout_parser.add_argument(
        "--provider", type=_explicit_logout_provider, default=None,
        help="Provider to log out from (default: active provider)")
    logout_parser.set_defaults(func=cmd_logout)


def _explicit_logout_provider(name: str) -> str:
    from argparse import ArgumentTypeError

    if name in ("nous", "openai-codex", "xai-oauth"):
        return name
    from hermes_cli.auth_plugin_providers import plugin_profile

    profile = plugin_profile(name)
    if profile and profile.owns_logout:
        return profile.name
    raise ArgumentTypeError(f"Unknown logout provider: {name}")


def _configured_provider(auth) -> str:
    try:
        config = auth.read_raw_config()
    except (OSError, ValueError):
        return ""
    model = config.get("model") if config else None
    provider = model.get("provider") if isinstance(model, dict) else None
    return provider.strip().lower() if isinstance(provider, str) else ""


def _reset_model_provider(auth) -> None:
    path = auth.get_config_path()
    if not auth.config_exists(path):
        return
    auth.require_readable_config_before_write(path)
    config = auth.read_raw_config()
    if not config:
        return
    model = config.get("model")
    if isinstance(model, dict):
        model["provider"] = "auto"
        if "base_url" in model:
            model["base_url"] = auth.OPENROUTER_BASE_URL
    auth.atomic_config_replace(path, config)


def logout_command(args) -> None:
    from hermes_cli import auth
    from hermes_cli.auth_plugin_providers import dispatch_plugin_auth, plugin_profile

    provider = getattr(args, "provider", None)
    if provider and not auth.is_known_auth_provider(provider):
        print(f"Unknown provider: {provider}")
        raise SystemExit(1)
    configured = _configured_provider(auth)
    target = provider or auth.get_active_provider()
    if not target:
        flow = auth.OAUTH_PROVIDER_FLOWS.get(configured)
        profile = plugin_profile(configured)
        if (flow and flow.logout_from_config) or (profile and profile.owns_logout):
            target = configured
    if not target:
        print("No provider is currently logged in.")
        return
    profile = plugin_profile(target)
    if profile and profile.owns_logout:
        if dispatch_plugin_auth("logout", args, profile.name):
            return
        raise SystemExit(f"{profile.name} did not handle logout; no credentials were changed.")
    if target == "nous":
        from hermes_cli.anon_auth import FREE_TIER_NOT_SIGNED_IN, is_guest_state

        if is_guest_state(auth.get_provider_auth_state("nous")):
            print(FREE_TIER_NOT_SIGNED_IN)
            return
    reset = target in auth.PROVIDER_REGISTRY and configured == target
    name = auth.get_auth_provider_display_name(target)
    if not (auth.clear_provider_auth(target) or reset):
        print(f"No auth state found for {name}.")
        return
    if target == "nous":
        from hermes_cli.auth_nous import _clear_shared_nous_state

        _clear_shared_nous_state("logout")
    if reset:
        _reset_model_provider(auth)
    print(f"Logged out of {name}.")
    if not reset:
        print("Model provider configuration was unchanged.")
    elif os.getenv("OPENROUTER_API_KEY"):
        print("Hermes will use OpenRouter for inference.")
    else:
        print("Run `hermes model` or configure an API key to use Hermes.")
