"""``hermes logout`` subcommand parser."""

from __future__ import annotations

from typing import Callable

from providers import list_providers


def build_logout_parser(subparsers, *, cmd_logout: Callable) -> None:
    """Attach the ``logout`` subcommand to ``subparsers``."""
    logout_parser = subparsers.add_parser(
        "logout", help="Clear authentication for an inference provider",
        description="Remove stored credentials and reset provider config")
    plugin_providers = sorted(
        profile.name for profile in list_providers() if profile.oauth_base_url and profile.disconnect_account
    )
    logout_parser.add_argument(
        "--provider", choices=["nous", "openai-codex", "xai-oauth", *plugin_providers], default=None,
        help="Provider to log out from (default: active provider)")
    logout_parser.set_defaults(func=cmd_logout)
