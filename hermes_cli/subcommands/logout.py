"""``hermes logout`` subcommand parser."""

from __future__ import annotations

from typing import Callable


def build_logout_parser(subparsers, *, cmd_logout: Callable) -> None:
    """Attach the ``logout`` subcommand to ``subparsers``."""
    logout_parser = subparsers.add_parser(
        "logout", help="Clear authentication for an inference provider",
        description="Remove stored credentials and reset provider config")
    logout_parser.add_argument(
        "--provider", type=_canonical_provider, choices=["nous", "openai-codex", "xai-oauth", "kilocode"], default=None,
        help="Provider to log out from (default: active provider)")
    logout_parser.set_defaults(func=cmd_logout)


def _canonical_provider(value: str) -> str:
    return "kilocode" if value in ("kilo-code", "kilo", "kilo-gateway") else value
