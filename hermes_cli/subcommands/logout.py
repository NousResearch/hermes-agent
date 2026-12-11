"""``hermes logout`` subcommand parser."""

from __future__ import annotations

from typing import Callable


def build_logout_parser(subparsers, *, cmd_logout: Callable) -> None:
    """Attach the ``logout`` subcommand to ``subparsers``."""
    logout_parser = subparsers.add_parser(
        "logout", help="Clear authentication for an inference provider",
        description="Remove stored credentials and reset provider config")
    logout_parser.add_argument(
        "--provider", metavar="PROVIDER", default=None,
        help="Provider to log out from (default: active provider). Any provider Hermes "
             "knows is accepted; an unknown one is named and rejected by the command.")
    logout_parser.set_defaults(func=cmd_logout)
