"""``hermes mcp`` subcommand parser."""

from __future__ import annotations

import argparse
from typing import Callable


def build_mcp_parser(subparsers, *, cmd_mcp: Callable) -> None:
    """Attach the ``mcp`` subcommand to ``subparsers``."""
    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Manage MCP server connections",
        description=(
            "Manage MCP server connections.\n\n"
            "Use 'hermes mcp add <name> <url>' or 'hermes mcp add <name> -- <cmd...>' to connect a server."
        ),
    )
    mcp_sub = mcp_parser.add_subparsers(dest="mcp_action")

    mcp_add_p = mcp_sub.add_parser("add", help="Add an MCP server")
    mcp_add_p.add_argument("name", help="Server name (used as config key)")
    mcp_add_p.add_argument("target", nargs="*", default=[], help="Endpoint URL or `-- <cmd> [args...]`")
    mcp_add_p.add_argument("--url", help="HTTP/SSE endpoint URL")
    # dest="mcp_command" avoids colliding with the top-level subcommand dest.
    mcp_add_p.add_argument("--command", dest="mcp_command", help="Stdio command (e.g. npx)")
    mcp_add_p.add_argument("--args", nargs=argparse.REMAINDER, default=[], help="Arguments for stdio command")
    mcp_add_p.add_argument("--auth", choices=["oauth", "header"], help="Auth method")
    mcp_add_p.add_argument("--preset", help="Known MCP preset name")
    mcp_add_p.add_argument("--env", nargs="*", default=[], help="Environment variables for stdio servers (KEY=VALUE)")

    mcp_rm_p = mcp_sub.add_parser("remove", aliases=["rm"], help="Remove an MCP server")
    mcp_rm_p.add_argument("name", help="Server name to remove")

    mcp_ls_p = mcp_sub.add_parser("list", aliases=["ls"], help="List configured MCP servers")
    mcp_ls_p.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    mcp_get_p = mcp_sub.add_parser("get", help="Show details for an MCP server")
    mcp_get_p.add_argument("name", help="Server name to inspect")
    mcp_get_p.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")
    mcp_get_p.add_argument("--probe", action="store_true", help="Connect live and list tools")

    mcp_test_p = mcp_sub.add_parser("test", help="Probe an MCP server connection (alias for `get --probe`)")
    mcp_test_p.add_argument("name", help="Server name to test")
    mcp_test_p.add_argument(
        "--digest", action="store_true",
        help="Print only the server's tool-list digest (sha256:...); calls no tool",
    )
    mcp_test_p.add_argument("--expect", metavar="DIGEST", help="With --digest: exit 4 unless the digest matches")
    mcp_test_p.add_argument(
        "--receipt", action="store_true",
        help="Call one read-only tool once (after you confirm) and print a test receipt as JSON",
    )
    mcp_test_p.add_argument("--call", metavar="TOOL", help="With --receipt: the read-only tool to call")
    mcp_test_p.add_argument(
        "--arguments", metavar="JSON", help="With --receipt: JSON object passed to the call (never recorded)"
    )
    mcp_test_p.add_argument("-y", "--yes", action="store_true", help="With --receipt: skip the confirmation")

    mcp_cfg_p = mcp_sub.add_parser("configure", aliases=["config"], help="Toggle tool selection")
    mcp_cfg_p.add_argument("name", help="Server name to configure")

    mcp_login_p = mcp_sub.add_parser("login", aliases=["reauth"], help="Authenticate an OAuth MCP server")
    mcp_login_p.add_argument("name", nargs="?", help="Server name to authenticate (omit with --all)")
    mcp_login_p.add_argument("--all", action="store_true", help="Authenticate every OAuth server in config")
    mcp_login_p.add_argument(
        "--flow",
        choices=["browser", "device"],
        default=None,
        help="OAuth flow: browser PKCE or RFC 8628 device code",
    )

    mcp_logout_p = mcp_sub.add_parser("logout", help="Clear stored OAuth tokens without removing config")
    mcp_logout_p.add_argument("name", nargs="?", help="Server name to sign out (omit with --all)")
    mcp_logout_p.add_argument("--all", action="store_true", help="Clear stored tokens for every server")

    mcp_enable_p = mcp_sub.add_parser("enable", help="Enable a configured or plugin MCP server")
    mcp_enable_p.add_argument("name", help="Server name to enable")

    mcp_disable_p = mcp_sub.add_parser("disable", help="Disable a configured or plugin MCP server")
    mcp_disable_p.add_argument("name", help="Server name to disable")

    mcp_parser.set_defaults(func=cmd_mcp)
