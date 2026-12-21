"""``hermes connectors`` subcommand parser."""

from __future__ import annotations

import argparse


def _cmd_connectors(args):
    from hermes_cli.connectors_cmd import cmd_connectors

    return cmd_connectors(args)


def build_connectors_parser(subparsers) -> None:
    """Attach the ``connectors`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "connectors", help="Manage hosted app connectors and their accounts",
        description="List, connect, rename and remove the app accounts Hermes uses through Nous Portal, "
                    "choose which apps each agent (profile) may use, and run read-only app calls from scripts.")
    actions = parser.add_subparsers(dest="connectors_action")

    actions.add_parser("list", aliases=["ls"], help="Show every connector and whether it is connected")

    accounts = actions.add_parser("accounts", help="Show connected accounts")
    accounts.add_argument("app", nargs="?", help="Only show accounts of this app")
    accounts.add_argument("--all", action="store_true", help="Also show retired accounts")

    connect = actions.add_parser("connect", help="Connect an app account in your browser")
    connect.add_argument("app", help="App to connect, for example gmail")
    connect.add_argument(
        "--alias", help="Name for a new account (for example work); with --reconnect, the name or label to repair")
    connect.add_argument("--reconnect", action="store_true", help="Repair an account that stopped working")
    connect.add_argument(
        "--force", action="store_true", help="With --reconnect, sign in again even if the account is connected")
    connect.add_argument(
        "--watch", action=argparse.BooleanOptionalAction, default=None,
        help="Let Hermes watch the new account for changes (asked when omitted; default no)")

    watch = actions.add_parser(
        "watch", help="Let Hermes watch an account for changes, or stop",
        description="Turn change watching on or off for one account. A watched account is checked every "
                    "5 minutes by a built-in scheduled job that reads only; the auxiliary model sorts what changed. "
                    "ACCOUNT is <app>, <app>/<account name>, or mcp:<server>.")
    watch.add_argument("account", help="For example gmail, gmail/work or mcp:mail")
    watch.add_argument("state", choices=("on", "off"), help="on to watch, off to stop")

    rename = actions.add_parser("rename", help="Rename an account")
    rename.add_argument("app", help="App the account belongs to")
    rename.add_argument("name", help="Current name or label of the account")
    rename.add_argument("--to", required=True, help="New name for the account")

    disconnect = actions.add_parser("disconnect", help="Remove an account")
    disconnect.add_argument("app", help="App the account belongs to")
    disconnect.add_argument("--alias", help="Name or label of the account to remove")
    disconnect.add_argument("--yes", "-y", action="store_true", help="Skip the confirmation prompt")

    call = actions.add_parser(
        "call", help="Run one read-only app tool and print its result as JSON",
        description="Run one read-only tool of a connected app and print its JSON result on stdout, for "
                    "check scripts. Only read-only tools run: an MCP tool marked readOnlyHint, or a hosted tool on "
                    "Hermes' read list. Exit status: 0 ok, 3 not signed "
                    "in or the account is not connected, 2 refused (not a read tool, unknown tool, bad "
                    "arguments), 1 any other failure.")
    call.add_argument("app", help="Hosted connector (for example gmail), or with --mcp an MCP server name")
    call.add_argument("tool", help="Tool name, for example GMAIL_FETCH_EMAILS")
    call.add_argument("--account", help="Name of the hosted account to use when the app has several")
    call.add_argument("--args", dest="call_args", default="{}", metavar="JSON",
                      help="Tool arguments as a JSON object (default: {})")
    call.add_argument("--mcp", action="store_true", help="APP is an MCP server configured in this profile")

    for verb, what in (("enable", "Let this agent (profile) use an app"),
                       ("disable", "Hide an app from this agent (profile); other agents keep it")):
        toggle = actions.add_parser(verb, help=what)
        toggle.add_argument("app", help="App to turn on or off, for example gmail")

    parser.set_defaults(func=_cmd_connectors)
    transfer = subparsers.add_parser("connector-transfer", help="Process a Desktop file transfer from standard input")
    transfer.set_defaults(func=_transfer)

    # Registered here, not in main.py: main.py is past its size cap, and awareness reads what the
    # connectors watch.
    from hermes_cli.subcommands.awareness import build_awareness_parser

    build_awareness_parser(subparsers)


def _transfer(args) -> None:
    from tools.connectors.gateway.device_transfer import main
    main(args)
