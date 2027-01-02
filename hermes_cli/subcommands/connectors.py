"""``hermes connectors`` subcommand parser."""

from __future__ import annotations

import argparse
import json


def _json_object(text: str) -> dict:
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not valid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return value


def _cmd_connectors(args):
    from hermes_cli.connectors_cmd import cmd_connectors

    return cmd_connectors(args)


def build_connectors_parser(subparsers) -> None:
    """Attach the ``connectors`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "connectors", help="Manage hosted app connectors and their accounts",
        description="List, connect, rename and remove the app accounts Hermes uses through Nous Portal, "
                    "and choose which apps each agent (profile) may use.")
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

    rename = actions.add_parser("rename", help="Rename an account")
    rename.add_argument("app", help="App the account belongs to")
    rename.add_argument("name", help="Current name or label of the account")
    rename.add_argument("--to", required=True, help="New name for the account")

    disconnect = actions.add_parser("disconnect", help="Remove an account")
    disconnect.add_argument("app", help="App the account belongs to")
    disconnect.add_argument("--alias", help="Name or label of the account to remove")
    disconnect.add_argument("--yes", "-y", action="store_true", help="Skip the confirmation prompt")

    for verb, what in (("enable", "Let this agent (profile) use an app"),
                       ("disable", "Hide an app from this agent (profile); other agents keep it")):
        toggle = actions.add_parser(verb, help=what)
        toggle.add_argument("app", help="App to turn on or off, for example gmail")

    watch = actions.add_parser(
        "watch", help="Check an account for new items and get told when something matters",
        description="Without arguments, list the watched accounts. Only the default profile can watch accounts.")
    watch.add_argument("account", nargs="?", help="gmail, googlecalendar or slack, <app>/<account name> when you have "
                                                  "several, or mcp:<server> for a configured MCP server")
    watch.add_argument("state", nargs="?", choices=("on", "off"), help="Turn watching on or off")

    call = actions.add_parser(
        "call", help="Run one read-only app call and print its result as JSON",
        description="For scripts: no model, no prompts and no browser. Only tools labelled read-only run. Prints one "
                    "JSON document. Exit codes: 0 result, 1 failed or refused, 2 bad usage, 3 sign-in needed.")
    call.add_argument("connector", help="App, for example gmail, or mcp:<server> for a configured MCP server")
    call.add_argument("tool", help="Tool to run, for example GMAIL_FETCH_EMAILS")
    call.add_argument("--args", dest="call_args", metavar="JSON", type=_json_object, default={},
                      help="The tool's arguments as a JSON object")

    parser.set_defaults(func=_cmd_connectors)
    transfer = subparsers.add_parser("connector-transfer", help="Process a Desktop file transfer from standard input")
    transfer.set_defaults(func=_transfer)


def _transfer(args) -> None:
    from tools.connectors.gateway.device_transfer import main
    main(args)
