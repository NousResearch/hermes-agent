"""``hermes connectors`` subcommand parser."""

from __future__ import annotations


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

    export = actions.add_parser(
        "audit-export", help="Export this agent's connector call records for the signed-in workspace",
        description="Write this profile's content-free connector records (JSON lines) for the workspace of the "
                    "signed-in account only. Refuses when the account names no workspace.")
    export.add_argument("--output", "-o", help="Write to this file instead of standard output")

    parser.set_defaults(func=_cmd_connectors)
    transfer = subparsers.add_parser("connector-transfer", help="Process a Desktop file transfer from standard input")
    transfer.set_defaults(func=_transfer)


def _transfer(args) -> None:
    from tools.connectors.gateway.device_transfer import main
    main(args)
