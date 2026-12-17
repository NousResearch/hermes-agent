"""``hermes roles`` subcommand parser."""

from __future__ import annotations


def build_roles_parser(subparsers) -> None:
    """Attach the ``roles`` subcommand to ``subparsers``."""
    from hermes_cli.roles_cmd import cmd_roles
    from hermes_cli.subcommands._shared import add_json_flag

    parser = subparsers.add_parser(
        "roles", help="Review worker roles that delegation routes can give subagents",
        description="List, review and approve worker roles: markdown files a delegation route names with its "
            "`role` key. Profile roles live in <HERMES_HOME>/roles/; project roles in <project>/.hermes/roles/ "
            "run only after you approve their exact content.")
    parser.add_argument("--dir", help="Project directory (default: the current directory)")
    sub = parser.add_subparsers(dest="roles_command")
    add_json_flag(sub.add_parser("list", aliases=["ls"], help="List roles and their review state (default)"),
                  "Print the roles as JSON")
    sub.add_parser("show", help="Print a role in full, with what it gives a subagent").add_argument(
        "ref", help="<name>, profile:<name> or project:<name>")
    sub.add_parser("approve", help="Approve a project role's current content in this profile").add_argument(
        "name", help="Project role name")
    sub.add_parser("revoke", help="Withdraw a project role's approval").add_argument("name", help="Project role name")
    parser.set_defaults(func=cmd_roles)
