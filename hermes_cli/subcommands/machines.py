"""``hermes machines`` subcommand parser."""

from __future__ import annotations


def build_machines_parser(subparsers) -> None:
    """Attach the ``machines`` subcommand to ``subparsers``."""
    machines_parser = subparsers.add_parser(
        "machines",
        help="Add, list, and test saved machines (shared with Desktop and Webapp)",
        description="Manage saved SSH machines in the shared machine registry and control "
            "which ones the agent may run tools on via device=\"<id>\".")
    from hermes_cli.machines_cmd import machines_command, register_cli as _machines_register
    _machines_register(machines_parser)
    machines_parser.set_defaults(func=machines_command)
