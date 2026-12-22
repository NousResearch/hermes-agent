"""``hermes bundles`` subcommand parser."""

from __future__ import annotations


def _cmd_bundles(args) -> None:
    from hermes_cli.bundles import bundles_command

    bundles_command(args)


def attach_bundles_subcommands(subparser) -> None:
    """Attach the ``hermes bundles`` subcommand tree without importing ``hermes_cli.bundles``."""
    subs = subparser.add_subparsers(dest="bundles_action")

    subs.add_parser("list", help="List installed skill bundles")

    p_show = subs.add_parser("show", help="Show one bundle's contents")
    p_show.add_argument("name", help="Bundle name")

    p_create = subs.add_parser(
        "create",
        help="Create a new skill bundle",
        description=(
            "Create a new bundle. Skills can be passed via --skill (repeat for "
            "multiple) or entered interactively when omitted."))
    p_create.add_argument("name", help="Bundle name (becomes the /slash command)")
    p_create.add_argument(
        "--skill", "-s", action="append", default=[],
        help="Skill name to include (repeat for multiple)")
    p_create.add_argument(
        "--description", "-d", default="",
        help="Human-readable description shown in /help and `hermes bundles list`")
    p_create.add_argument(
        "--instruction", "-i", default="",
        help="Extra guidance prepended to the loaded skill content")
    p_create.add_argument(
        "--force", "-f", action="store_true", help="Overwrite an existing bundle with the same name"
    )

    p_delete = subs.add_parser("delete", help="Delete a skill bundle")
    p_delete.add_argument("name", help="Bundle name")

    subs.add_parser("reload", help="Re-scan the bundles directory and report changes")


def build_bundles_parser(subparsers) -> None:
    """Attach the ``bundles`` subcommand to ``subparsers``."""
    bundles_parser = subparsers.add_parser(
        "bundles", help="Create, list, and manage skill bundles (aliases for multiple skills)",
        description="Skill bundles let you load several skills under one slash "
            "command. `/<bundle>` from the CLI or gateway loads every "
            "referenced skill at once.")
    attach_bundles_subcommands(bundles_parser)
    bundles_parser.set_defaults(func=_cmd_bundles)
