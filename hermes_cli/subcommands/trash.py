"""``hermes trash`` subcommand parser."""

from __future__ import annotations

from hermes_cli.subcommands._shared import add_json_flag


def _cmd_trash(args):
    from hermes_cli.trash import cmd_trash

    return cmd_trash(args)


def build_trash_parser(subparsers) -> None:
    """Attach the ``trash`` subcommand to ``subparsers``."""
    trash_parser = subparsers.add_parser(
        "trash", help="Move files to this machine's Trash instead of deleting them",
        description="Recoverable removal on the machine this command runs on. Items move to the "
            "Trash of their own volume (a symbolic link moves as the link, its target stays). "
            "When a volume has no usable Trash nothing is moved or deleted. Exit 0: done; 1: failed, "
            "nothing changed; 3: no usable Trash, nothing changed; 4: put stopped part-way, the moved "
            "items' restore commands are printed and the rest were left in place.")
    actions = trash_parser.add_subparsers(dest="trash_action", required=True)
    put_parser = actions.add_parser(
        "put", help="Move files or folders to the Trash",
        description="Move each path to the Trash. Every path is checked first; one refusal moves none.")
    put_parser.add_argument("paths", nargs="+", metavar="PATH", help="File, folder or link to move")
    add_json_flag(put_parser, "Print one JSON object on stdout")
    list_parser = actions.add_parser(
        "list", help="List items in the Trash",
        description="List the home Trash and the Trash of each volume holding a --near path "
            "(default: the current folder).")
    list_parser.add_argument("--near", action="append", metavar="PATH",
                             help="Also list the Trash of the volume holding PATH (repeatable)")
    add_json_flag(list_parser, "Print one JSON object on stdout")
    restore_parser = actions.add_parser(
        "restore", help="Put a trashed item back where it was",
        description="Restore the most recently trashed item that came from PATH. Refuses when "
            "PATH exists again or its folder is gone.")
    restore_parser.add_argument("path", metavar="PATH", help="The item's original path")
    add_json_flag(restore_parser, "Print one JSON object on stdout")
    for parser in (put_parser, list_parser, restore_parser):
        parser.set_defaults(func=_cmd_trash)
