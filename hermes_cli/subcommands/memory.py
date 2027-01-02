"""``hermes memory`` subcommand parser."""

from __future__ import annotations

from typing import Callable

from hermes_cli.subcommands._shared import add_yes_flag


def build_memory_parser(subparsers, *, cmd_memory: Callable) -> None:
    """Attach the ``memory`` subcommand to ``subparsers``."""
    memory_parser = subparsers.add_parser(
        "memory", help="Configure external memory provider",
        description="Set up and manage external memory provider plugins.\n\n"
            "Catalog providers (e.g. honcho, hindsight, supermemory,\n"
            "mem0, openviking, holographic): hermes plugins install <name>.\n\n"
            "Only one external provider can be active at a time.\n"
            "Built-in memory (MEMORY.md/USER.md) is always active.")
    memory_sub = memory_parser.add_subparsers(dest="memory_command")
    _setup_parser = memory_sub.add_parser(
        "setup", help="Interactive provider selection and configuration")
    _setup_parser.add_argument(
        "provider", nargs="?", default=None,
        help="Provider to configure directly (e.g. honcho), skipping the picker")
    memory_sub.add_parser("status", help="Show current memory provider config")
    memory_sub.add_parser("off", help="Disable external provider (built-in only)")
    _reset_parser = memory_sub.add_parser(
        "reset", help="Erase all built-in memory (MEMORY.md and USER.md)")
    add_yes_flag(_reset_parser)
    _reset_parser.add_argument(
        "--target", choices=["all", "memory", "user"], default="all",
        help="Which store to reset: 'all' (default), 'memory', or 'user'")
    _share_parser = memory_sub.add_parser(
        "share", help="Copy chosen user-profile entries (e.g. your time zone) to other profiles",
        description="Copy entries you pick from this profile's USER.md into the profiles you name. "
            "Shows each profile's result first; a different local value for the same field is only "
            "replaced if you confirm it, and a profile with memory.write_approval on gets a pending "
            "write for /memory pending. Agent notes (MEMORY.md) and sessions are never copied, and "
            "nothing stays in sync afterwards.")
    _share_parser.add_argument(
        "--to", action="append", metavar="PROFILE",
        help="Profile to copy into (repeat for several); required")
    _share_parser.add_argument(
        "--entry", action="append", type=int, metavar="N",
        help="Entry number from --list to copy (repeat for several); omitted = pick interactively")
    _share_parser.add_argument("--list", action="store_true", help="List this profile's USER.md entries")
    _share_parser.add_argument(
        "--replace", action="store_true",
        help="Replace a recipient's different value for the same field without asking")
    add_yes_flag(_share_parser, help="Copy without the final confirmation (conflicts are skipped "
                                     "unless --replace)")
    memory_parser.set_defaults(func=cmd_memory)
