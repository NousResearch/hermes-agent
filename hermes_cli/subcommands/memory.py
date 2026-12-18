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
    _irrelevant = memory_sub.add_parser(
        "irrelevant", help="Hide a recalled fact in one context (e.g. work) without changing it",
        description="Stop a recalled fact from being shown when your message falls in a context, "
            "e.g. keep your home address out of work questions. The fact itself is unchanged and "
            "still recalled everywhere else. Applies to providers that return typed recall.")
    _irrelevant.add_argument(
        "match", nargs="?", help="Topic or text of the recalled fact (e.g. 'home address')")
    _irrelevant.add_argument(
        "--context", help="Context name; a message containing this word is in the context (e.g. work)")
    _irrelevant.add_argument(
        "--also", default="", help="Comma-separated extra words that also put a message in the context")
    _irrelevant.add_argument("--undo", action="store_true", help="Remove the mark (restore recall)")
    _irrelevant.add_argument("--list", action="store_true", help="Show current marks")
    memory_parser.set_defaults(func=cmd_memory)
