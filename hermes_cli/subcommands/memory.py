"""``hermes memory`` subcommand parser."""

from __future__ import annotations

from typing import Callable

from hermes_cli.subcommands._shared import add_yes_flag


def build_memory_parser(subparsers, *, cmd_memory: Callable) -> None:
    """Attach the ``memory`` subcommand to ``subparsers``."""
    memory_parser = subparsers.add_parser(
        "memory", help="Configure external memory provider",
        description="Set up and manage external memory provider plugins.\n\n"
            "Bundled providers: retaindb, byterover.\n"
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
    _ledger_parser = memory_sub.add_parser(
        "ledger", help="Show the append-only audit ledger of built-in memory writes")
    _ledger_parser.add_argument("-n", "--limit", type=int, default=20,
                                help="How many recent rows to show (default 20, 0 = all)")
    _ledger_parser.add_argument("--target", choices=["memory", "user"], default=None,
                                help="Filter by store target")
    _ledger_parser.add_argument("--action", default=None,
                                help="Filter by action (add|replace|patch|remove|batch)")
    _ledger_parser.add_argument("--actor", default=None,
                                help="Filter by actor (agent|curator|user|system|cron)")
    _ledger_parser.add_argument("-v", "--verbose", action="store_true",
                                help="Show the per-entry diff of each row")
    _ledger_parser.add_argument("--scope", default=None,
                                help="Memory scope to inspect: 'profile' (default) or 'project:<slug>'")
    memory_parser.set_defaults(func=cmd_memory)
