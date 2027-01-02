"""``hermes swarm`` subcommand parser. Each verb lives in its own module under ``hermes_cli/swarm_verbs/``."""

from __future__ import annotations

import importlib

# Registration order is the ``--help`` order. ``_work`` is the run's own process, never typed by a person.
VERBS = ("run", "status", "wait", "stop", "resume", "race", "_work")


def build_swarm_parser(subparsers) -> None:
    """Attach the ``swarm`` subcommand to ``subparsers``."""
    swarm_parser = subparsers.add_parser(
        "swarm", help="Run many agents from a Python script, or race them for one score",
        description="Run a Python script that starts agents, keeps every finished step on disk and can be resumed "
            "after a crash or a stop. The script runs with your own rights, like any script you start. See: "
            "https://hermes-agent.nousresearch.com/docs/user-guide/features/swarm")
    verbs = swarm_parser.add_subparsers(dest="swarm_action", metavar="{run,status,wait,stop,resume,race}")
    for name in VERBS:
        importlib.import_module(f"hermes_cli.swarm_verbs.{name.lstrip('_')}").register(verbs)

    def _help(_args) -> int:
        swarm_parser.print_help()
        return 2

    swarm_parser.set_defaults(func=_help)
