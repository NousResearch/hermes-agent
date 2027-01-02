"""``hermes swarm wait``: block until a run ends and print its short report.

Started by an agent as a background terminal command with a notice on exit, this is the one message its chat gets.
"""

from __future__ import annotations

from hermes_cli.swarm_verbs._shared import wait_for, with_run


def register(subparsers) -> None:
    parser = subparsers.add_parser("wait", help="Wait until a run ends, then print its short report")
    parser.add_argument("id")
    parser.set_defaults(func=with_run(lambda _args, run: wait_for(run)))
