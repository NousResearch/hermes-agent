"""``hermes awareness`` subcommand parser."""

from __future__ import annotations


def build_awareness_parser(subparsers) -> None:
    """Attach the ``awareness`` subcommand to ``subparsers``."""
    from hermes_cli.awareness_cmd import cmd_awareness

    parser = subparsers.add_parser(
        "awareness", help="Inspect what Hermes noticed in the accounts it watches",
        description="Inspect the change queue: the new emails, events and messages the built-in "
                    "watchers found in the accounts you let Hermes watch (hermes connectors watch).")
    actions = parser.add_subparsers(dest="awareness_action")
    queue = actions.add_parser("queue", help="List queued changes")
    queue.add_argument("--all", action="store_true", help="Also list changes already handed on")
    queue.add_argument("--limit", type=int, default=50, help="At most this many rows (default 50)")
    queue.add_argument("--drain", action="store_true",
                       help="Hand the listed new changes on (marks them drained), as triage will")
    queue.add_argument("--json", action="store_true", help="Print JSON")
    status = actions.add_parser("status", help="Per watched account, the last 24 hours: changes, triage "
                                                "calls, wakes, cap holds and model cost")
    status.add_argument("--json", action="store_true", help="Print JSON")
    # Bare ``hermes awareness`` is ``queue`` with its defaults.
    parser.set_defaults(func=cmd_awareness, all=False, limit=50, drain=False, json=False)
