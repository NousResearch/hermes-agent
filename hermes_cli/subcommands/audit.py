"""``hermes audit`` subcommand parser."""

from __future__ import annotations

from typing import Callable


def build_audit_parser(subparsers, *, cmd_audit: Callable) -> None:
    """Attach the ``audit`` subcommand to ``subparsers``."""
    p = subparsers.add_parser(
        "audit",
        help="Audit ledger of tool calls (who started each run)",
        description="Show recorded tool-call audit events from state.db, with the initiator "
                    "of each run (person / cron / single_query / unattended).",
    )
    p.add_argument("--unattended", action="store_true",
                   help="Nobody watching: only runs NOT started by a person "
                        "(cron, -q single query, unattended platforms)")
    p.add_argument("--limit", type=int, default=50, help="Max rows (default 50, cap 1000)")
    p.add_argument("--session", default=None, help="Filter by session id")
    p.add_argument("--tool", default=None, help="Filter by tool name")
    p.add_argument("--initiator", default=None,
                   help="Filter by initiator kind: person | cron | single_query | unattended")
    p.add_argument("--json", action="store_true", help="Emit raw JSON rows")
    p.set_defaults(func=cmd_audit)
