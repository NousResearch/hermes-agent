"""``hermes approvals`` subcommand parser."""

from __future__ import annotations

import argparse
from typing import Callable

from hermes_cli.subcommands._shared import add_json_flag


def build_approvals_parser(subparsers, *, cmd_approvals: Callable) -> None:
    """Attach the ``approvals`` subcommand to ``subparsers``."""
    approvals_parser = subparsers.add_parser(
        "approvals", help="Approval-prompt tools (mine history into allowlist proposals)",
        description="Tools for the dangerous-command approval system. "
            "`hermes approvals suggest` mines past approval decisions from "
            "the session database and proposes command_allowlist entries so "
            "repeatedly-approved commands stop prompting.")
    approvals_subparsers = approvals_parser.add_subparsers(
        dest="approvals_command", metavar="<subcommand>")

    suggest_parser = approvals_subparsers.add_parser(
        "suggest", help="Propose command_allowlist entries from past approvals",
        description="Scan the session database for dangerous-classified commands "
            "that ran with user approval, rank the recurring patterns, and "
            "print a numbered allowlist proposal. Nothing is written unless "
            "--apply is given. Destructive classes (recursive delete, sudo, "
            "disk writes, credential edits, ...) are never proposed.")
    suggest_parser.add_argument(
        "--apply", dest="apply_indices", metavar="N[,M...]",
        help="Merge the numbered proposals (from a prior run) into "
        "command_allowlist in config.yaml")
    add_json_flag(suggest_parser, "Emit machine-readable JSON instead of human-readable text")
    suggest_parser.add_argument(
        "--days", type=int, default=90,
        help="How far back to scan session history (default: 90; 0 = all)")
    suggest_parser.add_argument(
        "--min-count", dest="min_count", type=int, default=2,
        help="Minimum approval count for a pattern to be proposed (default: 2)")
    suggest_parser.add_argument(
        "--limit", type=int, default=20, help="Maximum number of proposals to show (default: 20)")
    suggest_parser.add_argument(
        "--db", help="Path to an alternate session database (default: ~/.hermes/state.db)")
    suggest_parser.set_defaults(func=cmd_approvals)

    test_parser = approvals_subparsers.add_parser(
        "test", help="Dry-run the approval verdict for a command (never executes it)",
        description="Evaluate a command against the REAL runtime approval guards — "
            "hardline blocklist, user approvals.deny rules, dangerous-pattern "
            "detection, allowlist, yolo/off bypass — and print the verdict, "
            "the matching rule, and the normalized-command trace, without "
            "executing the command, prompting anyone, or persisting anything. "
            "Exit codes: 0 allow, 2 ask-approval, 3 deny (hardline, user "
            "deny rule, or a command too complex to scan under yolo/off). Tip: use `--` before the command so its own flags "
            "aren't parsed: hermes approvals test -- rm -rf ./build")
    test_parser.add_argument(
        "--env-type", dest="env_type", default="local",
        help="Terminal backend type to evaluate against (default: local; "
        "isolated container backends like docker skip the guards)")
    add_json_flag(test_parser, "Emit machine-readable JSON instead of human-readable text")
    test_parser.add_argument(
        "command_words",
        nargs=argparse.REMAINDER,
        metavar="command",
        # NOTE: dest must NOT be "command" — main.py's startup path reads
        # args.command as the top-level subcommand name ("approvals").
        help="The command to evaluate (prefix with -- to protect its flags)")
    test_parser.set_defaults(func=cmd_approvals)

    grant_parser = approvals_subparsers.add_parser(
        "grant", help="Grant a scoped, expiring approval for one exact command",
        description="Record a context-bound grant (goose ToolPermissionStore pattern): "
            "it covers ONLY the exact command given (hash of its real arguments), "
            "optionally until a TTL elapses, and never outranks the hard floors. "
            "The approval gate then runs that command without prompting. "
            "Use `--` before the command so its own flags aren't parsed.")
    grant_parser.add_argument(
        "command_words", nargs=argparse.REMAINDER, metavar="command",
        help="The exact command to grant (prefix with -- to protect its flags)")
    grant_parser.add_argument(
        "--minutes", type=float, default=None,
        help="TTL in minutes (default: no expiry; 0 = no expiry)")
    grant_parser.add_argument("--label", default="", help="Human-readable label stored with the grant")
    add_json_flag(grant_parser, "Emit the grant entry as JSON")
    grant_parser.set_defaults(func=cmd_approvals)

    grants_parser = approvals_subparsers.add_parser(
        "grants", help="List / revoke scoped expiring grants",
        description="List live scoped grants (context key, tool, expiry, label) or "
            "revoke one by key/prefix (--revoke) or all (--clear).")
    grants_parser.add_argument("--revoke", metavar="KEY", default=None,
                               help="Revoke the grant with this context key (or unique prefix)")
    grants_parser.add_argument("--clear", action="store_true", help="Revoke ALL scoped grants")
    add_json_flag(grants_parser, "Emit the grant list as JSON")
    grants_parser.set_defaults(func=cmd_approvals)

    approvals_parser.set_defaults(func=cmd_approvals)
