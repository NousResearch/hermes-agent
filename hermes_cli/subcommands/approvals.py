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
            "you approved at the prompt, rank the recurring patterns, and "
            "print a numbered allowlist proposal. Nothing is written unless "
            "--apply is given. Only reviewed routine patterns (docker "
            "restart/stop/kill) are ever proposed.")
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
        "isolated sandboxes skip the guards; docker does only without host bind mounts)")
    add_json_flag(test_parser, "Emit machine-readable JSON instead of human-readable text")
    test_parser.add_argument(
        "--tool", metavar="NAME",
        help="Preview the approvals.tools decision for one call of this tool instead of a command: "
        "the verdict and every matching rule (deny, then ask, then allow)")
    test_parser.add_argument(
        "--args", dest="tool_args", metavar="JSON",
        help="With --tool: the call's arguments as a JSON object, e.g. '{\"target\": \"telegram:123\"}'")
    test_parser.add_argument(
        "command_words",
        nargs=argparse.REMAINDER,
        metavar="command",
        # NOTE: dest must NOT be "command" — main.py's startup path reads
        # args.command as the top-level subcommand name ("approvals").
        help="The command to evaluate (prefix with -- to protect its flags)")
    test_parser.set_defaults(func=cmd_approvals)

    history_parser = approvals_subparsers.add_parser(
        "history", help="Show past approval decisions and what each approved command then did",
        description="List dangerous-command approvals from the session database, newest last: "
            "the command (secrets redacted), who decided (you, smart approval, an earlier grant; "
            "or denied / no answer), whether the command then succeeded, failed or never ran, and "
            "which command_allowlist entry would let it run without asking today. Read-only; "
            "records age out with their sessions.")
    history_parser.add_argument(
        "--days", type=int, default=30, help="How far back to read (default: 30; 0 = all)")
    history_parser.add_argument(
        "--limit", type=int, default=50, help="Show at most this many of the newest decisions (default: 50)")
    add_json_flag(history_parser, "Emit machine-readable JSON instead of human-readable text")
    history_parser.add_argument(
        "--db", help="Path to an alternate session database (default: ~/.hermes/state.db)")
    history_parser.set_defaults(func=cmd_approvals)

    revoke_parser = approvals_subparsers.add_parser(
        "revoke", help="Remove a standing grant from command_allowlist",
        description="Remove one entry (an 'always' answer or a hand-added pattern) from "
            "command_allowlist in config.yaml, so matching commands ask again in new sessions. A "
            "session that already approved the command keeps that approval until it ends. Past "
            "approval records are not changed.")
    revoke_parser.add_argument("entry", help="The command_allowlist entry, as `hermes approvals history` shows it")
    revoke_parser.set_defaults(func=cmd_approvals)

    approvals_parser.set_defaults(func=cmd_approvals)
