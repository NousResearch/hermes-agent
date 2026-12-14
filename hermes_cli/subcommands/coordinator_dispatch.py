"""``hermes coordinator-dispatch`` subcommand parser."""

from __future__ import annotations


def build_coordinator_dispatch_parser(subparsers) -> None:
    """Attach the ``coordinator-dispatch`` subcommand to *subparsers*.

    This is the real subprocess CLI entry point for an external relay (e.g.
    BigFlow's Factory bridge via ``HERMES_FACTORY_DISPATCH_COMMAND_PREFIX``):
    it calls the exact same fail-closed logic as the agent-facing
    ``coordinator_dispatch`` tool, with no LLM, chat session, or model
    provider in the path. See ``hermes profile enable-coordinator-dispatch``
    to mark a profile dispatch-only, and ``coordinator_dispatch.routes`` in
    that profile's config.yaml to configure routes.
    """
    from hermes_cli.coordinator_dispatch_cmd import cmd_coordinator_dispatch

    parser = subparsers.add_parser(
        "coordinator-dispatch",
        help="Run one operator-configured coordinator route (no LLM/chat/provider involved)",
        description="Execute a single configured `coordinator_dispatch.routes` entry exactly "
            "as the `coordinator_dispatch` agent tool would -- same marker check, same "
            "fail-closed-on-invalid-YAML behavior, same launcher snapshot/lock/SHA-256 "
            "verification, same busy/executed/failed/error outcome shape -- but invoked "
            "directly over argv with no LLM, chat session, or model provider anywhere in "
            "the path. This is the real subprocess command an external relay (e.g. BigFlow's "
            "Factory bridge via HERMES_FACTORY_DISPATCH_COMMAND_PREFIX) should call. Prints "
            "the tool's structured JSON payload (outcome/executed/success/returncode) to "
            "stdout and exits 0 on success, 75 on busy (the rc75 contract BigFlow already "
            "relies on), or the launcher's own nonzero exit code on any other failure.")
    parser.add_argument("--route", required=True, metavar="ROUTE", help="Configured route name")
    parser.add_argument(
        "--arg", action="append", default=None, dest="arg", metavar="TOKEN",
        help="One argument token allowlisted by the route's `allowed_args`; repeat for multiple")
    parser.set_defaults(func=cmd_coordinator_dispatch)
