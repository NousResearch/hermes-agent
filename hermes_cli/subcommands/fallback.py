"""``hermes fallback`` subcommand parser."""

from __future__ import annotations


def _cmd_fallback(args):
    from hermes_cli.fallback_cmd import cmd_fallback

    return cmd_fallback(args)


def build_fallback_parser(subparsers) -> None:
    """Attach the ``fallback`` subcommand to ``subparsers``."""
    from hermes_cli.subcommands._shared import add_json_flag

    fallback_parser = subparsers.add_parser(
        "fallback", help="Manage fallback providers (tried when the primary model fails)",
        description="Manage the fallback provider chain.  Fallback providers are tried "
            "in order when the primary model fails with rate-limit, overload, or "
            "connection errors.  See: "
            "https://hermes-agent.nousresearch.com/docs/user-guide/features/fallback-providers")
    fallback_subparsers = fallback_parser.add_subparsers(dest="fallback_command")
    fallback_subparsers.add_parser(
        "list", aliases=["ls"], help="Show the current fallback chain (default when no subcommand)")
    fallback_subparsers.add_parser(
        "add",
        help="Pick a provider + model (same picker as `hermes model`) and append to the chain")
    fallback_subparsers.add_parser(
        "remove", aliases=["rm"], help="Pick an entry to delete from the chain")
    fallback_subparsers.add_parser("clear", help="Remove all fallback entries")
    check = fallback_subparsers.add_parser(
        "check", help="Check each fallback entry is usable, without starting an agent session (exit 1 if not)")
    check.add_argument("--live", action="store_true",
                       help="Also send one minimal inference request per entry (on that entry's own provider/model)")
    add_json_flag(check, "Print the results as JSON")
    sticky = fallback_subparsers.add_parser(
        "sticky",
        help="Fallback Server Sticky Session (FSSS): keep the fallback primary after repeated primary failures",
        description="Fallback Server Sticky Session (FSSS). When the primary provider is unreachable across "
            "N consecutive prompt attempts (availability-class failures only), the fallback that served "
            "becomes the primary route machine-globally for a configured window; expiry reverts to "
            "primary-first. Opt-in: fallback.sticky_session.enabled in config.yaml (default off).")
    sticky_subs = sticky.add_subparsers(dest="sticky_action")
    sticky_status = sticky_subs.add_parser("status", help="Show FSSS state (default when no action is given)")
    add_json_flag(sticky_status, "Print the state as JSON")
    sticky_subs.add_parser("on", help="Enable FSSS (fallback.sticky_session.enabled=true)")
    sticky_subs.add_parser("off", help="Disable FSSS; prompts go primary-first again")
    sticky_set = sticky_subs.add_parser(
        "set", help="Set the sticky-window duration in hours (and optionally the trigger threshold)")
    sticky_set.add_argument("hours", type=float, help="Window duration in hours (e.g. 6, 12, 18)")
    sticky_set.add_argument("--trigger", type=int, default=None,
                            help="Consecutive primary availability failures that arm the window (default: keep current)")
    sticky_subs.add_parser("deactivate", help="Clear an armed window and the failure streak now")
    fallback_parser.set_defaults(func=_cmd_fallback)
