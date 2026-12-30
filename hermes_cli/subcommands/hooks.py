"""``hermes hooks`` subcommand parser."""

from __future__ import annotations

from typing import Callable


def build_hooks_parser(subparsers, *, cmd_hooks: Callable) -> None:
    """Attach the ``hooks`` subcommand to ``subparsers``."""
    from hermes_constants import display_hermes_home, get_process_hermes_home

    home = display_hermes_home(get_process_hermes_home())
    # argparse only %-formats a parser description when it contains "%(prog)".
    if "%(prog)" in home:
        home = home.replace("%", "%%")
    hooks_parser = subparsers.add_parser(
        "hooks", help="Inspect and manage shell-script hooks",
        description=f"Inspect shell-script hooks declared in {home}/config.yaml, "
            "test them against synthetic payloads, and manage the first-use "
            f"consent allowlist at {home}/shell-hooks-allowlist.json.")
    hooks_subparsers = hooks_parser.add_subparsers(dest="hooks_action")

    hooks_subparsers.add_parser(
        "list", aliases=["ls"],
        help="List configured hooks with matcher, timeout, and consent status")

    _hk_test = hooks_subparsers.add_parser(
        "test", help="Fire every hook matching <event> against a synthetic payload")
    _hk_test.add_argument(
        "event", help="Hook event name (e.g. pre_tool_call, pre_llm_call, subagent_stop)")
    _hk_test.add_argument(
        "--for-tool", dest="for_tool", default=None,
        help="Only fire hooks whose matcher matches this tool name "
            "(used for pre_tool_call / post_tool_call)")
    _hk_test.add_argument(
        "--payload-file", dest="payload_file", default=None,
        help="Path to a JSON file whose contents are merged into the "
            "synthetic payload before execution")

    _hk_revoke = hooks_subparsers.add_parser(
        "revoke", aliases=["remove", "rm"],
        help="Remove a command's allowlist entries (a running gateway drops it within about 30 seconds)")
    _hk_revoke.add_argument(
        "command", help="The exact command string to revoke (as declared in config.yaml)")

    hooks_subparsers.add_parser(
        "doctor",
        help="Check each configured hook: exec bit, allowlist, script changed since approval, "
            "JSON validity, and synthetic run timing")

    hooks_parser.set_defaults(func=cmd_hooks)
