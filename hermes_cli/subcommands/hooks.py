"""``hermes hooks`` subcommand parser."""

from __future__ import annotations

from typing import Callable

from hermes_cli.subcommands._shared import add_accept_hooks_flag


def build_hooks_parser(subparsers, *, cmd_hooks: Callable) -> None:
    """Attach the ``hooks`` subcommand to ``subparsers``."""
    hooks_parser = subparsers.add_parser(
        "hooks", help="Inspect and manage shell-script hooks",
        description="Inspect shell-script hooks declared in ~/.hermes/config.yaml, "
            "test them against synthetic payloads, and manage the first-use "
            "consent allowlist at ~/.hermes/shell-hooks-allowlist.json.")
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
        help="Check each configured hook: exec bit, allowlist, mtime drift, "
            "JSON validity, and synthetic run timing")

    _hk_setup = hooks_subparsers.add_parser(
        "setup",
        help="Prepare a project: run its approved hooks.project_setup tasks once, without a model turn",
        description="Select the hooks.project_setup tasks from your config.yaml for --phase and this "
            "project, run each once in the project root, and report ready only if all succeed. "
            "A task whose script changed since approval asks again; nothing in the repository grants consent.")
    _hk_setup.add_argument("--phase", default="init", help="Task phase to run (default: init)")
    _hk_setup.add_argument("--project", default=".", help="Project directory (default: current directory)")
    _hk_setup.add_argument("--plan", action="store_true", help="Show the selected tasks and their consent; run nothing")
    _hk_setup.add_argument("--json", action="store_true", help="Print a machine-readable status object")
    add_accept_hooks_flag(_hk_setup)

    hooks_parser.set_defaults(func=cmd_hooks)
