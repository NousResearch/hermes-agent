"""``hermes permissions`` — inspect the declarative permission rules.

The rules live in ``config.yaml`` under ``permissions`` with the buckets
``deny``, ``ask_always``, ``ask`` and ``allow`` (first match wins, in that
precedence). This command shows what is configured and proposes the allow rule
that would cover a command, so a human decides whether to persist it — the
same shape codex proposes when it records an approval as a policy amendment.
"""

from __future__ import annotations


def build_permissions_parser(subparsers) -> None:
    """Attach the ``permissions`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "permissions",
        help="Inspect the declarative permission rules",
        description="Show the configured permissions rules and propose allow rules")
    parser.add_argument(
        "target_command", nargs="?",
        help="Command to analyse (prints the allow rule that would cover it)")
    parser.set_defaults(func=cmd_permissions)


def cmd_permissions(args) -> int:
    """Print the configured rules, or the rule that would cover a command."""
    from tools.permission_rules import _bucket_rules, _permissions_config, propose_amendment

    # NOT dest="command": the top-level subparsers already use that dest, and a
    # second positional with the same name overwrites it with None, which sends
    # the bare `hermes permissions` invocation to the chat instead.
    command = getattr(args, "target_command", None)
    if command:
        rule = propose_amendment(command)
        if rule is None:
            print("No allow rule is proposed for this command: a shell or an interpreter can "
                  "run anything, so a prefix rule would widen what the agent may do.")
            return 1
        print("# add this under permissions.allow in config.yaml:")
        print(f'  - "{rule}"')
        return 0

    try:
        section = _permissions_config() or {}
    except Exception as exc:
        print(f"could not read the permissions section: {exc}")
        return 2
    if not section:
        print("No permissions section is configured (config.yaml).")
        return 0
    for bucket in ("deny", "ask_always", "ask", "allow"):
        rules = _bucket_rules(bucket, section)
        print(f"{bucket} ({len(rules)}):")
        for rule in rules:
            print(f"  - {rule.raw}")
    return 0
