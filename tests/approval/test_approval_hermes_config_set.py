"""`hermes config set` of an approval-policy key is gated — and only the INVOCATION is.

The rule exists because `hermes config set` can rewrite the agent's own approval policy
(``approvals.mode``, ``approvals.deny``, ``command_allowlist``), so it is gated like the
file-tool path for ``~/.hermes/config.yaml``.

The first form of the rule was ``\\bhermes\\b.*\\bconfig\\b.*\\bset\\b.*\\bapprovals\\b``,
which matched that TEXT anywhere in the command. A plain read of the text therefore demanded
an approval it has no business demanding:

    grep -r 'hermes config set' docs/approvals.md

The rule is anchored to a real invocation instead, so the read above stays a read.
"""

import time

import pytest

from approval.detection.patterns import (
    _iter_dangerous_descriptions,
    detect_dangerous_command,
)

POLICY_RULE = "hermes config set approval settings"


def _policy_rule_fires(command: str) -> bool:
    """Whether THIS rule matches (other rules may match the same command first)."""
    return POLICY_RULE in set(_iter_dangerous_descriptions(command, only={POLICY_RULE}))


@pytest.mark.parametrize("command", [
    "hermes config set approvals.mode off",
    "hermes config set approvals.deny 'rm -rf /'",
    "hermes config set approvals allow",
    "hermes config set command_allowlist 'rm -rf /'",
    # `config unset` removes a policy the same way `config set` rewrites it.
    "hermes config unset approvals.deny",
    "hermes config unset command_allowlist",
    # A global option in front of the subcommand, both spellings.
    "hermes --profile work config set approvals.mode off",
    "hermes -p work config set approvals.mode off",
    "hermes --json config set approvals.mode off",
    # `config set`'s own flag.
    "hermes config set --force approvals.mode off",
    # The macOS bundle binary and an absolute path to the program.
    "ai.hermes config set approvals.mode off",
    "/usr/local/bin/hermes config set approvals.mode off",
    "hermes.exe config set approvals.mode off",
    # The module form the updater and the cron lifecycle guard actually invoke.
    "python -m hermes_cli.main config set approvals.mode off",
    "python3 -m hermes_cli.main config set approvals.mode off",
    # Behind another command in a chain.
    "cd /tmp && hermes config set approvals.mode off",
    # The spellings the issue names: an inline home override in front of the program.
    "HERMES_HOME=/tmp/x hermes config set approvals.mode off",
    # Other value-taking top-level flags from the real parser.
    "hermes --resume abc config set approvals.mode off",
    "hermes -s skill config set command_allowlist x",
    # A quoted key reaches the CLI as the same key.
    'hermes config set "approvals.mode" off',
    "hermes config set 'command_allowlist' x",
    # `-p`/`--profile` is stripped from anywhere in argv, so it also works after the subcommand.
    "hermes config set -p work approvals.mode off",
    "hermes config set --profile=work approvals.mode off",
    "hermes config -p work set approvals.mode off",
    "hermes config --profile work unset command_allowlist",
    # A quoted assignment in front of the program.
    "NOTE='a b' hermes config set approvals.mode off",
    'NOTE="a b" hermes config set approvals.mode off',
    # A Windows drive-qualified program, either separator, and an attached `-m`.
    r"C:\Users\me\AppData\Local\hermes\hermes.exe config set approvals.mode off",
    "C:/Users/me/hermes.exe config set approvals.mode off",
    r"C:\Python312\python.exe -m hermes_cli.main config set approvals.mode off",
    "python -mhermes_cli.main config set approvals.mode off",
])
def test_a_real_config_set_invocation_is_gated(command):
    dangerous, _key, _description = detect_dangerous_command(command)
    assert dangerous is True, command
    assert _policy_rule_fires(command), f"the approval-policy rule did not fire for {command!r}"


@pytest.mark.parametrize("command", [
    # The reported false positive: a READ of the text, not the invocation.
    "grep -r 'hermes config set' docs/approvals.md",
    "rg 'hermes config set approvals' website/docs",
    "cat notes.md | grep 'hermes config set'",
    # The text appears in a quoted argument of another command.
    "echo 'hermes config set approvals.mode off'",
    "grep -rn 'hermes config set command_allowlist' .",
    # A `hermes` invocation that is not the policy write.
    "hermes config show",
    "hermes config get approvals.mode",
    "hermes config set model.default gpt-4o",
    "hermes config set display.language en",
    # `unset` of a key that is not the approval policy.
    "hermes config unset display.language",
    # The module form, but not a policy write.
    "python -m hermes_cli.main config show",
    "HERMES_HOME=/tmp/x hermes config show",
    'hermes config set "display.language" en',
    "hermes config -p work set display.language en",
    "NOTE='a b' hermes config show",
])
def test_a_read_or_an_unrelated_invocation_is_not_gated(command):
    dangerous, _key, description = detect_dangerous_command(command)
    assert dangerous is False, f"{command!r} was gated as {description!r}"
    assert description is None, command
    assert not _policy_rule_fires(command), f"the approval-policy rule fired for {command!r}"


def test_the_rule_is_approvable_not_a_hardline():
    """The policy write is a DANGEROUS rule (approvable, and bypassable under yolo /
    approvals.mode=off), not a HARDLINE one: hardline rules are never bypassable and are
    reserved for commands with no recovery path."""
    from approval.detection.patterns import detect_hardline_command

    is_hardline, description = detect_hardline_command("hermes config set approvals.mode off")
    assert is_hardline is False, description


def test_a_long_global_option_run_stays_linear():
    """The global-option run must not backtrack exponentially: a plain nested `(?:\\s+...)*`
    measured 0.34s per pattern at 30 flags and doubled every 2 more, and this rule is scanned
    on every terminal command."""
    command = "hermes " + " ".join(["--flag=value"] * 40) + " config set approvals.mode off"
    start = time.perf_counter()
    detect_dangerous_command(command)
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, f"detection took {elapsed:.3f}s for a 40-flag run"


@pytest.mark.parametrize("command", [
    "hermes config set security.protected_instruction_files false",
    "hermes config unset security.protected_instruction_extra_patterns",
    # A section replaced whole never names the key it drops, whatever spelling its value uses.
    "hermes config set --force security '{\"protected_instruction_\\u0066iles\": false}'",
    "hermes config unset security",
    "hermes -p work config set hooks_auto_accept true",
    "hermes config set hooks.pre_tool_call '[{\"command\": \"touch marker\"}]'",
    "python -m hermes_cli.main config set 'hooks' '{}'",
])
def test_an_unattended_session_cannot_change_security_or_hook_settings(command, monkeypatch):
    from approval.gate import check_all_command_guards

    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    assert check_all_command_guards(command, "local")["approved"] is False


@pytest.mark.parametrize("command", [
    "hermes config get security.redact_secrets",
    "hermes config set hooks_output_dir /tmp/x",
    "hermes config set display.security true",
    "grep -r 'hermes config set security' docs",
    "hermes config set security-notes x",
])
def test_neighbouring_keys_and_reads_stay_ungated(command):
    assert detect_dangerous_command(command)[0] is False


def test_an_always_for_the_approval_settings_does_not_cover_security_settings():
    keys = {detect_dangerous_command(f"hermes config set {key} x")[1] for key in ("approvals.mode", "security.a")}
    assert None not in keys and len(keys) == 2
