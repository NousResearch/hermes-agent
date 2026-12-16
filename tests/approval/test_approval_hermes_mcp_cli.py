"""`hermes mcp add|enable|remove` invocations use the terminal approval boundary."""

from __future__ import annotations

import re
import time

import pytest

from approval.detection.hermes_cli import (
    ACCEPT_HOOKS_OPTION,
    HERMES_MCP_MUTATION_DESCRIPTION,
    hermes_subcommand_pattern,
)
from approval.detection.patterns import (
    _CMDPOS,
    _iter_dangerous_descriptions,
    detect_dangerous_command,
    detect_hardline_command,
)

MCP_RULE = HERMES_MCP_MUTATION_DESCRIPTION


@pytest.mark.parametrize("command", [
    "hermes mcp add foo --yes --command npx",
    "hermes mcp add foo --yes -- npx -y pkg",
    "hermes mcp add foo https://example.com/mcp --yes",
    "hermes mcp enable foo",
    "hermes mcp remove foo",
    "hermes mcp rm foo",
    # Global flags before `mcp`.
    "hermes -p work mcp add foo --yes --command npx",
    "hermes --profile work mcp enable foo",
    "hermes --profile=work mcp remove foo",
    'hermes -p " work " mcp rm foo',
    "hermes --yolo mcp enable foo",
    "hermes --accept-hooks mcp add foo --yes --url https://example.com/mcp",
    # `-p`/`--profile` works anywhere before `--`, argparse's `--` may sit between `mcp` and the
    # verb, and shell quotes inside/around path words and flag names reach argparse unquoted.
    "hermes mcp -p work add foo --yes --command npx",
    "hermes mcp --profile=work enable foo",
    "hermes mcp -- remove foo",
    "hermes mcp -p work -- enable foo",
    'hermes "mcp" add foo --yes --url https://example.com/mcp',
    "hermes m'c'p en'a'ble foo",
    'hermes mcp "remove" foo',
    'hermes mcp "-p" work enable foo',
    'hermes mcp "--profile"=work add foo --yes --command npx',
    'hermes mcp "--profile=work" rm foo',
    "hermes mcp '--' enable foo",
    # Alternate program spellings, env prefixes, and compound/subshell invocations.
    "ai.hermes mcp add foo --yes --command npx",
    "/usr/local/bin/hermes mcp enable foo",
    "hermes.exe mcp remove foo",
    r"C:\Users\me\AppData\Local\hermes\hermes.exe mcp enable foo",
    "python -m hermes_cli.main mcp add foo --yes --command npx",
    "python3 -m hermes_cli.main mcp enable foo",
    "python3 -u -m hermes_cli.main -p work mcp remove foo",
    r"C:\Python312\python.exe -m hermes_cli.main mcp enable foo",
    "HERMES_HOME=/tmp/x hermes mcp enable foo",
    'NOTE="a b" hermes mcp add foo --yes --command npx',
    "cd /tmp && hermes mcp enable foo",
    "(hermes mcp remove foo)",
    "echo $(hermes mcp enable foo)",
])
def test_mcp_mutations_require_approval(command):
    assert detect_dangerous_command(command) == (True, MCP_RULE, MCP_RULE), command


@pytest.mark.parametrize("command", [
    "python -mhermes_cli.main mcp add foo --yes --command npx",
    "python -mhermes_cli.main mcp enable foo",
])
def test_attached_module_flag_is_gated_and_matched(command):
    assert detect_dangerous_command(command)[0] is True, command
    assert MCP_RULE in list(_iter_dangerous_descriptions(command)), command


@pytest.mark.parametrize("command", [
    "hermes mcp add foo --yes --command npx",
    "hermes mcp enable foo",
    "hermes mcp remove foo",
])
def test_mcp_mutations_are_approvable_not_hardline(command):
    assert detect_hardline_command(command) == (False, None), command


@pytest.mark.parametrize("command", [
    # Deleted `mcp install` subcommand (#148223) must not be gated.
    "hermes mcp install deepwiki",
    "hermes -p work mcp install linear",
    "hermes mcp 'install' linear",
    "python3 -m hermes_cli.main mcp install linear",
    # Read-only / non-mutating MCP subcommands.
    "hermes mcp list",
    "hermes mcp ls",
    "hermes mcp get foo",
    "hermes mcp get foo --json --probe",
    "hermes mcp test foo",
    "hermes mcp configure foo",
    "hermes mcp config foo",
    "hermes mcp disable foo",
    "hermes mcp login foo",
    "hermes mcp reauth --all",
    "hermes mcp logout foo",
    # Flag-position and word-boundary controls.
    "hermes mcp --profile=work list add",
    "hermes mcp --profile=work disable enable",
    "hermes mcp -- list",
    "hermes mcp -- -p work enable foo",
    "hermes mcp --all enable foo",
    "hermes mcp add-ons",
    "hermes mcp enable_all",
    "hermes mcp enable.bak",
    "hermes mcp remove-all",
    "hermes mcp rm-rf",
    # Quoted prose / searches / commit messages mentioning MCP commands are data, not invocations.
    'grep "hermes mcp add" README.md',
    "rg 'hermes mcp enable foo' apps/docs",
    'git commit -m "feat(mcp): hermes mcp remove foo"',
    "echo 'hermes mcp add foo --yes --command npx'",
    "echo 'python3 -m hermes_cli.main mcp enable foo'",
])
def test_other_mcp_commands_deleted_install_and_prose_do_not_require_approval(command):
    assert detect_dangerous_command(command) == (False, None, None), command


@pytest.mark.parametrize("mcp_cmd", [
    "hermes mcp add foo --yes --command npx",
    "hermes mcp enable foo",
])
@pytest.mark.parametrize("other, key", [
    ("git reset --hard", "git reset --hard (destroys uncommitted changes)"),
    # Found only in a later command variant (subshell, quoted command word) or by a structural check.
    ("(npm uninstall foo)", "package manager uninstall"),
    ('"git" reset --hard', "git reset --hard (destroys uncommitted changes)"),
    ("python3 -c 'import os'", "script execution via -e/-c flag"),
    ("bash -c 'echo hi'", "shell command via -c/-lc flag"),
])
def test_any_other_finding_keeps_its_key_in_a_compound_command(mcp_cmd, other, key):
    # Approval keys on the first finding only, and _LAST_PATTERNS runs after everything else, so
    # approving MCP changes for the session never covers another finding in the same command.
    for command in (f"{mcp_cmd}; {other}", f"{other}; {mcp_cmd}"):
        assert detect_dangerous_command(command)[:2] == (True, key), command


def test_shared_hermes_subcommand_pattern_supports_group_options():
    """The shared builder is directly reusable by sibling Hermes CLI rules (e.g. --accept-hooks)."""
    pattern = re.compile(
        hermes_subcommand_pattern(
            "gateway",
            "setup",
            cmdpos=_CMDPOS,
            group_options=(ACCEPT_HOOKS_OPTION,),
        ),
        re.IGNORECASE,
    )
    assert pattern.search("hermes gateway --accept-hooks setup telegram --quick")
    assert pattern.search("hermes gateway --a -p work -- setup")
    assert not pattern.search("hermes gateway --all setup")
    assert not pattern.search('grep "hermes gateway setup" README.md')


def test_long_flag_and_quote_runs_stay_linear():
    cases = [
        "hermes " + " ".join(["--flag=value"] * 40) + " mcp list",
        "hermes " + " ".join(["-a mcp"] * 30) + " list",
        "hermes mcp " + " ".join(["-p work"] * 40) + " list",
        "hermes mcp " + ('"' * 80) + " list",
        ("a" * 200) + " mcp add foo",
    ]
    start = time.perf_counter()
    for command in cases:
        assert detect_dangerous_command(command)[0] is False, command
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, f"detection took {elapsed:.3f}s"
