"""Messaging setup requires approval, including quoted words, program forms, and gateway flags."""

import time

import pytest

from approval.detection.patterns import _iter_dangerous_descriptions, detect_dangerous_command

SETUP_RULE = "configure a messaging platform (changes who can reach the agent)"


@pytest.mark.parametrize("command", [
    "hermes gateway setup telegram --quick", "hermes -p work gateway setup",
    'hermes "gateway" setup telegram --quick', "hermes gateway 'setup' telegram",
    # Intra-word quote splicing on command, group, and verb words.
    'hermes gate"way" setup telegram --quick', 'hermes gateway set"up" telegram --quick',
    'hermes g"a"t\'e\'way s\'e\'t"u"p telegram --quick',
    '"hermes" gateway setup telegram --quick', 'herm"es" gateway setup telegram --quick',
    # -p/--profile is accepted anywhere before `--`, and a quoted flag word reaches argparse unquoted.
    "hermes gateway -p work setup telegram --quick", 'hermes "-p" work gateway setup telegram --quick',
    "hermes gateway --profile=work setup",
    # A quoted value may hold spaces (the profile scanner strips them).
    'hermes gateway -p " work " setup telegram --quick', 'hermes -p " work " gateway setup',
    "hermes gateway '--profile=work' setup",
    # argparse's `--` may sit between the path words, and quotes may sit inside the profile flag's name.
    "hermes gateway -- setup telegram", 'hermes gateway -"p" work setup telegram --quick',
    'hermes gateway --"profile"=work setup', 'hermes gateway "--profile"=work setup',
    # --accept-hooks is attached directly to gateway_parser (with argparse prefix abbreviations) and
    # may appear alongside -p/--profile in any order before `--`.
    "hermes gateway --accept-hooks setup telegram --quick",
    "hermes gateway --accept setup telegram --quick",
    "hermes gateway --a setup telegram --quick",
    'hermes gateway --"accept-hooks" setup telegram --quick',
    "hermes gateway --acc'ept' setup telegram --quick",
    "hermes gateway --accept-hooks -p work setup telegram --quick",
    "hermes gateway -p work --accept-hooks setup telegram --quick",
    "hermes gateway --profile=work --accept -- setup telegram --quick",
    "hermes --accept-hooks gateway --accept-hooks setup telegram --quick",
    # Alternate program spellings, env prefixes, and compound/subshell invocations.
    "ai.hermes gateway setup telegram --quick",
    "/usr/local/bin/hermes gateway setup telegram --quick",
    "hermes.exe gateway setup telegram --quick",
    r"C:\Users\me\AppData\Local\hermes\hermes.exe gateway setup telegram --quick",
    "python -m hermes_cli.main gateway setup telegram --quick",
    "python3 -m hermes_cli.main gateway setup telegram --quick",
    "python3 -u -m hermes_cli.main -p work gateway --accept-hooks setup telegram --quick",
    r"C:\Python312\python.exe -m hermes_cli.main gateway setup telegram --quick",
    "HERMES_HOME=/tmp/x hermes gateway setup telegram --quick",
    'NOTE="a b" hermes gateway setup telegram --quick',
    "cd /tmp && hermes gateway setup telegram --quick",
    "(hermes gateway setup telegram --quick)",
    "echo $(hermes gateway setup telegram --quick)",
])
def test_setup_requires_approval(command):
    dangerous, description, _ = detect_dangerous_command(command)
    assert dangerous is True, command
    assert description == SETUP_RULE


def test_attached_module_flag_is_gated_and_matched():
    command = "python -mhermes_cli.main gateway setup telegram --quick"
    assert detect_dangerous_command(command)[0] is True
    assert SETUP_RULE in list(_iter_dangerous_descriptions(command))


@pytest.mark.parametrize("command", [
    "hermes gateway status", "hermes gateway list", "hermes gateway setup-help", "hermes gateway setup_extra",
    "hermes gateway -p work status",
    "hermes gateway --accept-hooks status",
    "hermes gateway --accept-hooks status setup",
    # Unrecognized gateway flags (not --profile/-p or a prefix of --accept-hooks).
    "hermes gateway --all setup",
    "hermes gateway --accept-other setup",
    # After the group only profile/--accept-hooks flags are valid, so the next non-flag word is the verb.
    "hermes gateway --profile=work status setup", "hermes gateway -- status",
    # Quoted prose / reads / commit messages mentioning `hermes gateway setup` are data, not invocations.
    'grep "hermes gateway setup" README.md',
    "rg 'hermes gateway setup telegram --quick' apps/docs",
    'git commit -m "feat(gateway): hermes gateway setup telegram --quick"',
    "echo 'hermes gateway setup telegram --quick'",
    "echo 'python3 -m hermes_cli.main gateway setup telegram --quick'",
])
def test_other_gateway_commands_and_prose_are_unchanged(command):
    assert detect_dangerous_command(command)[0] is False, command


@pytest.mark.parametrize("other, key", [
    ("git reset --hard", "git reset --hard (destroys uncommitted changes)"),
    # Found only in a later command variant (subshell, quoted command word) or by a structural check.
    ("(npm uninstall foo)", "package manager uninstall"),
    ('"git" reset --hard', "git reset --hard (destroys uncommitted changes)"),
    ("python3 -c 'import os'", "script execution via -e/-c flag"),
    ("bash -c 'echo hi'", "shell command via -c/-lc flag"),
])
def test_any_other_finding_keeps_its_key_in_a_compound_command(other, key):
    # Approval keys on the first finding only, and this rule is checked after everything else, so approving it for
    # the session never covers another finding in the same command.
    for command in ("hermes gateway setup telegram --quick; " + other, other + "; hermes gateway setup telegram --quick"):
        assert detect_dangerous_command(command)[:2] == (True, key), command


def test_long_flag_and_quote_runs_stay_linear():
    cases = [
        "hermes " + " ".join(["--flag=value"] * 40) + " gateway status",
        "hermes " + " ".join(["-a gateway"] * 30) + " status",
        "hermes gateway " + " ".join(["--accept-hooks"] * 40) + " status",
        "hermes gateway " + ('"' * 80) + " status",
    ]
    start = time.perf_counter()
    for command in cases:
        assert detect_dangerous_command(command)[0] is False
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, f"detection took {elapsed:.3f}s"
