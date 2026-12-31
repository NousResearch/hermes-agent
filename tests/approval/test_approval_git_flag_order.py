"""`git reset --hard` and `git clean -f` take their destructive flag after other options or
operands (`git reset -q --hard`, `git clean -d -f`); the approval gate must still see it."""

import re
import time

import pytest

from approval.detection.patterns import DANGEROUS_PATTERNS, _approval_key_aliases
from approval.gate import detect_dangerous_command


@pytest.mark.parametrize(
    "cmd",
    [
        "git reset -q --hard",
        "git reset --quiet --hard HEAD",
        "git reset HEAD~1 --hard",
        "git reset -q --ha",
        "git -C /tmp/x reset -q --hard",
        "git reset -q --hard && git status",
        "git clean -d -f",
        "git clean -x -d -f",
        "git clean -d --force",
        "git clean -d --forc",
        "git clean -q -xf",
        "git clean -e '*.log' -fd",
        "git clean -fe '*.log'",
        "git clean -n -e -f -f",
        "git clean -e 2>&1 build -f",
        "git clean --exclude build --force",
        "git -C /tmp/x clean -d -f",
        'git reset "$(git merge-base HEAD main)" --hard',
        "git reset `git rev-parse HEAD` --hard",
        "git clean -e 'a;b' -f",
        "git reset -q 2>&1 --hard",
        "git reset &>/dev/null --hard",
        "git reset >| reset.log --hard",
        "git reset>/dev/null --hard",
        "git clean -d >&2 -f",
    ],
)
def test_destructive_flag_after_other_arguments_is_flagged(cmd):
    assert detect_dangerous_command(cmd)[0], cmd


@pytest.mark.parametrize(
    "cmd",
    [
        "git reset -q",
        "git reset --soft HEAD~1",
        "git reset -q --mixed HEAD~1",
        "git reset HEAD file.txt",
        "git reset -q && echo --hard",
        "git reset -q; ls --hard",
        "git reset -q 2>&1 | grep -e --hard",
        "git clean -d 2>&1 && rm -f x",
        "git clean -n |& grep -f patterns.txt",
        "git clean -n",
        "git clean -d -n",
        "git clean --dry-run",
        "git clean -d --dry-run",
        "git clean -n --exclude=build.pdf",
        # The value of -e/--exclude is a pattern, also when it looks like an option.
        "git clean -n -efoo",
        "git clean -n -e*.pdf",
        "git clean -n -e -f",
        "git clean -n --exclude --force",
        "git clean -n -e 2>&1 -f",
        "git clean -n --exclude > clean.log --force",
        "git clean -d && rm -f x",
        "git clean -d | grep -f patterns.txt",
        'git commit -m "reset with --hard and clean -f"',
        "git reset -q\n--hard",
        # After `--` the word is a path.
        "git reset -q -- --hard",
        "git clean -n -- -f",
    ],
)
def test_safe_reset_and_clean_are_not_flagged(cmd):
    assert not detect_dangerous_command(cmd)[0], cmd


@pytest.mark.parametrize("cmd, stored_key", [
    ("git reset -q --hard", r"git\s+reset\s+--h(?:a(?:r(?:d)?)?)?"),
    ("git clean -d -f", r"git\s+clean\s+-[^\s]*f"),
])
def test_an_approval_stored_under_the_old_key_still_counts(cmd, stored_key):
    assert stored_key in _approval_key_aliases(detect_dangerous_command(cmd)[1])


@pytest.mark.parametrize("unit", ["-q ", "HEAD ", "git reset ", "git clean ", "a/git -d ", "'a' ", "$(x) ", "$( ", ">&", "2>&1 ",
                                  "&>x ", ">| ", "-e ", "-e -f ", "-e 2>&1 ", "-e >"])
def test_a_long_argument_run_is_scanned_linearly(unit):
    """The argument scan is atomic and stops at a `git` word, so neither a long run nor a repeated
    subcommand re-scans the rest. The detector's parser budget refuses huge commands before the
    rules run, so time the two rules."""
    rules = [re.compile(p, re.IGNORECASE) for p, desc in DANGEROUS_PATTERNS
             if desc.startswith(("git reset --hard", "git clean with force"))]
    assert len(rules) == 2
    start = time.monotonic()
    for verb in ("reset", "clean"):
        command = f"git {verb} " + unit * 20000 + "x"
        for rule in rules:
            assert not rule.search(command)
    assert time.monotonic() - start < 2
