"""A dangerous command that is only named in quoted text nothing runs needs no approval (#87973).

Quoted text a command DOES run keeps the prompt; every row below prompts without the masking."""

from types import SimpleNamespace

import pytest

from approval.gate import _command_findings


@pytest.fixture(autouse=True)
def posix_host(monkeypatch):
    monkeypatch.setattr("approval.detection.inert_text.os", SimpleNamespace(name="posix"))


@pytest.mark.parametrize("command", [
    'grep -rn "rm -rf" src/ | head -20',
    "rg 'chmod -R 777' .",
    'git add -A && git commit -m "fix: stop rm -rf / from running\n\nIt said \\"git clean -fdx\\"."',
    "git log --oneline | grep 'git clean -fdx'",
    "echo 'DROP TABLE users;' > notes.txt",
    "echo 'rm -rf x' >&2; echo 'rm -rf x' 2>&1 | cat",
    "gh search issues 'hermes update fails'",
])
def test_text_that_is_only_shown_or_searched_needs_no_approval(command):
    assert _command_findings(command, "local") == []


@pytest.mark.parametrize("command", [
    "echo 'rm -rf x' | sh",
    "echo 'rm -rf x' > notes.txt; sh notes.txt",
    "echo 'rm -rf x' > .git/hooks/pre-commit",
    "echo 'rm -rf x' >&2'.sh'",
    "echo 'rm -rf x' >&2=a.sh",
    "echo 'a b'; rm -rf x",
    "echo \\'; rm -rf x; echo \\'",
    "echo $'\\''; rm -rf x; echo $'\\''",
    'git commit -m "$(rm -rf x)"',
    'grep "`rm -rf x`" src',
    "GIT_EDITOR='rm -rf x' git commit",
    "git -c core.editor='rm -rf x' commit",
    "rg --pre 'rm -rf x' foo",
    "printf -v 'a[$(rm -rf x)]' '%s' y",
    "echo(){ sh -c \"$1\"; }; echo 'rm -rf x'",
    "echo 'rm -rf x' & true",
    "ssh host 'rm -rf x'",
    'git branch "-D" main && git reset "--hard"',
])
def test_text_a_command_runs_still_needs_approval(command):
    assert _command_findings(command, "local")


def test_text_another_shell_may_read_first_still_needs_approval(monkeypatch):
    # An SSH login shell may be fish, which ends some of these quotes early and runs the middle.
    command = "echo 'a b'; echo '; rm -rf x; '"
    assert not _command_findings(command, "local")
    assert _command_findings(command, "ssh") and _command_findings(command)
    # On Windows `!cmd` runs in cmd.exe, where `'` quotes nothing.
    monkeypatch.setattr("approval.detection.inert_text.os", SimpleNamespace(name="nt"))
    assert _command_findings(command, "local")
