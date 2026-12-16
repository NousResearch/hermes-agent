"""Every spelling of git's global options reaches the same subcommand (`git <opts> <subcommand>`).

The approval rules read the subcommand past the options the git binary skips, so `--git-dir=X`,
`--git-dir X`, `-C X`, `-CX` and a repeated option must give each command one verdict. A value that
ends in a `git` word (`--git-dir=<repo>/.git`, `-C ~/git`) used to end the option run, so the rules
anchored at the command position (the unattended default-branch push) never saw the push.
"""

import time

import pytest

from approval.gate import detect_dangerous_command
from approval.detection.remote_vcs import detect_remote_writes

REPO = "/home/user/scratch/repo"

# (option, value): every value-taking global option, with values that end in a `git` word.
OPTIONS = [
    ("--git-dir", f"{REPO}/.git"), ("--git-dir", REPO), ("--work-tree", REPO), ("-C", REPO),
    ("-C", "~/git"), ("-C", f"{REPO}/.git"), ("-c", "user.name=x"), ("-c", "alias.lg=git"),
    ("--namespace", "ns"), ("--exec-path", "/usr/lib/git"), ("--config-env", "a.b=GIT"),
    ("--attr-source", "HEAD"),
]
FLAGGED = ["reset --hard", "clean -fd", "branch -D old", "push --force origin x", "push origin +x",
           "push origin main", "push --all origin"]
BENIGN = ["status", "log --oneline", "push origin feature-x", "reset --soft HEAD~1", "branch -d old"]


def _spellings(option: str, value: str) -> list[str]:
    glued = f"{option}={value}" if option.startswith("--") else f"{option}{value}"
    return [f"{option} {value}", glued, f"{option} {value} {option} {value}", f"{glued} {glued}",
            f"{option} {value} --no-pager", f"--no-pager {glued}"]


def _verdict(command: str) -> tuple:
    dangerous = detect_dangerous_command(command)
    return dangerous[0], dangerous[2] if dangerous[0] else None, tuple(detect_remote_writes(command))


@pytest.mark.parametrize("subcommand", FLAGGED + BENIGN)
@pytest.mark.parametrize("option, value", OPTIONS)
def test_every_option_spelling_gets_the_plain_commands_verdict(option, value, subcommand):
    expected = _verdict(f"git {subcommand}")
    assert expected[0] or expected[2] or subcommand in BENIGN
    for spelling in _spellings(option, value):
        command = f"git {spelling} {subcommand}"
        assert _verdict(command) == expected, command


def test_the_unattended_push_rule_reads_past_a_git_dir():
    for command in (f"git --git-dir={REPO}/.git push origin main", f"git --git-dir {REPO}/.git push --all",
                    f"git -C ~/git --git-dir={REPO}/.git push origin HEAD:main",
                    "git -C a/git -C b/git -C c/git push origin main", "git -C a/git -C b/git -C c/git push --mirror"):
        assert detect_remote_writes(command), command
    assert detect_remote_writes(f"git --git-dir={REPO}/.git push origin feature-x") == []


def test_a_push_argument_ending_in_git_does_not_hide_a_later_force_flag():
    """A word like `x.git` inside a push's arguments is no new git command: the force rules read on."""
    for command in ("git --work-tree=/w/git push x.git --force -o x.git --force main-fix --mirror push",
                    "git push /w/git --force -o /a/git --force feat push",
                    "git push a=git https://h/r.git a=git --git-dir=/r/.git -f --git-dir=/r/.git push"):
        assert detect_dangerous_command(command)[0], command


def test_options_ending_in_git_are_read_in_linear_time():
    """Each inner `git` word starts its own search; every search must stop within a few words."""
    units = ["-C a/git ", "-c git ", f"--git-dir={REPO}/.git ", "--opt a/.git -q ", "-C a/git -c a -c a "]
    start = time.monotonic()
    for unit in units:
        run = unit * (3900 // len(unit))
        assert not detect_dangerous_command(f"git {run}log")[0], unit
        assert detect_remote_writes(f"git {run}log") == [], unit
    for unit in ("/a/git -o /b/git push ", "x.git -o y.git -q push "):
        run = unit * (3900 // len(unit))
        assert not detect_dangerous_command(f"git push {run}feature")[0], unit
    assert time.monotonic() - start < 3
