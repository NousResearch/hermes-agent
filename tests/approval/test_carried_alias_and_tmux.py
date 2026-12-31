"""A shell alias a git command defines and calls, and the command a tmux window starts with, reach the hardline
floor (#131563). Command strings are only passed to the detectors, never run.
"""

import pytest

from approval.detection.patterns import detect_hardline_command
from approval.detection.wrappers import _carried_payloads


@pytest.mark.parametrize("command", [
    "git -c 'alias.x=!shutdown now' x",
    "git -c alias.x='!shutdown now' x",
    "git -C /r -c alias.X='!reboot' x --flag",
    "git -c alias.x.command='!reboot' x",
    "git -c user.name=a -c alias.x='!cd /; reboot' x",
    "git -c alias.x='!nice' x reboot",
    "git --no-pager -c alias.x='!sh -c reboot' x",
    "sudo git -c alias.x='!reboot' x",
    "cd /r && git -c \"alias.x=!reboot\" x",
    "tmux new -d -s x 'shutdown now'",
    "tmux new-session -d shutdown now",
    "tmux -L sock -f /dev/null new -ds x -n w reboot",
    "tmux new -d 'ls' \\; splitw -h 'nice reboot'",
    "tmux new -d -nwork reboot",
    "git -c alias.x='!reboot' X",
    "tmux new -d -s a\\; splitw reboot",
    "tmux neww nice reboot\\; ls",
    "tmux neww -t s: 'cd /; reboot'",
    "tmux run-shell -b -d 5 reboot",
    "tmux respawn-pane -k -t 0 -- reboot",
    # tmux takes the `;` off the end of a word, also inside quotes
    "tmux neww rm -rf '/;' ls",
    "tmux neww rm -rf '/;'",
    'tmux neww rm -rf "/;" ls',
    'tmux neww rm -rf "$HOME;" ls',
    "tmux neww dd if=/dev/zero of=/dev/'sda;' ls",
    # before the subcommand, -c is a shell command
    "tmux -c 'shutdown now'",
    "tmux -c 'rm -rf /;'",
    "tmux -L s -c reboot",
    "tmux -uc reboot",
    "tmux -cshutdown",
    "tmux -c ls -c reboot",
    "tmux -c reboot --",
    "tmux -L 's;' neww reboot",
    "tmux new -d -c /tmp reboot",
    # an alias may name another alias, or carry its own -c
    "git -c alias.a='!reboot' -c alias.b=a b",
    "git -c alias.a='!reboot' -c alias.b=a -c alias.d='-p b -v' d",
    "git -c alias.b=\"-c 'alias.c=!reboot' c\" b",
    "git -c alias.a='!nice' -c alias.b='a reboot' b",
    "git -c alias.a='!nice' -c alias.b=a b reboot",
])
def test_command_run_by_the_carrier_hits_the_floor(command):
    assert detect_hardline_command(command)[0], command


@pytest.mark.parametrize("command", [
    "git -c 'alias.x=!shutdown now' status",  # git runs `status`; the alias is only defined
    "git -c alias.x='!reboot' -c alias.x='!ls' x",
    "git -c alias.x='!echo' x 'a; reboot'",
    "git -c alias.x='log --grep reboot' x",
    "git -c alias.x=xreboot x",  # an alias without `!` is a git command
    "git commit -m \"git -c alias.x='!reboot' x\"",
    "git -c",
    "git -c alias.x=!y",
    "tmux new -s reboot",
    "tmux neww echo 'a; reboot'",
    "tmux new -d -s a\\; rename-window reboot",
    r"tmux neww echo 'a\;' splitw reboot",
    "tmux new -d -s reboot 'npm start'",
    "tmux new -d -nreboot htop",
    "tmux kill-session -t reboot",
    "tmux send-keys -t s reboot Enter",
    "tmux new -d 'grep reboot log'",
    "tmux run-shell -d reboot 'echo a'",
    "tmux",
    "tmux new",
    "tmux neww echo 'a; reboot;'",
    "tmux -c reboot -c ls",
    "tmux -c reboot kill-server",  # tmux refuses -c together with a subcommand
    "tmux -c",
    "tmux new -d -c reboot ls",
    "git -c alias.a='!reboot' -c alias.b=a status",
    "git -c alias.a='!reboot' -c alias.b='log a' b",
    "git -c alias.a=b -c alias.b=a a",
    "git -c alias.a='!echo' -c alias.b=\"a 'x; reboot'\" b",
    "git -c alias.a='!reboot' -c alias.b=\"a 'x\" b",  # git rejects the unclosed quote
])
def test_names_arguments_and_uncalled_aliases_stay_off_the_floor(command):
    assert detect_hardline_command(command) == (False, None), command


def test_program_after_a_double_dash_may_start_with_a_dash():
    assert list(_carried_payloads("tmux new-session -d -- -t x")) == ["-t x"]
