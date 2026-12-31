"""A command git is told to run gets the answer it gets when typed. Command strings are only passed to the
detectors, never run.
"""

import pytest

from approval import floors
from approval.detection.patterns import detect_hardline_command


@pytest.mark.parametrize("command", [
    "git -c 'alias.x=!shutdown now' x",
    "git -C /r -c alias.X='!reboot' x --flag",
    "git -c alias.x.command='!reboot' x",
    "git -c user.name=a -c alias.x='!cd /; reboot' x",
    "git -c alias.x='!nice' x reboot",
    "sudo git -c alias.x='!reboot' x",
    "cd /r && git -c \"alias.x=!reboot\" x",
    "git -c alias.x='!reboot' X",
    # an alias may name another alias, or carry its own -c
    "git -c alias.a='!reboot' -c alias.b=a -c alias.d='-p b -v' d",
    "git -c alias.b=\"-c 'alias.c=!reboot' c\" b",
    "git -c alias.a='!nice' -c alias.b=a b reboot",
])
def test_called_shell_alias_hits_the_floor(command):
    assert detect_hardline_command(command)[0], command


@pytest.mark.parametrize("command", [
    "git -c 'alias.x=!shutdown now' status",  # git runs `status`; the alias is only defined
    "git -c alias.x='!reboot' -c alias.x='!ls' x",
    "git -c alias.x='!echo' x 'a; reboot'",
    "git -c alias.x='log --grep reboot' x",
    "git commit -m \"git -c alias.x='!reboot' x\"",
    "git -c",
    "git -c alias.x=!y",
    "git -c alias.a=b -c alias.b=a a",
    "git -c alias.a='!echo' -c alias.b=\"a 'x; reboot'\" b",
    "git -c alias.a='!reboot' -c alias.b=\"a 'x\" b",  # git rejects the unclosed quote
])
def test_alias_names_and_arguments_stay_off_the_floor(command):
    assert detect_hardline_command(command) == (False, None), command


def test_deny_rule_reads_the_command_of_a_called_alias(monkeypatch):
    monkeypatch.setattr(floors._ctx, "_get_approval_config", lambda: {"deny": ["rm *"]})
    assert floors._match_user_deny_rule("git -c alias.a='!rm -rf /srv/x' -c alias.b=a b") == "rm *"
