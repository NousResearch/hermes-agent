"""``approvals.deny`` rules read the program behind the wrappers and carriers the hardline floor reads.
Command strings are only passed to the matcher, never run.
"""

import pytest

from approval import context as approval_context
from approval import floors

_R = "r" + "m"


@pytest.fixture
def deny_rule(monkeypatch):
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"deny": [f"{_R} -rf*"]})
    return f"{_R} -rf*"


@pytest.mark.parametrize("prefix", [
    "doas -u root ", "xargs -n 1 ", "watch -n1 ", "flock -w 1 /tmp/l ", "systemd-run --scope ",
    "runuser -u root -- ", "sudo -D /tmp ", "doas watch flock /tmp/l ",
])
def test_deny_rule_reads_the_program_behind_a_wrapper(deny_rule, prefix):
    assert floors._match_user_deny_rule(f"{prefix}{_R} -rf /tmp/x") == deny_rule
    assert floors._match_user_deny_rule(f"{prefix}echo {_R} -rf /tmp/x") is None


@pytest.mark.parametrize("template", [
    "su -c '{}'", "su app -c '{}'", "runuser -l root -c '{}'", "script -c '{}' /dev/null", "flock /tmp/l -c '{}'",
    "watch 'cd /srv; {}'", "watch 'nice {}'",
    "xargs -n1 su -c '{}'", "su -c 'doas {}'", "find . -maxdepth 0 -exec {} \\;",
])
def test_deny_rule_reads_a_carried_command(deny_rule, template):
    assert floors._match_user_deny_rule(template.format(f"{_R} -rf /tmp/x")) == deny_rule
    assert floors._match_user_deny_rule(template.format(f"echo {_R} -rf /tmp/x")) is None


def test_deny_rule_reads_every_level_of_nested_carriers(deny_rule):
    for inner, verdict in ((f"{_R} -rf /tmp/x", deny_rule), ("ls", None)):
        command = f"su -c \"su -c 'doas watch {inner}'\""
        assert floors._match_user_deny_rule(command) == verdict


@pytest.mark.parametrize("template", ["find . -exec {} >/tmp/out -rf x \\;", "watch -x {} 2>/dev/null -rf x"])
def test_deny_rule_reads_an_argv_without_the_redirection_inside_it(deny_rule, template):
    assert floors._match_user_deny_rule(template.format(_R)) == deny_rule
