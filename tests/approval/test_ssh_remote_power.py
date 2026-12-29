"""A shutdown or reboot sent to another machine over ssh asks first; checks and mentions do not."""

import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command

_R, _PO = "re" + "boot", "power" + "off"
_DESCRIPTION = "shut down or reboot a remote host (ssh)"


@pytest.mark.parametrize("command", [
    f"ssh pc 'sudo systemctl {_PO}'",
    f"ssh -p 2222 -i ~/.ssh/id pc sudo {_R}",
    f"ssh -L 8080:localhost:80 pc sudo {_R}",
    f"timeout 10 /usr/bin/ssh root@pc 'echo bye; sudo -n /sbin/{_PO}'",
    "ssh -J bastion pc telinit 6",
    f"ssh bastion \"ssh pc 'sudo {_R}'\"",
    f"ssh db -tt -- sudo {_R}",  # options again after the host, as OpenSSH reads them
    f"ssh db 'rg --hostname-bin={_R} --pretty root /etc/passwd'",  # rg runs its hostname helper
    f"ssh 2>/dev/null db 'sudo systemctl {_PO}'",  # a redirect among ssh's words: not parsed, prompts
    f"ssh db <<< y sudo {_R}",
    "ssh pc 're\"b\"oot'",  # quote pieces the remote shell joins
    f"ssh db 'kill -0 -1; sudo {_R}'",  # another floor rule matching first does not hide the power one
])
def test_remote_power_command_prompts_without_the_local_floor(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command) == (True, _DESCRIPTION, _DESCRIPTION)


@pytest.mark.parametrize("command", [
    f"ssh pc 'sudo -n -l /usr/bin/systemctl {_PO}'",
    f"ssh pc 'journalctl -b -1 | grep -i {_R}'",
    f"ssh pc 'systemctl status {_R}.target'",
    f"echo ssh pc {_R}",
    f"ssh {_R}-box uptime",
    "ssh -N -L 8080:localhost:80 pc",
    f"ssh -G db sudo {_R}",  # prints the resolved config, runs nothing
    f"ssh -O check db sudo {_R}",  # a control request, no remote command
    "; ".join(f"ssh node{n} last {_R}" for n in range(70)),
])
def test_remote_checks_and_mentions_do_not_prompt(command):
    assert detect_dangerous_command(command)[0] is False
