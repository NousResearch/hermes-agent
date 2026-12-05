"""The sudo privilege-flag rule reads sudo's OWN options, not the wrapped command's argv.

`sudo -n hubctl ps -a` was refused as a privilege chain because a lazy regex span over the rest of
the line read ps's `-a` as sudo's. The rule now walks sudo's option run positionally and stops at
the command word, reusing the shared wrapper grammar (`_option_kind` / `_short_bundle` /
`_long_option`).
"""

import pytest

from approval.detection.patterns import detect_dangerous_command
from approval.detection.sudo_flags import (
    SUDO_COMBINED_FLAG_DESCRIPTION,
    SUDO_PRIVILEGE_FLAG_DESCRIPTION,
    sudo_own_flag_findings,
)

PRIVILEGE = SUDO_PRIVILEGE_FLAG_DESCRIPTION
COMBINED = SUDO_COMBINED_FLAG_DESCRIPTION


@pytest.mark.parametrize("command,description", [
    # Each privilege flag alone, in sudo's own option run.
    ("sudo -s", PRIVILEGE),
    ("sudo -S id", PRIVILEGE),
    ("sudo -a", PRIVILEGE),
    ("sudo --askpass id", PRIVILEGE),
    ("sudo --stdin id", PRIVILEGE),
    # Long options resolve by unambiguous prefix, as sudo does.
    ("sudo --ask id", PRIVILEGE),
    ("sudo --std id", PRIVILEGE),
    # Combined short-flag form.
    ("sudo -nS true", COMBINED),
    ("sudo -sa", COMBINED),
    ("sudo -las", COMBINED),
    # An option that takes an operand consumes it: a username or prompt is not a flag.
    ("sudo -u root -S id", PRIVILEGE),
    ("sudo --close-from 3 -s id", PRIVILEGE),
    ("sudo -uroot -S id", PRIVILEGE),
    ("sudo -h host -s id", PRIVILEGE),
    ("sudo -p 'Password:' -s id", PRIVILEGE),
    ("sudo -C 3 -s id", PRIVILEGE),
    # `-H` is set-HOME, not `-h` (--host): it must not swallow the flag that follows it.
    ("sudo -H -s id", PRIVILEGE),
    # `--` after the flag does not retract it; a wrapper in front does not hide sudo's flags.
    ("sudo -s -- id", PRIVILEGE),
    ("timeout 5 sudo -s id", PRIVILEGE),
    ("env X=1 sudo -S id", PRIVILEGE),
    ("command sudo -s id", PRIVILEGE),
    ("echo x | sudo -s id", PRIVILEGE),
    # A redirection between sudo's options is not the command word.
    ("sudo -n 2>/dev/null -s id", PRIVILEGE),
    # Quotes and escapes the token scan resolves still count for the cost gate.
    ("'sudo' -s id", PRIVILEGE),
    ("su\\do -S id", PRIVILEGE),
])
def test_sudos_own_privilege_flag_is_flagged(command, description):
    assert detect_dangerous_command(command)[:2] == (True, description)
    assert list(sudo_own_flag_findings(command)) == [description]


@pytest.mark.parametrize("command", [
    # The regression: ps's / ls's own flags are not sudo's.
    "sudo -n hubctl ps -a",
    "sudo -n hubctl ls -la",
    "sudo -n hubctl ps -a | grep hub",
    "sudo hubctl ps -a",
    # The command word ends the run, flags and all.
    "sudo grep -a foo file",
    "sudo id -u",
    "sudo whoami",
    "sudo -u root -i",
    # A glued operand is a value, not a bundle: `-uS` sets -u to "S".
    "sudo -uS id",
    "sudo -uhubctl ps -a",
    "sudo --user=bob ps -a",
    # `--` stops the walk; what follows is the wrapped command's argv.
    "sudo -- id",
    "sudo -- -s id",
    # These long/short options are not privilege flags for this rule.
    "sudo --set-home id",
    "sudo --shell id",
    "sudo -H id",
    # sudo named as an argument, not run.
    "grep sudo file",
    "which sudo",
    "man sudo",
    "echo SUDO_USER=$SUDO_USER",
])
def test_wrapped_command_and_mentions_of_sudo_stay_silent(command):
    assert detect_dangerous_command(command)[:2] == (False, None)
    assert list(sudo_own_flag_findings(command)) == []
