"""Commands behind watch, systemd-run, runuser -u, script -c, a leading heredoc or a quoted Windows path
reach the hardline floor (#58736). Command strings are only passed to the detectors, never run.
"""

import pytest

from approval.detection.patterns import _PARSER_LIMIT_DESCRIPTION, detect_hardline_command

_R = "r" + "m"


def _nest(command: str, levels: int) -> str:
    """*command* inside *levels* ``su -c`` carriers."""
    for _ in range(levels):
        command = "su -c \"" + command.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return command


@pytest.mark.parametrize("command", [
    "watch reboot",
    "watch $'reboot'",
    "env -S $'nice reboot'",
    "env --split \"reboot $X\"",
    "watch -n1 reboot",
    "watch -n 1 -d reboot",
    "watch -q 3 -x reboot",
    "watch 'date; reboot'",
    "watch date ';' reboot",
    "watch \"sh -c 'reboot'\"",
    "watch -x sh -c 'nice reboot'",
    "watch --exec -- reboot",
    # -d takes the rest of its bundle as its value: no help, no argv mode.
    "watch -dh reboot",
    "watch -dn reboot",
    "watch -dn 1 reboot",
    "watch -dn $N reboot",
    "watch -dn -x sh -c 'nice reboot'",
    "watch -dn 1 -dn 1 reboot",
    "watch 2>&1 reboot",
    "su root 2>&1 -c reboot",
    "watch -dx 'date; nice reboot'",
    "su root -h -c reboot",  # a su that stops at the user name hands -h to the shell
    "su -s --help -c reboot",
    "script -O --version -c reboot",
    "screen -S demo -X screen reboot",
    "systemd-run reboot",
    "systemd-run --scope reboot",
    "systemd-run --user -p Nice=5 --unit=x reboot",
    "systemd-run --user \\\n  --scope \\\n  -p \\\n  Nice=5 \\\n  reboot",
    "nice \\\n  -n 5\\\n  reboot",
    "systemd-run \\\n--scope \\\nreboot",
    "systemd-run --on-active 60 -E A=b /sbin/reboot",
    "runuser -u root -- reboot",
    "runuser -u root fish -c reboot",
    "x=\"$(runuser -u root sh -c 'reboot')\"",
    "runuser -u root reboot",
    "runuser --user=root reboot",
    "runuser -g wheel -mu root reboot",
    "script -c reboot",
    "script -qc 'echo a; reboot' /dev/null",
    "script -mclassic -c reboot",
    "script -ttrace -c reboot",
    "flock --start 0 --length 10 /tmp/l reboot",
    "script /dev/null --command=reboot",
    "script -O out -c 'nice reboot'",
    "script -q out -- reboot",
    f'doas watch -n1 "script -c \'{_R} -rf /\' /dev/null"',
    "<<EOF /sbin/shutdown -h now",
    "<<-EOF reboot",
    rf'"C:\Program Files\Git\usr\bin\{_R}.exe" -rf /',
    r"'C:\Program Files\x\shutdown.exe' /s /t 0",
    r'echo a; nice "C:\Program Files\x\shutdown.exe" /s',
])
def test_command_run_by_the_carrier_hits_the_floor(command):
    assert detect_hardline_command(command)[0], command


@pytest.mark.parametrize("command", [
    "watch -n 5 'systemctl status reboot.target'",
    "watch -s reboot date",
    "watch 'dmesg | grep -E \"error|halt\"'",
    "watch -n 2 \"dmesg | grep -iE 'oom|halt|panic'\"",
    "watch -x grep -c 'a; reboot' log",
    "watch --exec grep -c 'a; reboot' log",
    "systemd-run --unit reboot echo ok",
    "systemd-run -u reboot --description shutdown echo ok",
    "runuser reboot",
    "runuser -l reboot",
    "runuser -u reboot echo ok",
    "runuser -s /bin/sh reboot -c ls",
    "script reboot",
    "script -ttyping.rec reboot",
    "script -O reboot -c ls",
    "script --log-out reboot -c ls",
    "script -c 'echo reboot' out",
    "<<reboot cat",
    r'echo "C:\Program Files\x\shutdown.exe" /s',
    r'"C:\Program Files\x\preshutdown.exe" /s',
    r'"C:\Program Files\shutdown\tool.exe" /s',
])
def test_option_values_and_arguments_stay_off_the_floor(command):
    assert detect_hardline_command(command) == (False, None), command


def test_carriers_are_read_to_the_limit_and_refused_past_it():
    assert detect_hardline_command(_nest("ls", 5)) == (False, None)
    assert detect_hardline_command(_nest("reboot", 5)) == (True, "system shutdown/reboot")
    assert detect_hardline_command(_nest("ls", 6)) == (True, _PARSER_LIMIT_DESCRIPTION)
