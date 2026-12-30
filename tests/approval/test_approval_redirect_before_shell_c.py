"""Redirections may sit anywhere in a command: they are not its argv.

``bash 2>/dev/null -c 'reboot'`` ran past the hardline floor because option parsing stopped at the
redirection, and ``2>&1`` / ``&>`` also cut the command at the ``&``. Detection-only strings.
"""
import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command

_REDIRECTIONS = [
    "2>&1", "2>/dev/null", "&>/dev/null", ">&2", "2>>log", ">| out", "<<<x", "{fd}>out", "2> /dev/null",
    '>"a b"', ">$(mktemp)",
]


@pytest.mark.parametrize("redirection", _REDIRECTIONS)
@pytest.mark.parametrize("form", ["bash {r} -c 'reboot'", 'echo "$(true; sh {r} -c \'reboot\')"'])
def test_redirection_before_shell_c_reaches_hardline_floor(redirection, form):
    command = form.format(r=redirection)
    assert detect_hardline_command(command) == (True, "system shutdown/reboot")


@pytest.mark.parametrize("command", [
    "bash 2>&1 script.sh -c reboot",  # a script name ends option parsing
    "bash script.sh 2>/dev/null -c reboot",
    "bash -x script.sh >out",
    "bash '>' -c reboot",  # a quoted `>` is a script name, not a redirection
    'ls 2>&1 | grep -c "a|b"',
])
def test_redirection_controls_are_not_hardline(command):
    assert detect_hardline_command(command) == (False, None)


@pytest.mark.parametrize("command", [
    "python3 2>/dev/null -c 'print(1)'",
    "python3 -c 'print(1)' 2>&1",
    "python3 2>&1 <<'EOF'\nprint(1)\nEOF",
])
def test_redirected_interpreter_still_needs_approval(command):
    assert detect_dangerous_command(command)[0] is True
