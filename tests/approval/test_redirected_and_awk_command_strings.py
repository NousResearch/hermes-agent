"""The command string of a redirected ``sh -c`` is read like any other command."""

import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command

_REBOOT = (True, "system shutdown/reboot")
_REDIRECTIONS = ["2>/dev/null", "2>&1", "&>/dev/null", ">| out", ">& out", "{fd}>out", "2>> log"]


@pytest.mark.parametrize("redirection", _REDIRECTIONS)
@pytest.mark.parametrize("form", ["bash {r} -c 'reboot'", "sudo sh -c {r} 'reboot'"])
def test_redirection_does_not_hide_a_shell_command_string(redirection, form):
    assert detect_hardline_command(form.format(r=redirection)) == _REBOOT


@pytest.mark.parametrize("command", ["python3 2>/dev/null -c 'print(1)'", "perl 2>&1 -e 'print 1'"])
def test_redirection_does_not_hide_an_inline_script(command):
    assert detect_dangerous_command(command)[1] == "script execution via -e/-c flag"


@pytest.mark.parametrize("command", [
    "pwsh 2>/dev/null -Command 'Stop-Computer'",
    "pwsh -Command 2>/dev/null 'Stop-Computer'",
])
def test_redirection_does_not_hide_a_powershell_command_string(command):
    plain = detect_hardline_command("pwsh -Command 'Stop-Computer'")
    assert plain[0] is True and detect_hardline_command(command) == plain


def test_a_quoted_angle_bracket_argument_is_no_redirection():
    assert detect_dangerous_command("perl -F '>' -lane 'print $F[1]' f")[1] == "script execution via -e/-c flag"


@pytest.mark.parametrize("command", [
    # A script file ends the shell's own options: `-c` belongs to the script.
    "bash 2>&1 script.sh -c reboot",
    "python3 app.py 2>&1 -c x",
    # The options inside a process substitution belong to its own command.
    "bash <(grep -c reboot f)",
    "python3 <(jq -rc .script job.json)",
])
def test_data_stays_quiet(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command) == (False, None, None)
