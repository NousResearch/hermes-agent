"""The command string of a redirected ``sh -c`` and of an awk program is read like any other command."""

import os
import subprocess
import sys

import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_REBOOT = (True, "system shutdown/reboot")
_REDIRECTIONS = ["2>/dev/null", "2>&1", "&>/dev/null", ">| out", ">& out", "{fd}>out", "2>> log",
                 "2> >(cat)", "> >(tee err.log)", "< <(echo x)", "2> >(grep x | tee err.log; date)", "2> >(tee >(cat))"]


@pytest.mark.parametrize("redirection", _REDIRECTIONS)
@pytest.mark.parametrize("form", [
    "bash {r} -c 'reboot'", "sudo sh -c {r} 'reboot'", "su -c {r} 'reboot'", "runuser {r} -c 'reboot'",
    "script -c {r} 'reboot'", "env -S {r} 'reboot'", "env {r} -S 'reboot'", "eval {r} 'echo hi; reboot'",
])
def test_redirection_does_not_hide_a_command_string(redirection, form):
    assert detect_hardline_command(form.format(r=redirection)) == _REBOOT


@pytest.mark.parametrize("command", ["python3 2>/dev/null -c 'print(1)'", "perl 2>&1 -e 'print 1'",
                                     "python3 > >(tee log) -c 'print(1)'"])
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
    "awk 'BEGIN{system(\"reboot\")}'",
    'awk "BEGIN{system(\\"reboot\\")}"',
    "sudo gawk -F: 'BEGIN { system ( \"reboot\" ) }' f",
    "mawk '{print | \"reboot\"}' f",
    "gawk '{print |& \"reboot\"}' f",
    # The quote inside the regex literal opens no string.
    "awk '{gsub(/\"/, \"\"); system(\"reboot\")}' f",
    "awk '{x = /\"/; system(\"reboot\")}' f",
    # An escaped quote does not end the command.
    "awk 'BEGIN{system(\"echo \\\"x\\\"; reboot\")}'",
    "awk 2>&1 'BEGIN{system(\"reboot\")}'",
    "awk 'BEGIN{system((\"reboot\"))}'",
    "nawk '{print | (\"reboot\")}' f",
    "awk 'BEGIN{system(\"cd x\\nreboot\")}'",
    "awk '# strip the \" mark\n{system(\"reboot\")}' f",
    # Joined with a value that is not literal.
    "awk '{system(\"reboot \" $1)}' f",
])
def test_awk_shell_command_reaches_the_hardline_floor(command):
    assert detect_hardline_command(command) == _REBOOT


@pytest.mark.parametrize("command", [
    "awk '{system(\"rm -rf /home/\" $1 \"/.cache\")}' users.txt",
    "awk '{print | \"rm -rf ~/\" $1}' f",
])
def test_the_start_of_a_joined_path_asks_and_is_not_refused(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command)[0] is True


def test_an_unclosed_awk_string_is_read_in_one_pass():
    # Subprocess with a timeout: a search that restarts at every escaped quote holds the GIL for minutes.
    code = ("from approval.detection.awk_commands import awk_shell_commands\n"
            "assert awk_shell_commands(['{x' + chr(92) + chr(34) + (chr(92) + chr(34)) * 200_000]) == []\n")
    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, cwd=REPO_ROOT, env=env)


@pytest.mark.parametrize("command", [
    # A script file ends the shell's own options: `-c` belongs to the script.
    "bash 2>&1 script.sh -c reboot",
    "python3 app.py 2>&1 -c x",
    # The options inside a process substitution belong to its own command.
    "bash <(grep -c reboot f)",
    "python3 <(jq -rc .script job.json)",
    # Harmless commands awk runs, and command names that are data.
    "awk '{print $1 | \"sort\"}' f",
    "awk 'BEGIN{\"date\" | getline d; print d}'",
    # A command in front of `getline` is not read: its last string can be the end of a joined command.
    "awk '{sprintf(\"last %s\", \"reboot\") | getline x; print x}' f",
    "awk '{\"last \" $1 \" reboot\" | getline x; print x}' f",
    "awk -F'|' '{print $1 \"|\" \"reboot\"}' f",
    "awk '$1 == \"x\" || \"reboot\" ~ $2' f",
    "awk '/a|b/ {print \"reboot\"}' f",
    # The escaped quotes belong to the command awk runs: its `;` is text.
    "awk '{system(\"echo \\\"a; reboot\\\"\")}' f",
    # A quoted `>` is an argument, and a number apart from the operator is one too: `-c` belongs to the script.
    "bash -s '>' output -c reboot < parser.sh",
    "bash -s 1 >log -c reboot < parser.sh",
    "bash >(cat) -c reboot",
    "eval 'echo \">\" reboot'",
    "su -c 2>&1 'echo reboot'",
])
def test_data_and_harmless_awk_commands_stay_quiet(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command) == (False, None, None)
