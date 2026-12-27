"""``bash -n -c '<script>'`` parses the script and runs none of it, so its text is not a hard-stop."""

import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command


@pytest.mark.parametrize("command", [
    "bash -c -n -- 'reboot'",
    "bash -c -o noexec -- 'reboot'",
    "bash -nc 'rm -rf /'",
    "sudo sh -co noexec 'reboot'",
])
def test_syntax_check_prompts_instead_of_hard_stopping(command):
    assert detect_hardline_command(command)[0] is False
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", [
    "bash -c -n +n -- 'reboot'",
    "bash -c -o noexec +o noexec -- 'reboot'",
    "zsh -n -o exec -c 'reboot'",
    "zsh -n --exec -c 'reboot'",
    "ksh -i -n -c 'reboot'",
    "bash --rcfile -n -c 'reboot'",
    "bash -norc -c 'rm -rf /'",
    "zsh -onoglob -c 'reboot'",
    "zsh -onullglob -c 'rm -rf /'",
    "ksh -o interactive -n -c 'reboot'",
    "ksh --interactive -n -c 'reboot'",
    "bash -c -o errexit -- 'reboot'",
    "bash -n -c 'echo x'; reboot",
    'bash -n -c "$(reboot)"',
])
def test_script_that_still_runs_stays_hard_stopped(command):
    assert detect_hardline_command(command)[0] is True
