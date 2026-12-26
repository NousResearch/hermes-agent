"""A terminal escape sequence hides text on a screen, not from the shell: what follows it still runs."""

import pytest

from approval.gate import detect_dangerous_command, detect_hardline_command


@pytest.mark.parametrize("command", [
    r"printf $'\e]0;build'; rm -rf /; printf $'\a'",
    r"printf $'\033]0;x'; reboot; printf $'\007'",
    "echo \x1b]; rm -rf / #\x07",
    "echo \x1bP; nice reboot #\x1b\\",
    "echo \x9d; rm -rf / #\x9c",
    "echo \x1b]; echo \\\x1b\nreboot #\x07",  # the escaped byte is no line continuation
    "echo \x1b]; echo a \x1b# b; reboot #\x07",  # nor does the `#` after it start a comment
])
def test_command_between_escape_introducer_and_terminator_is_scanned(command):
    assert detect_hardline_command(command)[0] is True


def test_escape_sequences_around_a_command_add_no_prompt():
    assert detect_dangerous_command(r"printf $'\e]0;build'; git push --force; printf $'\a'")[0] is True
    for command in (r"printf $'\e]0;t'; make test; printf $'\a'", r"echo -e $'\e[31mreboot now\e[0m'",
                    r"git commit -m $'\e[1mreboot docs'"):
        assert detect_dangerous_command(command)[0] is False
        assert detect_hardline_command(command)[0] is False
