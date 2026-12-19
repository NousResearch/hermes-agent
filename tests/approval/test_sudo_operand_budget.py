"""Regression for #169499. All samples are input data, never executed."""
import shlex
from unittest.mock import patch

from approval.detection import parser_budget, sudo_stdin
from approval.detection.patterns import (
    detect_dangerous_command, detect_hardline_command, hardline_scan_incomplete,
)


def test_large_python_operand_is_not_a_sudo_stdin_option():
    examples = (
        ("", "x = 'hello'\n" * 5000),
        ("export EXAMPLE=demo; ", "folder = r'C:\\case\\demo'\n" + "x = 'case' + str(1234)\n" * 3500),
    )
    with patch.object(sudo_stdin, "_sudo_password_configured", return_value=False):
        for prefix, script in examples:
            segment = shlex.join(["sudo", "-k", "--", "python3", "-I", "-B", "-S", "-c", script])
            text = prefix + segment
            assert not sudo_stdin._sudo_requests_stdin(segment)
            assert sudo_stdin.check_sudo_stdin_guard(text) == (False, None)
            # A negative result from the hardline fallback is not a complete scan.
            assert detect_hardline_command(text) == (False, None)
            assert not hardline_scan_incomplete(text)
            assert detect_dangerous_command(text)[0]  # Separate operator review still applies.
            assert parser_budget.active() is None


def test_long_operand_does_not_hide_a_second_sudo_or_weaken_the_fallback():
    segment = shlex.join(["sudo", "--", "python3", "-S", "-c", "x = 'hello'\n" * 5000])
    with patch.object(sudo_stdin, "_sudo_password_configured", return_value=False):
        for flag in ("-S", "--stdin"):
            sample = segment + "; sudo " + flag + " -- true"
            assert sudo_stdin.check_sudo_stdin_guard(sample) == (True, sudo_stdin.SUDO_STDIN_DESCRIPTION)
        with patch.object(sudo_stdin, "_scan", side_effect=parser_budget.ParserBudgetExceeded):
            assert sudo_stdin.check_sudo_stdin_guard(segment)[0]
        assert detect_hardline_command(segment + "; reboot")[0]
        with patch.object(parser_budget, "MAX_SCAN_UNITS", 1), patch.object(parser_budget, "SCAN_UNITS_PER_CHAR", 0):
            assert detect_hardline_command(segment) == (False, None)
            assert hardline_scan_incomplete(segment)
    assert parser_budget.active() is None
