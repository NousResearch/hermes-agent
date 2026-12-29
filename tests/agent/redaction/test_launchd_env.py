"""``launchctl print`` lists a job's environment as ``NAME => value``; the values of credentials are masked."""

import pytest

from agent import redact

VALUE = "opaqueCredentialValue123456"
OUTPUT = (f"gui/501/com.example = {{\n\tstate = running\n\tenvironment = {{\n\t\tTHIRD_PARTY_TOKEN => {VALUE}\n"
          f"\t\tDB_PASSWORD => two words\n\t\tTOKENIZER => cl100k_base\n\t\tPATH => /usr/bin:/bin\n\t}}\n}}\n")


@pytest.mark.parametrize("command", [
    "launchctl print gui/501/com.example", "cd /; sudo -n /bin/launchctl print system/x | grep -i token",
    "id\n(sudo -u root launchctl print system/x)"])
def test_launchd_environment_credentials_are_masked(command):
    shown = redact.redact_terminal_output(OUTPUT, command, force=True)
    assert VALUE not in shown and "two words" not in shown
    assert "\t\tTHIRD_PARTY_TOKEN => " in shown
    for kept in ("state = running", "TOKENIZER => cl100k_base", "PATH => /usr/bin:/bin"):
        assert kept in shown


def test_source_code_and_the_opt_out_are_left_alone(monkeypatch):
    for command in ("cat lib/config.pl", "cat 'launchctl print.txt'", "sudo cat 'launchctl print a.pl'", "cat 'Notes (launchctl print x).pl'",
                    "grep 'a\nlaunchctl print x' f.pl"):
        assert redact.redact_terminal_output(OUTPUT, command, force=True) == OUTPUT
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)
    assert redact.redact_terminal_output(OUTPUT, "launchctl print x") == OUTPUT
