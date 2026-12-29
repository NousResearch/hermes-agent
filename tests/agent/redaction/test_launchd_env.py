"""``launchctl print`` lists a job's environment as ``NAME => value``; the values of credentials are masked."""

import pytest

from agent import redact

VALUE = "opaqueCredentialValue123456"
OUTPUT = (f"gui/501/com.example = {{\n\tstate = running\n\tenvironment = {{\n\t\tTHIRD_PARTY_TOKEN => {VALUE}\n"
          f"\t\tDB_PASSWORD => two words\n\t\tTOKENIZER => cl100k_base\n\t\tPATH => /usr/bin:/bin\n\t}}\n}}\n")
KEPT = ("state = running", "TOKENIZER => cl100k_base", "PATH => /usr/bin:/bin")


@pytest.mark.parametrize("command", [
    "launchctl print gui/501/com.example", "cd /; sudo -n /bin/launchctl print system/x | grep -i token",
    "id\n(sudo -u root launchctl print system/x)",
    # shell syntax in front of the command
    "for s in a b; do launchctl print system/$s; done", "if launchctl print x; then :; fi",
    "while ! launchctl print x; do sleep 1; done", "{ launchctl print x; }",
    'out=$(launchctl print system/x); echo "$out"', 'out="$(launchctl print system/x)"; echo "$out"',
    "echo `launchctl print system/x`", "FOO=1 launchctl print x", "time launchctl print x",
    "command launchctl print x", "exec launchctl print x", "builtin command launchctl print x",
    "sudo -u root -H launchctl print system/x", "sudo -Hu root launchctl print system/x",
    "sudo --user root -- launchctl print system/x", "sudo --user=root -n launchctl print system/x",
    "sudo -u $(id -un) launchctl print system/x", 'sudo -u "$(id -un)" launchctl print system/x',
    "case $1 in a) launchctl print x;; esac", "echo `launchctl print system/x` done",
    'out=$(echo "a)"; launchctl print system/x)',
    "# check the service's env\nlaunchctl print system/x", "id # isn't it\nlaunchctl print system/x",
    # quoted words
    '"/bin/launchctl" print gui/501/com.example', 'sudo -u "$USER" launchctl print gui/501/com.example',
    "'launchctl' 'print' system/x",
    # the other subcommands that list an environment
    "sudo launchctl procinfo 7475", "launchctl dumpstate", "launchctl dumpstate | grep -A3 environment",
])
def test_launchd_environment_credentials_are_masked(command):
    shown = redact.redact_terminal_output(OUTPUT, command, force=True)
    assert VALUE not in shown and "two words" not in shown
    assert "\t\tTHIRD_PARTY_TOKEN => " in shown
    for kept in KEPT:
        assert kept in shown


@pytest.mark.parametrize("gutter", ["4:", "5-", "     4\t", "12|", "  7: "])
def test_line_numbered_output_is_masked_and_keeps_its_numbers(gutter):
    numbered = "".join(f"{gutter}{line}\n" for line in OUTPUT.splitlines())
    shown = redact.redact_terminal_output(numbered, "launchctl print system/x | grep -n ''", force=True)
    assert VALUE not in shown and "two words" not in shown
    assert f"{gutter}\t\tTHIRD_PARTY_TOKEN => " in shown and f"{gutter}\t\tDB_PASSWORD => " in shown
    assert [line for line in numbered.splitlines() if any(kept in line for kept in KEPT)] == [
        line for line in shown.splitlines() if any(kept in line for kept in KEPT)]


def test_source_code_and_the_opt_out_are_left_alone(monkeypatch):
    for command in ("cat lib/config.pl", "cat 'launchctl print.txt'", "sudo cat 'launchctl print a.pl'", "cat 'Notes (launchctl print x).pl'",
                    "grep 'a\nlaunchctl print x' f.pl", 'grep "a\nlaunchctl print x" f.pl', 'cat "Notes (launchctl print x).pl"',
                    "cat 'a $(launchctl print x).pl'", "echo launchctl print x", "man launchctl print", "cat f.pl # launchctl print x",
                    "launchctl print-disabled system", "launchctl list", "sudo -u launchctl print x",
                    "cat it's.pl; cat launchctl print's.pl", 'cat f.pl; echo "$(date)" launchctl print x',
                    "cat f.pl; echo $(date) launchctl print x", "cat f.pl; echo `date` launchctl print x",
                    "command -v launchctl print; cat f.pl", "time -p cat launchctl print", "cat f.pl; `which echo` launchctl print x"):
        assert redact.redact_terminal_output(OUTPUT, command, force=True) == OUTPUT
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)
    assert redact.redact_terminal_output(OUTPUT, "launchctl print x") == OUTPUT
