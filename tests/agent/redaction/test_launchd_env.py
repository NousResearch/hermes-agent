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
    # backslash escapes, continued lines and $'...' strings
    "sudo launchctl \\\nprint system/x", "sudo -u \\\nroot launchctl print system/x", "echo it\\'s; launchctl print x",
    'grep "a\\"b" f; launchctl print x', 'echo "\\`foo"; launchctl print x', "echo $'Don\\'t'; launchctl print x",
    "laun\\\nchctl print x", "laun'ch'ctl print x", "\\launchctl print x", "echo `echo \\`launchctl print x\\``",
    'echo "`echo \\"a b\\"; launchctl print x`"', "echo a#b; launchctl print x",
    # every spelling of a prefix
    "sudo -uroot launchctl print x", "/usr/bin/sudo -u root launchctl print x", "sudo -nuroot -g wheel launchctl print x",
    "time -p launchctl print x", "time -- launchctl print x", "/usr/bin/time -o f launchctl print x",
    "command -p launchctl print x", "command -- launchctl print x", "exec -a name launchctl print x",
    "exec -cl launchctl print x", "builtin -- command launchctl print x", "sudo time -p launchctl print x",
    # commands that run the command after them
    "sudo launchctl asuser 501 launchctl print gui/501/x", "launchctl asuser $(id -u) /bin/launchctl print gui/501/x",
    "launchctl bsexec 1234 launchctl print x", "/bin/launchctl asuser 501 sudo -u me launchctl dumpstate",
    "timeout 10 launchctl print x", "sudo timeout -k 5 --signal KILL 30 launchctl dumpstate", "timeout --kill-after 5 -s KILL 9 launchctl print x", "gtimeout -v 5 launchctl print x",
    "/opt/homebrew/bin/timeout --kill-after=5 10 launchctl print x", "timeout 10 nice launchctl print x",
    "nice -n 5 launchctl dumpstate", "nice --adjustment 5 launchctl print x", "nice -5 launchctl print x", "caffeinate -dt 60 launchctl print x",
    "arch -arm64 launchctl print x", "arch -arch arm64 -d B -e A=b launchctl print x",
    "script -q /dev/null launchctl print x", "script -qt 0 -T %s out launchctl print x", "nohup launchctl print x",
    # redirections
    "2>/dev/null launchctl print x", "launchctl 2>/dev/null print x", "launchctl 2> /dev/null print x",
    "launchctl 2>&1 print x", "launchctl &>out print x", "<<<word launchctl print x", ">| 'a b' launchctl print x",
    "diff <(launchctl print a) b", "id | tee >(launchctl print x)", "id \nlaunchctl print x",
    # heredocs
    "cat > x.plist <<'EOF'\n<!-- the job's env -->\nEOF\nlaunchctl print x",
    "cat <<'EOF' \nit's\nEOF\nlaunchctl print x", "cat <<'a\\b'\nit's\na\\b\nlaunchctl print x",
    "cat <<-EOF > f\n\tit's\n\tEOF\nlaunchctl print x", "cat <<A <<\"B C\"\nit's\nA\nit's\nB C\nlaunchctl print x",
    "cat <<\\EOF && launchctl print x\nit's\nEOF", "cat <<EOF\nit's $(launchctl print x)\nEOF",
    'cat <<EOF\na "b `launchctl print x`\nEOF', "sudo /bin/bash <<'EOF'\nlaunchctl print x\nEOF",
    "cat <<'EOF' | sh\nlaunchctl print x\nEOF", "echo $((1 << n))\nlaunchctl print x",
    "out=$(cat <<'EOF'\na)\nEOF\nlaunchctl print x)",
    # nested deeper than the scan goes, so taken for a listing
    "".join(f"cat <<{i}\n$(" for i in range(12)) + "echo launchctl)" + ")".join(f"\n{i}\n" for i in range(11, -1, -1)),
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
                    "command -v launchctl print; cat f.pl", "time -p cat launchctl print", "cat f.pl; `which echo` launchctl print x",
                    'grep -A5 "\\$(launchctl print x)" f.pl', 'grep "\\`launchctl print x\\`" f.pl', "echo id\\; launchctl print x; cat f.pl",
                    "echo \\\nlaunchctl print x; cat f.pl", "echo $'a\\'\nlaunchctl print x'; cat f.pl", "echo '\\'; echo launchctl print x",
                    "command -pv launchctl print; cat f.pl", "command -V launchctl print", "sudo -nu launchctl print x",
                    "command -v bash launchctl print; cat f.pl", "command -p -V sudo -n launchctl print; cat f.pl",
                    "launchctl asuser 501 echo launchctl print x", "launchctl asuser launchctl print x", "launchctl bsexec 1 cat f.pl",
                    "timeout 10 echo launchctl print x", "timeout launchctl print x", "timeout 10 -v launchctl print x",
                    "nice -n launchctl print x", "caffeinate -w launchctl print x", "script launchctl print x", "arch -e launchctl print x",
                    "exec -a launchctl print x", "cat f.pl > launchctl print x", "cat f.pl >&2 launchctl print x",
                    "cat <<EOF\nlaunchctl print x\nEOF\ncat f.pl", "tee n <<'EOF'\nlaunchctl print x\nEOF\ncat f.pl",
                    "cat <<'EOF'\n$(launchctl print x)\nEOF\ncat f.pl", "cat <<EOF\n\\$(launchctl print x)\nEOF\ncat f.pl",
                    'cat <<EOF\n"\nlaunchctl print x\nEOF\ncat f.pl', 'echo "`echo \\"; launchctl print x\\"`"; cat f.pl',
                    "cat <<-'E F'\n\tlaunchctl print x\n\tE F\ncat f.pl", "bash -n f\ncat <<EOF\nlaunchctl print x\nEOF\ncat f.pl"):
        assert redact.redact_terminal_output(OUTPUT, command, force=True) == OUTPUT
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)
    assert redact.redact_terminal_output(OUTPUT, "launchctl print x") == OUTPUT
