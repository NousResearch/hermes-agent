"""An inline awk program that hands text to /bin/sh needs approval; awk strings, regexes and comments do not.

``system()``, ``print | "cmd"``, ``"cmd" | getline`` and ``|&`` run a shell command. Detection-only strings.
"""
import pytest

from approval.detection.awk_exec import AWK_EXEC_DESCRIPTION as _AWK
from approval.detection.patterns import detect_dangerous_command, detect_hardline_command


@pytest.mark.parametrize(("command", "description"), [
    ("awk 'BEGIN{system(1)}'", _AWK),
    ("echo \"$(awk 'BEGIN{system(1)}')\"", _AWK),
    ("awk '{print $1 | \"sort\"}' f", _AWK),
    ("awk 'BEGIN{\"date\" | getline d; print d}'", _AWK),
    ("gawk -e 'BEGIN{system(\"id\")}'", _AWK),
    # Real execution syntax next to regex literals, division and comment-like strings.
    ("awk '$1 ~ /a|b/ {print | \"sort\"}' f", _AWK),
    ("awk '{ x = 4 / 2; print x | \"sort\" }' f", _AWK),
    ("awk '/x/ { system(\"id\") }' f", _AWK),
    ("awk '{print \"#\" | \"sort\"}' f", _AWK),
    ("awk '# note\n{print | \"sh\"}' f", _AWK),
    # A `/` after a value divides; reading it as a regex opener would hide the system() call.
    ("awk 'BEGIN { x = \"4\" / 2; system(\"id\") }'", _AWK),
    ("echo \"$(awk 'BEGIN { x = \"4\" / 2; system(\"id\") }')\"", _AWK),
    ("awk 'BEGIN { x = 4; x++ / 2; system(\"id\") }'", _AWK),
    ("echo \"$(awk 'BEGIN { x = 4; x++ / 2; system(\"id\") }')\"", _AWK),
    ("awk 'BEGIN { x = 4; x-- / 2; system(\"id\") }'", _AWK),
    ("awk '{ y = a[1] / 2; system(\"id\") }' f", _AWK),
    ("awk '{ y = (1) / 2; system(\"id\") }' f", _AWK),
    ("awk '{ y = $1 / 2; system(\"id\") }' f", _AWK),
    ("awk '{ y = $1 /2; z = 3/ 4; print | \"sh\" }' f", _AWK),
    ("awk '{ \"date\" | getline d; y = d / 2; system(\"id\") }' f", _AWK),
    # After `)` a `/` may open a regex holding `#` or `"`: that reading must not be lost.
    ("awk '{ if (1) /#/; system(\\\"id\\\") }' f", _AWK),
    ("awk '{ if (1) /\\\"/; system(\\\"id\\\") }' f", _AWK),
    ("awk '{ if (x) a=1; else /#/; system(\\\"id\\\") }' f", _AWK),
    ("awk --source='BEGIN{system(1)}'", _AWK),
    ("gawk --sou='BEGIN{system(1)}'", _AWK),
    ("awk 'BEGIN{print \\\"id\\\" \\\n| \\\"sh\\\"}'", _AWK),
    ("awk 'BEGIN{\\\"date\\\" |\\\ngetline d}'", _AWK),
    ("awk 'BEGIN{print \\\"id\\\" |\n\\\"sh\\\"}'", _AWK),
    ("gawk -e'BEGIN{system(1);x=1}'", _AWK),
    ("awk -v x=1 'BEGIN{system(1)}'", _AWK),
    ("awk -- 'BEGIN{system(1)}'", _AWK),
    ("awk 'BEGIN{\\\"date\\\" |& getline d}'", _AWK),
])
def test_awk_program_that_runs_a_shell_needs_approval(command, description):
    assert detect_dangerous_command(command) == (True, description, description)


@pytest.mark.parametrize("command", [
    "awk -F: '{print $1 \"|\" $2}' /etc/passwd",
    "awk '{if (a || b) print $0}' f",
    "awk '/a|b/ {print}' f",
    "awk -f prog.awk f",
    # awk regex literals and comments are data, not system()/pipe syntax.
    "awk '/system\\(/ {print}' f",
    "awk '{print /a|b/}' f",
    "awk '{print $0 # | comment\n}' f",
    "awk '# system(\n{print}' f",
    "awk '{print $0 ~ /[|]/}' f",
    "awk '$0 ~ /[/|]/ {print}' f",
    "awk '{ if (/a/ || /b/) print }' f",
    "awk '{print $1 / $2 }' f",
    # Regex literals right after a value-ending token still read as data.
    "awk '{ n++; print /a|b/ }' f",
    "awk '{ x = \"s\" } /a|b/ { print }' f",
    "awk 'x++\n/a|b/ { print }' f",
    "awk '$0 !~ /system\\(|x/ && /a|b/' f",
    "awk '{ print (/a|b/) ? 1 : 0 }' f",
    "awk '{ n = split($0, a, /[|]/) }' f",
])
def test_awk_data_stays_unflagged(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command) == (False, None, None)
