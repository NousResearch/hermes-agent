"""The perl/ruby in-place rules count an ``-i`` only when perl or ruby reads it.

Regression for #177328: the rules matched the words ``perl``, ``-i`` and a protected path in that order, so
``perl -v && grep -i host ~/.ssh/config`` was reported as an in-place edit and refused in unattended runs.
"""

import re
import time

import pytest

from approval.detection.interpreter_in_place import InterpreterInPlaceMatcher
from approval.detection.patterns import detect_dangerous_command

SENSITIVE = "in-place edit of sensitive credential/SSH/shell-rc path (perl/ruby)"
HERMES = "in-place edit of Hermes config/env (perl/ruby)"
EXEC_FLAG = "script execution via -e/-c flag"


@pytest.mark.parametrize("command", [
    # The `-i` belongs to a later command.
    "perl -v && grep -i host ~/.ssh/config",
    "ruby --version && ssh -i ~/.ssh/id_ed25519 host true",
    "ruby --disable-gems report.rb; ssh -i ~/.ssh/id_ed25519 host true",
    "ruby-mri --version && grep -i host ~/.ssh/config",
    "ruby script.rb; ssh -i ~/.ssh/id_ed25519 host true",
    "perl -v && grep -i model ~/.hermes/config.yaml",
    "perl report.pl > out.txt 2>&1 && scp -i ~/.ssh/id_ed25519 out.txt host:",
    "perl -v\nssh -i ~/.ssh/id_ed25519 host true",
    "v=$(perl -v); ssh -i ~/.ssh/id_ed25519 host true",
    'ssh host "perl -v" && ssh -i ~/.ssh/id_ed25519 other true',
    'perl "$DIR"/x.pl; ssh -i ~/.ssh/id_ed25519 host true',
    # The word only names the interpreter.
    "brew install ruby && ssh -i ~/.ssh/id_ed25519 host true",
    # The `-i` is an argument of the script, or a letter of another switch's value.
    "perl deploy.pl -i ~/.ssh/id_ed25519",
    "ruby -- deploy.rb -i ~/.ssh/id_ed25519",
    "ruby -ruri check.rb ~/.ssh/config",
    "perl -MList::Pi check.pl ~/.ssh/config",
])
def test_an_i_flag_of_another_program_is_not_an_in_place_edit(command):
    assert detect_dangerous_command(command) == (False, None, None)


@pytest.mark.parametrize("command", [
    "perl -e 'alarm shift; exec @ARGV' 90 scp -i ~/.ssh/id_ed25519 host:/tmp/r.md .",
    "perl -e 'alarm shift; exec @ARGV' 60 ssh -i ~/.ssh/id_ed25519 host true",
    "ruby -e 'exec(*ARGV)' grep -i model ~/.hermes/config.yaml",
])
def test_a_launched_programs_i_flag_reports_the_script_execution(command):
    assert detect_dangerous_command(command)[1] == EXEC_FLAG


@pytest.mark.parametrize("command,key", [
    ("perl -pi -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    ("perl -i.bak -pe 's/a/b/' ~/.bashrc", SENSITIVE),
    ("ruby -i -pe 'gsub(/a/,\"b\")' ~/.ssh/config", SENSITIVE),
    ("perl -pi -e 's/a/b/' ~/.hermes/config.yaml", HERMES),
    # An `-i` after the script argument is still perl's own switch.
    ("perl -pe 's/a/b/;s/c/d/' -i ~/.ssh/config", SENSITIVE),
    # Switches before it: `-0` and `-F` take no next word, `-I` and `-r` do.
    ("perl -0 -pi -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    ("perl -F -pi -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    ("perl -I lib -pi -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    ("ruby --disable-gems -pi edit.rb ~/.ssh/config", SENSITIVE),
    ("ruby --disable-gems -pi -e '1' ~/.ssh/config", SENSITIVE),
    ("ruby --verbose --disable-gems -pi edit.rb ~/.hermes/config.yaml", HERMES),
    ("ruby-mri -pi -e '1' ~/.ssh/config", SENSITIVE),
    ("perl-5.38 -pi edit.pl ~/.ssh/config", SENSITIVE),
    ("ruby -r uri --encoding utf-8 -pi -e 'gsub(/a/,\"b\")' ~/.ssh/config", SENSITIVE),
    ("perl 2>/dev/null $OPTS -pi -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    ("perl &>/dev/null '-p' '-i' -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    # A second interpreter word, wrapped or launched, is read as well.
    ("perl -v && perl -pi -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    ("perl -e 'exec @ARGV' perl -pi -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    ("ssh host \"perl -pi -e 's/a/b/' ~/.ssh/config\"", SENSITIVE),
    ("echo x | xargs $(command -v perl 2>/dev/null) -pi -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    ("P=perl; \"$P\" -pi -e 's/a/b/' ~/.ssh/config", SENSITIVE),
    ("for p in perl ruby; do $p -pi -e '1' ~/.ssh/config; done", SENSITIVE),
    # Another command can hand the path to the edit.
    ("f() { perl -pi -e 's/a/b/' \"$1\"; }; f ~/.ssh/config", SENSITIVE),
    # Words whose end is lost with their backslashes keep the verdict.
    ("perl -pe s/\\(a\\)/b/ -i ~/.ssh/config", SENSITIVE),
    ("ssh host 'perl -pe \"s/\\\"x;y\\\"/z/\" -i ~/.ssh/config'", SENSITIVE),
    ("ssh host \"perl -w \\\\\n -pi -e 's/a/b/' ~/.ssh/config\"", SENSITIVE),
    ("ssh host \"perl -pe s/a/b/\\\\;s/c/d/ -i ~/.ssh/config\"", SENSITIVE),
])
def test_genuine_in_place_edits_stay_flagged(command, key):
    assert detect_dangerous_command(command)[:2] == (True, key)


@pytest.mark.parametrize("run", ["perl -w " * 4000, "perl; " + "a= " * 20000, "perl; " + "for a " * 12000])
def test_long_runs_stay_fast(run):
    matcher = InterpreterInPlaceMatcher("~/.ssh/", re.IGNORECASE | re.DOTALL)
    started = time.monotonic()
    matcher.search(run + "; ssh -i ~/.ssh/id_ed25519 host true")
    assert time.monotonic() - started < 2
