"""`sed` edits a file in place wherever `-i` stands among its arguments, so the in-place-edit rules must not
depend on it being the first option. Command strings are only classified, never run."""

import re
import time

import pytest

from approval.detection.patterns import DANGEROUS_PATTERNS
from approval.gate import detect_dangerous_command


@pytest.mark.parametrize("command, key", [
    ("sed -E -i 's/a/b/' ~/.hermes/config.yaml", "in-place edit of Hermes config/env"),
    ("sed -e 's/a/b/' -i ~/.hermes/config.yaml", "in-place edit of Hermes config/env"),
    ("sed 's|a|b|;s/x/y/' -i.bak ~/.hermes/.env", "in-place edit of Hermes config/env"),
    ("sed 's/a/b/' ~/.hermes/config.yaml -i", "in-place edit of Hermes config/env"),
    ("sed -e 's/a/b/' --in-place=.bak ~/.hermes/.env", "in-place edit of Hermes config/env"),
    ("sed -n -Ei 's/a/b/' \"$HOME/.hermes/config.yaml\"", "in-place edit of Hermes config/env"),
    ("bash -c \"sed -E -i 's/a/b/' ~/.hermes/config.yaml\"", "in-place edit of Hermes config/env"),
    ("sed -e s/\\(a\\)/b/ -i ~/.bashrc", "in-place edit of sensitive credential/SSH/shell-rc path"),
    ("echo $(sed -E -i 's/a/b/' /etc/hosts)", "in-place edit of system config"),
    ("echo `sed -E -i 's/a/b/' /etc/hosts`", "in-place edit of system config"),
    ("sed -E -i `cat script` /etc/hosts", "in-place edit of system config"),
    ("sed -E -i 1d $(ls -d *.md) /etc/hosts", "in-place edit of system config"),
    ("sed -E -i 's/a/b/' /etc/hosts # fix the name", "in-place edit of system config"),
    ("sed -E -i 's/a/b/' ~/.bashrc", "in-place edit of sensitive credential/SSH/shell-rc path"),
    ("sed -e 's/a/b/' -i ~/.ssh/config", "in-place edit of sensitive credential/SSH/shell-rc path"),
    ("sed -E -i 's/a/b/' /etc/hosts", "in-place edit of system config"),
    ("sudo sed -E -i 's/a/b/' \"/etc/hosts\"", "in-place edit of system config"),
])
def test_in_place_option_after_other_arguments_is_flagged(command, key):
    assert detect_dangerous_command(command)[1] == key, command


@pytest.mark.parametrize("command", [
    "sed -n 1p ~/.hermes/config.yaml",
    "sed -E 's/a/b/' ~/.hermes/config.yaml",
    "sed -E 's/ -i /x/' ~/.hermes/config.yaml",
    "sed -n -es/i/x/p ~/.hermes/config.yaml",
    "sed -E --expression='s/i/x/' /etc/hosts",
    "sed -E 's/a/b/' ~/.hermes/config.yaml | grep -i foo",
    "sed -n 5p ~/.bashrc && sed -E -i 's/a/b/' README.md",
    "sed -E -i 's/a/b/' README.md && cat ~/.hermes/config.yaml",
    "sed -n 1p /etc/hosts # no -i here",
    "sed -E -i 's/a/b/' README.md $(cat /etc/hostname)",
    "sed -E -i 's/a/b/' README.md `cat /etc/hostname`",
    "echo $(sed -n 1p README.md) -i /etc/hosts",
])
def test_reads_and_edits_of_other_files_are_not_flagged(command):
    assert detect_dangerous_command(command) == (False, None, None), command


@pytest.mark.parametrize("unit", ["sed ", "sed -i ", "-n ", "'a' ", "\" ", "' \" ", "~/.hermes ", "$( ", "` ", "# "])
def test_a_long_argument_run_is_scanned_linearly(unit):
    rules = [re.compile(p, re.IGNORECASE | re.DOTALL) for p, _ in DANGEROUS_PATTERNS if p.startswith(r"\bsed\b(?=")]
    assert len(rules) == 3
    start = time.monotonic()
    for rule in rules:
        assert not rule.search("sed -E -i " + unit * 10000)
    assert time.monotonic() - start < 4
