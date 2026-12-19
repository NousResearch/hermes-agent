"""Read-only skip: a wrapper or command option that runs or writes is never read-only.

The prefix skip reads past wrapper options to the wrapped executable, so an option such as
``env -S``, ``time -o`` or ``date -s`` must itself block the skip. All paths here are synthetic
stand-ins under ``tmp_path`` and nothing is executed.
"""

from __future__ import annotations

import pytest

from approval import decision_model

PREFIXES = ["cat", "date"]


@pytest.mark.parametrize(("command", "expected"), [
    # each uses a harmless stand-in path; before the fix these returned True.
    ("env -S 'rm -rf {victim}' cat f", False),
    ("env --split-string='rm -rf {victim}' cat f", False),
    ("time -o {out} cat f", False),
    ("time --output={out} cat f", False),
    ("date -s 2030-01-01", False),
    # the ordinary forms of the same wrappers and command stay read-only.
    ("date +%Y", True),
    ("date -u", True),
    ("env X=1 cat f", True),
    ("env -i cat f", True),
    ("time cat f", True),
    # the redirect rules from the redirection commit are unchanged.
    ("cat notes.txt > /dev/null", True),
    ("cat secret > cat", False),
])
def test_a_runs_or_writes_option_is_not_read_only(command, expected, tmp_path):
    victim = tmp_path / "r2-victim"
    out = tmp_path / "r2-time-out"
    command = command.format(victim=victim, out=out)

    assert decision_model.read_only_command(command, PREFIXES) is expected
