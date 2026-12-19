"""Read-only skip: a wrapper or command option that runs or writes is never read-only.

The prefix skip reads past wrapper options to the wrapped executable, so an option such as
``env -S``, ``time -o`` or ``date -s`` must itself block the skip, but only for the program it
belongs to: the same spelling on ``make``, ``cat``, ``ls``, ``grep`` or ``sort`` is harmless. All
paths here are synthetic stand-ins under ``tmp_path`` and nothing is executed.
"""

from __future__ import annotations

import pytest

from approval import decision_model

PREFIXES = ["cat", "date"]
# The harmless commands that spell the same option letters belong to their own programs.
PREFIXES_WITH_TOOLS = PREFIXES + ["make", "ls", "grep", "sort"]


@pytest.mark.parametrize(("command", "expected", "prefixes"), [
    # each uses a harmless stand-in path; before the fix these returned True.
    ("env -S 'rm -rf {victim}' cat f", False, PREFIXES),
    ("env --split-string='rm -rf {victim}' cat f", False, PREFIXES),
    ("time -o {out} cat f", False, PREFIXES_WITH_TOOLS),
    ("time --output={out} cat f", False, PREFIXES_WITH_TOOLS),
    ("date -s 2030-01-01", False, PREFIXES),
    ("date --set=2030-01-01", False, PREFIXES),
    ("X=1 date -s 2030-01-01", False, PREFIXES),
    # the ordinary forms of the same wrappers and command stay read-only.
    ("date +%Y", True, PREFIXES),
    ("date -u", True, PREFIXES),
    ("env X=1 cat f", True, PREFIXES),
    ("env -i cat f", True, PREFIXES),
    ("time cat f", True, PREFIXES),
    # the same option letters belong to other programs: no longer blocked for them.
    ("make -s", True, PREFIXES_WITH_TOOLS),
    ("cat -s /tmp/r2-notes", True, PREFIXES_WITH_TOOLS),
    ("ls -S", True, PREFIXES_WITH_TOOLS),
    ("grep -s needle /tmp/r2-notes", True, PREFIXES_WITH_TOOLS),
    ("sort -s", True, PREFIXES_WITH_TOOLS),
    ("make -o old", True, PREFIXES_WITH_TOOLS),
    ("cat /tmp/r2-notes -s", True, PREFIXES_WITH_TOOLS),
    # the redirect rules from the redirection commit are unchanged.
    ("cat notes.txt > /dev/null", True, PREFIXES),
    ("cat secret > cat", False, PREFIXES),
])
def test_a_runs_or_writes_option_is_not_read_only(command, expected, prefixes, tmp_path):
    victim = tmp_path / "r2-victim"
    out = tmp_path / "r2-time-out"
    command = command.format(victim=victim, out=out)

    assert decision_model.read_only_command(command, prefixes) is expected
