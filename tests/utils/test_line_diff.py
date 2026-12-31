"""A huge edit gets a real diff without difflib's quadratic pairing."""

import difflib
import re
from random import Random

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations
from utils import line_diff


def _apply(old: list[str], rows: list[str]) -> list[str]:
    out, at = [], 0
    for row in rows[2:]:
        if header := re.match(r"@@ -(\d+)(,0)?", row):
            start = int(header[1]) - (0 if header[2] else 1)
            out, at = out + old[at:start], start
        elif row[0] == "+":
            out.append(row[1:])
        else:
            assert old[at] == row[1:]
            out, at = out + ([] if row[0] == "-" else [row[1:]]), at + 1
    return out + old[at:]


def test_cheap_pairing_still_gives_a_valid_diff(monkeypatch):
    monkeypatch.setattr(line_diff, "_MAX_WORK", -1)
    random = Random(1)
    for _ in range(200):
        old = [f"{random.randrange(8)}\n" for _ in range(random.randrange(30))]
        new = [f"{random.randrange(12)}\n" if random.random() < .2 else line for line in old if random.random() > .1]
        assert old == new or _apply(old, line_diff.unified_diff(old, new, "a/f", "b/f")) == new


def test_edits_within_the_budget_read_as_before():
    old = [row for i in range(2_500) for row in ("{\n", f'"id": {i % 250},\n', '"kind": "x"\n', "},\n")]
    new = [*old[:5], *old[6:-2], '"kind": "y"\n', old[-1]]  # two small edits far apart, among repeated lines
    rows = line_diff.unified_diff(old, new, "a/f", "b/f")
    assert rows == list(difflib.unified_diff(old, new, "a/f", "b/f"))


def test_huge_replace_all_and_delete_keep_an_inspectable_diff(tmp_path):
    old = [line for i in range(10_000) for line in (f"keep {i}\n", "OLD\n")]
    with pytest.raises(line_diff._TooMuchWork):  # pairing them all this way takes 10 s
        line_diff._Budgeted(old, [line.replace("OLD", "NEW") for line in old]).get_matching_blocks()
    target = tmp_path / "big.txt"
    target.write_text("".join(old), encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(str(tmp_path)))

    result = ops.patch_replace(str(target), "OLD", "NEW", replace_all=True)
    assert result.success, result.error
    new = target.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    assert new.count("NEW\n") == 10_000 and _apply(old, result.diff.splitlines(keepends=True)) == new

    deleted = ops.patch_v4a(f"*** Begin Patch\n*** Delete File: {target}\n*** End Patch")
    assert deleted.success and deleted.diff.count("\n-") == 20_000
