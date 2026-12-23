import re
import sqlite3
from contextlib import closing
from itertools import permutations

import pytest

from hermes_upgrade.lib.rowid import RowId

SPELLED = [
    (None, "NULL"), (-3, "INTEGER -3"), (5, "INTEGER 5"), (5.0, "REAL 5.0"), (1e300, "REAL 1e+300"),
    ("", "''"), ("20261222_101500_ab12cd", "20261222_101500_ab12cd"), ("5", "5"), ("NULL", "'NULL'"),
    ("INTEGER 5", "'INTEGER 5'"), ("REAL 5.0", "'REAL 5.0'"), ("a, b", "'a, b'"),
    ("agent:main:x", "agent:main:x"),
    ("end.", "'end.'"), ("it's", "'it''s'"), ("x'6162'", "'x''6162'''"), ("char(97)", "'char(97)'"),
    ("a\nb", "char(97,10,98)"), ("a\0", "char(97,0)"), ("ść", "ść"), ("\ud800", "char(55296)"),
    (b"", "x''"), (b"ab", "x'6162'"), (b"\xff", "x'ff'"),
]


def _read(shown: str) -> object:
    """The documented spellings, read back."""
    if shown == "NULL":
        return None
    if number := re.fullmatch(r"(INTEGER|REAL) (.+)", shown):
        return int(number[2]) if number[1] == "INTEGER" else float(number[2])
    if blob := re.fullmatch(r"x'([0-9a-f]*)'", shown):
        return bytes.fromhex(blob[1])
    if points := re.fullmatch(r"char\(([0-9,]+)\)", shown):
        return "".join(chr(int(point)) for point in points[1].split(","))
    return shown[1:-1].replace("''", "'") if shown.startswith("'") else shown


@pytest.mark.parametrize(("value", "shown"), SPELLED)
def test_each_value_has_one_reversible_spelling(value, shown) -> None:
    assert str(RowId(value)) == shown
    back = _read(shown)
    assert type(back) is type(value) and back == value


def test_spellings_are_distinct_and_stay_one_line() -> None:
    shown = [str(RowId(value)) for value, _ in SPELLED]
    assert len(set(shown)) == len(shown) and all(s.isprintable() for s in shown)


def test_order_is_sqlites() -> None:
    stored = [None, -3, 1.5, 5, "", "B", "a", "a\0", "é", "\U0001f600", b"", b"a", b"\xff"]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE t(id)")
        db.executemany("INSERT INTO t VALUES (?)", [(v,) for v in reversed(stored)])
        assert [v for (v,) in db.execute("SELECT id FROM t ORDER BY id")] == stored
    assert [i.value for i in sorted(map(RowId, reversed(stored)))] == stored
    for some in permutations([None, 1, "a", b"a"]):
        assert [i.value for i in sorted(map(RowId, some))] == [None, 1, "a", b"a"]


def test_same_bytes_of_another_class_are_another_row() -> None:
    assert len({RowId("a"), RowId(b"a"), RowId("a"), RowId(1), RowId(1.0), RowId(None)}) == 5
    assert RowId(1) < RowId(1.0) and not RowId(1.0) <= RowId(1)


def test_only_stored_values_have_a_spelling() -> None:
    with pytest.raises(TypeError, match="not a SQLite value: list"):
        str(RowId([]))
