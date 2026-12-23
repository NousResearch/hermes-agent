"""Name a SQLite row by its stored identifier in a report.

A column can hold any storage class, whatever its declared type: neither comparing two raw values nor
formatting one is safe or unambiguous. ``str()`` gives one spelling per stored value:

    TEXT            as it is; ``'...'`` with doubled quotes where the bare text could be misread (another
                    form, a list separator, the end of the sentence); ``char(...)`` by code points where it
                    has unprintable characters
    BLOB            ``x'...'``
    INTEGER, REAL   ``INTEGER 5``, ``REAL 5.0``
    NULL            ``NULL``

The order is SQLite's: NULL, numbers, TEXT, BLOB, each by value.
"""

from functools import total_ordering

type Stored = str | bytes | int | float | None


def _render(value: Stored) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"x'{value.hex()}'"
    if isinstance(value, str):
        if not value.isprintable():
            return f"char({','.join(str(ord(c)) for c in value)})"
        if not value or value == "NULL" or value.endswith(".") or any(c in " '\",;()" for c in value):
            return "'" + value.replace("'", "''") + "'"
        return value
    if isinstance(value, (int, float)):
        return f"{'INTEGER' if isinstance(value, int) else 'REAL'} {value!r}"
    raise TypeError(f"not a SQLite value: {type(value).__name__}")


def _order(value: Stored) -> tuple:
    if value is None:
        return (0,)
    if isinstance(value, (int, float)):
        return 1, value, isinstance(value, float)
    return (2, value.encode("utf-8", "surrogatepass")) if isinstance(value, str) else (3, value)


@total_ordering
class RowId:
    """One stored row identifier: hashable, ordered, and rendered only through ``str()``."""

    __slots__ = ("value",)

    def __init__(self, value: Stored) -> None:
        self.value = value

    def __str__(self) -> str:
        return _render(self.value)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.value!r})"

    # Never through ``_order``: collecting ids in a set cannot fail.
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RowId) or type(self.value) is not type(other.value):
            return False
        return self.value == other.value

    def __lt__(self, other: object) -> bool:
        return _order(self.value) < _order(other.value) if isinstance(other, RowId) else NotImplemented

    def __hash__(self) -> int:
        return hash(self.value)
