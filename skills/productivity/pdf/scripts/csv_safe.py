"""Formula-injection guard for CSV export from PDF tables (OWASP CSV injection).

Same rule as microsoft-office/scripts/csv_safe.py, duplicated here because
skills are self-contained (no cross-skill imports): a cell starting with
= + - @ TAB CR is executed as a formula by spreadsheet apps on open, so it
is prefixed with a single quote to stay inert text.
"""
from __future__ import annotations

FORMULA_LEADING_CHARS = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value):
    """Return *value* safe to write into a CSV cell (quote formula starters)."""
    if isinstance(value, str) and value[:1] in FORMULA_LEADING_CHARS:
        return "'" + value
    return value
