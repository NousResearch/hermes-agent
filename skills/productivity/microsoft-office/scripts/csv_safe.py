"""Formula-injection guard for CSV/xlsx export (OWASP CSV injection).

Spreadsheet apps (Excel, LibreOffice, Google Sheets) execute a cell that
starts with = + - @ TAB CR as a formula when the file is opened, so an
exported CSV built from untrusted content (web pages, PDFs, scraped data)
can run =HYPERLINK / DDE payloads on the machine of whoever opens it.
Prefixing the cell with a single quote keeps it inert text.
"""
from __future__ import annotations

# Leading characters that spreadsheet apps interpret as formula introducers.
FORMULA_LEADING_CHARS = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value):
    """Return *value* safe to write into a CSV cell (quote formula starters)."""
    if isinstance(value, str) and value[:1] in FORMULA_LEADING_CHARS:
        return "'" + value
    return value


def sanitize_xlsx_cell(value):
    """Return *value* safe to assign to an openpyxl cell.

    openpyxl converts a string starting with "=" into a live formula cell,
    so only "=" needs the quote here; "-5" stays a number via infer() and a
    bare "-" string is plain text in xlsx, so it is left untouched.
    """
    if isinstance(value, str) and value.startswith("="):
        return "'" + value
    return value
