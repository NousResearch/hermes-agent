"""Shared plumbing for the read-only reconciliation helpers.

Exact decimal money, identifier normalisation, financial-identifier redaction,
CSV/XLSX worksheet output and unsent draft files. Nothing here sends, submits
or approves anything.
"""

from __future__ import annotations

import csv
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

DRAFT_HEADER = "DRAFT - not sent. Review and send it yourself; nothing was approved or submitted.\n\n"

_LONG_NUMBER = re.compile(r"\b(?:\d[ -]?){8,18}\d\b")
_SLUG = re.compile(r"[^a-z0-9]+")


def money(value, field: str = "amount") -> Decimal:
    """Parse a money/quantity value exactly; floats and blanks are refused."""
    if isinstance(value, float):
        raise ValueError(f"{field}: pass money as a string, not a float ({value!r})")
    text = str(value if value is not None else "").replace(",", "").strip()
    try:
        return Decimal(text)
    except InvalidOperation:
        raise ValueError(f"{field}: not a number ({value!r})") from None


def fmt(value: Decimal) -> str:
    """Quantities: `10`, `2.5`; never exponent notation."""
    return format(value.quantize(Decimal(1)), "f") if value == value.to_integral() else format(value.normalize(), "f")


def fmt2(value: Decimal) -> str:
    """Money: always two decimals."""
    return format(value.quantize(Decimal("0.01")), "f")


def norm_id(value) -> str:
    """`INV-001`, `inv 001` and `Inv#001` are the same document number."""
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


_ENTITY_SUFFIXES = {"INC", "LLC", "LTD", "CO", "CORP", "CORPORATION", "COMPANY", "GMBH", "SA", "PLC"}


def norm_vendor(value) -> str:
    words = re.findall(r"[A-Z0-9]+", str(value or "").upper())
    while words and words[-1] in _ENTITY_SUFFIXES:
        words.pop()
    return " ".join(words)


def redact(text) -> str:
    """Mask card/account numbers, keeping the last four digits."""
    def _mask(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return f"****{digits[-4:]}"
    return _LONG_NUMBER.sub(_mask, str(text or ""))


def slug(value) -> str:
    return _SLUG.sub("-", str(value or "unknown").lower()).strip("-") or "unknown"


def load_input(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def require_openpyxl():
    """Fail before any output is written, so --xlsx never leaves a half-written folder."""
    try:
        import openpyxl
    except ImportError:
        raise SystemExit(
            "--xlsx needs openpyxl: run with the documents environment "
            "(see the pdf skill's Prerequisites block); nothing was written"
        ) from None
    return openpyxl


def write_xlsx(path: Path, sheets: list[tuple[str, list[str], list[dict]]], summary: dict) -> None:
    """One sheet per table plus a Summary sheet; needs openpyxl (documents env)."""
    book = require_openpyxl().Workbook()
    book.remove(book.active)
    for title, columns, rows in sheets:
        sheet = book.create_sheet(title)
        sheet.append(columns)
        for row in rows:
            sheet.append([row.get(col, "") for col in columns])
        sheet.freeze_panes = "A2"
    info = book.create_sheet("Summary")
    for key, value in summary.items():
        info.append([key, json.dumps(value) if isinstance(value, (dict, list)) else value])
    book.save(path)


def write_drafts(out_dir: Path, groups: dict[str, list[str]], title: str) -> list[str]:
    """One unsent markdown draft per owner; returns the written paths."""
    folder = out_dir / "drafts"
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for owner, lines in sorted(groups.items()):
        body = DRAFT_HEADER + f"To: {owner}\nSubject: {title}\n\n" + "\n".join(lines) + "\n"
        path = folder / f"{slug(owner)}.md"
        path.write_text(redact(body), encoding="utf-8")
        written.append(str(path))
    return written
