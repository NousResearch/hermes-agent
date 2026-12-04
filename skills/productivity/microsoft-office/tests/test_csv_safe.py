"""Formula-injection guard for CSV/xlsx export-import (OWASP CSV injection).

Cells starting with = + - @ TAB CR are executed as formulas by Excel /
LibreOffice / Google Sheets when the exported file is opened. The guard
prefixes them with a single quote so they stay inert text.
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import importlib.util

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
PDF_SCRIPTS = SCRIPTS.parent.parent / "pdf" / "scripts"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_csv_safe = _load("moffice_csv_safe", SCRIPTS / "csv_safe.py")
sanitize_csv_cell = _csv_safe.sanitize_csv_cell
sanitize_xlsx_cell = _csv_safe.sanitize_xlsx_cell
pdf_csv_safe = _load("pdf_csv_safe", PDF_SCRIPTS / "csv_safe.py")


def run(script, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        capture_output=True, text=True, cwd=SCRIPTS, check=False,
    )


class TestSanitizeCsvCell:
    def test_formula_leading_chars_get_quoted(self):
        assert sanitize_csv_cell("=1+1") == "'=1+1"
        assert sanitize_csv_cell("+cmd|'/c x'!A1") == "'+cmd|'/c x'!A1"
        assert sanitize_csv_cell("-2+3") == "'-2+3"
        assert sanitize_csv_cell("@SUM(A1:A2)") == "'@SUM(A1:A2)"
        assert sanitize_csv_cell("\t=1+1") == "'\t=1+1"
        assert sanitize_csv_cell("\r=1+1") == "'\r=1+1"

    def test_plain_values_untouched(self):
        assert sanitize_csv_cell("hola") == "hola"
        assert sanitize_csv_cell("") == ""
        assert sanitize_csv_cell("a=b") == "a=b"
        assert sanitize_csv_cell(5) == 5
        assert sanitize_csv_cell(None) is None


class TestSanitizeXlsxCell:
    def test_equals_prefixed(self):
        # openpyxl turns a str starting with "=" into a live formula cell
        assert sanitize_xlsx_cell("=HYPERLINK(\"http://x\")") == "'=HYPERLINK(\"http://x\")"

    def test_minus_not_prefixed(self):
        # a bare "-5" string is text in xlsx (not a formula); infer() makes it a
        # real number anyway, so prefixing would corrupt legitimate negatives
        assert sanitize_xlsx_cell("-5") == "-5"
        assert sanitize_xlsx_cell("texto") == "texto"


class TestPdfSkillCopy:
    def test_pdf_script_has_same_guard(self):
        assert pdf_csv_safe.sanitize_csv_cell("=1+1") == "'=1+1"


class TestXlsxToCsvE2E:
    def test_exported_csv_cells_are_inert(self, tmp_path):
        openpyxl = __import__("openpyxl")
        book = tmp_path / "in.xlsx"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws["A1"] = '=HYPERLINK("http://evil.example";"click")'
        ws["B1"] = "normal"
        ws["C1"] = 5
        wb.save(book)

        out = tmp_path / "out.csv"
        proc = run("xlsx_to_csv.py", book, out)
        assert proc.returncode == 0, proc.stderr

        with open(out, newline="", encoding="utf-8") as fh:
            row = next(csv.reader(fh))
        assert row[0] == "'=HYPERLINK(\"http://evil.example\";\"click\")"
        assert row[1] == "normal"
        assert row[2] == "5"


class TestCsvToXlsxE2E:
    def test_imported_cells_are_not_live_formulas(self, tmp_path):
        openpyxl = __import__("openpyxl")
        src = tmp_path / "in.csv"
        src.write_text("a,b,c\n=1+1,-5,hola\n", encoding="utf-8")
        book = tmp_path / "out.xlsx"

        proc = run("csv_to_xlsx.py", src, book)
        assert proc.returncode == 0, proc.stderr

        wb = openpyxl.load_workbook(book)
        ws = wb.active
        assert ws["A2"].data_type != "f"
        assert ws["A2"].value == "'=1+1"
        assert ws["B2"].value == -5  # still inferred as a real number
        assert ws["C2"].value == "hola"
