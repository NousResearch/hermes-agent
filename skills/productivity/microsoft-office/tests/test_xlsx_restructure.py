"""Regression tests for reference-aware worksheet restructuring."""
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "xlsx_restructure.py"


def run(source, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(source), *map(str, args)],
        capture_output=True, text=True, encoding="utf-8", check=False, timeout=30,
    )


@pytest.mark.parametrize("operation", [("--insert-rows", "3:2"), ("--insert-cols", "A:1"),
                                        ("--delete-rows", "3:2"), ("--delete-cols", "A:1")])
def test_external_and_multisheet_references_are_preserved(tmp_path, operation):
    formulas = [
        "='[1]My Sheet'!$A$5", "=[1]Data!A5", "=SUM('2019:2023'!B5)",
        "=SUM(Jan:Dec!B5)", '=IF(A1="A5",Data!B5,Other!B5)',
        "=SUM($1:$1048576)", "=SUM(A:XFD)",
    ]
    wb = Workbook()
    ws = wb.active
    ws.title = "Data"
    for row, formula in enumerate(formulas, 40):
        ws.cell(row, 2, formula)
    source, output = tmp_path / "in.xlsx", tmp_path / "out.xlsx"
    wb.save(source)
    proc = run(source, *operation, "--out", output)
    assert proc.returncode == 0, proc.stderr
    result = load_workbook(output)["Data"]
    values = [c.value for c in result._cells.values() if c.data_type == "f"]
    assert values[:4] == formulas[:4]
    assert '"A5"' in values[4] and "Other!B5" in values[4]
    assert values[5:] == formulas[5:]


@pytest.mark.parametrize("axis,cell,operation", [
    ("cols", "XFD1", ("--insert-cols", "XFD:1")),
    ("rows", "A1048576", ("--insert-rows", "1048576:1")),
])
@pytest.mark.parametrize("destination", ["in_place", "existing", "missing"])
@pytest.mark.parametrize("styled_only", [False, True])
def test_overflow_is_rejected_without_writing(tmp_path, axis, cell, operation,
                                              destination, styled_only):
    wb = Workbook()
    ws = wb.active
    ws.title = "Data"
    ws["A1"] = 17
    if styled_only:
        ws[cell].font = Font(bold=True)
    else:
        ws[cell] = 123456789
    wb.create_sheet("Other")["A1"] = f"=Data!{cell}"
    source, output = tmp_path / "in.xlsx", tmp_path / "out.xlsx"
    wb.save(source)
    original = source.read_bytes()
    if destination == "existing":
        output.write_bytes(b"existing destination")
    args = [] if destination == "in_place" else ["--out", output]
    proc = run(source, "--sheet", "Data", *operation, *args)
    assert proc.returncode != 0
    assert json.loads(proc.stderr)["ok"] is False
    assert axis in json.loads(proc.stderr)["error"]
    assert source.read_bytes() == original
    if destination == "existing":
        assert output.read_bytes() == b"existing destination"
    else:
        assert not output.exists()


@pytest.mark.parametrize("cell,operation,expected", [
    ("XFC1", ("--insert-cols", "XFC:1"), "XFD1"),
    ("A1048575", ("--insert-rows", "1048575:1"), "A1048576"),
])
def test_insert_to_last_grid_cell_is_valid(tmp_path, cell, operation, expected):
    wb = Workbook()
    ws = wb.active
    ws.title = "Data"
    ws["A1"] = 17
    ws[cell] = 123456789
    wb.create_sheet("Other")["A1"] = f"=Data!{cell}"
    source, output = tmp_path / "in.xlsx", tmp_path / "out.xlsx"
    wb.save(source)
    proc = run(source, "--sheet", "Data", *operation, "--out", output)
    assert proc.returncode == 0, proc.stderr
    result = load_workbook(output)
    assert result["Data"][expected].value == 123456789
    assert result["Other"]["A1"].value == f"=Data!{expected}"
    with ZipFile(output) as archive:
        xml = archive.read("xl/worksheets/sheet1.xml").decode()
    assert f'r="{expected}"' in xml
    assert "XFE" not in xml and "1048577" not in xml


def test_local_refs_shift_and_literals_and_structured_refs_do_not(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Data"
    ws["D1"] = '=SUM(A5,$A$5,Data!B5,Other!B5,Table1[A5],"A5",LOG10(A5))'
    source, output = tmp_path / "in.xlsx", tmp_path / "out.xlsx"
    wb.save(source)
    proc = run(source, "--insert-rows", "3:2", "--out", output)
    assert proc.returncode == 0, proc.stderr
    assert load_workbook(output).active["D1"].value == (
        '=SUM(A7,$A$7,Data!B7,Other!B5,Table1[A5],"A5",LOG10(A7))'
    )


def test_range_endpoints_stay_inside_grid(tmp_path):
    wb = Workbook()
    wb.active.title = "Data"
    wb.active["A1"] = 1
    wb.create_sheet("Other")["A1"] = "=SUM(Data!XFC:XFD,Data!XFD1)"
    source, output = tmp_path / "in.xlsx", tmp_path / "out.xlsx"
    wb.save(source)
    proc = run(source, "--insert-cols", "XFC:1", "--out", output)
    assert proc.returncode == 0, proc.stderr
    assert load_workbook(output)["Other"]["A1"].value == "=SUM(Data!XFD:XFD,Data!#REF!)"


def test_column_width_moves_with_inserted_columns(tmp_path):
    wb = Workbook()
    wb.active["B1"] = 42
    wb.active.column_dimensions["B"].width = 24
    source, output = tmp_path / "in.xlsx", tmp_path / "out.xlsx"
    wb.save(source)
    proc = run(source, "--insert-cols", "A:1", "--out", output)
    assert proc.returncode == 0, proc.stderr
    result = load_workbook(output).active
    assert result["C1"].value == 42
    assert result.column_dimensions["C"].width == 24
