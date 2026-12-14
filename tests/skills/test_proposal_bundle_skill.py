"""microsoft-office proposal_bundle.py: one approved manifest, no internal data outward."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[2] / "skills/productivity/microsoft-office"
          / "scripts/proposal_bundle.py")
SECRET = "Client CFO said the ceiling is 90k"
MANIFEST = {
    "proposal_id": "P-1", "client": "Example Client Ltd", "title": "Website rebuild",
    "currency": "USD", "approved": {"by": "Sam", "on": "2026-12-10"},
    "lines": [
        {"id": "S-01", "scope": "Discovery", "quantity": 12, "unit": "hours", "rate": 150,
         "internal": {"cost_rate": 82.5}},
        {"id": "S-02", "scope": "Design", "quantity": 40, "unit": "hours", "rate": 140},
    ],
    "internal": {"notes": SECRET, "margin_pct": 38.25},
}


def _run(tmp_path: Path, manifest: dict, *args: str):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(SCRIPT), args[0], str(path), *args[1:]],
                          capture_output=True, text=True, encoding="utf-8", check=False)
    return proc.returncode, json.loads(proc.stdout)


def test_check_refuses_hidden_rates_sheet_and_secret_comment_and_local_only_stops(tmp_path):
    dirty = tmp_path / "client.xlsx"
    with zipfile.ZipFile(dirty, "w") as zf:
        zf.writestr("xl/workbook.xml", '<workbook><sheets><sheet name="Budget" sheetId="1"/>'
                    '<sheet name="Internal rates" sheetId="2" state="hidden"/></sheets></workbook>')
        zf.writestr("xl/worksheets/sheet2.xml", "<worksheet><c><v>82.5</v></c></worksheet>")
        zf.writestr("xl/comments1.xml", f"<comments><t>{SECRET}</t></comments>")
    code, out = _run(tmp_path, MANIFEST, "check", str(dirty))
    assert code == 1
    found = "\n".join(out["findings"])
    for expected in ("hidden worksheet 'Internal rates'", "comment/note part xl/comments1.xml",
                     "internal number 82.5", "internal text"):
        assert expected in found

    code, out = _run(tmp_path, dict(MANIFEST, local_only=True), "build", str(tmp_path / "out"),
                     "--route-base-url", "https://api.example.com/v1")
    assert code == 3 and "stop" in out["error"] and not (tmp_path / "out").exists()


def test_revised_hours_regenerate_every_total_without_internal_data(tmp_path):
    pytest.importorskip("docx")
    pytest.importorskip("openpyxl")
    revised = copy.deepcopy(MANIFEST)
    revised["lines"][1]["quantity"] = 52
    code, out = _run(tmp_path, revised, "build", str(tmp_path / "bundle"))
    assert code == 0, out
    assert out["total"] == "9080.00"  # 12*150 + 52*140
    note = (tmp_path / "bundle/P-1-cover-note.md").read_text(encoding="utf-8-sig")
    assert "USD 9,080.00" in note and note.startswith("<!-- DRAFT: not sent")
    for name in ("P-1-scope.docx", "P-1-budget.xlsx"):
        with zipfile.ZipFile(tmp_path / "bundle" / name) as zf:
            text = "".join(zf.read(n).decode("utf-8", "replace") for n in zf.namelist())
        assert "9080" in text.replace(",", "") and SECRET not in text and "82.5" not in text
