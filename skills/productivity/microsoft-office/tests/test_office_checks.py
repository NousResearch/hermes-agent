"""Behaviour contracts for the post-edit checks: invariants, workbook receipt, deck review.

Each helper runs as a subprocess the way the agent calls it. Fixtures are
synthetic and built in tmp_path; no network (the external link points at a
loopback port that nothing serves).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
HAVE_SOFFICE = bool(shutil.which("soffice"))
HAVE_RENDER = HAVE_SOFFICE and bool(shutil.which("pdftoppm") or shutil.which("pdftocairo"))


def run(script, *args, env_path=None):
    env = dict(os.environ, LC_ALL="C", LANG="C")
    if env_path is not None:
        env["PATH"] = env_path
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        capture_output=True, text=True, env=env, encoding="utf-8", check=False)
    return proc.returncode, json.loads(proc.stdout or proc.stderr)


def set_cached(path, values):
    """Write cached <v> results for formula cells, as Excel would leave them."""
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                xml = data.decode("utf-8")
                for ref, val in values.items():
                    xml = re.sub(rf'(<c r="{ref}"[^>]*>)(<f>[^<]*</f>)(<v>[^<]*</v>|<v\s*/>)?',
                                 rf"\1\2<v>{val}</v>", xml)
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    tmp.replace(path)


def add_external_link(path):
    """Register externalLink1 so '[1]Rates'!B2 resolves to a linked rate book."""
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    link = (f'<?xml version="1.0" encoding="UTF-8"?><externalLink xmlns="http://schemas.'
            f'openxmlformats.org/spreadsheetml/2006/main" xmlns:r="{r_ns}"><externalBook r:id="rId1">'
            '<sheetNames><sheetName val="Rates"/></sheetNames><sheetDataSet><sheetData sheetId="0">'
            '<row r="2"><cell r="B2"><v>12</v></cell></row></sheetData></sheetDataSet>'
            '</externalBook></externalLink>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.'
            'openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" '
            f'Type="{r_ns}/externalLinkPath" Target="http://127.0.0.1:9/rates.xlsx" '
            'TargetMode="External"/></Relationships>')
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(b"</Types>", b'<Override PartName="/xl/externalLinks/'
                                    b'externalLink1.xml" ContentType="application/vnd.openxml'
                                    b'formats-officedocument.spreadsheetml.externalLink+xml"/></Types>')
            elif item.filename == "xl/_rels/workbook.xml.rels":
                data = data.replace(b"</Relationships>", f'<Relationship Id="rIdX" Type="{r_ns}/'
                                    'externalLink" Target="externalLinks/externalLink1.xml"/>'
                                    '</Relationships>'.encode())
            elif item.filename == "xl/workbook.xml":
                data = data.replace(b"</sheets>", f'</sheets><externalReferences><externalReference '
                                    f'xmlns:r="{r_ns}" r:id="rIdX"/></externalReferences>'.encode())
            zout.writestr(item, data)
        zout.writestr("xl/externalLinks/externalLink1.xml", link)
        zout.writestr("xl/externalLinks/_rels/externalLink1.xml.rels", rels)
    tmp.replace(path)


@pytest.fixture
def budget(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Budget"
    for row in (["Item", "Q1", "Q2", "Total"], ["Rent", 1000, 1000, "=SUM(B2:C2)"],
                ["Payroll", 5000, 5200, "=SUM(B3:C3)"],
                ["Total", "=SUM(B2:B3)", "=SUM(C2:C3)", "=SUM(D2:D3)"]):
        ws.append(row)
    path = tmp_path / "budget.xlsx"
    wb.save(path)
    set_cached(path, {"D2": 2000, "D3": 10200, "B4": 6000, "C4": 6200, "D4": 12200})
    return path


@pytest.fixture
def orders(tmp_path):
    """Order sheet: correct subtotal, linked shipping rate, obsolete grand total."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Orders"
    ws.append(["Order", "Qty", "Price", "Amount"])
    for i, (q, p) in enumerate([(2, 15), (1, 40), (5, 8)], start=2):
        ws.append([f"A-{i}", q, p, f"=B{i}*C{i}"])
    ws.append(["Subtotal", None, None, "=SUM(D2:D4)"])
    ws.append(["Shipping", None, None, "='[1]Rates'!B2"])
    ws.append(["Total", None, None, "=D5+D6"])
    path = tmp_path / "orders.xlsx"
    wb.save(path)
    set_cached(path, {"D2": 30, "D3": 40, "D4": 40, "D5": 110, "D6": 12, "D7": 95})
    add_external_link(path)
    return path


# --- WORK-023: invariants after edits ---------------------------------------

def test_invariants_flag_label_and_formula_pasted_as_value(budget, tmp_path):
    baseline = tmp_path / "baseline.json"
    rc, cap = run("office_invariants.py", "capture", budget, "--out", baseline)
    assert rc == 0 and cap["format"] == "xlsx"

    edited = tmp_path / "edited.xlsx"
    wb = load_workbook(budget)
    wb["Budget"]["A3"] = "Salaries"
    wb["Budget"]["D4"] = 12200          # same number the formula produced
    wb.save(edited)

    rc, out = run("office_invariants.py", "check", baseline, edited)
    assert rc == 1 and out["status"] == "deviations" and out["parse_errors"] == []
    where = {(d["kind"], d["where"]) for d in out["deviations"]}
    assert ("formulas", "Budget!D4") in where
    assert ("labels", "Budget!A3") in where
    formula = next(d for d in out["deviations"] if d["where"] == "Budget!D4")
    assert formula["before"] == "=SUM(D2:D3)" and formula["after"] == 12200

    # The user said A3 may change: only the formula loss remains.
    rc, out = run("office_invariants.py", "check", budget, edited, "--allow", "Budget!A3")
    assert rc == 1 and [d["where"] for d in out["deviations"]] == ["Budget!D4"]


def test_invariants_pass_cosmetic_zip_reorder_and_report_parse_errors(budget, tmp_path):
    repacked = tmp_path / "repacked.xlsx"
    with zipfile.ZipFile(budget) as zin, zipfile.ZipFile(repacked, "w", zipfile.ZIP_STORED) as zout:
        for item in reversed(zin.infolist()):
            zout.writestr(item.filename, zin.read(item.filename))
    assert repacked.read_bytes() != budget.read_bytes()
    rc, out = run("office_invariants.py", "check", budget, repacked)
    assert rc == 0 and out["status"] == "pass" and out["deviations"] == []

    broken = tmp_path / "broken.xlsx"
    broken.write_bytes(budget.read_bytes()[:200])
    rc, out = run("office_invariants.py", "check", budget, broken)
    assert rc == 2 and out["status"] == "unreadable"
    assert out["deviations"] == [] and out["parse_errors"][0]["file"] == str(broken)


def test_invariants_deck_order_and_layout(tmp_path):
    from pptx import Presentation
    prs = Presentation()
    for title in ("Intro", "Plan", "Close"):
        prs.slides.add_slide(prs.slide_layouts[5]).shapes.title.text = title
    deck = tmp_path / "deck.pptx"
    prs.save(deck)

    rc, out = run("office_invariants.py", "check", deck, deck)
    assert rc == 0 and out["status"] == "pass"

    moved = tmp_path / "moved.pptx"
    rc, _ = run("pptx_edit.py", deck, "--output", moved, "--move-slide", "2", "0")
    assert rc == 0
    rc, out = run("office_invariants.py", "check", deck, moved)
    assert rc == 1 and {d["kind"] for d in out["deviations"]} == {"slide_order"}


# --- WORK-024: workbook receipt ---------------------------------------------

def test_receipt_without_engine_is_unverified_not_passing(orders, tmp_path):
    rc, out = run("xlsx_receipt.py", orders, "--control", "Orders!D2:D4=Orders!D5",
                  env_path=str(tmp_path))
    assert rc == 0
    assert out["status"] == "unverified"
    assert out["recalculation"]["status"] == "skipped"
    assert out["formulas"] == {"count": 6, "with_cached_value": 6, "missing_cache": []}
    assert out["external_links"][0]["target"] == "http://127.0.0.1:9/rates.xlsx"
    assert out["external_links"][0]["fetched"] is False
    assert out["external_links"][0]["cells"] == ["Orders!D6"]
    # independent sum of the cached amounts agrees, but nothing recalculated them
    control = out["controls"][0]
    assert control["independent_sum"] == 110 and control["status"] == "match"


@pytest.mark.skipif(not HAVE_SOFFICE, reason="LibreOffice not installed")
def test_receipt_flags_obsolete_total_and_verifies_subtotal(orders):
    before = orders.read_bytes()
    rc, out = run("xlsx_receipt.py", orders, "--control", "Orders!D2:D4=Orders!D5")
    assert rc == 0
    assert orders.read_bytes() == before          # read-only
    assert out["recalculation"]["status"] == "done"
    assert out["recalculation"]["engine"].startswith("LibreOffice")
    assert out["status"] == "stale"
    stale = {s["cell"]: s for s in out["stale_cells"]}
    assert stale["Orders!D7"]["cached"] == 95 and stale["Orders!D7"]["recalculated"] == 122
    assert stale["Orders!D7"]["depends_on_external"] is True
    assert "Orders!D5" not in stale
    control = out["controls"][0]
    assert control["status"] == "match" and control["independent_sum"] == 110
    assert control["total"] == 110


@pytest.mark.skipif(not HAVE_SOFFICE, reason="LibreOffice not installed")
def test_recalc_replaces_obsolete_cached_results(orders, tmp_path):
    out_path = tmp_path / "recalced.xlsx"
    rc, out = run("xlsx_recalc.py", orders, "--out", out_path)
    assert rc == 0 and out["recalculated"] is True
    assert load_workbook(out_path, data_only=True)["Orders"]["D7"].value == 122


# --- WORK-025: deck review contact sheet ------------------------------------

@pytest.fixture
def clipped_deck(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    for i, title in enumerate(["Overview", "Revenue grew in every region this quarter, led by "
                               "the northern territory expansion and renewed contracts", "Next"]):
        shape = prs.slides.add_slide(prs.slide_layouts[5]).shapes.title
        shape.text = title
        shape.text_frame.paragraphs[0].runs[0].font.size = Pt(54 if i == 1 else 40)
        shape.left, shape.top = Inches(0.5), Inches(0.3)
        shape.width, shape.height = Inches(12.3), Inches(1.0)
    path = tmp_path / "deck.pptx"
    prs.save(path)
    return path


def test_review_without_renderer_is_unchecked_but_flags_overflow(clipped_deck, tmp_path):
    sheet = tmp_path / "sheet.png"
    rc, out = run("pptx_render.py", clipped_deck, "--outdir", tmp_path / "r",
                  "--contact-sheet", sheet, env_path=str(tmp_path))
    assert rc == 0 and out["rendered"] is False
    review = out["review"]
    assert review["status"] == "unchecked"
    assert [s["status"] for s in review["slides"]] == ["unchecked"] * 3
    flagged = [s for s in review["slides"] if s["flags"]]
    assert [s["number"] for s in flagged] == [2]
    flag = flagged[0]["flags"][0]
    assert flag["kind"] == "likely_text_overflow" and flag["shape"].startswith("Title")
    assert out["contact_sheet"] == str(sheet) and sheet.exists()


@pytest.mark.skipif(not HAVE_RENDER, reason="soffice + poppler not installed")
def test_review_contact_sheet_targets_clipped_title_for_repair(clipped_deck, tmp_path):
    sheet = tmp_path / "sheet.png"
    rc, out = run("pptx_render.py", clipped_deck, "--outdir", tmp_path / "r",
                  "--contact-sheet", sheet)
    assert rc == 0 and out["rendered"] is True
    review = out["review"]
    assert review["status"] == "needs_attention"
    slide2 = review["slides"][1]
    assert slide2["status"] == "rendered" and slide2["png"].endswith(".png")
    assert slide2["flags"][0]["slide_index"] == 1
    from PIL import Image
    assert Image.open(sheet).size[0] > 0

    # Repair through the flag's target, then the deck reviews clean.
    title = slide2["flags"][0]["text"]
    fixed = tmp_path / "fixed.pptx"
    rc, _ = run("pptx_edit.py", clipped_deck, "--output", fixed,
                "--replace-text", title, "Revenue grew")
    assert rc == 0
    rc, out = run("pptx_render.py", fixed, "--outdir", tmp_path / "r2")
    assert out["review"]["status"] == "rendered_needs_visual_review"
    assert not any(s["flags"] for s in out["review"]["slides"])
