"""Behavior contracts for document extraction (.docx, .xlsx, .ipynb, .sqlite, PDF/anydoc, OCR gating)."""

import fcntl
import json
import os
import sqlite3
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tools.builtin.files import extract as read_extract
from tools.builtin.files.tool import read_file_tool
from tools.builtin.files.extract import (
    ExtractionError,
    _gap_map,
    _hosted_ocr_config,
    _pdf_coverage_note,
    extract_document_bytes,
    extract_document_text,
    is_extractable_document,
)

_NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_NS_S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _write_docx(path: Path, xml: str) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", xml)


def _write_xlsx(path: Path, workbook: str, rels: str, sheets: dict[str, str], shared: str | None = None) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        if shared is not None:
            z.writestr("xl/sharedStrings.xml", shared)
        for name, content in sheets.items():
            z.writestr(name, content)


def test_docx_xlsx_extraction_xxe_refusal_and_phonetic_exclusion(tmp_path, monkeypatch):
    pytest.importorskip("defusedxml")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))

    # DOCX paragraphs, runs, ruby phonetic exclusion, missing XML error, and XXE entity refusal.
    doc = tmp_path / "report.docx"
    _write_docx(
        doc,
        f'<w:document xmlns:w="{_NS_W}"><w:body>'
        "<w:p><w:r><w:t>Hello </w:t></w:r>"
        "<w:ruby><w:rt><w:r><w:t>PHONETIC</w:t></w:r></w:rt>"
        "<w:rubyBase><w:r><w:t>World</w:t></w:r></w:rubyBase></w:ruby></w:p>"
        "<w:p><w:r><w:t>Second</w:t></w:r></w:p></w:body></w:document>",
    )
    txt = extract_document_text(str(doc))
    assert "Hello World" in txt and "Second" in txt and "PHONETIC" not in txt

    read_res = json.loads(read_file_tool(str(doc), task_id="tdocx"))
    assert read_res.get("extracted_document") and "Hello World" in read_res["content"]

    nodoc = tmp_path / "nodoc.docx"
    with zipfile.ZipFile(nodoc, "w") as z:
        z.writestr("other.xml", "<x/>")
    with pytest.raises(ExtractionError):
        extract_document_text(str(nodoc))

    evil_doc = tmp_path / "evil.docx"
    _write_docx(
        evil_doc,
        '<?xml version="1.0"?><!DOCTYPE doc [<!ENTITY x "INJECT">]>'
        f'<w:document xmlns:w="{_NS_W}"><w:body><w:p><w:r><w:t>&x;</w:t></w:r></w:p></w:body></w:document>',
    )
    with pytest.raises(ExtractionError, match="entity declarations"):
        extract_document_text(str(evil_doc))

    # XLSX shared & inline strings, phonetic <rPh> exclusion, not-a-zip error, XXE sheet skipped.
    wb = tmp_path / "book.xlsx"
    wb_xml = f'<workbook xmlns="{_NS_S}" xmlns:r="{_R_NS}"><sheets><sheet name="S1" r:id="rId1"/></sheets></workbook>'
    rels_xml = f'<Relationships xmlns="{_RELS_NS}"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>'
    shared_xml = f'<sst xmlns="{_NS_S}"><si><t>Kanji</t><rPh sb="0" eb="1"><t>FURIGANA</t></rPh></si></sst>'
    sheet_xml = (
        f'<worksheet xmlns="{_NS_S}"><sheetData><row>'
        '<c t="s"><v>0</v></c>'
        '<c t="inlineStr"><is><t xml:space="preserve"> plain </t><rPh sb="0" eb="1"><t>NOISE</t></rPh></is></c>'
        "</row></sheetData></worksheet>"
    )
    _write_xlsx(wb, wb_xml, rels_xml, {"xl/worksheets/sheet1.xml": sheet_xml}, shared=shared_xml)
    xtxt = extract_document_text(str(wb))
    assert "Kanji" in xtxt and " plain " in xtxt and "FURIGANA" not in xtxt and "NOISE" not in xtxt

    bad_wb = tmp_path / "bad.xlsx"
    bad_wb.write_bytes(b"not-a-zip")
    with pytest.raises(ExtractionError):
        extract_document_text(str(bad_wb))

    evil_wb = tmp_path / "evil.xlsx"
    _write_xlsx(
        evil_wb, wb_xml, rels_xml,
        {"xl/worksheets/sheet1.xml": (
            '<!DOCTYPE worksheet [<!ENTITY x "INJECT">]>'
            f'<worksheet xmlns="{_NS_S}"><sheetData><row><c t="inlineStr"><is><t>&x;</t></is></c></row></sheetData></worksheet>'
        )},
    )
    with pytest.raises(ExtractionError, match="no visible sheets"):
        extract_document_text(str(evil_wb))


def test_notebook_extraction_outputs_truncation_and_recovery_path(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))

    nb = tmp_path / "analysis.ipynb"
    nb.write_text(json.dumps({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {"cell_type": "markdown", "source": ["# Title\n"]},
            {
                "cell_type": "code",
                "execution_count": 1,
                "source": ["print('hi')\n"],
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": ["step 1\rstep 2\n"]},
                    {"output_type": "error", "ename": "ValueError", "evalue": "bad", "traceback": ["\x1b[31mValueError: bad\x1b[0m"]},
                    {"output_type": "display_data", "data": {"image/png": "AAAA"}},
                    {"output_type": "execute_result", "data": {"text/plain": ["42"], "text/html": ["<b>42</b>"]}},
                    {"output_type": "display_data", "data": {"application/vnd.jupyter.widget-view+json": {}}},
                    {"output_type": "stream", "name": "stdout", "text": ["epoch progress\n" * 2000]},
                    "malformed-entry",
                ],
            },
        ],
    }), encoding="utf-8")

    out = extract_document_text(str(nb))
    assert "# Title" in out and "step 2" in out and "step 1" not in out
    assert "ValueError: bad" in out and "\x1b[" not in out
    assert "42" in out and "<b>42</b>" not in out
    assert "analysis.ipynb" in out

    # Line-numbered read via read_file_tool works end-to-end.
    r = json.loads(read_file_tool(str(nb), task_id="tnb"))
    assert r.get("extracted_document") and "1|" in r["content"]

    # Empty notebook raises ExtractionError.
    empty_nb = tmp_path / "empty.ipynb"
    empty_nb.write_text(json.dumps({"nbformat": 4, "cells": []}), encoding="utf-8")
    with pytest.raises(ExtractionError):
        extract_document_text(str(empty_nb))


def test_sqlite_schema_overview_and_open_db_lock_preservation(tmp_path):
    db = tmp_path / "app.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO items (name) VALUES ('widget')")
    conn.commit()
    try:
        out = extract_document_text(str(db))
        assert "items" in out and "widget" in out
    finally:
        conn.close()

    fake_db = tmp_path / "notdb.sqlite"
    fake_db.write_text("plain text", encoding="utf-8")
    with pytest.raises(ExtractionError):
        extract_document_text(str(fake_db))


@pytest.mark.platforms("posix")
def test_full_read_of_open_sqlite_database_keeps_process_posix_locks(tmp_path, monkeypatch):
    """Replays 058cd4c87d3: reading an open SQLite DB must not drop the process's fcntl locks."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))

    db = tmp_path / "locked.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE t (k INT)")
    conn.commit()
    conn.close()

    fh = open(db, "r+b")
    try:
        fcntl.lockf(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = json.loads(read_file_tool(str(db), task_id="tsql"))
        assert not r.get("error") and "t" in r["content"]
        # Verify another process still sees our exclusive lock intact.
        import subprocess, sys
        probe = subprocess.run(
            [sys.executable, "-c",
             f"import fcntl; f = open({str(db)!r}, 'r+b'); "
             "fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB)"],
            capture_output=True,
            check=False,
        )
        assert probe.returncode != 0, "POSIX fcntl lock was dropped by read_file!"
    finally:
        fh.close()


def test_anydoc_availability_size_limits_pdf_gap_map_and_ocr_gating(tmp_path, monkeypatch):
    assert is_extractable_document("a.ipynb") and is_extractable_document("a.docx")
    assert not is_extractable_document("a.py")

    # Missing file and unavailable anydoc raise ExtractionError cleanly.
    with pytest.raises(ExtractionError):
        extract_document_text(str(tmp_path / "missing.docx"))
    with patch.object(read_extract, "_anydoc", return_value=None):
        assert not is_extractable_document("scan.pdf")
        with pytest.raises(ExtractionError):
            extract_document_text(str(tmp_path / "scan.pdf"))

    # Fake anydoc module covers size cap, PDF gap-map warning, and bytes path.
    fake_mod = SimpleNamespace(
        to_markdown=lambda p: "extracted body",
        to_markdown_bytes=lambda b: "extracted body",
    )
    pdf = tmp_path / "owner's report.pdf"
    pdf.write_bytes(b"%PDF-1.7\nbody")
    with patch.object(read_extract, "_anydoc", return_value=fake_mod), \
         patch.object(read_extract, "_pdf_page_texts", return_value=["Intro\n" + "x" * 200, "", "", "", ""]):
        txt = extract_document_text(str(pdf))
        assert "extracted body" in txt and "scanned" in txt.lower() or "pages" in txt.lower()
        btxt = extract_document_bytes(pdf.read_bytes(), str(pdf))
        assert "extracted body" in btxt

    # Oversized file rejected before conversion.
    monkeypatch.setattr(read_extract, "MAX_ANYDOC_BYTES", 10)
    with patch.object(read_extract, "_anydoc", return_value=fake_mod):
        with pytest.raises(ExtractionError, match="large|size|MB|bytes|limit"):
            extract_document_text(str(pdf))

    # Gap map helper caps pathological alternation and stays silent on full-text PDFs.
    gaps = _gap_map([100, 0, 100, 0] * 40, ["Sec"] * 160, list(range(1, 160, 2)))
    assert len(gaps) < 2000
    with patch.object(read_extract, "_pdf_page_texts", return_value=["A" * 200, "B" * 200]):
        assert _pdf_coverage_note(str(pdf)) == ""

    # Hosted OCR gating: ONLY direct FIRECRAWL_API_KEY unlocks; gateway key never routes OCR.
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.setenv("NOUS_API_KEY", "sk-nous-only")
    assert not _hosted_ocr_config()[0]
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-direct-test")
    enabled, key, url = _hosted_ocr_config()[:3]
    assert enabled and key == "fc-direct-test" and url is None
