"""Behavior contracts for document extraction (.docx, .xlsx, .ipynb, .sqlite, PDF/anydoc, OCR gating)."""

import json
import os
import shlex
import sqlite3
import struct
import tracemalloc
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


def _one_sheet_xlsx(path: Path, rows: list[str]) -> str:
    workbook = f'<workbook xmlns="{_NS_S}" xmlns:r="{_R_NS}"><sheets><sheet name="S1" r:id="rId1"/></sheets></workbook>'
    rels = f'<Relationships xmlns="{_RELS_NS}"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>'
    sheet = f'<worksheet xmlns="{_NS_S}"><sheetData>{"".join(rows)}</sheetData></worksheet>'
    _write_xlsx(path, workbook, rels, {"xl/worksheets/sheet1.xml": sheet})
    return str(path)


def test_long_and_wide_xlsx_sheets_are_read_whole_or_say_what_is_missing(tmp_path, monkeypatch):
    pytest.importorskip("defusedxml")
    # XFD is Excel's last column: a cell there in a normal-sized sheet, and rows past the 5,000th, are read.
    rows = [f'<row r="{n}"><c r="A{n}"><v>{n}</v></c></row>' for n in range(1, 6001)]
    text = extract_document_text(_one_sheet_xlsx(tmp_path / "long.xlsx", [*rows, '<row><c r="B6001"><v>last</v></c></row>']))
    assert text.splitlines()[1:] == [*map(str, range(1, 6001)), "\tlast"]
    text = extract_document_text(_one_sheet_xlsx(tmp_path / "wide.xlsx", ['<row><c r="A1"><v>1</v></c><c r="XFD1"><v>far</v></c></row>']))
    assert text.splitlines()[1].split("\t")[16_383] == "far" and "missing" not in text

    # A sheet whose padding would explode keeps its first columns and names the gap before the rows.
    monkeypatch.setattr(read_extract, "_MAX_XLSX_GRID_CELLS", 1000)
    text = extract_document_text(_one_sheet_xlsx(tmp_path / "sparse.xlsx", ['<row><c r="A1"><v>1</v></c><c r="XFD1"><v>far</v></c></row>'] * 10))
    lines = text.splitlines()
    assert "first 256 of this sheet's 16,384 columns" in lines[1] and "16,128 are missing" in lines[1]
    assert lines[2:] == ["1"] * 10


def test_office_part_over_the_unpacked_limit_is_refused_by_name(tmp_path, monkeypatch):
    pytest.importorskip("defusedxml")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr(read_extract, "MAX_PART_BYTES", 64 * 1024)
    filler = "x" * (80 * 1024)
    para = "<w:p><w:r><w:t>{}</w:t></w:r></w:p>"

    doc = tmp_path / "big.docx"
    _write_docx(doc, f'<w:document xmlns:w="{_NS_W}"><w:body>{para.format(filler)}</w:body></w:document>')
    result = json.loads(read_file_tool(str(doc), task_id="tbigdocx"))
    assert "content" not in result
    assert "word/document.xml" in result["error"] and "limit is 65,536" in result["error"]

    # A part just under the limit still reads.
    _write_docx(doc, f'<w:document xmlns:w="{_NS_W}"><w:body>{para.format("x" * 60_000)}</w:body></w:document>')
    assert "x" * 60_000 in extract_document_text(str(doc))

    # Both workbook part kinds: a sheet, and the shared-strings table (an optional part, but not a skippable one).
    row = '<row><c t="inlineStr"><is><t>{}</t></is></c></row>'
    with pytest.raises(ExtractionError, match=r"xl/worksheets/sheet1\.xml unpacks to .* \(limit is 65,536 per part\)"):
        extract_document_text(_one_sheet_xlsx(tmp_path / "bigsheet.xlsx", [row.format(filler)]))
    wb = _one_sheet_xlsx(tmp_path / "bigshared.xlsx", [row.format("kept")])
    with zipfile.ZipFile(wb, "a") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{_NS_S}"><si><t>{filler}</t></si></sst>')
    with pytest.raises(ExtractionError, match=r"xl/sharedStrings\.xml unpacks to"):
        extract_document_text(wb)


def test_office_part_is_never_unpacked_past_its_declared_size(tmp_path):
    pytest.importorskip("defusedxml")
    # The directory entry says 100 bytes; the stream holds 16 MiB. The package is refused (its checksum
    # cannot match) without the stream being unpacked in full first.
    doc = tmp_path / "understated.docx"
    with zipfile.ZipFile(doc, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="{_NS_W}">' + " " * (16 * 1024 * 1024) + "</w:document>")
    raw = bytearray(doc.read_bytes())
    struct.pack_into("<I", raw, raw.rindex(b"PK\x01\x02") + 24, 100)  # central directory: uncompressed size
    doc.write_bytes(raw)
    tracemalloc.start()
    try:
        with pytest.raises(ExtractionError, match="Not a valid DOCX"):
            extract_document_text(str(doc))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * 1024 * 1024


def test_office_part_declaring_no_content_over_a_real_stream_is_refused(tmp_path):
    pytest.importorskip("defusedxml")
    # Declared size 0 over a non-empty stream is a broken package, not an empty part: reading it as empty
    # would drop every shared string and still report a successful read.
    wb = _one_sheet_xlsx(tmp_path / "zero.xlsx", ['<row><c t="s"><v>0</v></c><c><v>42</v></c></row>'])
    with zipfile.ZipFile(wb, "a", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{_NS_S}"><si><t>word</t></si></sst>')
    assert extract_document_text(wb).splitlines()[1] == "word\t42"
    raw = bytearray(Path(wb).read_bytes())
    struct.pack_into("<I", raw, raw.rindex(b"PK\x01\x02") + 24, 0)  # last directory entry: the shared strings
    Path(wb).write_bytes(raw)
    with pytest.raises(ExtractionError, match="Not a valid XLSX"):
        extract_document_text(wb)

    # A part that really is empty stays what it was: malformed XML.
    _write_docx(tmp_path / "empty.docx", "")
    with pytest.raises(ExtractionError, match=r"Malformed XML in word/document\.xml"):
        extract_document_text(str(tmp_path / "empty.docx"))


def test_office_part_packed_with_another_method_is_refused(tmp_path):
    pytest.importorskip("defusedxml")
    # Stored and deflate are the two methods an Office package uses; others are not unpacked at all.
    odd = tmp_path / "bzip2.docx"
    with zipfile.ZipFile(odd, "w", zipfile.ZIP_BZIP2) as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="{_NS_W}"><w:body><w:p><w:r><w:t>hi</w:t></w:r></w:p></w:body></w:document>')
    with pytest.raises(ExtractionError, match=r"word/document\.xml is packed with a method other than stored or deflate"):
        extract_document_text(str(odd))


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


@pytest.mark.parametrize("reader", ["bytes", "text", "read_file"])
def test_notebook_recovery_hint_opens_the_original_file(tmp_path, monkeypatch, reader):
    """The truncated-output hint is a shell command: it must name the user's notebook (not the byte
    transport's temp copy) and survive an apostrophe in the name."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    path = tmp_path / "training team's notebook.ipynb"
    output = "epoch progress\n" * 2000
    path.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [{
        "cell_type": "code", "id": "train", "execution_count": 1, "metadata": {}, "source": ["print(log)"],
        "outputs": [{"output_type": "stream", "name": "stdout", "text": output}]}]}), encoding="utf-8")
    if reader == "bytes":
        text = extract_document_bytes(path.read_bytes(), str(path))
    elif reader == "text":
        text = extract_document_text(str(path))
    else:
        result = json.loads(read_file_tool(str(path), task_id="notebook-hint-recovery"))
        assert result.get("extracted_document"), result
        text = result["content"]
    hint = next(line for line in text.splitlines() if "full output: jq" in line)
    argv = shlex.split(hint.split("full output: ", 1)[1].removesuffix("]"))
    assert argv == ["jq", "-r", ".cells[0].outputs", str(path)]
    assert json.loads(Path(argv[-1]).read_text(encoding="utf-8"))["cells"][0]["outputs"][0]["text"] == output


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

    import fcntl  # POSIX-only: a module-level import breaks collecting the whole file on Windows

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
        assert txt.endswith("extracted body\n")
        assert "4 of 5 pages" in txt and "pages 2-5" in txt  # the coverage warning names the gap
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


def _scanned_pdf_converter(hosted_result: str | None = None, hosted_exc: Exception | None = None):
    """A fake anydoc (no network) whose text pass raises NeedsOcrError for pages 2-3; ``calls`` records
    each ``to_markdown`` keyword set, so a hosted retry shows up as a second entry."""
    class NeedsOcrError(Exception):
        def __init__(self, pages):
            super().__init__("needs ocr")
            self.pages = pages

    calls: list[dict] = []

    def to_markdown(path, **kw):
        calls.append(kw)
        if not kw:
            raise NeedsOcrError([2, 3])
        if hosted_exc is not None:
            raise hosted_exc
        return hosted_result

    return SimpleNamespace(NeedsOcrError=NeedsOcrError, to_markdown=to_markdown), calls


def test_scanned_pdf_retries_with_hosted_ocr_only_when_it_is_on(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-direct-test")
    scan = tmp_path / "scan.pdf"
    scan.write_bytes(b"%PDF-1.7\nscanned")

    # On (direct key): the NeedsOcrError retries once with ocr="hosted" and returns its text.
    mod, calls = _scanned_pdf_converter(hosted_result="OCR TEXT")
    with patch.object(read_extract, "_anydoc", return_value=mod):
        assert read_extract._extract_anydoc(str(scan)) == "OCR TEXT\n"
    assert calls == [{}, {"ocr": "hosted", "api_key": "fc-direct-test"}]

    # A failed hosted attempt falls through to the warning that names the missing pages.
    mod, calls = _scanned_pdf_converter(hosted_exc=RuntimeError("HTTP 500"))
    with patch.object(read_extract, "_anydoc", return_value=mod):
        out = read_extract._extract_anydoc(str(scan))
    assert "[NEEDS OCR: pages 2, 3" in out and "Hosted OCR was attempted and failed" in out and len(calls) == 2

    # Off switch (file_tools.hosted_ocr: false beats the key): warn without any hosted attempt.
    (home / "config.yaml").write_text("file_tools:\n  hosted_ocr: false\n", encoding="utf-8")
    mod, calls = _scanned_pdf_converter(hosted_result="OCR TEXT")
    with patch.object(read_extract, "_anydoc", return_value=mod):
        out = read_extract._extract_anydoc(str(scan))
    assert "[NEEDS OCR: pages 2, 3" in out and "Hosted OCR was attempted" not in out
    assert calls == [{}]


@pytest.mark.platforms("linux")
@pytest.mark.skipif(not Path("/usr/bin/head").is_file(), reason="needs /usr/bin/head")
def test_capped_document_read_skips_shell_and_keeps_aliased_locks(tmp_path, monkeypatch):
    import base64
    import subprocess
    import sys

    from terminal_backends.local import LocalEnvironment
    from tools.builtin.files.operations import ShellFileOperations

    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1")
    db = tmp_path / "catalog.db"
    alias = tmp_path / "a b.xlsx"
    env = LocalEnvironment(cwd=str(tmp_path))
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TABLE records (n INTEGER)")
        alias.hardlink_to(db)
        expected = db.read_bytes()
        conn.execute("BEGIN IMMEDIATE")
        ops = ShellFileOperations(env, cwd=str(tmp_path))
        monkeypatch.setattr(env, "execute", lambda *a, **kw: pytest.fail("started a backend shell"))
        result = ops.read_file_bytes(str(alias), max_bytes=len(expected))
        assert base64.b64decode(result.base64_content) == expected
        probe = subprocess.run(
            [sys.executable, "-c", "import sqlite3, sys; sqlite3.connect(sys.argv[1], timeout=0).execute('BEGIN IMMEDIATE')", str(db)],
            capture_output=True, check=False,
        )
        assert b"database is locked" in probe.stderr
    finally:
        conn.close()
        env.cleanup()


def _chrome_style_pdf(text: str, producer: str = "Skia/PDF m159") -> bytes:
    """A one-page PDF as Chrome prints it: glyph numbers of the full font, one string per character."""
    gid = {ch: ord(ch) - 29 for ch in text}  # Arial, Times and their free twins number ASCII this way
    chars = "".join(f"<{g:04X}> <{ord(ch):04X}>\n" for ch, g in sorted(gid.items()))
    cmap = ("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CMapType 2 def\n1 begincodespacerange\n"
            f"<0000> <FFFF>\nendcodespacerange\n{len(gid)} beginbfchar\n{chars}endbfchar\nendcmap\nend\nend")
    page = "BT /F4 12 Tf 72 700 Td " + " 7 0 Td ".join(f"<{gid[ch]:04X}> Tj" for ch in text) + " ET"
    objects = [
        f"<</Producer ({producer})>>", "<</Type /Catalog /Pages 3 0 R>>", "<</Type /Pages /Count 1 /Kids [4 0 R]>>",
        "<</Type /Page /Parent 3 0 R /MediaBox [0 0 612 792] /Contents 5 0 R /Resources <</Font <</F4 6 0 R>>>>>>",
        f"<</Length {len(page)}>> stream\n{page}\nendstream",
        "<</Type /Font /Subtype /Type0 /BaseFont /AAAAAA+Arial /Encoding /Identity-H "
        "/DescendantFonts [7 0 R] /ToUnicode 8 0 R>>",
        "<</Type /Font /Subtype /CIDFontType2 /BaseFont /AAAAAA+Arial /CIDToGIDMap /Identity /W [0 [750]] /DW 583>>",
        f"<</Length {len(cmap)}>> stream\n{cmap}\nendstream"]
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    rows = "".join(f"{at:010d} 00000 n \n" for at in offsets)
    return (f"{out}xref\n0 9\n0000000000 65535 f \n{rows}trailer\n<</Size 9 /Root 2 0 R /Info 1 0 R>>\n"
            f"startxref\n{len(out)}\n%%EOF\n").encode()


@pytest.mark.parametrize("extract", [
    lambda pdf: read_extract._extract_anydoc(str(pdf)),
    lambda pdf: read_extract._extract_anydoc_bytes(pdf.read_bytes(), "/remote/invoice.pdf"),
], ids=["path", "backend-bytes"])
def test_figures_in_a_pdf_printed_by_chrome_keep_their_digits(tmp_path, monkeypatch, extract):
    """The real converter, without pdftotext to lean on."""
    pytest.importorskip("anydoc")
    monkeypatch.setattr(read_extract, "_pdf_page_texts", lambda path: None)
    pdf = tmp_path / "invoice.pdf"
    text = "Invoice 20726 to Orchard Foods Ltd, dated 2026-07-12, amount due 1,284.50 by 30 July"
    pdf.write_bytes(_chrome_style_pdf(text))
    assert " ".join(extract(pdf).split()) == text
