"""Behavior contracts for document extraction (.docx, .xlsx, .ipynb, .sqlite, PDF/anydoc, OCR gating)."""

import json
import os
import shlex
import sqlite3
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tools.builtin.files import extract as read_extract
from tools.builtin.files.models import ReadResult
from tools.builtin.files.operations import ShellFileOperations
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


@pytest.fixture
def wal_db(tmp_path, monkeypatch):
    """A WAL-mode database held open by its writer; its first commit has not reached the main file."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    path = tmp_path / "app.db"
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, item TEXT)")
    conn.execute("INSERT INTO orders (item) VALUES ('widget')")
    yield path, conn
    conn.close()


def _read_db(path: Path) -> str:
    result = json.loads(read_file_tool(str(path), task_id="wal-read"))
    assert result.get("extracted_document"), result
    return result["content"]


def test_sqlite_overview_includes_commits_still_in_the_wal(wal_db, tmp_path):
    path, conn = wal_db
    content = _read_db(path)
    assert "orders  (1 rows)" in content and "widget" in content

    # A partly checkpointed database: the main file alone is readable, but one commit behind.
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("ALTER TABLE orders ADD COLUMN paid INTEGER")
    conn.execute("INSERT INTO orders (item, paid) VALUES ('gadget', 1)")
    content = _read_db(path)
    assert "orders  (2 rows)" in content and "paid" in content and "gadget" in content

    # The read is a copy: it leaves the writer's own files alone.
    assert conn.execute("SELECT count(*) FROM orders").fetchone() == (2,)
    assert sorted(p.name for p in tmp_path.glob("app.db*")) == ["app.db", "app.db-shm", "app.db-wal"]


@pytest.mark.parametrize("log_ends_empty", [False, True])
def test_sqlite_overview_survives_a_checkpoint_between_the_two_copies(wal_db, monkeypatch, log_ends_empty):
    """The main file and the WAL are copied one after the other. A checkpoint that restarts the WAL in
    between pairs an old main file with a WAL that no longer holds its missing commits: copy again, and
    refuse rather than guess when that never settles."""
    path, conn = wal_db
    if log_ends_empty:  # empty before and after: the log alone shows no sign of the commit in between
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    real, raced, races = ShellFileOperations.read_file_bytes, [], 1

    def checkpoint_after_main_copy(self, target, max_bytes=None):
        result = real(self, target, max_bytes=max_bytes)
        if target == str(path) and len(raced) < races:
            raced.append(target)
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("INSERT INTO orders (item) VALUES ('gadget')")
            if log_ends_empty:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return result

    monkeypatch.setattr(ShellFileOperations, "read_file_bytes", checkpoint_after_main_copy)
    content = _read_db(path)
    assert raced and "orders  (2 rows)" in content and "NOTE" not in content

    races = float("inf")
    assert "written too fast" in json.loads(read_file_tool(str(path), task_id="wal-read"))["error"]


@pytest.mark.parametrize("cause", [
    "unreadable", "no_cksum", pytest.param("protected", marks=pytest.mark.platforms("posix"))])
def test_sqlite_overview_says_when_wal_commits_are_missing(wal_db, monkeypatch, cause):
    """Without the WAL the overview is behind, so it must say so instead of reading as complete."""
    path, conn = wal_db
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("INSERT INTO orders (item) VALUES ('gadget')")
    real = ShellFileOperations.read_file_bytes

    def read(self, target, max_bytes=None):
        if cause == "unreadable" and target.endswith("-wal"):
            return ReadResult(error="File is too large")
        return real(self, target, max_bytes=max_bytes)

    monkeypatch.setattr(ShellFileOperations, "read_file_bytes", read)
    if cause == "no_cksum":  # nothing can show that the two copies belong together
        run = ShellFileOperations._exec
        monkeypatch.setattr(ShellFileOperations, "_exec", lambda self, command, *args, **kwargs: run(
            self, command.replace("cksum", "no-such-cksum"), *args, **kwargs))
    if cause == "protected":
        # A sidecar that points into a protected store must not be read through the database beside it.
        protected = Path(os.environ["HERMES_HOME"]) / "browser-profile" / "Cookies-wal"
        protected.parent.mkdir(parents=True)
        protected.write_bytes(Path(f"{path}-wal").read_bytes())
        path = path.with_name("copy.db")
        path.write_bytes(path.with_name("app.db").read_bytes())
        Path(f"{path}-wal").symlink_to(protected)
    content = _read_db(path)
    assert "NOTE" in content and f"{path.name}-wal" in content and "## orders" in content


@pytest.mark.parametrize("cause", [
    "too_large", pytest.param("fifo_wal", marks=pytest.mark.platforms("posix"))])
def test_sqlite_overview_does_not_read_what_it_will_refuse(wal_db, monkeypatch, cause):
    """A database over the limit is refused on its size, not after a checksum of all of it, and a pipe at
    ``-wal`` is never opened: that would wait for a writer until the terminal times out."""
    source, conn = wal_db
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    path = source.with_name("copy.db")
    path.write_bytes(source.read_bytes())
    monkeypatch.setenv("TERMINAL_TIMEOUT", "5")
    run, ran = ShellFileOperations._exec, []

    def record(self, command, *args, **kwargs):
        result = run(self, command, *args, **kwargs)
        ran.append((command, result.exit_code))
        return result

    monkeypatch.setattr(ShellFileOperations, "_exec", record)
    if cause == "too_large":
        monkeypatch.setattr(read_extract, "MAX_DOCUMENT_BYTES", 1024)
        assert "too large" in json.loads(read_file_tool(str(path), task_id="wal-read"))["error"]
        assert not [command for command, _ in ran if "cksum" in command]
    else:
        os.mkfifo(f"{path}-wal")
        content = _read_db(path)
        assert "NOTE" in content and "## orders" in content
        assert 124 not in [code for _, code in ran]  # 124: the command timed out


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
