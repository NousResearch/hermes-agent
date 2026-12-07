#!/usr/bin/env python3
"""
Tests for structured-document extraction in the read_file tool.

Covers .ipynb / .docx / .xlsx extraction (ported from Kilo-Org/kilocode
#10733, #10737, #10740) and the read_file_tool integration: pagination,
line-numbering, graceful fallback on malformed input, and hidden-sheet
omission.

Run with:  python -m pytest tests/tools/test_read_extract.py -v
"""

import base64
import json
import os
import shlex
import tempfile
import unittest
import zipfile
from pathlib import PurePosixPath
from unittest import mock

import pytest

from tools.read_extract import (
    ExtractionError,
    extract_document_bytes,
    extract_document_text,
    is_extractable_document,
)
from tools.file_tools import read_file_tool


# ---------------------------------------------------------------------------
# Fixture builders — construct minimal valid OOXML / notebook files.
# ---------------------------------------------------------------------------

def _write_notebook(path, cells, nbformat=4):
    nb = {"cells": cells, "metadata": {}, "nbformat": nbformat, "nbformat_minor": 5}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(nb, fh)


def _write_docx(path, document_xml):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", document_xml)


def _write_xlsx(path, *, workbook, rels, shared, sheets):
    """sheets: dict of part-name -> xml string."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        if shared is not None:
            z.writestr("xl/sharedStrings.xml", shared)
        for part, xml in sheets.items():
            z.writestr(part, xml)


_NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_NS_S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def _write_pdf(path, texts):
    """Hermetic minimal PDF (correct xref) so tests run without any PDF toolchain but pdftotext."""
    import shutil

    if shutil.which("pdftotext") is None:
        raise unittest.SkipTest("pdftotext not installed")
    objs = {1: b"<< /Type /Catalog /Pages 2 0 R >>"}
    page_ids = [f"{3 + i * 2} 0 R" for i in range(len(texts))]
    objs[2] = (f"<< /Type /Pages /Kids [{' '.join(page_ids)}] /Count {len(texts)} >>").encode()
    n = 3
    for i, text in enumerate(texts):
        objs[n] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {n + 1} 0 R "
                   f"/Resources << /Font << /F1 99 0 R >> >> >>").encode()
        content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objs[n + 1] = f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"
        n += 2
    objs[99] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    order = [1, 2] + list(range(3, n)) + [99]
    parts = [b"%PDF-1.4\n"]
    offsets = {}
    for num in order:
        offsets[num] = sum(len(p) for p in parts)
        parts.append(f"{num} 0 obj\n".encode() + objs[num] + b"\nendobj\n")
    xref = sum(len(p) for p in parts)
    parts.append(f"xref\n0 {n}\n".encode() + b"0000000000 65535 f \n")
    for num in range(1, n):
        parts.append(f"{offsets[num]:010d} 00000 n \n".encode())
    parts.append(f"trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    with open(path, "wb") as fh:
        fh.write(b"".join(parts))


_PPTX_SLIDE_XML = (
    '<?xml version="1.0"?>'
    '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
    "<p:cSld><p:spTree><p:sp><p:txBody>{body}</p:txBody></p:sp></p:spTree></p:cSld></p:sld>")


def _write_pptx(path, slide_paragraphs):
    """slide_paragraphs: list of list[str] — each slide's text lines."""
    with zipfile.ZipFile(path, "w") as z:
        for i, lines in enumerate(slide_paragraphs, 1):
            body = "".join(f"<a:p><a:r><a:t>{line}</a:t></a:r></a:p>" for line in lines)
            z.writestr(f"ppt/slides/slide{i}.xml", _PPTX_SLIDE_XML.format(body=body))


# ---------------------------------------------------------------------------
# is_extractable_document
# ---------------------------------------------------------------------------

class TestIsExtractable(unittest.TestCase):
    def test_recognized_extensions(self):
        self.assertTrue(is_extractable_document("a.ipynb"))
        self.assertTrue(is_extractable_document("/x/B.DOCX"))
        self.assertTrue(is_extractable_document("report.xlsx"))

    def test_unrecognized_extensions(self):
        self.assertFalse(is_extractable_document("a.py"))
        self.assertFalse(is_extractable_document("a.txt"))
        self.assertFalse(is_extractable_document("a.mp4"))

    def test_anydoc_extensions_track_availability(self):
        """PDF and PPTX are always extractable now (stdlib), while the other anydoc
        formats (ODF, RTF, EPUB, ...) are extractable exactly when `anydoc` is importable."""
        from tools import read_extract

        available = read_extract._anydoc() is not None
        self.assertTrue(is_extractable_document("a.pdf"))
        self.assertTrue(is_extractable_document("a.pptx"))
        self.assertEqual(is_extractable_document("a.odt"), available)
        self.assertEqual(is_extractable_document("a.epub"), available)


# ---------------------------------------------------------------------------
# Stdlib PDF / PPTX extraction (machine-parseable page/slide markers)
# ---------------------------------------------------------------------------

class TestStdlibPdfPptx(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rex_stdlib_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pdf_pages_labeled(self):
        from tools.read_extract import _extract_pdf

        path = os.path.join(self.tmp, "r.pdf")
        _write_pdf(path, ["Q1 revenue 42M", "Q2 revenue 55M"])
        text = _extract_pdf(path)
        self.assertIn("===== 页1（page 1）=====\nQ1 revenue 42M", text)
        self.assertIn("===== 页2（page 2）=====\nQ2 revenue 55M", text)

    def test_pdf_bytes_routing(self):
        path = os.path.join(self.tmp, "r.pdf")
        _write_pdf(path, ["Bytes page"])
        with open(path, "rb") as fh:
            data = fh.read()
        text = extract_document_bytes(data, path)
        self.assertIn("===== 页1（page 1）=====", text)
        self.assertIn("Bytes page", text)

    def test_pdf_missing_pdftotext_raises(self):
        from tools import read_extract

        path = os.path.join(self.tmp, "r.pdf")
        _write_pdf(path, ["Anything"])
        with mock.patch.object(read_extract.shutil, "which", return_value=None):
            with self.assertRaises(ExtractionError):
                read_extract._extract_pdf(path)

    def test_pdf_malformed_raises(self):
        path = os.path.join(self.tmp, "junk.pdf")
        with open(path, "wb") as fh:
            fh.write(b"\x00\x01 not a pdf at all")
        with self.assertRaises(ExtractionError):
            extract_document_text(path)

    def test_pptx_slides_labeled(self):
        from tools.read_extract import _extract_pptx

        path = os.path.join(self.tmp, "s.pptx")
        _write_pptx(path, [["Pipeline slide", "Latency 3.2s"], ["Budget notes"]])
        text = _extract_pptx(path)
        self.assertIn("# ── Slide 1 ──\nPipeline slide\nLatency 3.2s", text)
        self.assertIn("# ── Slide 2 ──\nBudget notes", text)

    def test_pptx_bytes_routing(self):
        path = os.path.join(self.tmp, "s.pptx")
        _write_pptx(path, [["Bytes slide"]])
        with open(path, "rb") as fh:
            data = fh.read()
        text = extract_document_bytes(data, path)
        self.assertIn("# ── Slide 1 ──", text)
        self.assertIn("Bytes slide", text)

    def test_pptx_without_slides_raises(self):
        path = os.path.join(self.tmp, "bad.pptx")
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("docProps/core.xml", "<x/>")
        with self.assertRaises(ExtractionError):
            extract_document_text(path)

    def test_pptx_not_a_zip_raises(self):
        path = os.path.join(self.tmp, "junk.pptx")
        with open(path, "wb") as fh:
            fh.write(b"not a zip")
        with self.assertRaises(ExtractionError):
            extract_document_text(path)


# ---------------------------------------------------------------------------
# Optional anydoc-backed formats (legacy Office, ODF, RTF, EPUB)
# ---------------------------------------------------------------------------

class TestAnydocExtraction(unittest.TestCase):
    """Real-binding tests — skipped when firecrawl-anydoc is not installed."""

    @classmethod
    def setUpClass(cls):
        from tools import read_extract

        cls.mod = read_extract._anydoc()
        if cls.mod is None:
            raise unittest.SkipTest("firecrawl-anydoc not installed")

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rex_anydoc_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_rtf_extracts_markdown(self):
        p = os.path.join(self.tmp, "doc.rtf")
        with open(p, "w", encoding="ascii") as fh:
            fh.write(r"{\rtf1\ansi {\b Bold title}\par plain body\par}")
        text = extract_document_text(p)
        self.assertIn("Bold title", text)
        self.assertIn("plain body", text)
        self.assertTrue(text.endswith("\n"))

    def test_malformed_file_raises_extraction_error(self):
        p = os.path.join(self.tmp, "junk.pdf")
        with open(p, "wb") as fh:
            fh.write(b"\x00\x01 not a pdf at all")
        with self.assertRaises(ExtractionError):
            extract_document_text(p)

    def test_stdlib_docx_path_still_authoritative(self):
        """A .docx keeps using the stdlib extractor even with anydoc
        installed — behavior must be identical either way."""
        p = os.path.join(self.tmp, "d.docx")
        _write_docx(
            p,
            f'<w:document xmlns:w="{_NS_W}"><w:body>'
            "<w:p><w:r><w:t>hello</w:t></w:r></w:p>"
            "</w:body></w:document>",
        )
        text = extract_document_text(p)
        self.assertEqual(text, "hello\n")


class TestAnydocSizeCap(unittest.TestCase):
    """Oversized inputs must be rejected before anydoc converts them.
    Uses a fake binding so it runs regardless of local install state."""

    def setUp(self):
        from tools import read_extract

        self.rex = read_extract
        self._saved_module = read_extract._anydoc_module
        self._saved_cap = read_extract.MAX_ANYDOC_BYTES
        self.tmp = tempfile.mkdtemp(prefix="rex_cap_")
        self.calls = []

        class _FakeAnydoc:
            def to_markdown(_self, path):
                self.calls.append(path)
                return "converted\n"

        read_extract._anydoc_module = _FakeAnydoc()

    def tearDown(self):
        import shutil

        self.rex._anydoc_module = self._saved_module
        self.rex.MAX_ANYDOC_BYTES = self._saved_cap
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, name, size):
        p = os.path.join(self.tmp, name)
        with open(p, "wb") as fh:
            fh.write(b"x" * size)
        return p

    def test_oversized_file_rejected_before_conversion(self):
        from tools.read_extract import _extract_anydoc

        self.rex.MAX_ANYDOC_BYTES = 10
        p = self._write("big.pdf", 11)
        with self.assertRaises(ExtractionError) as ctx:
            _extract_anydoc(p)
        self.assertIn("too large", str(ctx.exception))
        self.assertEqual(self.calls, [])

    def test_file_at_limit_converts(self):
        from tools.read_extract import _extract_anydoc

        self.rex.MAX_ANYDOC_BYTES = 10
        p = self._write("ok.pdf", 10)
        self.assertEqual(_extract_anydoc(p), "converted\n")
        self.assertEqual(self.calls, [p])

    def test_missing_file_raises_extraction_error(self):
        from tools.read_extract import _extract_anydoc

        with self.assertRaises(ExtractionError):
            _extract_anydoc(os.path.join(self.tmp, "gone.pdf"))
        self.assertEqual(self.calls, [])


class TestAnydocAbsent(unittest.TestCase):
    """The absent-dep contract, verified regardless of local install state
    by forcing the cached module handle to None."""

    def setUp(self):
        from tools import read_extract

        self._saved = read_extract._anydoc_module
        read_extract._anydoc_module = None

    def tearDown(self):
        from tools import read_extract

        read_extract._anydoc_module = self._saved

    def test_anydoc_gated_ext_not_extractable_without_anydoc(self):
        self.assertFalse(is_extractable_document("a.rtf"))
        self.assertFalse(is_extractable_document("a.odt"))

    def test_stdlib_pdf_pptx_extractable_without_anydoc(self):
        self.assertTrue(is_extractable_document("a.pdf"))
        self.assertTrue(is_extractable_document("a.pptx"))

    def test_extract_raises_unsupported_without_anydoc(self):
        from tools.read_extract import _extract_anydoc

        with self.assertRaises(ExtractionError):
            _extract_anydoc("/tmp/whatever.pdf")



class TestAnydocInitLifecycle(unittest.TestCase):
    """First-load lifecycle: one failed load must not disable extraction
    for the rest of the process, and concurrent first use must not race."""

    def setUp(self):
        from tools import read_extract

        self.rex = read_extract
        self._saved_module = read_extract._anydoc_module
        self._saved_failed_at = read_extract._anydoc_failed_at
        self._saved_retry = read_extract.ANYDOC_RETRY_SECONDS
        read_extract._anydoc_module = read_extract._ANYDOC_UNSET
        read_extract._anydoc_failed_at = None
        self._ensure = mock.patch("pm.ensure_import", return_value=None)
        self._ensure.start()

    def tearDown(self):
        self._ensure.stop()
        self.rex._anydoc_module = self._saved_module
        self.rex._anydoc_failed_at = self._saved_failed_at
        self.rex.ANYDOC_RETRY_SECONDS = self._saved_retry


    def test_failed_reconciliation_does_not_import_unverified_binding(self):
        with mock.patch(
            "pm.ensure_import", side_effect=RuntimeError("wrong version")
        ), mock.patch("importlib.import_module") as import_module:
            self.assertIsNone(self.rex._anydoc())
        import_module.assert_not_called()

    def test_failed_load_is_retried_after_cooldown(self):
        fake = object()
        calls = []

        def fake_import(name):
            calls.append(name)
            if len(calls) == 1:
                raise ImportError("boom")
            return fake

        self.rex.ANYDOC_RETRY_SECONDS = 0.0
        with mock.patch("importlib.import_module", side_effect=fake_import):
            self.assertIsNone(self.rex._anydoc())
            self.assertIs(self.rex._anydoc(), fake)
        self.assertEqual(calls, ["anydoc", "anydoc"])

    def test_failed_load_not_retried_within_cooldown(self):
        calls = []

        def fake_import(name):
            calls.append(name)
            raise ImportError("boom")

        self.rex.ANYDOC_RETRY_SECONDS = 3600.0
        with mock.patch("importlib.import_module", side_effect=fake_import):
            self.assertIsNone(self.rex._anydoc())
            self.assertIsNone(self.rex._anydoc())
        # One import attempt total, and the handle stays UNSET so a retry
        # remains possible once the cooldown expires.
        self.assertEqual(calls, ["anydoc"])
        self.assertIs(self.rex._anydoc_module, self.rex._ANYDOC_UNSET)

    def test_concurrent_first_load_imports_once(self):
        import threading

        fake = object()
        calls = []
        barrier = threading.Barrier(4)

        def fake_import(name):
            calls.append(name)
            return fake

        def worker(out):
            barrier.wait(5)
            out.append(self.rex._anydoc())

        with mock.patch("importlib.import_module", side_effect=fake_import):
            results = []
            threads = [threading.Thread(target=worker, args=(results,)) for _ in range(3)]
            for t in threads:
                t.start()
            barrier.wait(5)
            for t in threads:
                t.join(5)
        self.assertEqual(calls, ["anydoc"])
        self.assertEqual(results, [fake, fake, fake])


# ---------------------------------------------------------------------------
# Notebooks (.ipynb) — #10733
# ---------------------------------------------------------------------------

class TestNotebookExtraction(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rex_nb_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_markdown_and_code_in_order(self):
        p = os.path.join(self.tmp, "nb.ipynb")
        _write_notebook(p, [
            {"cell_type": "markdown", "source": ["# Title\n", "para"]},
            {"cell_type": "code", "source": "x = 1\nprint(x)",
             "outputs": [{"output_type": "stream", "text": ["1\n"]}],
             "execution_count": 1},
        ])
        text = extract_document_text(p)
        self.assertIn("# Title", text)
        self.assertIn("print(x)", text)
        # Output payloads must NOT leak into the extracted text.
        self.assertNotIn("output_type", text)
        self.assertNotIn("execution_count", text)
        # Order preserved: markdown before code.
        self.assertLess(text.index("Title"), text.index("print(x)"))


    def test_empty_cells_raises(self):
        p = os.path.join(self.tmp, "empty.ipynb")
        _write_notebook(p, [])
        with self.assertRaises(ExtractionError):
            extract_document_text(p)

    def test_stream_output_rendered(self):
        p = os.path.join(self.tmp, "nb_out.ipynb")
        _write_notebook(p, [
            {"cell_type": "code", "source": "print('epoch done')",
             "outputs": [{"output_type": "stream", "name": "stdout",
                          "text": ["epoch done\n", "loss=0.42\n"]}]},
        ])
        text = extract_document_text(p)
        self.assertIn("Output (cell 1)", text)
        self.assertIn("loss=0.42", text)

    def test_error_output_keeps_traceback_strips_ansi(self):
        p = os.path.join(self.tmp, "nb_err.ipynb")
        _write_notebook(p, [
            {"cell_type": "code", "source": "1/0",
             "outputs": [{"output_type": "error", "ename": "ZeroDivisionError",
                          "evalue": "division by zero",
                          "traceback": ["\x1b[31mZeroDivisionError\x1b[0m: division by zero"]}]},
        ])
        text = extract_document_text(p)
        self.assertIn("Error: ZeroDivisionError: division by zero", text)
        self.assertNotIn("\x1b", text)

    def test_image_output_replaced_with_placeholder(self):
        payload = "A" * 4096  # ~3 KB decoded
        p = os.path.join(self.tmp, "nb_img.ipynb")
        _write_notebook(p, [
            {"cell_type": "code", "source": "plot()",
             "outputs": [{"output_type": "display_data",
                          "data": {"image/png": payload}}]},
        ])
        text = extract_document_text(p)
        self.assertIn("[image/png output — 3 KB, omitted]", text)
        self.assertNotIn(payload, text)

    def test_execute_result_prefers_text_plain_over_html(self):
        p = os.path.join(self.tmp, "nb_df.ipynb")
        _write_notebook(p, [
            {"cell_type": "code", "source": "df.head()",
             "outputs": [{"output_type": "execute_result",
                          "data": {"text/html": "<table><tr><td>1</td></tr></table>",
                                   "text/plain": "   col\n0    1"}}]},
        ])
        text = extract_document_text(p)
        self.assertIn("   col", text)
        self.assertNotIn("<table>", text)

    def test_carriage_return_progress_collapsed(self):
        p = os.path.join(self.tmp, "nb_tqdm.ipynb")
        _write_notebook(p, [
            {"cell_type": "code", "source": "train()",
             "outputs": [{"output_type": "stream",
                          "text": [" 10%|█\r 50%|█████\r100%|██████████\n"]}]},
        ])
        text = extract_document_text(p)
        self.assertIn("100%|██████████", text)
        self.assertNotIn("50%", text)

    def test_widget_output_placeholder(self):
        p = os.path.join(self.tmp, "nb_widget.ipynb")
        _write_notebook(p, [
            {"cell_type": "code", "source": "slider",
             "outputs": [{"output_type": "display_data",
                          "data": {"application/vnd.jupyter.widget-view+json": {"model_id": "abc"},
                                   "text/plain": "IntSlider(value=0)"}}]},
        ])
        text = extract_document_text(p)
        self.assertIn("[interactive widget — omitted]", text)

    def test_oversized_outputs_truncated(self):
        from tools.read_extract import _MAX_OUTPUT_CHARS
        p = os.path.join(self.tmp, "nb_big.ipynb")
        _write_notebook(p, [
            {"cell_type": "markdown", "source": "# intro"},
            {"cell_type": "code", "source": "spam()",
             "outputs": [{"output_type": "stream",
                          "text": "x" * (_MAX_OUTPUT_CHARS + 5000)}]},
        ])
        text = extract_document_text(p)
        self.assertIn("output chars truncated", text)
        command = text.split("full output: ", 1)[1].splitlines()[0].removesuffix("]")
        self.assertEqual(shlex.split(command), ["jq", "-r", ".cells[1].outputs", p])
        self.assertLess(len(text), _MAX_OUTPUT_CHARS + 2000)

    def test_oversized_outputs_truncated_v3_jq_hint(self):
        from tools.read_extract import _MAX_OUTPUT_CHARS
        p = os.path.join(self.tmp, "nb_v3_big.ipynb")
        nb = {"worksheets": [{"cells": [
            {"cell_type": "markdown", "source": "# intro"},
            {"cell_type": "code", "source": "spam()",
             "outputs": [{"output_type": "stream",
                          "text": "x" * (_MAX_OUTPUT_CHARS + 5000)}]},
        ]}], "nbformat": 3}
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(nb, fh)
        text = extract_document_text(p)
        self.assertIn("output chars truncated", text)
        command = text.split("full output: ", 1)[1].splitlines()[0].removesuffix("]")
        self.assertEqual(shlex.split(command), ["jq", "-r", ".worksheets[0].cells[1].outputs", p])

    def test_legacy_v3_pyout_flat_fields(self):
        p = os.path.join(self.tmp, "nb_v3.ipynb")
        nb = {"worksheets": [{"cells": [
            {"cell_type": "code", "source": "1+1",
             "outputs": [{"output_type": "pyout", "text": ["2"]}]},
        ]}], "nbformat": 3}
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(nb, fh)
        text = extract_document_text(p)
        self.assertIn("Output (cell 1)", text)
        self.assertIn("2", text)

    def test_malformed_outputs_ignored(self):
        p = os.path.join(self.tmp, "nb_bad_out.ipynb")
        _write_notebook(p, [
            {"cell_type": "code", "source": "ok()",
             "outputs": ["not-a-dict", {"output_type": "bogus"}, None]},
            {"cell_type": "code", "source": "also_ok()", "outputs": "not-a-list"},
        ])
        text = extract_document_text(p)
        self.assertIn("ok()", text)
        self.assertIn("also_ok()", text)
        self.assertNotIn("Output (cell", text)


# ---------------------------------------------------------------------------
# Word documents (.docx) — #10737
# ---------------------------------------------------------------------------

class TestDocxExtraction(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rex_docx_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _doc(self, body):
        return (f'<?xml version="1.0"?><w:document xmlns:w="{_NS_W}">'
                f'<w:body>{body}</w:body></w:document>')

    def test_paragraphs_and_runs(self):
        p = os.path.join(self.tmp, "d.docx")
        _write_docx(p, self._doc(
            '<w:p><w:r><w:t>Hello </w:t></w:r><w:r><w:t>World</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Second</w:t></w:r></w:p>'))
        text = extract_document_text(p)
        self.assertIn("Hello World", text)
        self.assertIn("Second", text)


    def test_missing_document_xml_raises(self):
        p = os.path.join(self.tmp, "nodoc.docx")
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("other.xml", "<x/>")
        with self.assertRaises(ExtractionError):
            extract_document_text(p)


# ---------------------------------------------------------------------------
# Excel workbooks (.xlsx) — #10740
# ---------------------------------------------------------------------------

class TestXlsxExtraction(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rex_xlsx_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build(self, path, *, include_hidden=True):
        r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        hidden_sheet = (f'<sheet name="Hidden" sheetId="2" state="hidden" '
                        f'xmlns:r="{r}" r:id="rId2"/>') if include_hidden else ""
        workbook = (
            f'<workbook xmlns="{_NS_S}" xmlns:r="{r}"><sheets>'
            f'<sheet name="Data" sheetId="1" r:id="rId1"/>{hidden_sheet}'
            f'</sheets></workbook>')
        rels = (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="x"/>'
            '<Relationship Id="rId2" Target="worksheets/sheet2.xml" Type="x"/>'
            '</Relationships>')
        shared = (f'<sst xmlns="{_NS_S}"><si><t>Name</t></si><si><t>Score</t></si>'
                  f'<si><t>Alice</t></si></sst>')
        sheet1 = (
            f'<worksheet xmlns="{_NS_S}"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>95</v></c></row>'
            '</sheetData></worksheet>')
        sheet2 = (f'<worksheet xmlns="{_NS_S}"><sheetData>'
                  '<row r="1"><c r="A1" t="str"><v>SECRETDATA</v></c></row>'
                  '</sheetData></worksheet>')
        _write_xlsx(path, workbook=workbook, rels=rels, shared=shared,
                    sheets={"xl/worksheets/sheet1.xml": sheet1,
                            "xl/worksheets/sheet2.xml": sheet2})

    def test_visible_sheet_content(self):
        p = os.path.join(self.tmp, "wb.xlsx")
        self._build(p)
        text = extract_document_text(p)
        self.assertIn("Data", text)        # sheet label
        self.assertIn("Name\tScore", text)  # shared-string header row
        self.assertIn("Alice\t95", text)    # string + numeric cells


    def test_not_a_zip_raises(self):
        p = os.path.join(self.tmp, "bad.xlsx")
        with open(p, "wb") as fh:
            fh.write(b"nope")
        with self.assertRaises(ExtractionError):
            extract_document_text(p)


# ---------------------------------------------------------------------------
# read_file_tool integration
# ---------------------------------------------------------------------------

class TestReadFileToolIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rex_int_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_notebook_read_is_line_numbered(self):
        p = os.path.join(self.tmp, "nb.ipynb")
        _write_notebook(p, [
            {"cell_type": "markdown", "source": "# H"},
            {"cell_type": "code", "source": "print(1)"},
        ])
        res = json.loads(read_file_tool(p))
        self.assertTrue(res.get("extracted_document"))
        self.assertIn("1|", res["content"])  # line-number gutter
        self.assertIn("print(1)", res["content"])


    def test_corrupt_docx_surfaces_extraction_error(self):
        p = os.path.join(self.tmp, "bad.docx")
        with open(p, "wb") as fh:
            fh.write(b"not a zip")
        res = json.loads(read_file_tool(p))
        # Should NOT crash; the binary guard fires but surfaces the
        # specific extraction failure instead of the generic message.
        self.assertIn("error", res)
        self.assertIn("extraction failed", res["error"].lower())
        self.assertIn("docx", res["error"].lower())

    def test_oversized_anydoc_read_surfaces_size_error(self):
        import tools.read_extract as rex

        saved_cap = rex.MAX_ANYDOC_BYTES
        saved_module = rex._anydoc_module

        class _FakeAnydoc:
            def to_markdown(self, path):  # pragma: no cover - must not be called
                raise AssertionError("conversion should be rejected before call")

        rex._anydoc_module = _FakeAnydoc()
        rex.MAX_ANYDOC_BYTES = 10
        try:
            p = os.path.join(self.tmp, "big.odt")
            with open(p, "wb") as fh:
                fh.write(b"x" * 11)
            res = json.loads(read_file_tool(p))
            self.assertIn("error", res)
            self.assertIn("too large", res["error"].lower())
            # The size hint reaches the agent instead of a generic binary error.
            self.assertNotIn("cannot read binary file", res["error"].lower())
        finally:
            rex.MAX_ANYDOC_BYTES = saved_cap
            rex._anydoc_module = saved_module

    def test_unavailable_converter_falls_back_to_raw_read(self):
        import time

        import tools.read_extract as rex

        saved_module = rex._anydoc_module
        saved_failed_at = rex._anydoc_failed_at
        # Simulate "converter unavailable and in cooldown": _anydoc() returns
        # None, the .rtf is not treated as extractable, and read_file keeps
        # its historical raw-read fallthrough (no extraction error surfaced).
        rex._anydoc_module = None
        rex._anydoc_failed_at = time.monotonic()
        try:
            p = os.path.join(self.tmp, "doc.rtf")
            with open(p, "wb") as fh:
                fh.write(b"{\\rtf1 hello}")
            res = json.loads(read_file_tool(p))
            self.assertNotIn("error", res)
            self.assertIn("hello", res.get("content", ""))
        finally:
            rex._anydoc_module = saved_module
            rex._anydoc_failed_at = saved_failed_at

    def test_docx_read_extracts(self):
        p = os.path.join(self.tmp, "d.docx")
        _write_docx(p, (f'<?xml version="1.0"?><w:document xmlns:w="{_NS_W}">'
                        '<w:body><w:p><w:r><w:t>Report body</w:t></w:r></w:p>'
                        '</w:body></w:document>'))
        res = json.loads(read_file_tool(p))
        self.assertTrue(res.get("extracted_document"))
        self.assertIn("Report body", res["content"])

    def test_backend_only_anydoc_path_uses_transferred_bytes(self):
        from tools import file_tools, read_extract
        from tools.file_operations import ReadResult

        payload = br"{\rtf1\ansi Remote body\par}"

        class FakeAnydoc:
            def to_markdown_bytes(self, data):
                self.seen = data
                return "Remote body\n"

        class FakeFileOps:
            def read_file_bytes(self, path, max_bytes=None):
                self.path = path
                return ReadResult(
                    base64_content=base64.b64encode(payload).decode("ascii"),
                    file_size=len(payload),
                    is_binary=True,
                )

            @staticmethod
            def _add_line_numbers(content, start_line=1):
                return "\n".join(
                    f"{number}|{line}"
                    for number, line in enumerate(content.split("\n"), start_line)
                )

        fake_anydoc = FakeAnydoc()
        fake_ops = FakeFileOps()
        saved_module = read_extract._anydoc_module
        read_extract._anydoc_module = fake_anydoc
        try:
            with mock.patch.object(file_tools, "_get_file_ops", return_value=fake_ops), \
                    mock.patch.object(
                        file_tools,
                        "_resolve_path_for_task",
                        return_value=PurePosixPath("/workspace/remote.rtf"),
                    ), mock.patch("os.path.getsize", side_effect=AssertionError("host read")):
                res = json.loads(read_file_tool("/workspace/remote.rtf", task_id="remote"))
        finally:
            read_extract._anydoc_module = saved_module

        self.assertTrue(res.get("extracted_document"))
        self.assertIn("Remote body", res["content"])
        self.assertEqual(fake_anydoc.seen, payload)
        self.assertEqual(fake_ops.path, "/workspace/remote.rtf")


# ---------------------------------------------------------------------------
# Scanned-PDF coverage warning
# ---------------------------------------------------------------------------

class TestPdfCoverageNote(unittest.TestCase):
    """The coverage footer flags PDFs whose pages yielded no text."""

    def _note_with_counts(self, counts):
        """Drive _pdf_coverage_note with synthetic per-page texts whose
        stripped lengths equal ``counts``."""
        from tools import read_extract
        texts = None if counts is None else ["x" * n for n in counts]
        with mock.patch.object(read_extract, "_pdf_page_texts",
                               return_value=texts):
            return read_extract._pdf_coverage_note("/x/doc.pdf")

    def test_mostly_scanned_pdf_warns_with_page_ranges(self):
        # 3 text pages then 6 empty ones (scanned) — well past the ratio.
        note = self._note_with_counts([900, 800, 700, 0, 0, 3, 0, 0, 0])
        self.assertIn("EXTRACTION COVERAGE WARNING", note)
        self.assertIn("6 of 9 pages", note)
        self.assertIn("pages 4-9", note)        # contiguous empty gap
        self.assertIn("(6 pages)", note)        # gap size stated

    def test_gap_labels_carry_preceding_section_text(self):
        """Each gap is labeled with the last text page before it (usually
        a section divider), so the agent can pick which gaps to read."""
        from tools import read_extract
        texts = (
            ["Section One: Bylaws of the Corporation"] + [""] * 5
            + ["Section Two: Budget details here"] + [""] * 4
        )
        with mock.patch.object(read_extract, "_pdf_page_texts",
                               return_value=texts):
            note = read_extract._pdf_coverage_note("/x/doc.pdf")
        self.assertIn(
            'pages 2-6 (5 pages) — after "Section One: Bylaws of the Corporation" (p1)',
            note,
        )
        self.assertIn(
            'pages 8-11 (4 pages) — after "Section Two: Budget details here" (p7)',
            note,
        )

    def test_gap_map_caps_pathological_alternation(self):
        """Hundreds of alternating text/scan pages must not balloon the
        warning — gaps beyond the cap collapse to one summary line."""
        from tools import read_extract
        texts = []
        for i in range(60):  # 60 gaps of 1 page each
            texts.extend([f"Divider page number {i} with enough text", ""])
        with mock.patch.object(read_extract, "_pdf_page_texts",
                               return_value=texts):
            note = read_extract._pdf_coverage_note("/x/doc.pdf")
        gap_lines = [ln for ln in note.splitlines() if ln.startswith("  ")]
        self.assertEqual(
            len(gap_lines), read_extract.PDF_GAP_MAP_MAX_ENTRIES + 1
        )
        self.assertIn("more gaps", gap_lines[-1])
        self.assertIn("(40 pages)", gap_lines[-1])

    def test_full_text_pdf_is_silent(self):
        self.assertEqual(self._note_with_counts([500] * 20), "")

    def test_one_blank_page_is_tolerated(self):
        # A single separator/blank page in a text PDF should not warn.
        self.assertEqual(self._note_with_counts([500, 0, 500, 500]), "")

    def test_small_share_below_ratio_and_absolute_is_silent(self):
        # 3 empty of 40 (7.5% < 20%, and < absolute threshold of 10).
        counts = [400] * 37 + [0, 0, 0]
        self.assertEqual(self._note_with_counts(counts), "")

    def test_large_absolute_count_warns_even_below_ratio(self):
        # 12 empty of 100 (12% < 20% ratio) still warns: 12 lost pages
        # is real data loss regardless of document size.
        counts = [400] * 88 + [0] * 12
        note = self._note_with_counts(counts)
        self.assertIn("12 of 100 pages", note)

    def test_undeterminable_counts_are_silent(self):
        self.assertEqual(self._note_with_counts(None), "")
        self.assertEqual(self._note_with_counts([0]), "")  # single page

    def test_page_texts_missing_pdftotext(self):
        from tools import read_extract
        with mock.patch.object(read_extract.shutil, "which", return_value=None):
            self.assertIsNone(read_extract._pdf_page_texts("/x/doc.pdf"))

    def test_page_texts_parses_formfeeds(self):
        from tools import read_extract
        fake = mock.Mock(returncode=0, stdout=b"alpha beta\fgamma\f\f")
        with mock.patch.object(read_extract.shutil, "which",
                               return_value="/usr/bin/pdftotext"), \
             mock.patch.object(read_extract.subprocess, "run",
                               return_value=fake):
            pages = read_extract._pdf_page_texts("/x/doc.pdf")
        # Trailing empty segment after the final \f is dropped; the real
        # empty page between the two \f markers is preserved.
        self.assertEqual(pages, ["alpha beta", "gamma", ""])

    def test_extract_anydoc_prepends_note_for_pdf(self):
        """The warning leads the extracted text for .pdf inputs (a trailing
        footer would land on a page the model may never fetch)."""
        from tools import read_extract
        fake_mod = mock.Mock()
        fake_mod.to_markdown.return_value = "# Title\n\nBody"
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as fh:
            fh.write(b"%PDF-1.4 fake")
            p = fh.name
        try:
            with mock.patch.object(read_extract, "_anydoc",
                                   return_value=fake_mod), \
                 mock.patch.object(read_extract, "_pdf_coverage_note",
                                   return_value="[EXTRACTION COVERAGE WARNING: test]\n"):
                text = read_extract._extract_anydoc(p)
        finally:
            os.unlink(p)
        self.assertTrue(text.startswith("[EXTRACTION COVERAGE WARNING"))
        self.assertIn("# Title", text)

    def test_extract_anydoc_no_note_for_non_pdf(self):
        from tools import read_extract
        fake_mod = mock.Mock()
        fake_mod.to_markdown.return_value = "converted"
        with tempfile.NamedTemporaryFile(suffix=".rtf", delete=False) as fh:
            fh.write(b"{\\rtf1 fake}")
            p = fh.name
        try:
            with mock.patch.object(read_extract, "_anydoc",
                                   return_value=fake_mod), \
                 mock.patch.object(read_extract, "_pdf_coverage_note") as note:
                text = read_extract._extract_anydoc(p)
        finally:
            os.unlink(p)
        note.assert_not_called()
        self.assertEqual(text, "converted\n")

    def test_bytes_path_prepends_note_with_display_path(self):
        """Backend-transferred PDF bytes get the same warning, and the
        recovery command names the backend-visible path, not the host
        temp file the scan ran against."""
        from tools import read_extract
        fake_mod = mock.Mock()
        fake_mod.to_markdown_bytes.return_value = "# Title\n\nBody"
        seen = {}

        def fake_note(path, display_path=None):
            seen["scan_path"] = path
            seen["display_path"] = display_path
            return f"[EXTRACTION COVERAGE WARNING: test '{display_path}']\n"

        with mock.patch.object(read_extract, "_anydoc",
                               return_value=fake_mod), \
             mock.patch.object(read_extract, "_pdf_coverage_note",
                               side_effect=fake_note):
            text = read_extract._extract_anydoc_bytes(
                b"%PDF-1.4 fake", "/workspace/remote.pdf"
            )
        self.assertTrue(text.startswith("[EXTRACTION COVERAGE WARNING"))
        self.assertIn("/workspace/remote.pdf", text)
        self.assertEqual(seen["display_path"], "/workspace/remote.pdf")
        # The scanned file is a host temp materialization, already removed.
        self.assertNotEqual(seen["scan_path"], "/workspace/remote.pdf")
        self.assertFalse(os.path.exists(seen["scan_path"]))

    def test_bytes_path_no_note_for_non_pdf(self):
        from tools import read_extract
        fake_mod = mock.Mock()
        fake_mod.to_markdown_bytes.return_value = "converted"
        with mock.patch.object(read_extract, "_anydoc",
                               return_value=fake_mod), \
             mock.patch.object(read_extract,
                               "_pdf_coverage_note_from_bytes") as note:
            text = read_extract._extract_anydoc_bytes(
                b"{\\rtf1 fake}", "/workspace/remote.rtf"
            )
        note.assert_not_called()
        self.assertEqual(text, "converted\n")


if __name__ == "__main__":
    unittest.main()


class TestSqliteExtraction(unittest.TestCase):
    def test_sqlite_reads_as_schema_overview_and_non_sqlite_db_is_refused(self):
        import sqlite3

        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "shop.db")
            con = sqlite3.connect(db)
            con.executescript(
                "CREATE TABLE users(id INTEGER PRIMARY KEY, name TEXT, blob BLOB);"
                "CREATE INDEX ix_name ON users(name);"
                "INSERT INTO users VALUES(1,'ann|pipe',x'0011'),(2,'bob',NULL);")
            con.commit()
            con.close()

            result = json.loads(read_file_tool(db))
            content = result["content"]
            self.assertTrue(result.get("extracted_document"))
            self.assertIn("## users  (2 rows)", content)
            self.assertIn("CREATE TABLE users", content)
            self.assertIn("<blob 2 bytes>", content)  # blobs never enter context raw
            self.assertIn("ann\\|pipe", content)  # table cell escaping keeps the markdown table intact
            self.assertIn("index ix_name", content)

            fake = os.path.join(d, "notdb.db")
            with open(fake, "wb") as fh:
                fh.write(b"hello, not a database")
            refused = json.loads(read_file_tool(fake))
            self.assertIn("not a SQLite database", refused["error"])

    @pytest.mark.platforms("posix")
    def test_full_read_of_an_open_database_keeps_this_process_locks(self):
        # Closing any descriptor of a file drops every POSIX lock this process holds on it (#162877).
        import sqlite3
        import subprocess
        import sys

        probe = ("import errno, fcntl, os, sys\n"
                 "fd = os.open(sys.argv[1], os.O_RDWR)\n"
                 "try:\n"
                 "    fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                 "except OSError as e:\n"
                 "    if e.errno not in (errno.EACCES, errno.EAGAIN):\n"
                 "        raise\n"
                 "    print('held')\n"
                 "else:\n"
                 "    print('free')\n")
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "store.db")
            con = sqlite3.connect(db, isolation_level=None)
            try:
                con.execute("PRAGMA journal_mode=WAL")
                con.execute("CREATE TABLE t(x)")
                con.execute("INSERT INTO t VALUES(1)")
                con.execute("BEGIN")
                con.execute("SELECT count(*) FROM t").fetchone()

                def lock_state():
                    return subprocess.run([sys.executable, "-c", probe, db], capture_output=True,
                                          text=True, timeout=30, check=True).stdout.strip()

                self.assertEqual(lock_state(), "held")
                result = json.loads(read_file_tool(db, task_id="sqlite-lock"))
                self.assertTrue(result.get("extracted_document"))
                self.assertFalse(result["truncated"])
                self.assertEqual(lock_state(), "held")
            finally:
                con.close()


# ---------------------------------------------------------------------------
# Hostile package parts: entity declarations are refused, never expanded.
# ---------------------------------------------------------------------------

_ENTITY_DOCX = (
    '<?xml version="1.0"?><!DOCTYPE w:document [<!ENTITY x "INJECTED">]>'
    f'<w:document xmlns:w="{_NS_W}"><w:body><w:p><w:r><w:t>&x;</w:t></w:r></w:p></w:body></w:document>'
)


def test_docx_entity_declaration_is_refused_not_expanded(tmp_path):
    path = tmp_path / "hostile.docx"
    _write_docx(path, _ENTITY_DOCX)
    with pytest.raises(ExtractionError, match=r"Refused XML \(entity declarations\) in word/document.xml"):
        extract_document_text(str(path))


def test_xlsx_sheet_with_entity_declaration_is_skipped(tmp_path):
    path = tmp_path / "hostile.xlsx"
    rels_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    _write_xlsx(
        path,
        workbook=f'<workbook xmlns="{_NS_S}" xmlns:r="{r_ns}"><sheets>'
                 '<sheet name="Evil" r:id="rId1"/></sheets></workbook>',
        rels=f'<Relationships xmlns="{rels_ns}"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        shared=None,
        sheets={"xl/worksheets/sheet1.xml":
                '<!DOCTYPE worksheet [<!ENTITY x "INJECTED">]>'
                f'<worksheet xmlns="{_NS_S}"><sheetData><row><c t="inlineStr"><is><t>&x;</t></is></c></row>'
                '</sheetData></worksheet>'},
    )
    with pytest.raises(ExtractionError, match="XLSX has no visible sheets with content") as excinfo:
        extract_document_text(str(path))
    assert "INJECTED" not in str(excinfo.value)
