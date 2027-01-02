"""Invariants for the pdf skill's LiteParse helper (scripts/extract_liteparse.py)."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PDF_SKILL = REPO_ROOT / "skills" / "productivity" / "pdf"
SCRIPT = PDF_SKILL / "scripts" / "extract_liteparse.py"
REFERENCE = PDF_SKILL / "references" / "ocr-extraction.md"


def test_missing_liteparse_exits_1_with_install_line(tmp_path):
    """Without liteparse importable, the helper names the side-env install, never a traceback."""
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    # A stub module that raises on import shadows any real install for this run.
    (tmp_path / "liteparse.py").write_text("raise ImportError('liteparse absent')\n", encoding="utf-8")
    code = (
        f"import sys, runpy; sys.path.insert(0, {str(tmp_path)!r}); "
        f"sys.argv = ['extract_liteparse.py', {str(pdf)!r}]; "
        f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        check=False, capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    assert proc.returncode == 1, proc.stderr
    assert "hermes pm environment pdf-liteparse" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_script_and_reference_pin_the_same_liteparse_version():
    """The helper's install hint and the reference's install block must not drift apart."""
    pin = re.compile(r"liteparse==(\d+\.\d+\.\d+)")
    script_pins = set(pin.findall(SCRIPT.read_text(encoding="utf-8-sig")))
    ref_pins = set(pin.findall(REFERENCE.read_text(encoding="utf-8-sig")))
    assert len(script_pins) == 1 and script_pins == ref_pins, (script_pins, ref_pins)


def test_ocr_backend_is_explicit_so_pulled_models_never_switch_it(tmp_path):
    """liteparse defaults to OCRia-nano once its (separately licensed) models are pulled;
    the helper must pass Tesseract unless --ocr-backend asks otherwise."""
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    (tmp_path / "liteparse").mkdir()
    (tmp_path / "liteparse" / "__init__.py").write_text(
        "import sys\n"
        "class LiteParse:\n"
        "    def __init__(self, **kw): self.kw = kw\n"
        "    def parse(self, path):\n"
        "        print('BACKEND=' + str(self.kw.get('ocr_backend')), file=sys.stderr)\n"
        "        page = type('P', (), {'page_num': 1, 'text': 'ok'})()\n"
        "        return type('R', (), {'text': 'ok', 'pages': [page]})()\n",
        encoding="utf-8",
    )
    (tmp_path / "liteparse" / "types.py").write_text("class ParseError(Exception): pass\n", encoding="utf-8")
    seen = []
    for extra in ([], ["--ocr-backend", "ocria-nano"]):
        code = (
            f"import sys, runpy; sys.path.insert(0, {str(tmp_path)!r}); "
            f"sys.argv = ['extract_liteparse.py', {str(pdf)!r}, '--ocr', *{extra!r}]; "
            f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            check=False, capture_output=True, text=True, encoding="utf-8", timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        seen.append(proc.stderr.strip().splitlines()[-1])
    assert seen == ["BACKEND=tesseract", "BACKEND=ocria-nano"]


@pytest.mark.parametrize("pages,code,stderr", [
    (["", "", ""], 1, "liteparse returned no text (image-only pages? rerun with --ocr)"),
    (["cover", "", "", "end"], 0, "No text on page(s) 2, 3 (image-only pages? rerun with --ocr)"),
    (["cover", "end"], 0, ""),
])
def test_scanned_pages_are_named_instead_of_passing_as_text(tmp_path, pages, code, stderr):
    """LiteParse joins pages with separators, so the joined Markdown of a blank scan is never empty."""
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    (tmp_path / "liteparse").mkdir()
    (tmp_path / "liteparse" / "__init__.py").write_text(
        "from types import SimpleNamespace as N\n"
        f"PAGES = {pages!r}\n"
        "class LiteParse:\n"
        "    def __init__(self, **kw): pass\n"
        "    def parse(self, path):\n"
        "        return N(text='\\n-----\\n'.join(t or '```text\\n\\n```' for t in PAGES),\n"
        "                 pages=[N(page_num=i, text=t) for i, t in enumerate(PAGES, 1)])\n",
        encoding="utf-8",
    )
    (tmp_path / "liteparse" / "types.py").write_text("class ParseError(Exception): pass\n", encoding="utf-8")
    run = (f"import sys, runpy; sys.path.insert(0, {str(tmp_path)!r}); "
           f"sys.argv = ['extract_liteparse.py', {str(pdf)!r}]; runpy.run_path({str(SCRIPT)!r}, run_name='__main__')")
    proc = subprocess.run([sys.executable, "-I", "-c", run], check=False, capture_output=True, text=True,
                          encoding="utf-8", timeout=60)
    assert (proc.returncode, proc.stderr.strip()) == (code, stderr)
