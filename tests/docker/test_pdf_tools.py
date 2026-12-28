"""The image ships poppler, so the PDF paths that shell out to it work as the runtime user.

``read_file``'s scanned-page coverage check silently skips without ``pdftotext``, and the
``pdftoppm`` it tells the agent to run next, like the ``pdf.attach`` RPC, fails without it.
The runtime user cannot ``apt-get`` either one later.
"""
from __future__ import annotations

import subprocess

import pytest

_PROBE = """
import subprocess, sys, tempfile
from pathlib import Path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas
from tools.builtin.files.extract import _pdf_page_texts

font, text = sys.argv[1:]
if font != 'Helvetica':
    pdfmetrics.registerFont(UnicodeCIDFont(font))
work = Path(tempfile.mkdtemp())
pdf = work / 'probe.pdf'
c = canvas.Canvas(str(pdf))
c.setFont(font, 40)
c.drawString(72, 720, text)
c.save()

texts = _pdf_page_texts(str(pdf))
assert texts is not None, 'pdftotext missing or it found no text'
assert [t.strip() for t in texts] == [text], texts

def ink(path):
    subprocess.run(['pdftoppm', '-gray', '-r', '50', str(path), str(work / path.stem)], check=True)
    pixels = (work / (path.stem + '-1.pgm')).read_bytes().split(b'255\\n', 1)[1]
    return sum(p < 128 for p in pixels)

# A missing font draws at most an outline box per character; real glyphs carry far more ink.
assert ink(pdf) > 40 * len(text), ink(pdf)
"""


@pytest.mark.parametrize(("font", "text"), [
    ("Helvetica", "Hermes"),
    # Named, not embedded: needs poppler-data to decode and a CJK font to draw.
    ("STSong-Light", "\u4e2d\u6587\u53d1\u7968"),
])
def test_runtime_user_extracts_and_renders_pdf_pages(built_image: str, font: str, text: str) -> None:
    result = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--user", "hermes",
         "--entrypoint", "/opt/hermes/.venv/bin/python", built_image, "-c", _PROBE, font, text],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
