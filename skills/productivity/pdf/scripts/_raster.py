"""Shared page rasterizer with a fallback chain: pdfc -> pypdfium2 -> pdftoppm.

Returns PIL Images so callers can annotate/save. Not a CLI.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


def _pdfc_binary() -> str | None:
    import _pdfc
    return _pdfc.find_binary()


def available_backends() -> list[str]:
    """Names of usable rasterizer backends, in preference order."""
    backends = []
    if _pdfc_binary():
        backends.append("pdfc")
    try:
        import pypdfium2
        backends.append("pypdfium2")
    except ImportError:
        pass
    if shutil.which("pdftoppm"):
        backends.append("pdftoppm")
    return backends


def missing_hints() -> list[str]:
    """Install hints for when no backend is available."""
    return [
        "hermes-pdfc: build skills/productivity/pdf/native with `cargo build --release`",
        "pypdfium2: rerun with the documents interpreter $PY from the pdf skill's Prerequisites setup block",
        "poppler-utils (provides pdftoppm), e.g. apt-get install poppler-utils",
    ]


def rasterize_page(pdf_path: str, page: int, dpi: int = 150, password: str | None = None):
    """Render one 1-based page to a PIL Image, or None if no backend works.

    Raises ValueError for an out-of-range page when a backend is present.
    """
    for backend in available_backends():
        if backend == "pdfc":
            img = _via_pdfc(pdf_path, page, dpi, password)
            if img is not None:
                return img
        if backend == "pypdfium2":
            return _via_pdfium(pdf_path, page, dpi, password)
        if backend == "pdftoppm":
            img = _via_pdftoppm(pdf_path, page, dpi, password)
            if img is not None:
                return img
    return None


def _via_pdfc(pdf_path: str, page: int, dpi: int, password: str | None):
    from PIL import Image
    binary = _pdfc_binary()
    if not binary:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            binary, "render", pdf_path,
            "--pages", str(page),
            "--dpi", str(dpi),
            "--out-dir", tmp,
            "--prefix", "page",
        ]
        if password:
            cmd += ["--password", password]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
        if proc.returncode == 4:
            raise ValueError(proc.stderr.strip() or f"page {page} out of range")
        if proc.returncode != 0:
            return None
        produced = sorted(Path(tmp).glob("page*.png"))
        if not produced:
            return None
        with Image.open(produced[0]) as img:
            return img.convert("RGB")


def _via_pdfium(pdf_path: str, page: int, dpi: int, password: str | None):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf_path, password=password)
    try:
        if not 1 <= page <= len(doc):
            raise ValueError(f"page {page} out of range 1-{len(doc)}")
        bitmap = doc[page - 1].render(scale=dpi / 72.0)
        return bitmap.to_pil().convert("RGB")
    finally:
        doc.close()


def _via_pdftoppm(pdf_path: str, page: int, dpi: int, password: str | None):
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        prefix = str(Path(tmp) / "page")
        cmd = ["pdftoppm", "-png", "-r", str(dpi), "-f", str(page), "-l", str(page)]
        if password:
            cmd += ["-upw", password]
        cmd += [pdf_path, prefix]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
        if proc.returncode != 0:
            raise ValueError(f"pdftoppm failed: {proc.stderr.strip()}")
        produced = sorted(Path(tmp).glob("page*.png"))
        if not produced:
            raise ValueError(f"page {page} out of range (pdftoppm produced no image)")
        with Image.open(produced[0]) as img:
            return img.convert("RGB")
