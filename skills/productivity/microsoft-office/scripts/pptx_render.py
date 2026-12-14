#!/usr/bin/env python3
"""Render every slide of a .pptx to per-slide PNG images, with a review.

Pipeline: LibreOffice (soffice --headless --convert-to pdf) turns the deck
into a PDF, then poppler (pdftoppm, or pdftocairo as an alternate) splits
the PDF into one PNG per slide.

Output is JSON. When both tools are present:
  {"rendered": true, "files": ["render/slide-1.png", ...], "review": {...}}
When either tool is missing the script still exits 0 and reports:
  {"rendered": false, "missing": ["soffice"], "guidance": "...", "review": {...}}
so callers can degrade gracefully (fall back to pptx_read.py --outline).

The review lists every slide (number, 0-based slide_index for pptx_edit.py,
slide_id, title, png) with a status and any likely text overflow, named by
shape. Review status: "unchecked" when nothing was rendered,
"needs_attention" when a slide has a flag, otherwise
"rendered_needs_visual_review" (look at the PNGs; this is not a pixel check).
--contact-sheet PATH also writes one PNG grid of all slides with those
labels; unrendered slides appear as grey "unchecked" tiles.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

from pptx_review import contact_sheet, review


def find_tools():
    """Return (soffice, splitter, missing) using shutil.which."""
    soffice = shutil.which("soffice")
    splitter = shutil.which("pdftoppm") or shutil.which("pdftocairo")
    missing = []
    if not soffice:
        missing.append("soffice")
    if not splitter:
        missing.append("pdftoppm (or pdftocairo)")
    return soffice, splitter, missing


def render(pptx_path, out_dir, prefix, dpi):
    soffice, splitter, missing = find_tools()
    if missing:
        return {
            "rendered": False, "missing": missing,
            "guidance": "Install LibreOffice (soffice) and poppler-utils "
                        "(pdftoppm/pdftocairo) to render slides. Without "
                        "them, verify decks with pptx_read.py --outline "
                        "instead.",
        }

    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf",
             "--outdir", tmp, pptx_path],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=300, check=False)
        pdfs = glob.glob(os.path.join(tmp, "*.pdf"))
        if proc.returncode != 0 or not pdfs:
            raise SystemExit(f"soffice PDF conversion failed: {proc.stderr}")
        pdf = pdfs[0]
        out_prefix = os.path.join(out_dir, prefix)
        proc = subprocess.run(
            [splitter, "-png", "-r", str(dpi), pdf, out_prefix],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=300, check=False)
        if proc.returncode != 0:
            raise SystemExit(f"{os.path.basename(splitter)} failed: "
                             f"{proc.stderr}")

    files = sorted(glob.glob(out_prefix + "*.png"))
    return {"rendered": True, "files": files}


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Render each slide of a .pptx to a PNG via "
                    "soffice + pdftoppm/pdftocairo.",
        epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pptx", help="path to the .pptx file")
    parser.add_argument("--outdir", default="render",
                        help="directory for PNGs (default: ./render)")
    parser.add_argument("--prefix", default="slide",
                        help="PNG filename prefix (default: slide)")
    parser.add_argument("--dpi", type=int, default=100,
                        help="render resolution (default: 100)")
    parser.add_argument("--contact-sheet", metavar="PNG",
                        help="also write a labelled grid of every slide")
    args = parser.parse_args(argv)

    result = render(args.pptx, args.outdir, args.prefix, args.dpi)
    result["review"] = review(args.pptx, result.get("files", []))
    if args.contact_sheet:
        result["contact_sheet"] = contact_sheet(result["review"]["slides"],
                                                args.contact_sheet)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
