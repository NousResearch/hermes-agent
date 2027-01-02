#!/usr/bin/env python3
"""Extract fast text from local PDFs using liteparse.

liteparse is the light OCR path (native wheel, built-in Tesseract, CPU) and
a Markdown fallback when pymupdf's tables or reading order come out scrambled.
pymupdf stays the default for text PDFs; marker-pdf handles equations and
scans liteparse misreads.

Install into a side environment (never Hermes's own interpreter):
    LP="$(hermes pm environment pdf-liteparse --requirement 'liteparse==2.21.0')"
    "$LP" extract_liteparse.py document.pdf

Usage:
    "$LP" extract_liteparse.py document.pdf
    "$LP" extract_liteparse.py document.pdf --pages 1-3
    "$LP" extract_liteparse.py document.pdf --max-pages 5
    "$LP" extract_liteparse.py document.pdf --ocr       # enable OCR (slower)
    "$LP" extract_liteparse.py document.pdf --ocr --ocr-backend ocria-nano
                                       # opt-in model, see references/ocr-extraction.md

The OCR backend is always passed explicitly: once `lit models pull ocria-nano`
has run, liteparse's own default silently switches to that separately
licensed model, so the helper stays on Tesseract unless asked.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def positive_int(value: str) -> int:
    """Return a positive integer for argparse options."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast PDF text extraction with optional liteparse."
    )
    parser.add_argument("pdf", type=Path, help="Local PDF to extract")
    parser.add_argument(
        "--pages",
        help=(
            "liteparse target pages, e.g. '1', '1-3', or '1,3'. "
            "Uses liteparse's 1-based page selector."
        ),
    )
    parser.add_argument(
        "--max-pages",
        type=positive_int,
        help="Stop after this many pages, useful for quick reading-order checks.",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable liteparse OCR. Default is disabled so text PDFs stay fast.",
    )
    parser.add_argument(
        "--ocr-backend",
        choices=("tesseract", "ocria-nano"),
        default="tesseract",
        help=(
            "OCR engine for --ocr. ocria-nano needs `lit models pull ocria-nano` "
            "and is licensed separately (see references/ocr-extraction.md)."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show liteparse timing output on stderr.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.pdf.exists():
        print(f"Missing PDF: {args.pdf}", file=sys.stderr)
        return 2

    try:
        from liteparse import LiteParse
        from liteparse.types import ParseError
    except ImportError:
        print(
            "liteparse is not installed in this interpreter. Run the helper with: "
            "LP=\"$(hermes pm environment pdf-liteparse --requirement 'liteparse==2.21.0')\" "
            "&& \"$LP\" extract_liteparse.py ...",
            file=sys.stderr,
        )
        return 1

    try:
        parser = LiteParse(
            ocr_enabled=args.ocr,
            ocr_backend=args.ocr_backend,
            target_pages=args.pages,
            max_pages=args.max_pages,
            output_format="markdown",
            quiet=not args.verbose,
        )
        result = parser.parse(args.pdf)
    except (ParseError, ValueError, OSError) as exc:
        print(f"liteparse failed: {exc}", file=sys.stderr)
        return 1

    hint = "" if args.ocr else " (image-only pages? rerun with --ocr)"
    # Ask each page: in the joined Markdown, empty pages still leave fences and separators.
    empty = [str(page.page_num) for page in result.pages if not page.text.strip()]
    if len(empty) == len(result.pages):
        print(f"liteparse returned no text{hint}", file=sys.stderr)
        return 1

    print(result.text)
    if empty:
        print(f"No text on page(s) {', '.join(empty)}{hint}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
