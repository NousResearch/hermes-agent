#!/usr/bin/env python3
# MIT License. Shared helpers for the docx skill scripts.
"""Shared helpers: package size check, paragraph iteration and run-preserving
text replacement."""
from __future__ import annotations

import copy
import zipfile
import zlib

# A .docx is a ZIP archive and repetitive XML packs about 1000:1, so the size of
# the file says little about what it unpacks to. Same limit as Hermes' read_file.
MAX_PART_BYTES = 256 * 1024 * 1024
PIECE_BYTES = 1024 * 1024


def check_package(path: str) -> None:
    """Raise ValueError when a part of the package at `path` unpacks past
    MAX_PART_BYTES. Call it before anything reads a part whole.

    Anything that is not a ZIP file is left to the caller's own open error.
    """
    try:
        zf = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile):
        return
    with zf:
        for info in zf.infolist():
            _check_part(zf, info)


def _check_part(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> None:
    # Only these two methods can be unpacked a bounded piece at a time.
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"{info.filename} is packed with a method other "
                         "than stored or deflate")
    if info.file_size > MAX_PART_BYTES:
        raise ValueError(f"{info.filename} unpacks to {info.file_size:,} bytes "
                         f"(limit is {MAX_PART_BYTES:,} per part)")
    # The declared size can be too small, and ZipFile.read(), which python-docx
    # uses, unpacks the whole part before cutting it to that size. zipfile also
    # stops at the declared size, so ask for one byte more to see the overrun.
    probe = copy.copy(info)
    probe.file_size += 1
    # No checksum here: that is left to the real read.
    probe.CRC = None  # ty: ignore[invalid-assignment]
    left = probe.file_size
    try:
        with zf.open(probe) as part:
            while piece := part.read(PIECE_BYTES):
                left -= len(piece)
    except EOFError:
        # Packed size past the end of the file. ZipFile.read() takes all there is
        # in one go and does not notice, so this cannot be left to the real read.
        raise ValueError(f"{info.filename} is shorter than the package "
                         "declares") from None
    except (RuntimeError, zipfile.BadZipFile, zlib.error, UnicodeDecodeError):
        return  # unreadable: the real read fails at the same place, if it is read
    if left <= 0:
        raise ValueError(f"{info.filename} unpacks to more than the "
                         f"{info.file_size:,} bytes it declares")


def iter_all_paragraphs(doc, include_headers_footers: bool = True):
    """Yield every paragraph in body, tables (recursively), headers, footers."""
    yield from _iter_container(doc)
    if include_headers_footers:
        for section in doc.sections:
            for part in (
                section.header, section.footer,
                section.first_page_header, section.first_page_footer,
                section.even_page_header, section.even_page_footer,
            ):
                if part is not None:
                    yield from _iter_container(part)


def _iter_container(container):
    yield from container.paragraphs
    for table in container.tables:
        yield from _iter_table(table)


def _iter_table(table):
    for row in table.rows:
        for cell in row.cells:
            yield from cell.paragraphs
            for nested in cell.tables:
                yield from _iter_table(nested)


def iter_part_roots(doc):
    """Yield the XML root of the body plus every header/footer part."""
    yield doc.element.body
    seen = set()
    for section in doc.sections:
        for part in (
            section.header, section.footer,
            section.first_page_header, section.first_page_footer,
            section.even_page_header, section.even_page_footer,
        ):
            if part is not None and id(part._element) not in seen:
                seen.add(id(part._element))
                yield part._element


def replace_in_paragraph(para, old: str, new: str) -> int:
    """Replace `old` with `new` in a paragraph, preserving run formatting.

    Strategy: first replace occurrences fully contained in a single run
    (formatting fully preserved). If the needle spans multiple runs, the
    matched runs are collapsed: the replacement inherits the formatting of
    the run where the match starts. Returns number of replacements made.
    """
    if not old or old not in para.text:
        return 0
    count = 0
    # Pass 1: within-run replacements.
    for run in para.runs:
        if old in run.text:
            count += run.text.count(old)
            run.text = run.text.replace(old, new)
    # Pass 2: cross-run occurrences.
    while old in para.text:
        runs = para.runs
        # Map paragraph text offsets to (run_index, offset_in_run).
        full = "".join(r.text for r in runs)
        start = full.find(old)
        if start < 0:
            break
        end = start + len(old)
        pos = 0
        spans = []  # (run_idx, cut_start, cut_end) portions inside the match
        for i, r in enumerate(runs):
            r_start, r_end = pos, pos + len(r.text)
            if r_end > start and r_start < end:
                spans.append((i, max(start, r_start) - r_start,
                              min(end, r_end) - r_start))
            pos = r_end
        first = True
        for i, cs, ce in spans:
            t = runs[i].text
            if first:
                runs[i].text = t[:cs] + new + t[ce:]
                first = False
            else:
                runs[i].text = t[:cs] + t[ce:]
        count += 1
    return count
