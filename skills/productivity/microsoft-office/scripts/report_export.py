#!/usr/bin/env python3
# MIT License. Part of the Hermes microsoft-office skill.
"""Export one cited Markdown report to Markdown, Word and PDF together.

Usage:
  report_export.py report.md --out-dir out/ [--formats md,docx,pdf] [--require-all]
  report_export.py --preflight [--formats md,docx,pdf]   # what can be written, no output

Every format is built from the same snapshot of report.md (its sha256 is in
the manifest). Before anything is written the script checks which converters
exist: Word needs python-docx, PDF needs python-docx, pypdf and LibreOffice
(``soffice``). A requested format whose converter is missing is listed under
``unavailable`` with the reason, and other selected formats are still written. If none are
available or ``--require-all`` is set, missing formats mean exit 3 and no output.

Citations ``[n]`` become superscript links to the matching Sources entry,
each Sources entry and every inline ``[text](url)`` stays a clickable
external hyperlink, tables stay tables. A citation with no Sources entry
stops the export (exit 2) because the snapshot is not self-consistent.
Images ``![alt](path)`` are decoded with Pillow before publication, embedded
in Word and PDF and copied beside the Markdown copy when they are PNG/JPEG/GIF/BMP files in the report's folder
(``--base-dir``); a URL, ``../`` path, other type or missing file stops the
export (exit 2) before anything is written. ``--plan`` lists every file an
export publishes without opening images or writing files. If --out-dir already
exists, a fresh subfolder is used; read out_dir in the result.

After writing, each output is reopened and its link targets compared with
the report's sources and links (``verified`` per format). Output is JSON;
``<stem>.export.json`` beside the outputs records the same result, naming
files relative to that folder.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_md import missing_sources, parse_inline, parse_report, raw_link_targets

FORMATS = ("md", "docx", "pdf")
#: Images Word embeds as they are; anything else is refused before writing.
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".gif", ".bmp")
_MAX_IMAGE_WIDTH_EMU = 5486400  # 6 in: the body width of a default Word page


def _has_module(name):
    # A package can be installed but unusable (e.g. a missing native dependency).
    try:
        importlib.import_module(name)
    except (ImportError, OSError):
        return False
    return True


_REASONS = {
    "python_docx_missing": "python-docx is not importable in this interpreter",
    "needs_word": "PDF is converted from the Word file, which needs python-docx",
    "documents_env_missing": "the documents environment with python-docx and pypdf is required",
    "libreoffice_missing": "LibreOffice (soffice) is not installed",
}


def preflight_codes(formats, without_documents=False):
    """Return ({fmt: reason code} for unavailable formats, soffice path) without writing."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    codes = {}
    if not {"docx", "pdf"}.intersection(formats):
        return {}, None
    if without_documents:
        codes["docx"] = codes["pdf"] = "documents_env_missing"
    elif not _has_module("docx"):
        codes["docx"] = "python_docx_missing"
        codes["pdf"] = "needs_word"
    elif not soffice:
        codes["pdf"] = "libreoffice_missing"
    elif "pdf" in formats and not _has_module("pypdf"):
        codes["pdf"] = "documents_env_missing"
    return {f: codes[f] for f in formats if f in codes}, soffice


# ── Word ─────────────────────────────────────────────────────────────────────

def _external_link(paragraph, text, url, superscript=False):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    rid = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    return _hyperlink(paragraph, text, {"r:id": rid}, superscript)


def _hyperlink(paragraph, text, attrs, superscript=False):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    link = OxmlElement("w:hyperlink")
    for key, value in attrs.items():
        link.set(qn(key), value)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    style = OxmlElement("w:rStyle")
    style.set(qn("w:val"), "Hyperlink")
    props.append(style)
    if superscript:
        valign = OxmlElement("w:vertAlign")
        valign.set(qn("w:val"), "superscript")
        props.append(valign)
    run.append(props)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)
    link.append(run)
    paragraph._p.append(link)
    return link


def _bookmark(paragraph, name, bid):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bid))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bid))
    paragraph._p.insert(0, start)
    paragraph._p.append(end)


def _write_runs(paragraph, runs, base_dir=""):
    for run in runs:
        if run.image:
            shape = paragraph.add_run().add_picture(os.path.join(base_dir, run.image))
            if shape.width > _MAX_IMAGE_WIDTH_EMU:
                shape.height = int(shape.height * _MAX_IMAGE_WIDTH_EMU / shape.width)
                shape.width = _MAX_IMAGE_WIDTH_EMU
            if run.text:
                shape._inline.docPr.set("descr", run.text)
        elif run.cite is not None:
            _hyperlink(paragraph, run.text, {"w:anchor": f"source_{run.cite}"}, superscript=True)
        elif run.link:
            _external_link(paragraph, run.text, run.link)
        else:
            out = paragraph.add_run(run.text)
            out.bold = run.bold or None
            out.italic = run.italic or None


def _write_table(doc, rows, base_dir):
    width = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=width)
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c in range(width):
            para = table.cell(r, c).paragraphs[0]
            _write_runs(para, row[c] if c < len(row) else [], base_dir)
            if r == 0:
                for run in para.runs:
                    run.bold = True


_STYLES = {"bullet": "List Bullet", "numbered": "List Number", "quote": "Quote"}


def _write_rule(doc):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    borders.append(bottom)
    doc.add_paragraph()._p.get_or_add_pPr().append(borders)


def write_docx(report, path, base_dir=""):
    from docx import Document
    doc = Document()
    for n, block in enumerate(report.blocks, start=1):
        if block.kind == "heading":
            _write_runs(doc.add_heading("", level=min(block.level, 9)), block.runs, base_dir)
        elif block.kind == "rule":
            _write_rule(doc)
        elif block.kind == "table":
            _write_table(doc, block.rows, base_dir)
        else:
            para = doc.add_paragraph(style=_STYLES.get(block.kind))
            _write_runs(para, block.runs, base_dir)
            if block.source_id is not None:
                _bookmark(para, f"source_{block.source_id}", n)
    doc.save(path)


def read_docx_links(path):
    from docx import Document
    from docx.oxml.ns import qn
    doc = Document(path)
    rels = doc.part.rels
    external, anchors, bookmarks = set(), Counter(), set()
    body = doc.element.body
    for link in body.iter(qn("w:hyperlink")):
        rid = link.get(qn("r:id"))
        if rid and rid in rels:
            external.add(rels[rid].target_ref)
        if link.get(qn("w:anchor")):
            anchors[link.get(qn("w:anchor"))] += 1
    for mark in body.iter(qn("w:bookmarkStart")):
        bookmarks.add(mark.get(qn("w:name")))
    # Runs encode evidence newlines as w:br, not as characters in w:t.
    controls = {qn("w:br"): "\n", qn("w:cr"): "\n", qn("w:tab"): "\t"}
    text_tag = qn("w:t")
    text = "\n".join("".join(controls.get(node.tag, node.text or "")
                             for node in p.iter(text_tag, *controls)) for p in body.iter(qn("w:p")))
    images = sum(1 for _ in body.iter("{http://schemas.openxmlformats.org/drawingml/2006/picture}pic"))
    return {"external": external, "anchors": set(anchors), "anchor_counts": anchors, "bookmarks": bookmarks,
            "tables": len(doc.tables), "text": text, "images": images}


# ── PDF ──────────────────────────────────────────────────────────────────────

def write_pdf(docx_path, out_dir, soffice):
    with tempfile.TemporaryDirectory() as profile:
        profile_url = Path(profile).as_uri()
        proc = subprocess.run(
            [soffice, f"-env:UserInstallation={profile_url}", "--headless",
             "--convert-to", "pdf", "--outdir", out_dir, docx_path],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=240, check=False)
    pdf = os.path.splitext(os.path.join(out_dir, os.path.basename(docx_path)))[0] + ".pdf"
    if proc.returncode != 0 or not os.path.exists(pdf):
        raise RuntimeError(f"soffice PDF conversion failed: {proc.stderr.strip()}")
    return pdf


def read_pdf_links(path, *, page_text=None):
    if not _has_module("pypdf"):
        return None
    from pypdf import PdfReader
    uris, internal, images = set(), 0, 0
    for page in PdfReader(path).pages:
        if page_text is not None:
            page_text.append(page.extract_text())
        # Count placements, not resources: the same image may be drawn more
        # than once, including byte-identical charts with different filenames.
        resources = page["/Resources"].get("/XObject", {})
        objects = resources.get_object() if resources else {}
        content = page.get_contents()
        if content is not None:
            images += sum(1 for operands, op in content.operations if op == b"Do" and
                          objects[operands[0]].get("/Subtype") == "/Image")
        for annot in page.get("/Annots") or []:
            obj = annot.get_object()
            action = obj.get("/A")
            if action is not None and action.get_object().get("/URI"):
                uris.add(str(action.get_object()["/URI"]))
            elif obj.get("/Dest") is not None or (action is not None and action.get_object().get("/S") == "/GoTo"):
                internal += 1
    return uris, internal, images


# ── verification ─────────────────────────────────────────────────────────────

def _expected(report, raw_text):
    urls = {s["url"] for s in report.sources.values()} | set(report.link_urls())
    urls.update(raw_link_targets(raw_text))
    return report.cited_ids(), urls


def _url_key(url):
    # LibreOffice adds the HTTP root slash. Preserve path case, query and fragment.
    parts = urlsplit(url)
    return parts._replace(path=parts.path or "/") if parts.scheme in ("http", "https") else parts


def _displayed(markdown):
    """Text a reader sees once the Markdown is rendered (links show their label)."""
    return "".join(run.text for run in parse_inline(markdown, citations=False) if not run.image)  # a picture shows no text


def verify_docx(report, path, raw_text):
    links = read_docx_links(path)
    cited, urls = _expected(report, raw_text)
    missing_urls = sorted(urls - links["external"])
    dangling = sorted(a for a in links["anchors"] if a not in links["bookmarks"])
    counts = Counter(r.cite for r in report.all_runs() if r.cite is not None)
    unlinked = [c for c in cited if links["anchor_counts"][f"source_{c}"] != counts[c]]
    quotes = [q for s in report.sources.values() for q in s.get("quotes", [])]
    lost_quotes = [q for q in quotes if _displayed(q) not in links["text"]]
    want_images = len(report.images())
    ok = not (missing_urls or dangling or unlinked or lost_quotes) and links["images"] == want_images
    return {"verified": ok, "link_targets": sorted(links["external"]),
            "images": links["images"], "images_in_report": want_images,
            "missing_link_targets": missing_urls, "dangling_citation_links": dangling,
            "citations_without_link": unlinked, "tables": links["tables"],
            "supporting_quotes": len(quotes), "missing_quotes": lost_quotes}


def _pdf_text(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def verify_pdf(report, path, raw_text):
    quotes = [q for s in report.sources.values() for q in s["quotes"]]
    pages = []
    links = read_pdf_links(path, page_text=pages if quotes else None)
    if links is None:
        return {"verified": False, "note": "pypdf is not importable; PDF links not checked"}
    uris, internal, images = links
    _, urls = _expected(report, raw_text)
    found = {_url_key(u) for u in uris}
    missing = sorted(u for u in urls if _url_key(u) not in found)
    # Line wraps and ligatures change during PDF conversion. Keep punctuation,
    # signs and digits: a missing qualifier must not pass the reopen check.
    text = _pdf_text("".join(pages))
    lost_quotes = [q for q in quotes if _pdf_text(_displayed(q)) not in text]
    expected_internal = report.citation_count()
    want_images = len(report.images())
    return {"verified": not missing and not lost_quotes and internal >= expected_internal and images >= want_images,
            "supporting_quotes": len(quotes), "missing_quotes": lost_quotes,
            "images": images, "images_in_report": want_images,
            "link_targets": sorted(uris), "missing_link_targets": missing,
            "citation_links": internal, "citations_in_text": expected_internal}


# ── driver ───────────────────────────────────────────────────────────────────

def image_problems(report, base_dir):
    """Why each image cannot be carried into every format; checked before anything is written."""
    problems = []
    for target in dict.fromkeys(report.images()):
        rel = target.replace("\\", "/")
        parts = rel.split("/")
        if re.match(r"^[a-zA-Z][\w+.-]*:", rel) or rel.startswith("/") or ".." in parts:
            problems.append(f"{target}: only images in the report's folder are exported (no URLs or ../)")
        elif "\\" in target or any(":" in part for part in parts):
            problems.append(f"{target}: use a relative path with forward slashes")
        elif os.path.splitext(rel)[1].lower() not in IMAGE_TYPES:
            problems.append(f"{target}: {os.path.splitext(rel)[1] or 'no extension'} is not one of {', '.join(IMAGE_TYPES)}")
        else:
            problem = _image_file_problem(base_dir, parts) if base_dir else None
            if problem:
                problems.append(f"{target}: {problem}")
    return problems


def _image_file_problem(base_dir, parts):
    """Refuse missing files, non-regular files and links along the path."""
    path = base_dir
    for part in parts:
        path = os.path.join(path, part)
        if os.path.islink(path):
            return "is a link; only plain files are exported"
    try:
        st = os.lstat(path)
    except OSError:
        return "file not found beside the report"
    if not stat.S_ISREG(st.st_mode):
        return "is not a regular file"
    return None


# Limit each private copy and its cumulative decode work, including animation.
_MAX_CHART_BYTES = 32 * 1024 * 1024
_MAX_CHART_PIXELS = 25_000_000
_MAX_CHART_FRAMES = 256


def _check_chart_end(path, kind):
    # Some decoders accept a missing trailer once all pixels are available.
    size = path.stat().st_size
    with path.open("rb") as fh:
        head = fh.read(6)
        fh.seek(max(0, size - 12))
        tail = fh.read(12)
    if ((kind == "PNG" and not tail.endswith(b"IEND\xae\x42\x60\x82"))
            or (kind == "GIF" and not tail.endswith(b";"))
            or (kind in ("JPG", "JPEG") and b"\xff\xd9" not in tail)
            or (kind == "BMP" and int.from_bytes(head[2:6], "little") != size)):
        raise ValueError(f"{path.name}: incomplete {kind} image")


def _decode_chart(path):
    # Pillow ships with Hermes and the documents environment. Text-only exports
    # should still work in a standalone interpreter without it.
    try:
        from PIL import Image, ImageSequence
    except ImportError as exc:
        raise ValueError(f"{path.name}: image export requires Pillow") from exc
    kind = path.suffix[1:].upper()
    formats = ("JPEG" if kind == "JPG" else kind,)
    try:
        # verify() checks PNG chunk checksums, not the compressed pixels. It
        # invalidates the decoder, so reopen this same private file for load().
        with Image.open(path, formats=formats) as image:
            _check_chart_end(path, kind)
            image.verify()
        pixels = 0
        with Image.open(path, formats=formats) as image:
            for number, frame in enumerate(ImageSequence.Iterator(image), 1):
                pixels += frame.width * frame.height
                if pixels > _MAX_CHART_PIXELS or number > _MAX_CHART_FRAMES:
                    raise ValueError(f"{path.name}: chart exceeds pixel or frame limit")
                frame.load()
    except (Image.DecompressionBombError, OSError, SyntaxError, EOFError) as exc:
        raise ValueError(f"{path.name}: is not a {kind} image or has corrupt image data") from exc


def _snapshot_image(src, dst):
    # All writers consume this private copy, not a second read of a live chart.
    st = src.lstat()
    with src.open("rb") as fh:
        if not stat.S_ISREG(st.st_mode) or not os.path.samestat(st, os.fstat(fh.fileno())):
            raise ValueError(f"{src.name}: image changed while opening")
        if st.st_size > _MAX_CHART_BYTES:
            raise ValueError(f"{src.name}: chart exceeds the file size limit")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as copy:
            remaining = st.st_size
            while remaining:
                chunk = fh.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError(f"{src.name}: chart changed while copying")
                copy.write(chunk)
                remaining -= len(chunk)
            if fh.read(1):
                raise ValueError(f"{src.name}: chart changed while copying")
    _decode_chart(dst)


def planned_files(report, stem, ready):
    """Only files that leave staging. PDF's Word input is private unless selected."""
    files = [stem + "." + fmt for fmt in ready] + [stem + ".export.json"]
    if "md" in ready:
        files.extend(dict.fromkeys(report.images()))
    return files


def _build(report, raw, staging, stem, ready, soffice, base_dir):
    outputs, text = {}, raw.decode("utf-8")
    delivery = staging / "delivery"
    delivery.mkdir()
    images = delivery if "md" in ready else staging / "images"
    for name in dict.fromkeys(Path(i) for i in report.images()):
        _snapshot_image(Path(base_dir) / name, images / name)
    if "md" in ready:
        path = delivery / (stem + ".md")
        path.write_bytes(raw)
        same = path.read_bytes() == raw and all((images / i).is_file() for i in report.images())
        outputs["md"] = {"path": path.name, "verified": same, "images": len(report.images())}
    if "docx" in ready or "pdf" in ready:
        word = (delivery if "docx" in ready else staging) / (stem + ".docx")
        write_docx(report, str(word), str(images))
        checked = verify_docx(report, str(word), text)
        if not checked["verified"]:
            raise ValueError(f"Word verification failed: {checked}")
        if "docx" in ready:
            outputs["docx"] = {"path": word.name, **checked}
        if "pdf" in ready:
            pdf = write_pdf(str(word), str(delivery), soffice)
            outputs["pdf"] = {"path": os.path.basename(pdf), **verify_pdf(report, pdf, text)}
    return outputs


def _refusal(report, base_dir):
    if report.problems:
        return "; ".join(report.problems)
    missing = missing_sources(report)
    if missing:
        return f"citations without a Sources entry: {missing}"
    images = image_problems(report, base_dir)
    return f"images that cannot be exported: {images}" if images else None


def plan(source, formats, without_documents=False):
    """What ``export`` would write and whether it would refuse, without writing anything."""
    with open(source, "rb") as fh:
        report = parse_report(fh.read().decode("utf-8"))
    codes, _ = preflight_codes(formats, without_documents)
    ready = [f for f in formats if f not in codes]
    stem = Path(source).stem
    # Planning must not open any image before the gateway approves its read.
    error = _refusal(report, None)
    if not ready and not error:
        error = "; ".join(dict.fromkeys(_REASONS[code] for code in codes.values()))
    return {"ok": error is None, **({"error": error} if error else {}),
            "writes": [] if error else planned_files(report, stem, ready),
            "reads": [] if error else [i.replace("\\", "/") for i in dict.fromkeys(report.images())],
            "unavailable_codes": codes}


def export(source, out_dir, formats, require_all=False, base_dir=None, fresh=False, without_documents=False):
    with open(source, "rb") as fh:
        raw = fh.read()
    report = parse_report(raw.decode("utf-8"))
    base_dir = base_dir or os.path.dirname(os.path.abspath(source))
    result = {"source": source, "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
              "requested": list(formats)}
    error = _refusal(report, base_dir)
    if error:  # the snapshot cannot be carried into every format as it is: write nothing
        result.update(ok=False, error=error)
        return result, 2
    codes, soffice = preflight_codes(formats, without_documents)
    ready = [f for f in formats if f not in codes]
    unavailable = {f: _REASONS[c] for f, c in codes.items()}
    result.update(unavailable=unavailable, unavailable_codes=codes)
    if not ready or (unavailable and require_all):
        result.update(ok=False, error="required format unavailable; nothing written")
        return result, 3
    try:
        return _publish(result, report, raw, Path(out_dir), ready, soffice, base_dir, fresh), 0
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return {**result, "ok": False, "error": f"nothing published: {exc}"}, 2


def _publish(result, report, raw, target, ready, soffice, base_dir, fresh):
    """Publish one complete directory. Never mix snapshots or replace a prior delivery."""
    stem = Path(result["source"]).stem
    if target.is_symlink():
        raise ValueError("export directory cannot be a link")
    if target.exists():
        if fresh or not target.is_dir():
            raise ValueError("export destination already exists; retry with a new folder")
        # CLI users often supply an existing directory. Do not replace the
        # directory itself (including its permissions) or anything inside it.
        target = target / f"{stem}-export-{uuid4().hex[:10]}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".report-", dir=target.parent) as staging:
        outputs = _build(report, raw, Path(staging), stem, ready, soffice, base_dir)
        for name, output in outputs.items():
            if not output["verified"]:
                raise ValueError(f"{name} verification failed: {output}")
        record = {**result, "ok": True, "source": Path(result["source"]).name, "outputs": outputs}
        delivery = Path(staging) / "delivery"
        (delivery / (stem + ".export.json")).write_text(json.dumps(record, indent=2), encoding="utf-8")
        delivery.rename(target)
    return {**result, "ok": True, "out_dir": str(target),
            "outputs": {f: {**o, "path": str(target / o["path"])} for f, o in outputs.items()}}


def main(argv=None):
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Export a cited Markdown report to md/docx/pdf.",
                                 epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", nargs="?", help="approved Markdown report (the snapshot)")
    ap.add_argument("--out-dir")
    ap.add_argument("--without-documents", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--fresh", action="store_true", help="require an unused output directory")
    ap.add_argument("--preflight", action="store_true",
                    help="print which formats can be written here and why not, then exit")
    ap.add_argument("--formats", default="md,docx,pdf",
                    help="comma list from md,docx,pdf (only selected formats are published)")
    ap.add_argument("--base-dir", help="folder the report's relative image paths are read from "
                                        "(default: the report's own folder)")
    ap.add_argument("--plan", action="store_true",
                    help="print every file the export would write (or why it would refuse), then exit")
    ap.add_argument("--require-all", action="store_true",
                    help="exit 3 without writing when any requested format is unavailable")
    args = ap.parse_args(argv)
    formats = list(dict.fromkeys(f.strip() for f in args.formats.split(",") if f.strip()))
    if not formats:
        ap.error("select at least one format")
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        ap.error(f"unknown format(s): {bad}")
    if args.preflight:
        codes, _ = preflight_codes(formats, args.without_documents)
        print(json.dumps({"ready": [f for f in formats if f not in codes],
                          "unavailable": {f: _REASONS[c] for f, c in codes.items()},
                          "unavailable_codes": codes}, indent=2))
        return 0
    if not args.report or (not args.plan and not args.out_dir):
        ap.error("report and --out-dir are required unless --preflight or --plan")
    try:
        if args.plan:
            result, code = plan(args.report, formats, args.without_documents), 0
        else:
            result, code = export(args.report, args.out_dir, formats, args.require_all, args.base_dir, args.fresh,
                                  args.without_documents)
    except Exception as exc:
        # Third-party readers have independent exception hierarchies. At the
        # subprocess boundary even a malformed stream must yield a JSON refusal.
        logging.exception("Report export failed")
        result, code = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
