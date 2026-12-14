#!/usr/bin/env python3
# MIT License. Part of the Hermes microsoft-office skill.
"""Export one cited Markdown report to Markdown, Word and PDF together.

Usage:
  report_export.py report.md --out-dir out/ [--formats md,docx,pdf] [--require-all]
  report_export.py --preflight [--formats md,docx,pdf]   # what can be written, no output

Every format is built from the same snapshot of report.md (its sha256 is in
the manifest). Before anything is written the script checks which converters
exist: Word needs python-docx, PDF needs python-docx plus LibreOffice
(``soffice``). A requested format whose converter is missing is listed under
``unavailable`` with the reason, and the Markdown copy is still written, so
nothing is lost; ``--require-all`` turns that into exit 3 before any output.

Citations ``[n]`` become superscript links to the matching Sources entry,
each Sources entry and every inline ``[text](url)`` stays a clickable
external hyperlink, tables stay tables. A citation with no Sources entry
stops the export (exit 2) because the snapshot is not self-consistent.

After writing, each output is reopened and its link targets compared with
the report's sources and links (``verified`` per format). Output is JSON;
``<stem>.export.json`` beside the outputs records the same result, naming
files relative to that folder.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_md import missing_sources, parse_inline, parse_report

FORMATS = ("md", "docx", "pdf")


def _has_module(name):
    return importlib.util.find_spec(name) is not None


_REASONS = {
    "python_docx_missing": "python-docx is not importable in this interpreter",
    "needs_word": "PDF is converted from the Word file, which needs python-docx",
    "libreoffice_missing": "LibreOffice (soffice) is not installed",
}


def preflight_codes(formats):
    """Return ({fmt: reason code} for unavailable formats, soffice path) without writing."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    codes = {}
    if not _has_module("docx"):
        codes["docx"] = "python_docx_missing"
        codes["pdf"] = "needs_word"
    elif not soffice:
        codes["pdf"] = "libreoffice_missing"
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


def _write_runs(paragraph, runs):
    for run in runs:
        if run.cite is not None:
            _hyperlink(paragraph, run.text, {"w:anchor": f"source_{run.cite}"}, superscript=True)
        elif run.link:
            _external_link(paragraph, run.text, run.link)
        else:
            out = paragraph.add_run(run.text)
            out.bold = run.bold or None
            out.italic = run.italic or None


def _write_table(doc, rows):
    width = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=width)
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c in range(width):
            para = table.cell(r, c).paragraphs[0]
            _write_runs(para, row[c] if c < len(row) else [])
            if r == 0:
                for run in para.runs:
                    run.bold = True


_STYLES = {"bullet": "List Bullet", "numbered": "List Number"}


def write_docx(report, path):
    from docx import Document
    doc = Document()
    for block in report.blocks:
        if block.kind == "heading":
            _write_runs(doc.add_heading("", level=min(block.level, 9)), block.runs)
        elif block.kind == "table":
            _write_table(doc, block.rows)
        else:
            _write_runs(doc.add_paragraph(style=_STYLES.get(block.kind)), block.runs)
    if report.sources:
        doc.add_heading("Sources", level=2)
    for n, (sid, src) in enumerate(sorted(report.sources.items()), start=1):
        para = doc.add_paragraph(f"[{sid}] ")
        _external_link(para, src["url"], src["url"])
        if src["title"]:
            para.add_run(f" — {src['title']}")
        _bookmark(para, f"source_{sid}", n)
        for quote in src.get("quotes", []):
            _write_runs(doc.add_paragraph(style="Quote"), parse_inline(quote))
    doc.save(path)


def read_docx_links(path):
    from docx import Document
    from docx.oxml.ns import qn
    doc = Document(path)
    rels = doc.part.rels
    external, anchors, bookmarks = set(), set(), set()
    body = doc.element.body
    for link in body.iter(qn("w:hyperlink")):
        rid = link.get(qn("r:id"))
        if rid and rid in rels:
            external.add(rels[rid].target_ref)
        if link.get(qn("w:anchor")):
            anchors.add(link.get(qn("w:anchor")))
    for mark in body.iter(qn("w:bookmarkStart")):
        bookmarks.add(mark.get(qn("w:name")))
    text = "\n".join("".join(t.text or "" for t in p.iter(qn("w:t"))) for p in body.iter(qn("w:p")))
    return {"external": external, "anchors": anchors, "bookmarks": bookmarks,
            "tables": len(doc.tables), "text": text}


# ── PDF ──────────────────────────────────────────────────────────────────────

def write_pdf(docx_path, out_dir, soffice):
    with tempfile.TemporaryDirectory() as profile:
        profile_url = "file:///" + os.path.abspath(profile).replace(os.sep, "/").lstrip("/")
        proc = subprocess.run(
            [soffice, f"-env:UserInstallation={profile_url}", "--headless",
             "--convert-to", "pdf", "--outdir", out_dir, docx_path],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=300, check=False)
    pdf = os.path.splitext(os.path.join(out_dir, os.path.basename(docx_path)))[0] + ".pdf"
    if proc.returncode != 0 or not os.path.exists(pdf):
        raise RuntimeError(f"soffice PDF conversion failed: {proc.stderr.strip()}")
    return pdf


def read_pdf_links(path):
    if not _has_module("pypdf"):
        return None
    from pypdf import PdfReader
    uris, internal = set(), 0
    for page in PdfReader(path).pages:
        for annot in page.get("/Annots") or []:
            obj = annot.get_object()
            action = obj.get("/A")
            if action is not None and action.get_object().get("/URI"):
                uris.add(str(action.get_object()["/URI"]))
            elif obj.get("/Dest") is not None or action is not None:
                internal += 1
    return uris, internal


# ── verification ─────────────────────────────────────────────────────────────

_RAW_LINK = re.compile(r"\]\((https?://(?:[^()\s]|\([^()\s]*\))+)\)")


def _expected(report, raw_text):
    """Citations and link targets the export must keep.

    Inline link targets are read from the raw Markdown, not from the parsed
    runs, so a construct the parser mishandles shows up as a missing target
    instead of being silently left out of both sides of the comparison.
    """
    cited = report.cited_ids()
    urls = {s["url"] for s in report.sources.values()} | set(_RAW_LINK.findall(raw_text))
    return cited, urls


def _displayed(markdown):
    """Text a reader sees once the Markdown is rendered (links show their label)."""
    return "".join(run.text for run in parse_inline(markdown))


def verify_docx(report, path, raw_text):
    links = read_docx_links(path)
    cited, urls = _expected(report, raw_text)
    missing_urls = sorted(urls - links["external"])
    dangling = sorted(a for a in links["anchors"] if a not in links["bookmarks"])
    unlinked = [c for c in cited if f"source_{c}" not in links["anchors"]]
    quotes = [q for s in report.sources.values() for q in s.get("quotes", [])]
    lost_quotes = [q for q in quotes if _displayed(q) not in links["text"]]
    ok = not (missing_urls or dangling or unlinked or lost_quotes)
    return {"verified": ok, "link_targets": sorted(links["external"]),
            "missing_link_targets": missing_urls, "dangling_citation_links": dangling,
            "citations_without_link": unlinked, "tables": links["tables"],
            "supporting_quotes": len(quotes), "missing_quotes": lost_quotes}


def verify_pdf(report, path, raw_text):
    links = read_pdf_links(path)
    if links is None:
        return {"verified": False, "note": "pypdf is not importable; PDF links not checked"}
    uris, internal = links
    _, urls = _expected(report, raw_text)
    missing = sorted(urls - uris)
    expected_internal = report.citation_count()
    return {"verified": not missing and internal >= expected_internal,
            "link_targets": sorted(uris), "missing_link_targets": missing,
            "citation_links": internal, "citations_in_text": expected_internal}


# ── driver ───────────────────────────────────────────────────────────────────

def _build(report, raw, source, out_dir, stem, ready, soffice):
    """Write every ready format from the one snapshot ``raw`` (bytes)."""
    outputs, text = {}, raw.decode("utf-8")
    md_path = os.path.join(out_dir, stem + ".md")
    if not os.path.exists(md_path) or not os.path.samefile(md_path, source):
        with open(md_path, "wb") as fh:  # the snapshot bytes, never a re-read of the source
            fh.write(raw)
    with open(md_path, "rb") as fh:
        same = hashlib.sha256(fh.read()).hexdigest() == hashlib.sha256(raw).hexdigest()
    outputs["md"] = {"path": md_path, "verified": same}
    if "docx" in ready or "pdf" in ready:
        docx_path = os.path.join(out_dir, stem + ".docx")
        write_docx(report, docx_path)
        if "docx" in ready:
            outputs["docx"] = {"path": docx_path, **verify_docx(report, docx_path, text)}
    if "pdf" in ready:
        pdf_path = write_pdf(docx_path, out_dir, soffice)
        outputs["pdf"] = {"path": pdf_path, **verify_pdf(report, pdf_path, text)}
    return outputs


def export(source, out_dir, formats, require_all=False):
    with open(source, "rb") as fh:
        raw = fh.read()
    report = parse_report(raw.decode("utf-8"))
    result = {"source": source, "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
              "requested": list(formats)}
    missing = missing_sources(report)
    if missing:
        result.update(ok=False, error=f"citations without a Sources entry: {missing}")
        return result, 2
    codes, soffice = preflight_codes(formats)
    ready = [f for f in formats if f not in codes]
    unavailable = {f: _REASONS[c] for f, c in codes.items()}
    result.update(unavailable=unavailable, unavailable_codes=codes)
    if unavailable and require_all:
        result.update(ok=False, error="required format unavailable; nothing written")
        return result, 3
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(source))[0]
    result["outputs"] = _build(report, raw, source, out_dir, stem, ready, soffice)
    result["ok"] = all(o.get("verified") for o in result["outputs"].values())
    # The record sits beside the files it describes, so it names them relative to
    # that folder: it stays true when the folder moves and shows no host paths.
    record = {**result, "source": os.path.basename(source),
              "outputs": {f: {**o, "path": os.path.basename(o["path"])} for f, o in result["outputs"].items()}}
    with open(os.path.join(out_dir, stem + ".export.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    return result, 0 if result["ok"] else 1


def main(argv=None):
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Export a cited Markdown report to md/docx/pdf.",
                                 epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", nargs="?", help="approved Markdown report (the snapshot)")
    ap.add_argument("--out-dir")
    ap.add_argument("--preflight", action="store_true",
                    help="print which formats can be written here and why not, then exit")
    ap.add_argument("--formats", default="md,docx,pdf",
                    help="comma list from md,docx,pdf (md is always written)")
    ap.add_argument("--require-all", action="store_true",
                    help="exit 3 without writing when any requested format is unavailable")
    args = ap.parse_args(argv)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        ap.error(f"unknown format(s): {bad}")
    if args.preflight:
        codes, _ = preflight_codes(formats)
        print(json.dumps({"ready": [f for f in formats if f not in codes],
                          "unavailable": {f: _REASONS[c] for f, c in codes.items()},
                          "unavailable_codes": codes}, indent=2))
        return 0
    if not (args.report and args.out_dir):
        ap.error("report and --out-dir are required unless --preflight")
    result, code = export(args.report, args.out_dir, formats, args.require_all)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
