#!/usr/bin/env python3
"""Turn one approved example (.pptx, .docx, .xlsx) into a reusable profile template.

  office_template_extract.py propose SOURCE --field NAME=EXAMPLE [...] --out PROPOSAL.json
        [--title T] [--instructions TEXT] [--notes flag|replace|strip]
  office_template_extract.py save PROPOSAL.json --slug SLUG --approve TOKEN
        [--preview] [--home DIR]
  office_template_extract.py check BUNDLE_DIR FILLED_FILE

``propose`` reads SOURCE (never writes it) and prints the replaceable fields with
every location they occur, the locked layout (masters, per-slide layouts, sheet
order, sections), tone constraints, other likely field candidates (money,
percentages, quarters, dates) and findings. A finding is blocking when the
sanitized copy would still carry an example value: a case variant the exact
replacement misses (``ACME`` for ``Acme Corp``), or text in a part the helpers
cannot edit (comments, embedded workbooks, custom properties). Speaker notes
that mention an example (or a distinctive word of one, ``ACME`` for
``Acme Corp``) block by default, because notes usually carry contact names and
deal context no field covers: reread them, then propose again with
``--notes replace`` (swap the examples, keep the rest) or ``--notes strip``
(blank every note in the copy). Repeat ``--field`` with the same NAME to map
several spellings to one token.

``save`` only runs with ``--approve`` set to the proposal's ``approval_token``,
which hashes the source bytes and everything the user approved, so an edited
proposal or a changed source is refused. It copies SOURCE into a staging dir
under ``<home>/office-templates/``, replaces every example with ``{{NAME}}``,
clears document properties, scans every XML part of the copy (nested
embeddings too) for any example, case-insensitively, and confirms the locked
layout survived. Any hit refuses the save and deletes the staging dir. Success
publishes ``<home>/office-templates/<slug>/`` with ``manifest.json``
(version 1, title, format, template, fields, instructions, optional preview)
and the sanitized copy. ``<home>`` is ``--home``, else ``$HERMES_HOME``, else
``~/.hermes``. The original is hashed before and after and never opened for
writing.

``check`` compares a filled file against the bundle: locked layout unchanged
and no ``{{token}}`` left. Fill with the format's own helper first
(``pptx_from_template.py``, ``docx_template.py``, ``xlsx_edit.py --set``).

Exit codes: 0 ok, 1 refused (findings, residue, layout drift, unfilled tokens),
2 bad input (missing approval, wrong token, existing slug, unsupported file).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

FORMATS = {".pptx": "pptx", ".docx": "docx", ".xlsx": "xlsx"}
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
TOKEN_RE = re.compile(r"\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}")
CANDIDATE_RES = {
    "money": re.compile(r"[$€£¥]\s?\d[\d,]*(?:\.\d+)?\s?(?:[KMB]|bn|m|k)?\b"),
    "percent": re.compile(r"\b\d+(?:\.\d+)?\s?%"),
    "quarter": re.compile(r"\bQ[1-4]\s?(?:FY)?\s?'?\d{2,4}\b"),
    "date": re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|"
                       r"Nov|Dec)[a-z]*\.? \d{1,2},? \d{4}\b"),
}
# Parts the editing helpers never touch; an example found here cannot be sanitized.
_UNEDITABLE = re.compile(r"(^|/)(comments?[^/]*\.xml|comments/|threadedComments/|"
                         r"commentAuthors\.xml|docProps/custom\.xml|customXml/)", re.IGNORECASE)


class Refused(Exception):
    """A rule the user must resolve before a template can be saved."""


class BadInput(Exception):
    pass


def _emit(obj: dict, code: int) -> int:
    print(json.dumps(obj, indent=2, ensure_ascii=False))
    return code


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _format_of(path: Path) -> str:
    fmt = FORMATS.get(path.suffix.lower())
    if fmt is None:
        raise BadInput(f"unsupported file type {path.suffix!r}; use .pptx, .docx or .xlsx")
    return fmt


# ---- text segments per format: (location, text, editable) -------------------

def _pptx_frames(prs):
    from pptx_edit import iter_text_frames
    for master_no, master in enumerate(prs.slide_masters, start=1):
        for shape in master.shapes:
            if shape.has_text_frame:
                yield f"master {master_no} {shape.name}", shape.text_frame
        for layout in master.slide_layouts:
            for shape in layout.shapes:
                if shape.has_text_frame:
                    yield f"layout {layout.name!r} {shape.name}", shape.text_frame
    for number, slide in enumerate(prs.slides, start=1):
        notes = slide.notes_slide.notes_text_frame._txBody if slide.has_notes_slide else None
        for tf in iter_text_frames(slide):
            where = "notes" if tf._txBody is notes else "body"
            yield f"slide {number} {where}", tf


def _docx_paragraphs(doc):
    from docx_common import iter_all_paragraphs
    for number, para in enumerate(iter_all_paragraphs(doc), start=1):
        yield f"paragraph {number}", para


def _xlsx_cells(wb):
    for ws in wb.worksheets:
        hidden = "" if ws.sheet_state == "visible" else f" ({ws.sheet_state})"
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and not cell.value.startswith("="):
                    yield f"{ws.title}!{cell.coordinate}{hidden}", cell


def segments(fmt: str, path: Path) -> list[tuple[str, str]]:
    if fmt == "pptx":
        from pptx import Presentation
        return [(where, tf.text) for where, tf in _pptx_frames(Presentation(path))]
    if fmt == "docx":
        from docx import Document
        return [(where, p.text) for where, p in _docx_paragraphs(Document(path))]
    from openpyxl import load_workbook
    return [(where, c.value) for where, c in _xlsx_cells(load_workbook(path))]


# ---- locked layout -----------------------------------------------------------

def _pptx_locks(path: Path) -> dict:
    from pptx import Presentation
    prs = Presentation(path)
    masters = list(prs.slide_masters)
    return {"slide_size": [prs.slide_width, prs.slide_height],
            "masters": [f"{m.name or 'master'} ({len(m.slide_layouts)} layouts)"
                        for m in masters],
            "slides": [f"{s.slide_layout.name} (master "
                       f"{masters.index(s.slide_layout.slide_master) + 1})"
                       for s in prs.slides]}


def _docx_locks(path: Path) -> dict:
    from docx import Document
    doc = Document(path)
    sections = [f"{round(s.page_width.inches, 2)}x{round(s.page_height.inches, 2)}in"
                for s in doc.sections]
    styles = []
    for p in doc.paragraphs:
        name = p.style.name if p.style is not None else ""
        if name and name not in styles:
            styles.append(name)
    return {"sections": sections, "paragraph_styles": styles,
            "tables": [f"{len(t.rows)}x{len(t.columns)}" for t in doc.tables]}


def _xlsx_locks(path: Path) -> dict:
    from openpyxl import load_workbook
    wb = load_workbook(path)
    formulas = sum(1 for ws in wb.worksheets for row in ws.iter_rows() for c in row
                   if isinstance(c.value, str) and c.value.startswith("="))
    return {"sheets": [f"{ws.title} ({ws.sheet_state})" for ws in wb.worksheets],
            "formula_cells": formulas, "defined_names": sorted(wb.defined_names)}


LOCKS = {"pptx": _pptx_locks, "docx": _docx_locks, "xlsx": _xlsx_locks}


# ---- tone --------------------------------------------------------------------

def tone(segs: list[tuple[str, str]], examples: list[str]) -> list[str]:
    lines = []
    for loc, text in segs:
        if loc.startswith(("master ", "layout ")):  # placeholder prompts, not the author's voice
            continue
        for line in text.splitlines():
            for ex in examples:
                line = line.replace(ex, "")
            if line.strip():
                lines.append(line.strip())
    if not lines:
        return []
    words = [len(ln.split()) for ln in lines]
    blob = " ".join(lines).casefold().split()
    first_plural = sum(w.strip(".,;:") in {"we", "our", "us"} for w in blob)
    second = sum(w.strip(".,;:") in {"you", "your"} for w in blob)
    rules = [f"Keep lines short: average {sum(words) / len(words):.0f} words, "
             f"longest {max(words)}."]
    rules.append("Voice: first-person plural (we/our)." if first_plural > second
                 else "Voice: address the reader (you/your)." if second
                 else "Voice: impersonal, no we/you.")
    exclaims = sum(ln.count("!") for ln in lines)
    rules.append("No exclamation marks." if not exclaims
                 else f"Exclamation marks used {exclaims}x; keep that sparing.")
    return rules


# ---- proposal ----------------------------------------------------------------

def _parse_fields(pairs: list[str]) -> dict[str, list[str]]:
    fields: dict[str, list[str]] = {}
    for pair in pairs:
        name, sep, example = pair.partition("=")
        if not sep or not NAME_RE.match(name) or not example.strip():
            raise BadInput(f"--field wants NAME=EXAMPLE with a word-like NAME, got {pair!r}")
        fields.setdefault(name, [])
        if example not in fields[name]:
            fields[name].append(example)
    if not fields:
        raise BadInput("give at least one --field NAME=EXAMPLE")
    return fields


def _xml_parts(data: bytes, prefix: str = "") -> dict[str, str]:
    """Every XML-ish part, unescaped, recursing into embedded Office packages."""
    out: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            body = zf.read(name)
            if name.endswith((".xml", ".rels", ".vml")):
                out[prefix + name] = html.unescape(body.decode("utf-8", "replace"))
            elif zipfile.is_zipfile(io.BytesIO(body)):
                out.update(_xml_parts(body, f"{prefix}{name}::"))
    return out


_SUFFIXES = {"corp", "corporation", "inc", "ltd", "llc", "plc", "gmbh", "group", "company",
             "holdings", "the", "and"}


def name_words(examples: list[str]) -> list[str]:
    """Distinctive words of multi-word name examples ("Acme" from "Acme Corp"), so a
    bare "ACME" in a note is caught too. Examples with digits are values, not names."""
    words = []
    for ex in examples:
        parts = re.findall(r"[^\W\d_]{4,}", ex)
        if len(ex.split()) < 2 or any(ch.isdigit() for ch in ex):
            continue
        words += [w for w in parts if w.casefold() not in _SUFFIXES and w not in words]
    return words


def residue(data: bytes, examples: list[str]) -> list[dict]:
    words = [(w, re.compile(rf"(?<![^\W\d_]){re.escape(w)}(?![^\W\d_])", re.IGNORECASE))
             for w in name_words(examples)]
    hits = []
    for part, body in _xml_parts(data).items():
        lowered = body.casefold()
        for ex in examples:
            if ex.casefold() in lowered:
                hits.append({"part": part, "example": ex})
        for word, rx in words:
            if rx.search(body):
                hits.append({"part": part, "example": word})
    return hits


def _field_hits(fields, segs):
    report, findings = [], []
    for name, examples in fields.items():
        where = [{"location": loc, "example": ex, "count": text.count(ex)}
                 for ex in examples for loc, text in segs if ex in text]
        report.append({"name": name, "token": f"{{{{{name}}}}}", "examples": examples,
                       "occurrences": where})
        if not where:
            findings.append({"kind": "field_not_found", "field": name, "blocking": True,
                             "detail": f"no example of {name!r} occurs in the visible text"})
        for loc, text in segs:
            rest = text
            for ex in sorted(examples, key=len, reverse=True):
                rest = rest.replace(ex, "")
            for ex in examples:
                if ex.casefold() in rest.casefold():
                    # Informational: the dry-run residue finding is what blocks.
                    findings.append({"kind": "case_variant", "field": name, "location": loc,
                                     "blocking": False,
                                     "detail": f"{loc} spells {ex!r} differently; add it "
                                               f"as another --field {name}=... example"})
    return report, findings


def _notes_findings(fields, segs, notes_policy):
    found = []
    for loc, text in segs:
        if not loc.endswith(" notes"):
            continue
        for name, examples in fields.items():
            hits = [ex for ex in examples + name_words(examples)
                    if re.search(rf"(?<![^\W\d_]){re.escape(ex)}", text, re.IGNORECASE)]
            if hits:
                action = {"strip": "every note is blanked in the copy",
                          "replace": f"examples become {{{{{name}}}}}, the rest of the "
                                     "note is kept as reviewed",
                          "flag": "reread the note, then propose again with --notes "
                                  "replace (keep the rest) or --notes strip"}[notes_policy]
                found.append({"kind": "stale_in_notes", "field": name, "location": loc,
                              "blocking": notes_policy == "flag", "examples": hits,
                              "text": text[:300],
                              "detail": f"speaker notes still mention the old {name}: "
                                        f"{action}"})
    return found


def _part_findings(source: Path, fmt: str, fields, notes_policy) -> list[dict]:
    """Dry-run the same sanitizer save uses on a throwaway copy; whatever
    survives it is residue the user must resolve first."""
    examples = [ex for exs in fields.values() for ex in exs]
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / f"dry.{fmt}"
        shutil.copyfile(source, copy)
        SANITIZERS[fmt](copy, fields, notes_policy)
        hits = residue(copy.read_bytes(), examples)
    return [{"kind": "residue_after_sanitize", "location": h["part"], "blocking": True,
             "detail": f"{h['example']!r} would still be in {h['part']} after sanitizing"
                       + (" (a part the helpers cannot rewrite)" if _uneditable(h["part"]) else "")
                       + "; add that spelling as another --field example, use --notes strip "
                         "for notes, or fix a working copy of the example first"}
            for h in hits]


def _uneditable(part: str) -> bool:
    return "::" in part or bool(_UNEDITABLE.search(part))


def _candidates(segs, examples):
    seen, out = set(), []
    for loc, text in segs:
        for kind, rx in CANDIDATE_RES.items():
            for m in rx.finditer(text):
                value = m.group(0).strip()
                if value in seen or any(value in ex for ex in examples):
                    continue
                seen.add(value)
                out.append({"kind": kind, "value": value, "location": loc})
    for loc, text in segs:
        for m in TOKEN_RE.finditer(text):
            out.append({"kind": "existing_token", "value": m.group(0), "location": loc})
    return out


def _instructions(user: str, fmt: str, locks: dict, tone_rules: list[str],
                  fields: list[dict]) -> str:
    fill = {"pptx": "scripts/pptx_from_template.py TEMPLATE OUT --values values.json",
            "docx": "scripts/docx_template.py TEMPLATE values.json OUT --strict",
            "xlsx": "scripts/xlsx_edit.py TEMPLATE --out OUT --set CELL=VALUE"}[fmt]
    lock_lines = "; ".join(f"{k}: {v}" for k, v in locks.items())
    parts = [user.strip()] if user.strip() else []
    parts.append("Fill every field: " + ", ".join(f["token"] for f in fields)
                 + f" with `{fill}`.")
    parts.append(f"Locked layout, do not change: {lock_lines}.")
    parts.extend(f"Tone: {rule}" for rule in tone_rules)
    parts.append("Check the result with scripts/office_template_extract.py check "
                 "BUNDLE_DIR OUT before sending it.")
    return "\n".join(parts)


def approval_token(proposal: dict) -> str:
    body = {k: v for k, v in proposal.items() if k != "approval_token"}
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()[:16]


def build_proposal(source: Path, field_pairs, title, user_instructions, notes_policy) -> dict:
    fmt = _format_of(source)
    fields = _parse_fields(field_pairs)
    examples = [ex for exs in fields.values() for ex in exs]
    segs = segments(fmt, source)
    field_report, findings = _field_hits(fields, segs)
    findings += _notes_findings(fields, segs, notes_policy)
    hidden = sorted({loc.split("!")[0] for loc, _ in segs if loc.lower().endswith("hidden)")})
    findings += [{"kind": "hidden_sheet", "location": sheet, "blocking": False,
                  "detail": f"hidden sheet {sheet!r} travels with the template; check it "
                            "holds nothing client-specific"} for sheet in hidden]
    findings += _part_findings(source, fmt, fields, notes_policy)
    locks = LOCKS[fmt](source)
    tone_rules = tone(segs, examples)
    proposal = {
        "source": str(source.resolve()), "source_sha256": _sha(source), "format": fmt,
        "title": title or source.stem, "notes_policy": notes_policy,
        "fields": field_report, "locked_layout": locks, "tone": tone_rules,
        "candidates": _candidates(segs, examples), "findings": findings,
        "instructions": _instructions(user_instructions or "", fmt, locks, tone_rules,
                                      field_report),
    }
    proposal["approval_token"] = approval_token(proposal)
    return proposal


# ---- sanitize ----------------------------------------------------------------

def _clear_core(props) -> None:
    for attr in ("author", "last_modified_by", "title", "subject", "keywords",
                 "comments", "category", "content_status", "identifier"):
        if hasattr(props, attr):
            setattr(props, attr, "")


_APP_DROP = re.compile(r"<(Company|Manager|HyperlinkBase)>.*?</\1>", re.DOTALL)
_APP_TITLES = re.compile(r"<(HeadingPairs|TitlesOfParts)>.*?</\1>", re.DOTALL)


def _scrub_app_props(package) -> None:
    """docProps/app.xml repeats the company and every slide title; drop those
    extended properties (Office rebuilds them on the next save)."""
    for part in package.iter_parts():
        if str(part.partname) == "/docProps/app.xml" and hasattr(part, "_blob"):
            text = part._blob.decode("utf-8", "replace")
            part._blob = _APP_TITLES.sub("", _APP_DROP.sub("", text)).encode("utf-8")


def _sanitize_pptx(path: Path, fields, notes_policy) -> None:
    from pptx import Presentation
    from pptx_edit import replace_in_text_frame
    prs = Presentation(path)
    for where, tf in _pptx_frames(prs):
        if notes_policy == "strip" and where.endswith(" notes"):
            tf.text = ""
            continue
        for name, examples in fields.items():
            for ex in sorted(examples, key=len, reverse=True):
                replace_in_text_frame(tf, ex, f"{{{{{name}}}}}")
    _clear_core(prs.core_properties)
    _scrub_app_props(prs.part.package)
    prs.save(path)


def _sanitize_docx(path: Path, fields: dict[str, list[str]], _notes) -> None:
    from docx import Document
    from docx_common import replace_in_paragraph
    doc = Document(path)
    for _, para in _docx_paragraphs(doc):
        for name, examples in fields.items():
            for ex in sorted(examples, key=len, reverse=True):
                replace_in_paragraph(para, ex, f"{{{{{name}}}}}")
    _clear_core(doc.core_properties)
    _scrub_app_props(doc.part.package)
    doc.save(path)


def _sanitize_xlsx(path: Path, fields, _notes) -> None:
    from openpyxl import load_workbook
    wb = load_workbook(path)
    for _, cell in _xlsx_cells(wb):
        value = cell.value
        for name, examples in fields.items():
            for ex in sorted(examples, key=len, reverse=True):
                value = value.replace(ex, f"{{{{{name}}}}}")
        cell.value = value
    _clear_core(wb.properties)
    wb.save(path)


SANITIZERS = {"pptx": _sanitize_pptx, "docx": _sanitize_docx, "xlsx": _sanitize_xlsx}


def _home(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    env = os.environ.get("HERMES_HOME")
    return Path(env) if env else Path.home() / ".hermes"


def _load_proposal(path: Path, token: str | None) -> dict:
    proposal = json.loads(path.read_text(encoding="utf-8-sig"))
    if not token:
        raise BadInput("not saved: show the proposal to the user and pass --approve "
                       f"{proposal.get('approval_token')} only after they approve it")
    if approval_token(proposal) != proposal.get("approval_token"):
        raise BadInput("proposal was edited after it was generated; run propose again")
    if token != proposal["approval_token"]:
        raise BadInput("--approve does not match this proposal's approval_token")
    blocking = [f for f in proposal["findings"] if f.get("blocking")]
    if blocking:
        raise Refused(json.dumps({"blocking_findings": blocking}, ensure_ascii=False))
    source = Path(proposal["source"])
    if not source.is_file() or _sha(source) != proposal["source_sha256"]:
        raise BadInput("source file changed or moved since the proposal; run propose again")
    return proposal


def _render_preview(template: Path, stage: Path) -> str | None:
    from pptx_render import find_tools, render
    if find_tools()[2]:
        return None
    out = render(str(template), str(stage / ".render"), "page", 60)
    files = out.get("files") or []
    if not files:
        return None
    shutil.move(files[0], stage / "preview.png")
    shutil.rmtree(stage / ".render", ignore_errors=True)
    return "preview.png"


def save(proposal_path: Path, slug: str, token: str | None, home_arg, want_preview) -> dict:
    if not SLUG_RE.match(slug):
        raise BadInput("slug must be lowercase letters, digits and dashes")
    proposal = _load_proposal(proposal_path, token)
    source = Path(proposal["source"])
    root = _home(home_arg) / "office-templates"
    dest = root / slug
    if dest.exists():
        raise BadInput(f"{dest} already exists; pick another slug or delete it yourself")
    fields = {f["name"]: f["examples"] for f in proposal["fields"]}
    examples = [ex for exs in fields.values() for ex in exs]
    before = proposal["source_sha256"]
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".staging-{slug}-", dir=root))
    try:
        template = stage / f"{slug}.{proposal['format']}"
        shutil.copyfile(source, template)
        SANITIZERS[proposal["format"]](template, fields, proposal["notes_policy"])
        left = residue(template.read_bytes(), examples)
        if left:
            raise Refused(json.dumps({"residue_in_copy": left}, ensure_ascii=False))
        if LOCKS[proposal["format"]](template) != proposal["locked_layout"]:
            raise Refused("locked layout changed while sanitizing; nothing saved")
        manifest = {"version": 1, "title": proposal["title"], "format": proposal["format"],
                    "template": template.name, "fields": list(fields),
                    "instructions": proposal["instructions"]}
        preview = _render_preview(template, stage) if want_preview else None
        if preview:
            manifest["preview"] = preview
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)
                                             + "\n", encoding="utf-8")
        os.replace(stage, dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    if _sha(source) != before:
        raise Refused("the original changed during save; check it")  # never expected
    return {"ok": True, "bundle": str(dest), "manifest": manifest,
            "original_unchanged": True}


# ---- check -------------------------------------------------------------------

def check(bundle: Path, filled: Path) -> tuple[int, dict]:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("version") != 1:
        raise BadInput("unsupported manifest version")
    template = bundle / Path(manifest["template"]).name
    fmt = manifest["format"]
    if _format_of(filled) != fmt:
        raise BadInput(f"filled file is not .{fmt}")
    problems = []
    want, got = LOCKS[fmt](template), LOCKS[fmt](filled)
    for key in want:
        if want[key] != got.get(key):
            problems.append({"kind": "layout_changed", "what": key,
                             "template": want[key], "filled": got.get(key)})
    for loc, text in segments(fmt, filled):
        for m in TOKEN_RE.finditer(text):
            problems.append({"kind": "unfilled_token", "token": m.group(0), "location": loc})
    return (1 if problems else 0), {"ok": not problems, "problems": problems}


def main(argv=None) -> int:
    if callable(reconfigure := getattr(sys.stdout, "reconfigure", None)):
        reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose")
    p.add_argument("source")
    p.add_argument("--field", action="append", default=[], metavar="NAME=EXAMPLE")
    p.add_argument("--title")
    p.add_argument("--instructions")
    p.add_argument("--notes", choices=("flag", "replace", "strip"), default="flag",
                   help="speaker notes naming an example: flag (block, default), "
                        "replace (reviewed: swap examples only) or strip (blank all notes)")
    p.add_argument("--out", help="write the proposal JSON here as well")
    s = sub.add_parser("save")
    s.add_argument("proposal")
    s.add_argument("--slug", required=True)
    s.add_argument("--approve", metavar="TOKEN")
    s.add_argument("--home")
    s.add_argument("--preview", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("bundle")
    c.add_argument("filled")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "propose":
            proposal = build_proposal(Path(args.source), args.field, args.title,
                                      args.instructions, args.notes)
            if args.out:
                Path(args.out).write_text(json.dumps(proposal, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
            blocking = any(f["blocking"] for f in proposal["findings"])
            return _emit(proposal, 1 if blocking else 0)
        if args.cmd == "save":
            return _emit(save(Path(args.proposal), args.slug, args.approve, args.home,
                              args.preview), 0)
        code, report = check(Path(args.bundle), Path(args.filled))
        return _emit(report, code)
    except Refused as exc:
        return _emit({"ok": False, "refused": str(exc)}, 1)
    except (BadInput, FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        return _emit({"ok": False, "error": str(exc)}, 2)


if __name__ == "__main__":
    sys.exit(main())
