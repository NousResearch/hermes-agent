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
proposal or a changed source is refused. The token has no secret, so save
reruns every blocking check against the source instead of trusting the stored
findings. It copies SOURCE into a staging dir under ``<home>/office-templates/``
(refused when that folder is a symlink), replaces every example with
``{{NAME}}``, clears document properties, drops the first-page thumbnail image,
scans every XML part of the copy (nested embeddings too, raw and with runs
joined) for any example, case-insensitively, checks the manifest and slug the
same way, and confirms the locked layout survived. Any hit refuses the save and
deletes the staging dir. Oversized or deeply nested packages are refused before
parsing (see the MAX_* limits). Success
publishes ``<home>/office-templates/<slug>/`` with ``manifest.json``
(version 1, title, format, template, fields, instructions, optional preview)
and the sanitized copy. ``<home>`` is ``--home``, else ``$HERMES_HOME``, else
``~/.hermes``. The original is hashed before and after and never opened for
writing.

``check`` compares a filled file against the bundle: locked layout unchanged
and no ``{{token}}`` left in any part (charts, comments and formulas too).

Fields are replaced in one pass: where examples overlap (``Jane`` and
``Jane Doe``) the longest wins, one value given to two fields is refused, and
a field that ends up with no token, or a token the fill helper cannot reach
(pptx_from_template.py fills slides, tables, notes, masters and layouts),
blocks the save. Fill with the format's own helper first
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
# Resource limits. Every package is opened in memory by python-pptx/docx/openpyxl
# and every XML part is scanned as text, so oversized or deeply nested input is
# refused before anything is parsed.
MAX_SOURCE_BYTES = 256 * 1024 * 1024     # file on disk
MAX_UNCOMPRESSED = 256 * 1024 * 1024     # sum of declared member sizes, per package
MAX_MEMBERS = 10_000
MAX_XML_PART = 32 * 1024 * 1024          # one XML part, uncompressed
MAX_SCAN_TOTAL = 128 * 1024 * 1024       # all XML scanned, nested packages included
MAX_DEPTH = 3                            # package -> embedded package -> ...
MAX_JSON_BYTES = 4 * 1024 * 1024         # proposal / manifest files read back
# What the Desktop gallery (plugins/office-templates) accepts; a manifest outside
# these limits is hidden there, or cut off mid-instructions.
GALLERY_MAX_FIELDS = 32
GALLERY_MAX_TITLE = 120
GALLERY_MAX_INSTRUCTIONS = 2000
GALLERY_MAX_PREVIEW = 2 * 1024 * 1024
_THUMBNAIL = re.compile(r"^docProps/thumbnail\.[A-Za-z0-9]+$")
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
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, what: str) -> dict:
    if path.stat().st_size > MAX_JSON_BYTES:
        raise BadInput(f"{what} {path} is larger than {MAX_JSON_BYTES} bytes")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise BadInput(f"{what} {path} is not a JSON object")
    return data


def _check_package(zf: zipfile.ZipFile, label: str) -> None:
    """Refuse a package whose declared sizes exceed the limits, before reading it."""
    infos = zf.infolist()
    if len(infos) > MAX_MEMBERS:
        raise Refused(f"{label} has {len(infos)} parts (limit {MAX_MEMBERS})")
    total = 0
    for info in infos:
        total += info.file_size
        if info.filename.endswith((".xml", ".rels", ".vml")) and info.file_size > MAX_XML_PART:
            raise Refused(f"{label} part {info.filename} is {info.file_size} bytes "
                          f"uncompressed (limit {MAX_XML_PART}); not scanned")
    if total > MAX_UNCOMPRESSED:
        raise Refused(f"{label} unpacks to {total} bytes (limit {MAX_UNCOMPRESSED})")


def preflight(path: Path) -> None:
    """Size checks on the source before any library loads it into memory."""
    if not path.is_file():
        raise BadInput(f"{path} is not a file")
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise Refused(f"{path.name} is larger than {MAX_SOURCE_BYTES} bytes")
    try:
        with zipfile.ZipFile(path) as zf:
            _check_package(zf, path.name)
    except zipfile.BadZipFile as exc:
        raise BadInput(f"{path.name} is not an Office package: {exc}") from exc


def _format_of(path: Path) -> str:
    fmt = FORMATS.get(path.suffix.lower())
    if fmt is None:
        raise BadInput(f"unsupported file type {path.suffix!r}; use .pptx, .docx or .xlsx")
    return fmt


# ---- text segments per format: (location, text, editable) -------------------

def _pptx_frames(prs):
    # The same walk pptx_from_template.py fills, so every token made here is fillable.
    from pptx_edit import iter_deck_text_frames
    yield from iter_deck_text_frames(prs)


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
    Plan(fields)  # one value mapped to two fields is refused up front
    return fields


def _xml_parts(package, prefix: str = "", depth: int = 0, budget: list | None = None):
    """Yield (part, raw XML) for every XML-ish part, recursing into embedded Office
    packages, one part in memory at a time. Refuses past the size and depth limits."""
    budget = [MAX_SCAN_TOTAL] if budget is None else budget
    src = package if isinstance(package, Path) else io.BytesIO(package)
    with zipfile.ZipFile(src) as zf:
        _check_package(zf, prefix.rstrip(":") or "package")
        for info in zf.infolist():
            name = info.filename
            if name.endswith((".xml", ".rels", ".vml")):
                budget[0] -= info.file_size
                if budget[0] < 0:
                    raise Refused(f"more than {MAX_SCAN_TOTAL} bytes of XML to scan; "
                                  "refused rather than scanned partially")
                yield prefix + name, zf.read(info).decode("utf-8", "replace")
                continue
            with zf.open(info) as fh:
                if fh.read(4) != b"PK\x03\x04":
                    continue
            if depth + 1 > MAX_DEPTH:
                raise Refused(f"{prefix}{name} nests Office packages deeper than {MAX_DEPTH}")
            yield from _xml_parts(zf.read(info), f"{prefix}{name}::", depth + 1, budget)


# Paragraph-like ends become line breaks; every other tag joins its neighbours, so
# a word split across runs ("AC</a:t></a:r><a:r><a:t>ME") reads back as "ACME".
_BREAK_TAGS = re.compile(r"</(?:\w+:)?(?:p|si|is|tc|c|row|txBody|comment)>"
                         r"|<(?:\w+:)?(?:br|cr|tab)\b[^>]*/>")
_ANY_TAG = re.compile(r"<[^>]*>")


def _flat_text(raw: str) -> str:
    return html.unescape(_ANY_TAG.sub("", _BREAK_TAGS.sub("\n", raw)))


def text_hits(text: str, examples: list[str]) -> list[str]:
    """Examples (case-insensitive) and distinctive name words found in text."""
    lowered = text.casefold()
    hits = [ex for ex in examples if ex.casefold() in lowered]
    hits += [w for w in name_words(examples)
             if re.search(rf"(?<![^\W\d_]){re.escape(w)}(?![^\W\d_])", text, re.IGNORECASE)]
    return hits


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


def residue(package: Path, examples: list[str]) -> list[dict]:
    """Every example or name word left in any part: in attribute values and raw
    text (unescaped) and in the run-joined text, so split runs cannot hide one."""
    hits = []
    for part, raw in _xml_parts(package):
        found = set(text_hits(html.unescape(raw), examples))
        found.update(text_hits(_flat_text(raw), examples))
        hits += [{"part": part, "example": ex} for ex in sorted(found)]
    return hits


class Plan:
    """One replacement pass for every field at once: at each position the longest
    example wins (``Jane Doe`` before ``Jane``), and existing ``{{tokens}}`` are
    matched first and kept, so inserted tokens are never rescanned."""

    def __init__(self, fields: dict[str, list[str]]):
        self.owner: dict[str, str] = {}
        for name, examples in fields.items():
            for ex in examples:
                if self.owner.setdefault(ex, name) != name:
                    raise BadInput(f"{ex!r} is an example of both {self.owner[ex]!r} and "
                                   f"{name!r}; give each value to one field only")
        alts = "|".join(re.escape(ex) for ex in sorted(self.owner, key=len, reverse=True))
        self.rx = re.compile(r"\{\{\s*[A-Za-z0-9_.-]+\s*\}\}|" + alts)

    def matches(self, text: str):
        """(start, end, field name) of every example the pass replaces."""
        return [(m.start(), m.end(), self.owner[m.group(0)])
                for m in self.rx.finditer(text) if m.group(0) in self.owner]

    def sub(self, text: str) -> str:
        return self.rx.sub(lambda m: f"{{{{{self.owner[m.group(0)]}}}}}"
                           if m.group(0) in self.owner else m.group(0), text)

    def apply_runs(self, runs) -> int:
        """Replace in a paragraph's runs: a match inside one run keeps that run's
        formatting; one spanning runs goes into the run where it starts."""
        runs = list(runs)
        found = self.matches("".join(r.text for r in runs))
        for start, end, name in reversed(found):
            pos, first = 0, True
            for run in runs:
                text = run.text
                r_start, r_end = pos, pos + len(text)
                pos = r_end
                if r_end <= start or r_start >= end:
                    continue
                cs, ce = max(start, r_start) - r_start, min(end, r_end) - r_start
                run.text = text[:cs] + (f"{{{{{name}}}}}" if first else "") + text[ce:]
                first = False
        return len(found)


def package_tokens(package: Path) -> list[dict]:
    """Every ``{{token}}`` in any part (charts, comments, formulas, nested packages
    too), in attribute values and raw text and with runs joined."""
    found = []
    for part, raw in _xml_parts(package):
        names = {m.group(0) for text in (html.unescape(raw), _flat_text(raw))
                 for m in TOKEN_RE.finditer(text)}
        found += [{"part": part, "token": t} for t in sorted(names)]
    return found


def token_findings(copy: Path, fmt: str, fields) -> list[dict]:
    """A sanitized copy is only reusable when every field became a token and every
    token sits where the format's fill helper reaches. Package-wide occurrences
    beyond the fillable text (a chart title, a comment, a group shape) block."""
    reachable: dict[str, int] = {}
    for _, text in segments(fmt, copy):
        for m in TOKEN_RE.finditer(text):
            reachable[m.group(1)] = reachable.get(m.group(1), 0) + 1
    everywhere: dict[str, list[str]] = {}
    for part, raw in _xml_parts(copy):
        for m in TOKEN_RE.finditer(_flat_text(raw)):
            everywhere.setdefault(m.group(1), []).append(part)
    findings = [{"kind": "field_lost", "field": name, "blocking": True,
                 "detail": f"no {{{{{name}}}}} is left in the copy after sanitizing; another "
                           "field's example covers every occurrence of this one"}
                for name in fields if not reachable.get(name)]
    findings += [{"kind": "unfillable_token", "field": name, "location": ", ".join(sorted(set(parts))),
                  "blocking": True,
                  "detail": f"{{{{{name}}}}} occurs {len(parts)} times in "
                            f"{', '.join(sorted(set(parts)))} but the fill helper reaches "
                            f"{reachable.get(name, 0)} (charts, comments, formulas and grouped "
                            "shapes stay unfilled); remove it from a working copy first"}
                 for name, parts in everywhere.items() if len(parts) > reachable.get(name, 0)]
    return findings


def _field_hits(fields, segs):
    report, findings = [], []
    plan = Plan(fields)
    for name, examples in fields.items():
        where = []
        for loc, text in segs:
            hits = [text[s:e] for s, e, owner in plan.matches(text) if owner == name]
            where += [{"location": loc, "example": ex, "count": hits.count(ex)}
                      for ex in examples if ex in hits]
        report.append({"name": name, "token": f"{{{{{name}}}}}", "examples": examples,
                       "occurrences": where})
        if not where:
            findings.append({"kind": "field_not_found", "field": name, "blocking": True,
                             "detail": f"no example of {name!r} occurs in the visible text "
                                       "on its own (a longer example of another field may "
                                       "cover it)"})
        for loc, text in segs:
            rest = plan.rx.sub("", text)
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
        sanitize(fmt, copy, fields, notes_policy)
        hits = residue(copy, examples)
        tokens = token_findings(copy, fmt, fields)
    return tokens + [{"kind": "residue_after_sanitize", "location": h["part"], "blocking": True,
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


def _summarize_lock(value) -> str:
    """A bounded description of one lock: lists become in-order counts per distinct
    value ("Title and Content x12"), so a long deck does not grow the instructions
    past what the gallery shows. ``check`` still compares the full per-slide list."""
    if not isinstance(value, list) or len(value) <= 4:
        return str(value)
    counts: dict[str, int] = {}
    for item in value:
        counts[str(item)] = counts.get(str(item), 0) + 1
    shown = [f"{k} x{n}" if n > 1 else k for k, n in list(counts.items())[:8]]
    more = f", +{len(counts) - 8} more" if len(counts) > 8 else ""
    return f"{len(value)} in the template's order ({', '.join(shown)}{more})"


def _manifest_findings(title: str, instructions: str, examples: list[str]) -> list[dict]:
    """The manifest is shown in the gallery as-is, so it must be as clean as the copy
    and fit what the gallery accepts."""
    findings = []
    for what, text in (("title", title), ("instructions", instructions)):
        hits = text_hits(text, examples)
        if hits:
            findings.append({"kind": "example_in_manifest", "location": what, "blocking": True,
                             "examples": hits,
                             "detail": f"the manifest {what} names {', '.join(map(repr, hits))}; "
                                       f"propose again with a neutral --{what}"})
    if len(instructions) > GALLERY_MAX_INSTRUCTIONS:
        findings.append({"kind": "instructions_too_long", "location": "instructions",
                         "blocking": True,
                         "detail": f"instructions are {len(instructions)} characters; the "
                                   f"gallery shows {GALLERY_MAX_INSTRUCTIONS}, so shorten "
                                   "--instructions"})
    return findings


def _instructions(user: str, fmt: str, locks: dict, tone_rules: list[str],
                  fields: list[dict]) -> str:
    fill = {"pptx": "scripts/pptx_from_template.py TEMPLATE OUT --values values.json",
            "docx": "scripts/docx_template.py TEMPLATE values.json OUT --strict",
            "xlsx": "scripts/xlsx_edit.py TEMPLATE --out OUT --set CELL=VALUE"}[fmt]
    lock_lines = "; ".join(f"{k}: {_summarize_lock(v)}" for k, v in locks.items())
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


def gating_findings(source: Path, fmt: str, fields, notes_policy, title: str,
                    instructions: str, segs=None) -> list[dict]:
    """Every finding computed from the source itself. ``save`` reruns this rather
    than trusting the findings stored in the proposal file."""
    segs = segments(fmt, source) if segs is None else segs
    examples = [ex for exs in fields.values() for ex in exs]
    findings = _field_hits(fields, segs)[1]
    findings += _notes_findings(fields, segs, notes_policy)
    hidden = sorted({loc.split("!")[0] for loc, _ in segs if loc.lower().endswith("hidden)")})
    findings += [{"kind": "hidden_sheet", "location": sheet, "blocking": False,
                  "detail": f"hidden sheet {sheet!r} travels with the template; check it "
                            "holds nothing client-specific"} for sheet in hidden]
    findings += _part_findings(source, fmt, fields, notes_policy)
    findings += _manifest_findings(title, instructions, examples)
    return findings


def build_proposal(source: Path, field_pairs, title, user_instructions, notes_policy) -> dict:
    fmt = _format_of(source)
    preflight(source)
    fields = _parse_fields(field_pairs)
    if len(fields) > GALLERY_MAX_FIELDS:
        raise BadInput(f"{len(fields)} fields; the template gallery lists at most "
                       f"{GALLERY_MAX_FIELDS}, so merge or drop some")
    if title is not None and not (0 < len(title.strip()) <= GALLERY_MAX_TITLE):
        raise BadInput(f"--title must be 1 to {GALLERY_MAX_TITLE} characters")
    title = (title or source.stem).strip()[:GALLERY_MAX_TITLE]
    examples = [ex for exs in fields.values() for ex in exs]
    segs = segments(fmt, source)
    field_report = _field_hits(fields, segs)[0]
    locks = LOCKS[fmt](source)
    tone_rules = tone(segs, examples)
    instructions = _instructions(user_instructions or "", fmt, locks, tone_rules, field_report)
    proposal = {
        "source": str(source.resolve()), "source_sha256": _sha(source), "format": fmt,
        "title": title, "notes_policy": notes_policy,
        "fields": field_report, "locked_layout": locks, "tone": tone_rules,
        "candidates": _candidates(segs, examples),
        "findings": gating_findings(source, fmt, fields, notes_policy, title, instructions,
                                    segs),
        "instructions": instructions,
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
    plan = Plan(fields)
    prs = Presentation(path)
    for where, tf in _pptx_frames(prs):
        if notes_policy == "strip" and where.endswith(" notes"):
            tf.text = ""
            continue
        for para in tf.paragraphs:
            plan.apply_runs(para.runs)
    _clear_core(prs.core_properties)
    _scrub_app_props(prs.part.package)
    prs.save(path)


def _sanitize_docx(path: Path, fields: dict[str, list[str]], _notes) -> None:
    from docx import Document
    plan = Plan(fields)
    doc = Document(path)
    for _, para in _docx_paragraphs(doc):
        plan.apply_runs(para.runs)
    _clear_core(doc.core_properties)
    _scrub_app_props(doc.part.package)
    doc.save(path)


def _sanitize_xlsx(path: Path, fields, _notes) -> None:
    from openpyxl import load_workbook
    plan = Plan(fields)
    wb = load_workbook(path)
    for _, cell in _xlsx_cells(wb):
        cell.value = plan.sub(cell.value)
    _clear_core(wb.properties)
    wb.save(path)


SANITIZERS = {"pptx": _sanitize_pptx, "docx": _sanitize_docx, "xlsx": _sanitize_xlsx}

_THUMB_REL = re.compile(r"<Relationship\b[^>]*\bTarget=\"/?docProps/thumbnail\.[A-Za-z0-9]+\""
                        r"[^>]*/>")
_THUMB_OVERRIDE = re.compile(r"<Override\b[^>]*\bPartName=\"/docProps/thumbnail\.[A-Za-z0-9]+\""
                             r"[^>]*/>")


def _drop_thumbnail(path: Path) -> None:
    """Office saves a picture of page/slide 1 as docProps/thumbnail.*, client name
    and all, and no text scan can see into it: remove the part and its references."""
    with zipfile.ZipFile(path) as zin:
        if not any(_THUMBNAIL.match(n) for n in zin.namelist()):
            return
        rebuilt = path.with_name(path.name + ".tmp")
        with zipfile.ZipFile(rebuilt, "w") as zout:
            for info in zin.infolist():
                if _THUMBNAIL.match(info.filename):
                    continue
                body = zin.read(info)
                if info.filename == "_rels/.rels":
                    body = _THUMB_REL.sub("", body.decode("utf-8")).encode("utf-8")
                elif info.filename == "[Content_Types].xml":
                    body = _THUMB_OVERRIDE.sub("", body.decode("utf-8")).encode("utf-8")
                zout.writestr(info, body, compress_type=info.compress_type)
    os.replace(rebuilt, path)


def sanitize(fmt: str, path: Path, fields, notes_policy) -> None:
    SANITIZERS[fmt](path, fields, notes_policy)
    _drop_thumbnail(path)


def _home(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    env = os.environ.get("HERMES_HOME")
    return Path(env) if env else Path.home() / ".hermes"


def _load_proposal(path: Path, token: str | None) -> dict:
    """Check the proposal file itself; nothing here reads the source document."""
    proposal = _read_json(path, "proposal")
    if not token:
        raise BadInput("not saved: show the proposal to the user and pass --approve "
                       f"{proposal.get('approval_token')} only after they approve it")
    if approval_token(proposal) != proposal.get("approval_token"):
        raise BadInput("proposal was edited after it was generated; run propose again")
    if token != proposal["approval_token"]:
        raise BadInput("--approve does not match this proposal's approval_token")
    fmt = proposal["format"]
    if fmt not in SANITIZERS or _format_of(Path(proposal["source"])) != fmt:
        raise BadInput("proposal format does not match the source; run propose again")
    fields = {f["name"]: f["examples"] for f in proposal["fields"]}
    if not fields or len(fields) > GALLERY_MAX_FIELDS or not all(
            NAME_RE.match(n) and ex and all(isinstance(e, str) and e.strip() for e in ex)
            for n, ex in fields.items()):
        raise BadInput("proposal fields are not valid; run propose again")
    if proposal.get("notes_policy") not in ("flag", "replace", "strip"):
        raise BadInput("proposal notes policy is not valid; run propose again")
    return proposal


def _vet_snapshot(snapshot: Path, proposal: dict, fields) -> None:
    """Every source check runs on the one copy ``save`` publishes from, so a
    document saved by another program mid-run can never slip past them."""
    if _sha(snapshot) != proposal["source_sha256"]:
        raise BadInput("source file changed or moved since the proposal; run propose again")
    preflight(snapshot)
    # The token only proves the file is unchanged since it was written, and anyone
    # can recompute it, so every blocking check is rerun here from the source bytes.
    findings = gating_findings(snapshot, proposal["format"], fields,
                               proposal["notes_policy"], str(proposal.get("title", "")),
                               str(proposal.get("instructions", "")))
    blocking = [f for f in findings if f.get("blocking")]
    if blocking:
        raise Refused(json.dumps({"blocking_findings": blocking}, ensure_ascii=False))


def _templates_root(home: Path) -> Path:
    """``<home>/office-templates``, refused when it is a symlink or not a directory:
    the gallery ignores a symlinked root, and writes would land outside the profile."""
    root = home / "office-templates"
    if root.is_symlink():
        raise BadInput(f"{root} is a symlink; templates are only saved inside the "
                       "profile home itself")
    if root.exists() and not root.is_dir():
        raise BadInput(f"{root} is not a directory")
    root.mkdir(parents=True, exist_ok=True)
    if root.resolve() != home.resolve() / "office-templates":
        raise BadInput(f"{root} resolves outside {home}")
    return root


def _render_preview(template: Path, stage: Path) -> str | None:
    from pptx_render import find_tools, render
    if find_tools()[2]:
        return None
    out = render(str(template), str(stage / ".render"), "page", 60)
    files = out.get("files") or []
    if not files or Path(files[0]).stat().st_size > GALLERY_MAX_PREVIEW:
        shutil.rmtree(stage / ".render", ignore_errors=True)
        return None  # the gallery refuses previews over its size cap
    shutil.move(files[0], stage / "preview.png")
    shutil.rmtree(stage / ".render", ignore_errors=True)
    return "preview.png"


def save(proposal_path: Path, slug: str, token: str | None, home_arg, want_preview) -> dict:
    if not SLUG_RE.match(slug):
        raise BadInput("slug must be lowercase letters, digits and dashes")
    proposal = _load_proposal(proposal_path, token)
    source = Path(proposal["source"])
    fields = {f["name"]: f["examples"] for f in proposal["fields"]}
    examples = [ex for exs in fields.values() for ex in exs]
    if text_hits(slug.replace("-", " "), examples) or text_hits(slug, examples):
        raise BadInput("the slug names an example value; pick a neutral slug")
    if not source.is_file():
        raise BadInput("source file changed or moved since the proposal; run propose again")
    root = _templates_root(_home(home_arg))
    dest = root / slug
    if dest.exists() or dest.is_symlink():
        raise BadInput(f"{dest} already exists; pick another slug or delete it yourself")
    before = proposal["source_sha256"]
    stage = Path(tempfile.mkdtemp(prefix=f".staging-{slug}-", dir=root))
    try:
        template = stage / f"{slug}.{proposal['format']}"
        shutil.copyfile(source, template)  # the only read of the original
        _vet_snapshot(template, proposal, fields)
        sanitize(proposal["format"], template, fields, proposal["notes_policy"])
        left = residue(template, examples)
        if left:
            raise Refused(json.dumps({"residue_in_copy": left}, ensure_ascii=False))
        unfillable = token_findings(template, proposal["format"], fields)
        if unfillable:
            raise Refused(json.dumps({"template_fields": unfillable}, ensure_ascii=False))
        if LOCKS[proposal["format"]](template) != proposal["locked_layout"]:
            raise Refused("locked layout changed while sanitizing; nothing saved")
        manifest = {"version": 1, "title": proposal["title"], "format": proposal["format"],
                    "template": template.name, "fields": list(fields),
                    "instructions": proposal["instructions"]}
        preview = _render_preview(template, stage) if want_preview else None
        if preview:
            manifest["preview"] = preview
        text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        if text_hits(text, examples):
            raise Refused(json.dumps({"residue_in_manifest": text_hits(text, examples)},
                                     ensure_ascii=False))
        (stage / "manifest.json").write_text(text, encoding="utf-8")
        if not source.is_file() or _sha(source) != before:
            raise Refused("the original changed during save; nothing saved, "
                          "run propose again")
        os.rename(stage, dest)  # fails rather than replacing if dest appeared meanwhile
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    return {"ok": True, "bundle": str(dest), "manifest": manifest,
            "original_unchanged": True}


# ---- check -------------------------------------------------------------------

def check(bundle: Path, filled: Path) -> tuple[int, dict]:
    manifest = _read_json(bundle / "manifest.json", "manifest")
    if manifest.get("version") != 1:
        raise BadInput("unsupported manifest version")
    template = bundle / Path(manifest["template"]).name
    fmt = manifest["format"]
    if _format_of(filled) != fmt:
        raise BadInput(f"filled file is not .{fmt}")
    preflight(template)
    preflight(filled)
    problems = []
    want, got = LOCKS[fmt](template), LOCKS[fmt](filled)
    for key in want:
        if want[key] != got.get(key):
            problems.append({"kind": "layout_changed", "what": key,
                             "template": want[key], "filled": got.get(key)})
    problems += [{"kind": "unfilled_token", "token": t["token"], "location": t["part"]}
                 for t in package_tokens(filled)]
    return (1 if problems else 0), {"ok": not problems, "problems": problems}


def _refuse_source_alias(out: Path, source: Path) -> None:
    """``propose`` never writes the original: refuse an --out that is the source,
    a symlink to it, or a hard link to the same file."""
    same = out.resolve() == source.resolve()
    if not same and out.exists() and source.exists():
        same = os.path.samefile(out, source)
    if same:
        raise BadInput(f"--out {out} is the source document; write the proposal elsewhere")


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
            if args.out:
                _refuse_source_alias(Path(args.out), Path(args.source))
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
