#!/usr/bin/env python3
# MIT License. Part of the Hermes microsoft-office skill.
"""Build a brief, a workbook and a deck from one versioned fact table.

Usage:
  handoff_pack.py build pack.json --out-dir out/ [--force]
  handoff_pack.py check pack.json --out-dir out/

pack.json (paths relative to it):
{
  "version": "2026-12-14.1",
  "sources": {"1": {"url": "https://example.com/pilot", "title": "Pilot results"}},
  "facts": [
    {"id": "handling_time", "case": "C-101", "claim": "Ticket handling time",
     "value": -32, "unit": "%", "as_of": "2026-10-01", "source": "1",
     "maturity": "pilot",
     "caveat": "Six-week pilot at one site; not a production result."}
  ],
  "brief": "brief.template.md",   # optional; Markdown with {{fact:ID}} tokens
  "deck": "deck.template.json"    # optional; pptx_create.py spec, {{fact:ID}}
}                                 # tokens in text, optional "facts": [IDs]

Every token renders the same text everywhere: ``-32% (as of 2026-10-01)[1]``.
Outputs: facts.xlsx (Facts sheet + chart + Sources sheet), brief.md (with a
Sources block report_export.py can turn into Word/PDF), deck.pptx (each
slide's speaker notes carry case ID, claim, value, source and caveat for its
facts, plus a Sources slide), and handoff.manifest.json.

build regenerates only the outputs whose inputs changed. An affected output
edited by hand since the last build is a conflict: exit 2, nothing written
(``--force`` overwrites). Changed outputs are written to a staging folder
first; a writer that fails (a missing slide image, say) exits 2 and leaves
the delivered files and manifest as they were. After building, check runs;
any disagreement between the fact table and an output, a slide presenting a
pilot-stage fact as production, or a Verified badge on a slide whose fact
lacks a case ID makes it exit 1 with ``deliverable: false``.

The deck check finds each template slide by its PowerPoint slide ID (kept
when slides are reordered), so it does not trust the editable speaker notes
to say which facts a slide carries.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TOKEN = re.compile(r"\{\{fact:([\w.-]+)\}\}")
EARLY_STAGES = {"pilot", "trial", "prototype", "experiment", "proposed", "preliminary"}
PRODUCTION_WORDS = re.compile(
    r"\b(in production|production|rolled out|deployed|at scale|company-wide|"
    r"generally available|enterprise-wide)\b", re.IGNORECASE)
# A production phrase counts as a claim unless its clause negates or defers it:
# "not in production", "pre-production", "before it is deployed".
NEGATION = re.compile(r"\b(not|no|never|without|yet to|before|until|pre|ahead of|instead of)\b"
                      r"|n't\b", re.IGNORECASE)
CLAUSE_BREAK = re.compile(r"[.;:,()\[\]!?\n—–]")
# A slide that sets stages side by side ("Pilot versus production") is a
# comparison; on any other slide a figure-less production line speaks for it all.
COMPARISON = re.compile(r"\b(vs\.?|versus|compared (with|to)|against|relative to)\b", re.IGNORECASE)
BADGE = "handoff-badge"
OUTPUTS = {"workbook": "facts.xlsx", "brief": "brief.md", "deck": "deck.pptx"}
MANIFEST = "handoff.manifest.json"


class PackError(Exception):
    pass


# ── fact table ───────────────────────────────────────────────────────────────

def load_pack(path):
    with open(path, encoding="utf-8") as fh:
        pack = json.load(fh)
    base = os.path.dirname(os.path.abspath(path))
    facts, errors = {}, []
    for fact in pack.get("facts", []):
        fid = fact.get("id")
        if not fid or fid in facts:
            errors.append(f"fact id missing or duplicated: {fid!r}")
        elif str(fact.get("source")) not in pack.get("sources", {}):
            errors.append(f"fact {fid} cites unknown source {fact.get('source')!r}")
        elif "value" not in fact:
            errors.append(f"fact {fid} has no value")
        facts[fid] = fact
    if errors:
        raise PackError("; ".join(errors))
    pack["facts_by_id"] = facts
    for key in ("brief", "deck"):
        if pack.get(key):
            with open(os.path.join(base, pack[key]), encoding="utf-8") as fh:
                pack[key + "_text"] = fh.read()
    return pack


def value_text(fact):
    value = fact["value"]
    if isinstance(value, float):
        value = f"{value:g}"
    return f"{value}{fact.get('unit', '')}"


def fact_text(fact):
    return f"{value_text(fact)} (as of {fact.get('as_of', 'undated')})[{fact['source']}]"


def _render(text, facts):
    def sub(m):
        if m.group(1) not in facts:
            raise PackError(f"unknown fact token {{{{fact:{m.group(1)}}}}}")
        return fact_text(facts[m.group(1)])
    return TOKEN.sub(sub, text)


def _digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def _sources_for(pack, ids):
    return {str(pack["facts_by_id"][i]["source"]) for i in ids}


def deck_spec(pack):
    return json.loads(pack["deck_text"]) if pack.get("deck_text") else None


def slide_fact_ids(spec):
    ids = list(spec.get("facts", []))
    for found in TOKEN.findall(json.dumps(spec)):
        if found not in ids:
            ids.append(found)
    return ids


def output_inputs(pack):
    """name -> (fact ids used, input digest) for every output the pack asks for."""
    facts, sources = pack["facts_by_id"], pack["sources"]
    used = {"workbook": list(facts)}
    if pack.get("brief_text"):
        used["brief"] = list(dict.fromkeys(TOKEN.findall(pack["brief_text"])))
    if pack.get("deck_text"):
        slides = deck_spec(pack)["slides"]
        for s in slides:  # refuse an unbound chart value before anything is written
            chart_bindings(s)
        used["deck"] = [i for s in slides for i in slide_fact_ids(s)]
    out = {}
    for name, ids in used.items():
        ids = list(dict.fromkeys(ids))
        missing = [i for i in ids if i not in facts]
        if missing:
            raise PackError(f"{name} uses unknown fact(s): {missing}")
        template = pack.get(name + "_text", "")
        rows = [facts[i] for i in ids]
        srcs = {s: sources[s] for s in sorted(_sources_for(pack, ids))}
        extra = {}
        if name == "workbook":  # its Chart, Sources and About sheets read these too
            extra = {"chart": chart_fact_ids(pack), "sources": sources,
                     "version": pack.get("version", "")}
        out[name] = (ids, _digest(template, rows, srcs, extra))
    return out


# ── writers ──────────────────────────────────────────────────────────────────

_HEADER = ["ID", "Case", "Claim", "Value", "Unit", "As of", "Maturity", "Caveat",
           "Source", "Source URL"]


def chart_fact_ids(pack):
    """The pack's "chart" list, else the numeric facts sharing the most common unit."""
    facts = pack["facts_by_id"]
    if pack.get("chart"):
        return [i for i in pack["chart"] if i in facts]
    numeric = [f for f in facts.values() if isinstance(f["value"], (int, float))]
    if not numeric:
        return []
    units = [f.get("unit", "") for f in numeric]
    unit = max(units, key=units.count)
    return [f["id"] for f in numeric if f.get("unit", "") == unit]


def _chart_sheet(pack):
    ids = chart_fact_ids(pack)
    facts = pack["facts_by_id"]
    unit = facts[ids[0]].get("unit", "").strip() if ids else ""
    rows = [[{"value": "ID", "bold": True}, {"value": f"Value ({unit})" if unit else "Value", "bold": True}]]
    rows += [[i, facts[i]["value"]] for i in ids]
    spec = {"name": "Chart", "rows": rows, "column_widths": {"A": 20, "B": 14}}
    if ids:
        spec["charts"] = [{"type": "bar", "title": f"Fact table {pack.get('version', '')}",
                           "data": f"B1:B{len(ids) + 1}", "categories": f"A2:A{len(ids) + 1}",
                           "anchor": f"A{len(ids) + 3}"}]
    return spec


def write_workbook(pack, path):
    from openpyxl import Workbook
    from xlsx_create import build_sheet
    facts, sources = list(pack["facts_by_id"].values()), pack["sources"]
    rows = [[{"value": h, "bold": True} for h in _HEADER]]
    for f in facts:
        url = sources[str(f["source"])]["url"]
        rows.append([f["id"], f.get("case", ""), f.get("claim", ""), f["value"], f.get("unit", ""),
                     f.get("as_of", ""), f.get("maturity", ""), f.get("caveat", ""),
                     str(f["source"]), {"value": url, "hyperlink": url}])
    widths = dict(zip("ABCDEFGHIJ", (18, 9, 28, 9, 7, 12, 12, 48, 8, 36)))
    facts_sheet = {"name": "Facts", "rows": rows, "freeze_panes": "A2", "column_widths": widths}
    src_rows = [[{"value": "Source", "bold": True}, {"value": "Title", "bold": True},
                 {"value": "URL", "bold": True}]]
    for sid, src in sorted(sources.items()):
        src_rows.append([sid, src.get("title", ""), {"value": src["url"], "hyperlink": src["url"]}])
    wb = Workbook()
    wb.remove(wb.active)
    for spec in (facts_sheet, _chart_sheet(pack), {"name": "Sources", "rows": src_rows},
                 {"name": "About", "rows": [["Fact table version", pack.get("version", "")]]}):
        build_sheet(wb.create_sheet(spec["name"]), spec)
    facts_ws = wb["Facts"]  # print the whole table on one page width
    facts_ws.page_setup.orientation = "landscape"
    facts_ws.sheet_properties.pageSetUpPr.fitToPage = True
    facts_ws.page_setup.fitToWidth, facts_ws.page_setup.fitToHeight = 1, 0
    for chart in wb["Chart"]._charts:  # one series: no legend; labels clear of negative bars
        chart.x_axis.tickLblPos = "low"
        chart.legend = None
    wb.save(path)


def sources_block(pack, ids):
    lines = ["## Sources", ""]
    for sid in sorted(_sources_for(pack, ids), key=int):
        src = pack["sources"][sid]
        lines.append(f"[{sid}] {src['url']} — {src.get('title', '')}".rstrip(" —"))
    return "\n".join(lines) + "\n"


def write_brief(pack, path, ids):
    body = _render(pack["brief_text"], pack["facts_by_id"]).rstrip() + "\n\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body + sources_block(pack, ids))


def chart_bindings(spec):
    """[chart][series] -> the fact id behind each plotted value of a template slide.

    Every deck chart value must be a ``{{fact:<id>}}`` token: a literal number
    keeps plotting the old figure after the fact table changes, under labels
    that rebuild correctly around it."""
    out = []
    for cht in spec.get("charts", []):
        series = []
        for name, values in cht.get("series", {}).items():
            ids = []
            for v in values:
                m = TOKEN.fullmatch(v) if isinstance(v, str) else None
                if not m:
                    raise PackError(f"deck chart series {name!r} plots {v!r}, which is not bound to a fact; "
                                    "write {{fact:<id>}} instead")
                ids.append(m.group(1))
            series.append(ids)
        out.append(series)
    return out


def _bind_chart_values(spec, facts):
    """A copy of the template slide whose chart values are the facts' numbers."""
    spec = json.loads(json.dumps(spec))
    for cht, bound in zip(spec.get("charts", []), chart_bindings(spec)):
        for name, ids in zip(list(cht["series"]), bound):
            for fid in ids:
                if fid not in facts or not isinstance(facts[fid]["value"], (int, float)):
                    raise PackError(f"deck chart series {name!r} plots {fid}, which is not a numeric fact")
            cht["series"][name] = [facts[fid]["value"] for fid in ids]
    return spec


def shown_fact_ids(spec):
    """fact id -> how often its figure is printed on the slide (tokens outside notes)."""
    visible = {k: v for k, v in spec.items() if k not in ("facts", "notes")}
    if visible.get("charts"):  # plotted values are numbers, not printed figures; labels still count
        visible["charts"] = [{k: (list(v) if k == "series" else v) for k, v in c.items()}
                             for c in visible["charts"]]
    shown = {}
    for fid in TOKEN.findall(json.dumps(visible)):
        shown[fid] = shown.get(fid, 0) + 1
    return shown


def evidence_lines(pack, fid):
    """The speaker-note lines that carry one fact's case, claim, figure, source and caveat."""
    f = pack["facts_by_id"][fid]
    src = pack["sources"][str(f["source"])]
    lines = [f"- {f.get('case') or 'NO CASE ID'} {fid}: {f.get('claim', '')}: "
             f"{fact_text(f)}, source [{f['source']}] {src.get('title', '')} {src['url']}"]
    if f.get("caveat"):
        lines.append(f"  Do not overstate ({f.get('maturity', 'unstated')}): {f['caveat']}")
    return lines


def evidence_notes(pack, ids, version, shown=()):
    facts, lines = pack["facts_by_id"], [f"Evidence (fact table {version}):"]
    for fid in ids:
        lines += evidence_lines(pack, fid)
    missing = [fid for fid in ids if not facts[fid].get("case")]
    lines.append(f"NOT VERIFIED: no case ID for {', '.join(missing)}" if missing
                 else "Verified: every claim has a case ID")
    lines.append("facts: " + ", ".join(ids))
    if shown:
        lines.append("shown: " + ", ".join(shown))
    return "\n".join(lines)


def _add_badge(slide, prs, cases):
    from pptx.util import Inches, Pt
    box = slide.shapes.add_textbox(Inches(0.4), prs.slide_height - Inches(0.7), Inches(8), Inches(0.5))
    box.name = BADGE
    box.text_frame.text = "Verified: " + ", ".join(cases)
    box.text_frame.paragraphs[0].runs[0].font.size = Pt(16)


def _render_spec(value, facts):
    """Substitute tokens inside the parsed template's strings only."""
    if isinstance(value, str):
        return _render(value, facts)
    if isinstance(value, list):
        return [_render_spec(v, facts) for v in value]
    if isinstance(value, dict):
        # Keys are text too: chart ``series`` keys become the legend labels.
        return {_render(k, facts): _render_spec(v, facts) for k, v in value.items()}
    return value


def deck_template_slides(spec):
    """[(template position, fact ids, shown ids, chart bindings)] for slides that carry facts."""
    return [(n, slide_fact_ids(raw), shown_fact_ids(raw), chart_bindings(raw))
            for n, raw in enumerate(spec["slides"], start=1) if slide_fact_ids(raw)]


def write_deck(pack, path):
    """Write the deck; return the slide map the check uses (template slide -> slide ID)."""
    from pptx_create import build_slide, new_presentation
    spec, facts = deck_spec(pack), pack["facts_by_id"]
    prs = new_presentation(spec)
    all_ids, slide_map = [], []
    for n, raw in enumerate(spec["slides"], start=1):
        ids = slide_fact_ids(raw)
        rendered = _render_spec(_bind_chart_values(raw, facts), facts)
        if ids:
            note = evidence_notes(pack, ids, pack.get("version", ""), shown_fact_ids(raw))
            rendered["notes"] = (rendered.get("notes", "") + "\n\n" + note).strip()
        slide = build_slide(prs, rendered)
        if ids:
            slide_map.append({"template": n, "slide_id": slide.slide_id, "facts": ids})
        if ids and all(facts[i].get("case") for i in ids):
            _add_badge(slide, prs, list(dict.fromkeys(facts[i]["case"] for i in ids)))
        all_ids += ids
    bullets = [{"text": f"[{sid}] {pack['sources'][sid].get('title') or pack['sources'][sid]['url']}",
                "link": pack["sources"][sid]["url"]}
               for sid in sorted(_sources_for(pack, all_ids), key=int)]
    if bullets:
        build_slide(prs, {"layout": "title_content", "title": "Sources", "bullets": bullets})
    prs.save(path)
    return {"slides": slide_map}


# ── check ────────────────────────────────────────────────────────────────────

def check_workbook(pack, path):
    from openpyxl import load_workbook
    wb = load_workbook(path)
    ws, problems = wb["Facts"], []
    rows = {r[0]: r for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}
    for fid, f in pack["facts_by_id"].items():
        row = rows.get(fid)
        url = pack["sources"][str(f["source"])]["url"]
        want = (fid, f.get("case", ""), f.get("claim", ""), f["value"], f.get("unit", ""),
                f.get("as_of", ""), f.get("maturity", ""), f.get("caveat", ""), str(f["source"]), url)
        if row is None:
            problems.append(f"workbook has no row for {fid}")
        elif tuple("" if v is None else v for v in row[:10]) != want:
            problems.append(f"workbook row {fid} disagrees with the fact table: {list(row[:10])}")
    for extra in set(rows) - set(pack["facts_by_id"]):
        problems.append(f"workbook has a row for unknown fact {extra}")
    return problems + _check_chart(pack, wb)


def _ref_values(wb, ref):
    """Cell values a chart reference such as 'Chart'!$B$2:$B$3 points at."""
    from openpyxl.utils.cell import range_to_tuple
    sheet, (c1, r1, c2, r2) = range_to_tuple(ref)
    if sheet not in wb.sheetnames:
        return []
    cells = wb[sheet].iter_rows(min_row=r1, max_row=r2, min_col=c1, max_col=c2, values_only=True)
    return [v for row in cells for v in row]


def _check_chart(pack, wb):
    """Read the chart's own series references and compare what it plots."""
    ids = chart_fact_ids(pack)
    if not ids:
        return []
    charts = wb["Chart"]._charts if "Chart" in wb.sheetnames else []
    if len(charts) != 1 or len(charts[0].series) != 1:
        return ["workbook chart is missing or does not plot exactly one series"]
    series = charts[0].series[0]
    cat_ref = series.cat and (series.cat.numRef or series.cat.strRef)
    cats = _ref_values(wb, cat_ref.f) if cat_ref else []
    values = _ref_values(wb, series.val.numRef.f) if series.val and series.val.numRef else []
    facts = pack["facts_by_id"]
    want = [facts[i]["value"] for i in ids]
    if cats != ids or len(values) != len(ids):
        return [f"chart series plots {list(zip(cats, values))} ({cat_ref.f if cat_ref else 'no categories'}), "
                f"fact table says {list(zip(ids, want))}"]
    return [f"chart value for {i} is {v!r}, fact table says {w!r}"
            for i, v, w in zip(ids, values, want) if v != w]


def check_brief(pack, path, ids):
    """Every token occurrence in the template must appear rendered in the brief."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    problems = []
    for fid in ids:
        expected = fact_text(pack["facts_by_id"][fid])
        want = len(re.findall(r"\{\{fact:" + re.escape(fid) + r"\}\}", pack["brief_text"]))
        have = text.count(expected)
        if have == 0:
            problems.append(f"brief does not state {fid} as '{expected}'")
        elif have < want:
            problems.append(f"brief states {fid} {have} of {want} times as '{expected}'")
    for sid in _sources_for(pack, ids):
        if pack["sources"][sid]["url"] not in text:
            problems.append(f"brief Sources block lacks [{sid}]")
    return problems


def _slide_paragraphs(slide):
    """Visible text: text boxes, table cells and chart titles (not the badge)."""
    out = []
    for shape in slide.shapes:
        if shape.name == BADGE:
            continue
        if shape.has_text_frame:
            out += [p.text for p in shape.text_frame.paragraphs]
        if getattr(shape, "has_table", False):
            out += [cell.text for row in shape.table.rows for cell in row.cells]
        if getattr(shape, "has_chart", False):
            chart = shape.chart
            if chart.has_title:
                out.append(chart.chart_title.text_frame.text)
            out += [s.name for s in chart.series]
            out += [str(c) for plot in chart.plots for c in plot.categories]
    return out


def _affirms_production(paragraph):
    for m in PRODUCTION_WORDS.finditer(paragraph):
        clause = CLAUSE_BREAK.split(paragraph[:m.start()])[-1]
        if not NEGATION.search(clause):
            return True
    return False


def promoted_facts(pack, ids, paragraphs):
    """Early-stage facts an affirmative production phrase speaks for.

    A phrase belongs to the facts printed in its own paragraph. A paragraph
    printing no fact (a title such as "Now rolled out in production") speaks
    for every early-stage fact on the slide, unless that paragraph is itself a
    maturity comparison ("Pilot versus production") on a slide that also
    carries a production fact.
    """
    facts = pack["facts_by_id"]
    early = {i for i in ids if str(facts[i].get("maturity", "")).lower() in EARLY_STAGES}
    hit = set()
    for para in paragraphs:
        if _affirms_production(para):
            named = {i for i in ids if fact_text(facts[i]) in para}
            if named:
                hit |= named & early
            elif not (early != set(ids) and _compares_maturity(para)):
                hit |= early
    return [i for i in ids if i in hit]


def _compares_maturity(paragraph):
    """The phrase itself sets an early stage beside production ("Pilot versus production"),
    so a comparison word elsewhere on the slide ("against baseline") excuses nothing."""
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", paragraph)}
    return bool(COMPARISON.search(paragraph)) and bool(words & EARLY_STAGES)


_NOTE_FIELDS = (("case ID", lambda f, s: f.get("case") or "NOT VERIFIED"),
                ("claim", lambda f, s: f.get("claim", "")),
                ("figure", lambda f, s: fact_text(f)),
                ("source URL", lambda f, s: s["url"]),
                ("maturity", lambda f, s: f.get("maturity", "") if f.get("caveat") else ""),
                ("caveat", lambda f, s: f.get("caveat", "")))


def _check_notes(pack, n, fid, notes):
    if all(line in notes for line in evidence_lines(pack, fid)):
        return []
    f = pack["facts_by_id"][fid]
    src = pack["sources"][str(f["source"])]
    lacking = [name for name, get in _NOTE_FIELDS if get(f, src) and get(f, src) not in notes]
    detail = f"lack the {', '.join(lacking)}" if lacking else "disagree with the fact table"
    return [f"slide {n} notes for {fid} {detail}"]


def _check_slide(pack, n, slide, ids, shown):
    notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
    paragraphs = _slide_paragraphs(slide)
    text, facts = "\n".join(paragraphs), pack["facts_by_id"]
    badge = any(s.name == BADGE for s in slide.shapes)
    problems = []
    for fid in ids:
        f = facts[fid]
        problems += _check_notes(pack, n, fid, notes)
        want, have = shown.get(fid, 0), text.count(fact_text(f))
        if want and have == 0:
            problems.append(f"slide {n} does not show {fid} as '{fact_text(f)}'")
        elif have < want:
            problems.append(f"slide {n} shows {fid} {have} of {want} times as '{fact_text(f)}'")
        if badge and not f.get("case"):
            problems.append(f"slide {n} carries a Verified badge but {fid} has no case ID")
    for fid in promoted_facts(pack, ids, paragraphs):
        f = facts[fid]
        problems.append(f"slide {n} presents {f.get('maturity')} fact {fid} "
                        f"({f.get('case') or 'no case ID'}) as production")
    return problems


def check_deck(pack, path, slide_map):
    """Check each template slide's facts on the slide built for it, wherever it now sits."""
    from pptx import Presentation
    expected = deck_template_slides(deck_spec(pack))
    if [(e["template"], e["facts"]) for e in slide_map] != [(t, ids) for t, ids, _, _ in expected]:
        return ["deck.pptx was not built from the current deck template; rebuild it"]
    by_id = {s.slide_id: (n, s) for n, s in enumerate(Presentation(path).slides, start=1)}
    problems = []
    for (t, ids, shown, bound), entry in zip(expected, slide_map):
        if entry["slide_id"] not in by_id:
            problems.append(f"deck has no slide for template slide {t} ({', '.join(ids)})")
            continue
        n, slide = by_id[entry["slide_id"]]
        problems += _check_slide(pack, n, slide, ids, shown) + _check_plotted(pack, n, slide, bound)
    return problems


def _check_plotted(pack, n, slide, bound):
    """Read the reopened slide's plotted numbers and compare them with the facts they are bound to."""
    facts = pack["facts_by_id"]
    charts = [s.chart for s in slide.shapes if getattr(s, "has_chart", False)]
    if [len(c) for c in bound] != [len(c.series) for c in charts]:
        return [f"slide {n} charts plot {[len(c.series) for c in charts]} series, template binds {[len(c) for c in bound]}"]
    text, problems = "\n".join(_slide_paragraphs(slide)), []
    for k, (chart, series_ids) in enumerate(zip(charts, bound), start=1):
        for series, ids in zip(chart.series, series_ids):
            values = list(series.values)
            if len(values) != len(ids):
                problems.append(f"slide {n} chart {k} series {series.name!r} plots {len(values)} values, "
                                f"template binds {len(ids)}")
                continue
            for fid, v in zip(ids, values):
                f = facts[fid]
                if v != f["value"]:
                    problems.append(f"slide {n} chart {k} plots {fid} {v!r}, fact table says "
                                    f"{value_text(f).removesuffix(f.get('unit', ''))} (as of {f.get('as_of', 'undated')})")
                if f.get("as_of") and str(f["as_of"]) not in text:
                    problems.append(f"slide {n} chart {k} plots {fid} without showing its date {f['as_of']}")
    return problems


def _read_manifest(out_dir):
    path = os.path.join(out_dir, MANIFEST)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def check(pack, out_dir, paths=None, manifest=None):
    """Compare each output with the fact table. ``paths``/``manifest`` override the
    delivered files, so a staged build is checked before it replaces them."""
    inputs, problems = output_inputs(pack), []
    manifest = _read_manifest(out_dir) if manifest is None else manifest
    for name, (ids, _) in inputs.items():
        path = (paths or {}).get(name) or os.path.join(out_dir, OUTPUTS[name])
        if not os.path.exists(path):
            problems.append(f"{OUTPUTS[name]} is missing")
        elif name == "workbook":
            problems += check_workbook(pack, path)
        elif name == "brief":
            problems += check_brief(pack, path, ids)
        else:
            slide_map = manifest.get("outputs", {}).get("deck", {}).get("slides")
            problems += (check_deck(pack, path, slide_map) if slide_map is not None
                         else ["deck.pptx has no slide map in the build manifest; rebuild it"])
    return problems


# ── build ────────────────────────────────────────────────────────────────────

def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _plan(inputs, manifest, out_dir, force):
    plan = {"rebuild": [], "unchanged": [], "conflicts": []}
    for name, (_, digest) in inputs.items():
        path = os.path.join(out_dir, OUTPUTS[name])
        prior = manifest.get("outputs", {}).get(name, {})
        if os.path.exists(path) and prior.get("inputs") == digest:
            plan["unchanged"].append(name)
        elif os.path.exists(path) and prior and prior.get("sha256") != _sha(path) and not force:
            plan["conflicts"].append(f"{OUTPUTS[name]} was edited after the last build "
                                     "and its facts changed; refusing to overwrite (--force)")
        else:
            plan["rebuild"].append(name)
    return plan


def _write_staged(pack, inputs, names, staging):
    writers = {"workbook": lambda p, ids: write_workbook(pack, p),
               "brief": lambda p, ids: write_brief(pack, p, ids),
               "deck": lambda p, ids: write_deck(pack, p)}
    staged = {}
    for name in names:
        path = os.path.join(staging, OUTPUTS[name])
        extra = writers[name](path, inputs[name][0]) or {}
        staged[name] = {"path": OUTPUTS[name], "inputs": inputs[name][1], "sha256": _sha(path),
                        "facts": inputs[name][0], **extra}
    return staged


def build(pack, out_dir, force=False):
    inputs = output_inputs(pack)
    manifest = _read_manifest(out_dir)
    plan = _plan(inputs, manifest, out_dir, force)
    if plan["conflicts"]:
        return {"ok": False, "deliverable": False, "conflicts": plan["conflicts"],
                "would_rebuild": plan["rebuild"], "unchanged": plan["unchanged"],
                "written": []}, 2
    os.makedirs(out_dir, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".handoff-staging-", dir=out_dir)
    try:
        try:
            staged = _write_staged(pack, inputs, plan["rebuild"], staging)
        except (OSError, ValueError, KeyError, PackError) as exc:
            return {"ok": False, "deliverable": False, "error": f"build failed, nothing replaced: {exc}",
                    "would_rebuild": plan["rebuild"], "written": []}, 2
        outputs = {**manifest.get("outputs", {}), **staged}
        manifest = {"version": pack.get("version", ""), "outputs": outputs}
        problems = check(pack, out_dir, {n: os.path.join(staging, OUTPUTS[n]) for n in staged}, manifest)
        manifest["deliverable"] = not problems
        with open(os.path.join(staging, MANIFEST), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        for name in [*staged, None]:
            target = OUTPUTS[name] if name else MANIFEST
            os.replace(os.path.join(staging, target), os.path.join(out_dir, target))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    result = {"ok": not problems, "deliverable": not problems, "version": pack.get("version", ""),
              **plan, "problems": problems}
    return result, 0 if not problems else 1


def main(argv=None):
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Brief, workbook and deck from one fact table.",
                                 epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "check"])
    ap.add_argument("pack", help="pack.json fact table")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite outputs edited since the last build")
    args = ap.parse_args(argv)
    try:
        pack = load_pack(args.pack)
        if args.command == "build":
            result, code = build(pack, args.out_dir, args.force)
        else:
            problems = check(pack, args.out_dir)
            result, code = {"ok": not problems, "deliverable": not problems, "problems": problems}, int(bool(problems))
    except PackError as exc:
        result, code = {"ok": False, "deliverable": False, "error": str(exc)}, 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
