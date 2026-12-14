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
(``--force`` overwrites). After building, check runs; any disagreement
between the fact table and an output, a slide presenting a pilot-stage fact
as production, or a Verified badge on a slide whose fact lacks a case ID
makes it exit 1 with ``deliverable: false``.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TOKEN = re.compile(r"\{\{fact:([\w.-]+)\}\}")
EARLY_STAGES = {"pilot", "trial", "prototype", "experiment", "proposed", "preliminary"}
PRODUCTION_WORDS = re.compile(
    r"\b(in production|production|rolled out|deployed|at scale|company-wide|"
    r"generally available|enterprise-wide)\b", re.IGNORECASE)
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
        used["deck"] = [i for s in deck_spec(pack)["slides"] for i in slide_fact_ids(s)]
    out = {}
    for name, ids in used.items():
        ids = list(dict.fromkeys(ids))
        missing = [i for i in ids if i not in facts]
        if missing:
            raise PackError(f"{name} uses unknown fact(s): {missing}")
        template = pack.get(name + "_text", "")
        rows = [facts[i] for i in ids]
        srcs = {s: sources[s] for s in sorted(_sources_for(pack, ids))}
        out[name] = (ids, _digest(template, rows, srcs))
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


def shown_fact_ids(spec):
    """Facts whose figure is printed on the slide itself (tokens outside notes)."""
    visible = {k: v for k, v in spec.items() if k not in ("facts", "notes")}
    return list(dict.fromkeys(TOKEN.findall(json.dumps(visible))))


def evidence_notes(pack, ids, version, shown=()):
    facts, lines = pack["facts_by_id"], [f"Evidence (fact table {version}):"]
    for fid in ids:
        f = facts[fid]
        src = pack["sources"][str(f["source"])]
        lines.append(f"- {f.get('case') or 'NO CASE ID'} {fid}: {f.get('claim', '')}: "
                     f"{fact_text(f)}, source [{f['source']}] {src.get('title', '')} {src['url']}")
        if f.get("caveat"):
            lines.append(f"  Do not overstate ({f.get('maturity', 'unstated')}): {f['caveat']}")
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


def write_deck(pack, path):
    from pptx import Presentation
    from pptx.util import Inches
    from pptx_create import build_slide
    spec, facts = deck_spec(pack), pack["facts_by_id"]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    all_ids = []
    for raw in spec["slides"]:
        ids = slide_fact_ids(raw)
        rendered = json.loads(_render(json.dumps(raw), facts))
        if ids:
            note = evidence_notes(pack, ids, pack.get("version", ""), shown_fact_ids(raw))
            rendered["notes"] = (raw.get("notes", "") + "\n\n" + note).strip()
        slide = build_slide(prs, rendered)
        if ids and all(facts[i].get("case") for i in ids):
            _add_badge(slide, prs, list(dict.fromkeys(facts[i]["case"] for i in ids)))
        all_ids += ids
    bullets = [{"text": f"[{sid}] {pack['sources'][sid].get('title') or pack['sources'][sid]['url']}",
                "link": pack["sources"][sid]["url"]}
               for sid in sorted(_sources_for(pack, all_ids), key=int)]
    if bullets:
        build_slide(prs, {"layout": "title_content", "title": "Sources", "bullets": bullets})
    prs.save(path)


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


def _check_chart(pack, wb):
    ids = chart_fact_ids(pack)
    if not ids:
        return []
    if "Chart" not in wb.sheetnames or not wb["Chart"]._charts:
        return ["workbook chart is missing"]
    plotted = {r[0]: r[1] for r in wb["Chart"].iter_rows(min_row=2, values_only=True) if r[0]}
    facts = pack["facts_by_id"]
    return [f"chart value for {i} is {plotted.get(i)!r}, fact table says {facts[i]['value']!r}"
            for i in ids if plotted.get(i) != facts[i]["value"]]


def check_brief(pack, path, ids):
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    problems = [f"brief does not state {fid} as '{fact_text(pack['facts_by_id'][fid])}'"
                for fid in ids if fact_text(pack["facts_by_id"][fid]) not in text]
    for sid in _sources_for(pack, ids):
        if pack["sources"][sid]["url"] not in text:
            problems.append(f"brief Sources block lacks [{sid}]")
    return problems


def _slide_text(slide):
    parts = []
    for shape in slide.shapes:
        if shape.name != BADGE and shape.has_text_frame:
            parts.append(shape.text_frame.text)
    return "\n".join(parts)


def _notes_ids(notes, key):
    line = next((ln for ln in notes.splitlines() if ln.startswith(key + ": ")), None)
    if line is None:
        return None
    return [i.strip() for i in line[len(key) + 2:].split(",") if i.strip()]


def _check_fact_on_slide(n, fid, f, notes, text, shown, badge):
    problems = []
    if fact_text(f) not in notes or (f.get("caveat") and f["caveat"] not in notes):
        problems.append(f"slide {n} notes for {fid} disagree with the fact table")
    if fid in shown and fact_text(f) not in text:
        problems.append(f"slide {n} does not show {fid} as '{fact_text(f)}'")
    if f.get("maturity", "").lower() in EARLY_STAGES and PRODUCTION_WORDS.search(text):
        problems.append(f"slide {n} presents {f.get('maturity')} fact {fid} "
                        f"({f.get('case') or 'no case ID'}) as production")
    if badge and not f.get("case"):
        problems.append(f"slide {n} carries a Verified badge but {fid} has no case ID")
    return problems


def _check_slide(pack, n, slide):
    notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
    ids = _notes_ids(notes, "facts")
    if ids is None:
        return []
    shown = _notes_ids(notes, "shown") or []
    text = _slide_text(slide)
    badge = any(s.name == BADGE for s in slide.shapes)
    problems = []
    for fid in ids:
        f = pack["facts_by_id"].get(fid)
        if f is None:
            problems.append(f"slide {n} notes cite unknown fact {fid}")
        else:
            problems += _check_fact_on_slide(n, fid, f, notes, text, shown, badge)
    return problems


def check_deck(pack, path):
    from pptx import Presentation
    problems = []
    for n, slide in enumerate(Presentation(path).slides, start=1):
        problems += _check_slide(pack, n, slide)
    return problems


def check(pack, out_dir):
    inputs, problems = output_inputs(pack), []
    for name, (ids, _) in inputs.items():
        path = os.path.join(out_dir, OUTPUTS[name])
        if not os.path.exists(path):
            problems.append(f"{OUTPUTS[name]} is missing")
        elif name == "workbook":
            problems += check_workbook(pack, path)
        elif name == "brief":
            problems += check_brief(pack, path, ids)
        else:
            problems += check_deck(pack, path)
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


def build(pack, out_dir, force=False):
    inputs = output_inputs(pack)
    manifest_path = os.path.join(out_dir, MANIFEST)
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
    plan = _plan(inputs, manifest, out_dir, force)
    if plan["conflicts"]:
        return {"ok": False, "deliverable": False, "conflicts": plan["conflicts"],
                "would_rebuild": plan["rebuild"], "unchanged": plan["unchanged"],
                "written": []}, 2
    os.makedirs(out_dir, exist_ok=True)
    writers = {"workbook": lambda p, ids: write_workbook(pack, p),
               "brief": lambda p, ids: write_brief(pack, p, ids),
               "deck": lambda p, ids: write_deck(pack, p)}
    outputs = manifest.get("outputs", {})
    for name in plan["rebuild"]:
        path = os.path.join(out_dir, OUTPUTS[name])
        writers[name](path, inputs[name][0])
        outputs[name] = {"path": OUTPUTS[name], "inputs": inputs[name][1], "sha256": _sha(path),
                         "facts": inputs[name][0]}
    problems = check(pack, out_dir)
    manifest = {"version": pack.get("version", ""), "outputs": outputs, "deliverable": not problems}
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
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
