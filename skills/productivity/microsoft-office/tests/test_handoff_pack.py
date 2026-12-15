"""Contract tests for handoff_pack.py: brief, workbook and deck from one fact table.

Runs offline through the real CLIs (handoff_pack.py, pptx_edit.py) and reopens
every output with the Office libraries.
"""
import copy
import hashlib
import json
import os
import subprocess
import sys
from typing import Any

import pytest

SKILL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(SKILL, "scripts")

PACK: dict[str, Any] = {
    "version": "v1",
    "sources": {"1": {"url": "https://example.com/pilot-results", "title": "Pilot results"},
                "2": {"url": "https://example.net/fleet-report", "title": "Fleet report"}},
    "facts": [
        {"id": "handling_time", "case": "C-101", "claim": "Handling time", "value": -32,
         "unit": "%", "as_of": "2026-10-01", "source": "1", "maturity": "pilot",
         "caveat": "Six-week pilot at one site; not a production result."},
        {"id": "uptime", "case": "C-202", "claim": "Fleet uptime", "value": 99.2, "unit": "%",
         "as_of": "2026-11-30", "source": "2", "maturity": "production",
         "caveat": "Excludes planned maintenance."},
        {"id": "cost", "case": "C-101", "claim": "Cost per ticket", "value": 4.1, "unit": " USD",
         "as_of": "2026-10-01", "source": "1", "maturity": "pilot", "caveat": "Pilot staffing only."},
    ],
    "brief": "brief.template.md",
    "deck": "deck.template.json",
}
BRIEF = ("# Brief\n\nThe pilot cut handling time by {{fact:handling_time}} at "
         "{{fact:cost}} per ticket. Fleet uptime held at {{fact:uptime}}.\n")
DECK: dict[str, Any] = {"slides": [
    {"layout": "title_content", "title": "Pilot: handling time {{fact:handling_time}}",
     "bullets": ["One site, six weeks"]},
    {"layout": "title_content", "title": "Fleet uptime {{fact:uptime}}",
     "bullets": ["Across the production fleet"]},
]}


def run(script, *args):
    proc = subprocess.run([sys.executable, os.path.join(SCRIPTS, script), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", check=False,
                          env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return proc.returncode, json.loads(proc.stdout)


def write_pack(d, pack=PACK, brief=BRIEF, deck=DECK):
    (d / "pack.json").write_text(json.dumps(pack), encoding="utf-8")
    (d / "brief.template.md").write_text(brief, encoding="utf-8")
    (d / "deck.template.json").write_text(json.dumps(deck), encoding="utf-8")
    return d / "pack.json"


def build(d, *extra):
    return run("handoff_pack.py", "build", d / "pack.json", "--out-dir", d / "out", *extra)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def notes_by_title(path):
    from pptx import Presentation
    out = {}
    for slide in Presentation(str(path)).slides:
        notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        out[slide.shapes.title.text] = (notes, [s.name for s in slide.shapes])
    return out


@pytest.fixture
def pack_dir(tmp_path):
    write_pack(tmp_path)
    code, result = build(tmp_path)
    assert code == 0 and result["deliverable"], result
    return tmp_path


def test_reordered_deck_keeps_each_claims_citation_and_caveat(pack_dir):
    deck = pack_dir / "out" / "deck.pptx"
    code, _ = run("pptx_edit.py", deck, "--move-slide", 1, 0)
    assert code == 0
    code, result = run("handoff_pack.py", "check", pack_dir / "pack.json", "--out-dir", pack_dir / "out")
    assert code == 0, result
    slides = notes_by_title(deck)
    titles = list(slides)
    assert titles[0].startswith("Fleet uptime 99.2% (as of 2026-11-30)[2]")
    pilot_notes, pilot_shapes = slides[titles[1]]
    assert "C-101" in pilot_notes and "https://example.com/pilot-results" in pilot_notes
    assert "Six-week pilot at one site" in pilot_notes and "Excludes planned" not in pilot_notes
    assert "handoff-badge" in pilot_shapes


def test_missing_case_id_withholds_badge_and_pilot_promotion_is_flagged(tmp_path):
    pack = copy.deepcopy(PACK)
    pack["facts"][0]["case"] = ""
    deck = copy.deepcopy(DECK)
    deck["slides"][0]["bullets"] = ["Now rolled out in production"]
    write_pack(tmp_path, pack=pack, deck=deck)
    code, result = build(tmp_path)
    assert code == 1 and not result["deliverable"]
    assert any("presents pilot fact handling_time" in p for p in result["problems"])
    notes, shapes = next(iter(notes_by_title(tmp_path / "out" / "deck.pptx").values()))
    assert "NOT VERIFIED: no case ID for handling_time" in notes
    assert "handoff-badge" not in shapes


def test_changed_facts_rebuild_only_affected_outputs_and_agree(pack_dir):
    out = pack_dir / "out"
    deck_before = sha(out / "deck.pptx")
    pack = copy.deepcopy(PACK)
    pack["version"] = "v2"
    pack["facts"][2]["value"] = 3.8              # amount: brief + workbook only
    pack["facts"][2]["as_of"] = "2026-12-01"     # date
    write_pack(pack_dir, pack=pack)
    code, result = build(pack_dir)
    assert code == 0, result
    assert sorted(result["rebuild"]) == ["brief", "workbook"] and result["unchanged"] == ["deck"]
    assert sha(out / "deck.pptx") == deck_before
    assert "3.8 USD (as of 2026-12-01)[1]" in (out / "brief.md").read_text(encoding="utf-8")
    from openpyxl import load_workbook
    rows = {r[0]: r for r in load_workbook(out / "facts.xlsx")["Facts"].iter_rows(values_only=True)}
    assert rows["cost"][3] == 3.8 and rows["cost"][5] == "2026-12-01"


def check(d):
    return run("handoff_pack.py", "check", d / "pack.json", "--out-dir", d / "out")


def test_deck_check_follows_slide_identity_not_editable_notes(pack_dir):
    from pptx import Presentation
    path = pack_dir / "out" / "deck.pptx"
    prs = Presentation(str(path))
    pilot = prs.slides[0]
    pilot.shapes.title.text += " (not in production)"
    prs.save(str(path))
    code, result = check(pack_dir)
    assert code == 0, result  # a negated production word is not a promotion

    pilot.notes_slide.notes_text_frame.text = ""
    pilot.shapes.title.text = "Now in production"
    prs.save(str(path))
    code, result = check(pack_dir)
    problems = " | ".join(result["problems"])
    assert code == 1 and "slide 1 notes for handling_time lack the case ID" in problems
    assert "slide 1 presents pilot fact handling_time (C-101) as production" in problems

    sld_ids = prs.slides._sldIdLst
    sld_ids.remove(sld_ids[1])  # delete the uptime slide
    prs.save(str(path))
    code, result = check(pack_dir)
    assert any("no slide for template slide 2 (uptime)" in p for p in result["problems"])


def test_chart_series_selection_and_failed_writer_are_caught(pack_dir):
    from openpyxl import load_workbook
    out = pack_dir / "out"
    wb_path = out / "facts.xlsx"
    wb = load_workbook(wb_path)
    wb["Chart"]._charts[0].series[0].val.numRef.f = "'Chart'!$B$3:$B$3"
    wb.save(wb_path)
    code, result = check(pack_dir)
    assert code == 1 and any("chart series plots" in p for p in result["problems"]), result

    pack = copy.deepcopy(PACK)
    pack["chart"] = ["uptime"]
    write_pack(pack_dir, pack=pack)
    code, result = build(pack_dir, "--force")
    assert code == 0 and "workbook" in result["rebuild"], result

    pack["facts"][1]["value"] = 98.7
    deck = copy.deepcopy(DECK)
    deck["slides"][1]["images"] = [{"path": str(pack_dir / "missing.png")}]
    write_pack(pack_dir, pack=pack, deck=deck)
    before = {p.name: sha(p) for p in out.iterdir()}
    code, result = build(pack_dir)
    assert code == 2 and "missing.png" in result["error"]
    assert {p.name: sha(p) for p in out.iterdir()} == before  # nothing replaced
    write_pack(pack_dir, pack=pack)
    code, result = build(pack_dir)
    assert code == 0 and sorted(result["rebuild"]) == ["brief", "deck", "workbook"], result


def test_slide_wide_production_title_and_chart_labels_are_checked(tmp_path):
    from pptx import Presentation
    slides: list[dict[str, Any]] = [{"layout": "title_content", "title": "Now rolled out in production",
                                      "bullets": ["Handling time {{fact:handling_time}}", "Uptime {{fact:uptime}}"]}]
    deck = {"slides": slides}
    write_pack(tmp_path, deck=deck)
    code, result = build(tmp_path)
    assert code == 1 and any("presents pilot fact handling_time" in p for p in result["problems"]), result
    assert not any("uptime" in p for p in result["problems"]), result

    slides[0]["bullets"].append("Measured against baseline")  # a comparison elsewhere excuses nothing
    write_pack(tmp_path, deck=deck)
    code, result = build(tmp_path)
    assert code == 1 and any("presents pilot fact handling_time" in p for p in result["problems"]), result

    slides[0]["title"] = "Pilot versus production"
    slides.append({"layout": "title_only", "title": "Fleet uptime {{fact:uptime}}", "charts": [
        {"title": "Fleet", "categories": ["Fleet"], "series": {"Uptime {{fact:uptime}}": ["{{fact:uptime}}"]}}]})
    write_pack(tmp_path, deck=deck)
    code, result = build(tmp_path)
    assert code == 0 and result["deliverable"], result
    deck_path = tmp_path / "out" / "deck.pptx"
    prs = Presentation(str(deck_path))
    chart = next(s.chart for s in prs.slides[1].shapes if s.has_chart)
    assert [s.name[:13] for s in chart.series] == ["Uptime 99.2% "]
    assert "{{" not in chart.series[0].name

    chart.series[0]._element.tx.xpath(".//c:v")[0].text = "Uptime 98.7%"  # stale legend label
    prs.save(str(deck_path))
    code, result = check(tmp_path)
    assert code == 1 and any("shows uptime 1 of 2 times" in p for p in result["problems"]), result


def test_deck_chart_plots_the_fact_table_value(tmp_path):
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    spec: dict[str, Any] = {"title": "Fleet", "categories": ["Fleet"], "series": {"Uptime {{fact:uptime}}": [99.2]}}
    chart_slide: dict[str, Any] = {"layout": "title_only", "title": "Fleet uptime", "charts": [spec]}
    write_pack(tmp_path, deck={"slides": [chart_slide]})
    code, result = build(tmp_path)
    assert code == 2 and "not bound to a fact" in result["error"], result  # a literal would go stale

    spec["series"] = {"Uptime {{fact:uptime}}": ["{{fact:uptime}}"]}
    pack = copy.deepcopy(PACK)
    pack["facts"][1].update(value=98.7, as_of="2026-12-12")
    write_pack(tmp_path, pack=pack, deck={"slides": [chart_slide]})
    code, result = build(tmp_path)
    assert code == 0 and result["deliverable"], result
    deck_path = tmp_path / "out" / "deck.pptx"
    prs = Presentation(str(deck_path))
    chart = next(s.chart for s in prs.slides[0].shapes if s.has_chart)
    assert chart.series[0].values == (98.7,)
    assert chart.series[0].name == "Uptime 98.7% (as of 2026-12-12)[2]"

    data = CategoryChartData()  # stale plotted number under a correct label
    data.categories = ["Fleet"]
    data.add_series(chart.series[0].name, (99.2,))
    chart.replace_data(data)
    prs.save(str(deck_path))
    code, result = check(tmp_path)
    assert code == 1 and "slide 1 chart 1 plots uptime 99.2, fact table says 98.7 (as of 2026-12-12)" \
        in result["problems"], result


def test_each_repeated_brief_figure_must_agree(tmp_path):
    write_pack(tmp_path, brief=BRIEF + "\nRecap: uptime {{fact:uptime}}.\n")
    assert build(tmp_path)[0] == 0
    brief = tmp_path / "out" / "brief.md"
    text = brief.read_text(encoding="utf-8")
    brief.write_text(text.replace("Recap: uptime 99.2%", "Recap: uptime 98.7%"), encoding="utf-8")
    code, result = check(tmp_path)
    assert code == 1 and any("states uptime 1 of 2 times" in p for p in result["problems"]), result


def test_unbuilt_or_hand_edited_change_stops_delivery(pack_dir):
    pack = copy.deepcopy(PACK)
    pack["facts"][1]["value"] = 98.7
    write_pack(pack_dir, pack=pack)
    code, result = run("handoff_pack.py", "check", pack_dir / "pack.json", "--out-dir", pack_dir / "out")
    assert code == 1 and not result["deliverable"]
    problems = " | ".join(result["problems"])
    assert "workbook row uptime" in problems and "brief does not state uptime" in problems
    assert "chart value for uptime is 99.2, fact table says 98.7" in problems
    assert "slide 2 notes for uptime" in problems
    assert "slide 2 does not show uptime as '98.7% (as of 2026-11-30)[2]'" in problems

    brief = pack_dir / "out" / "brief.md"
    brief.write_text(brief.read_text(encoding="utf-8") + "\nReviewer note.\n", encoding="utf-8")
    before = sha(pack_dir / "out" / "facts.xlsx")
    code, result = build(pack_dir)
    assert code == 2 and any("brief.md was edited" in c for c in result["conflicts"])
    assert sha(pack_dir / "out" / "facts.xlsx") == before  # nothing written
