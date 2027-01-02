"""office_template_extract.py: an approved example becomes a sanitized profile template.

Runs offline against a real quarterly deck with a branded master, an old
customer in the speaker notes (once as a bare uppercase "ACME"), and the
customer in the document properties.
"""
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile

import pytest

pptx = pytest.importorskip("pptx")
from pptx.util import Inches

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def run(script, *args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("HERMES_HOME", None)
    proc = subprocess.run([sys.executable, os.path.join(SCRIPTS, script), *args],
                          capture_output=True, text=True, encoding="utf-8", env=env, check=False)
    return proc.returncode, (json.loads(proc.stdout) if proc.stdout.strip() else {})


def all_parts_text(data):
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            body = zf.read(name)
            if zipfile.is_zipfile(io.BytesIO(body)):
                out.append(all_parts_text(body))
            else:
                out.append(body.decode("utf-8", "replace"))
    return "\n".join(out)


@pytest.fixture()
def qbr(tmp_path):
    prs = pptx.Presentation()
    master = prs.slide_masters[0]
    scratch = prs.slides.add_slide(prs.slide_layouts[6])
    box = scratch.shapes.add_textbox(Inches(0.3), Inches(7), Inches(5), Inches(0.4))
    box.text_frame.text = "Northwind Advisory | Confidential"
    master.shapes._spTree.append(copy.deepcopy(box._element))
    sld = prs.slides._sldIdLst[0]
    prs.part.drop_rel(sld.rId)
    prs.slides._sldIdLst.remove(sld)
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "Acme Corp Quarterly Business Review"
    s.placeholders[1].text = "Q3 2026 results"
    s.notes_slide.notes_text_frame.text = "Thank Acme Corp's CFO Dana Ruiz for the renewal."
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Q3 2026 highlights"
    s.placeholders[1].text_frame.text = "Revenue reached $4.2M for Acme Corp"
    s.notes_slide.notes_text_frame.text = "Mention the ACME procurement freeze."
    prs.core_properties.author = "Dana Ruiz (Acme Corp)"
    path = tmp_path / "acme-qbr.pptx"
    prs.save(path)
    return path


FIELDS = ["--field", "customer=Acme Corp", "--field", "revenue=$4.2M",
          "--field", "quarter=Q3 2026"]


def test_stale_notes_block_and_nothing_is_saved_without_explicit_approval(qbr, tmp_path):
    before = hashlib.sha256(qbr.read_bytes()).hexdigest()
    home = tmp_path / "home"
    proposal = tmp_path / "p.json"
    code, p = run("office_template_extract.py", "propose", str(qbr), *FIELDS,
                  "--out", str(proposal))
    assert code == 1
    stale = [f for f in p["findings"] if f["kind"] == "stale_in_notes"]
    assert {f["location"] for f in stale} == {"slide 1 notes", "slide 2 notes"}
    assert all(f["blocking"] for f in stale)
    assert "Dana Ruiz" in stale[0]["text"]
    assert p["locked_layout"]["slides"] == ["Title Slide (master 1)",
                                            "Title and Content (master 1)"]

    code, out = run("office_template_extract.py", "save", str(proposal), "--slug", "qbr",
                    "--home", str(home))
    assert code == 2 and p["approval_token"] in out["error"]
    code, out = run("office_template_extract.py", "save", str(proposal), "--slug", "qbr",
                    "--home", str(home), "--approve", p["approval_token"])
    assert code == 1 and "stale_in_notes" in out["refused"]

    # Reviewed notes, but only the full name mapped: bare "ACME" would survive.
    code, p2 = run("office_template_extract.py", "propose", str(qbr), *FIELDS,
                   "--notes", "replace", "--out", str(proposal))
    assert code == 1
    assert any(f["kind"] == "residue_after_sanitize" and "notesSlide2" in f["location"]
               for f in p2["findings"])
    code, _ = run("office_template_extract.py", "save", str(proposal), "--slug", "qbr",
                  "--home", str(home), "--approve", p2["approval_token"])
    assert code == 1
    assert not (home / "office-templates" / "qbr").exists()
    assert hashlib.sha256(qbr.read_bytes()).hexdigest() == before


def test_approved_bundle_is_sanitized_keeps_master_and_round_trips(qbr, tmp_path):
    before = hashlib.sha256(qbr.read_bytes()).hexdigest()
    home = tmp_path / "home"
    proposal = tmp_path / "p.json"
    code, p = run("office_template_extract.py", "propose", str(qbr), *FIELDS,
                  "--notes", "strip", "--title", "QBR", "--out", str(proposal))
    assert code == 0, p["findings"]
    code, out = run("office_template_extract.py", "save", str(proposal), "--slug", "qbr",
                    "--home", str(home), "--approve", "0" * 16)
    assert code == 2 and "does not match" in out["error"]
    code, out = run("office_template_extract.py", "save", str(proposal), "--slug", "qbr",
                    "--home", str(home), "--approve", p["approval_token"])
    assert code == 0, out
    bundle = home / "office-templates" / "qbr"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8-sig"))
    assert set(manifest) == {"version", "title", "format", "template", "fields", "instructions"}
    assert (manifest["version"], manifest["format"], manifest["template"]) == (1, "pptx",
                                                                                "qbr.pptx")
    assert manifest["fields"] == ["customer", "revenue", "quarter"]
    assert "Title Slide (master 1)" in manifest["instructions"]

    text = all_parts_text((bundle / "qbr.pptx").read_bytes())
    for old in ("acme", "dana ruiz", "4.2m", "q3 2026"):
        assert old not in text.casefold()
    assert "Northwind Advisory | Confidential" in text  # the master travels intact
    assert hashlib.sha256(qbr.read_bytes()).hexdigest() == before

    values = tmp_path / "v.json"
    values.write_text(json.dumps({"customer": "Globex", "revenue": "$6.8M",
                                  "quarter": "Q4 2026"}), encoding="utf-8")
    filled = tmp_path / "globex.pptx"
    assert run("pptx_from_template.py", str(bundle / "qbr.pptx"), str(filled),
               "--values", str(values))[0] == 0
    assert run("office_template_extract.py", "check", str(bundle), str(filled)) == (
        0, {"ok": True, "problems": []})
    assert not any(n.startswith("docProps/thumbnail")
                   for n in zipfile.ZipFile(bundle / "qbr.pptx").namelist())
    dropped = tmp_path / "dropped.pptx"
    assert run("pptx_edit.py", str(filled), "--remove-slide", "1",
               "--output", str(dropped))[0] == 0
    code, report = run("office_template_extract.py", "check", str(bundle), str(dropped))
    assert code == 1 and report["problems"][0]["kind"] == "layout_changed"


def test_split_runs_manifest_text_and_forged_findings_cannot_leak_the_client(tmp_path):
    prs = pptx.Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Acme Corp QBR"
    para = s.placeholders[1].text_frame.paragraphs[0]
    bold = para.add_run()
    bold.text, bold.font.bold = "Thanks to the AC", True
    para.add_run().text = "ME team"  # "ACME" split across differently formatted runs
    src = tmp_path / "acme-corp-qbr.pptx"
    prs.save(src)
    proposal, home = tmp_path / "p.json", tmp_path / "home"
    code, p = run("office_template_extract.py", "propose", str(src), "--field",
                  "customer=Acme Corp", "--instructions", "Like the Acme renewal.",
                  "--out", str(proposal))
    blocking = {(f["kind"], f["location"]) for f in p["findings"] if f["blocking"]}
    assert code == 1
    assert ("residue_after_sanitize", "ppt/slides/slide1.xml") in blocking
    assert {("example_in_manifest", "title"), ("example_in_manifest", "instructions")} <= blocking

    # Dropping the findings and recomputing the (keyless) token does not get past save.
    sys.path.insert(0, SCRIPTS)
    import office_template_extract as ote
    forged = dict(p, findings=[])
    forged["approval_token"] = ote.approval_token(forged)
    proposal.write_text(json.dumps(forged), encoding="utf-8")
    code, out = run("office_template_extract.py", "save", str(proposal), "--slug", "qbr",
                    "--home", str(home), "--approve", forged["approval_token"])
    assert code == 1 and "example_in_manifest" in out["refused"]
    assert not (home / "office-templates" / "qbr").exists()

    code, p = run("office_template_extract.py", "propose", str(src), "--field",
                  "customer=Acme Corp", "--field", "customer=ACME", "--title", "QBR",
                  "--out", str(proposal))
    assert code == 0, p["findings"]
    code, out = run("office_template_extract.py", "save", str(proposal), "--slug", "qbr",
                    "--home", str(home), "--approve", p["approval_token"])
    assert code == 0, out
    bundle = home / "office-templates" / "qbr"
    text = all_parts_text((bundle / "qbr.pptx").read_bytes())
    text += (bundle / "manifest.json").read_text(encoding="utf-8-sig")
    assert "acme" not in text.casefold()


def test_propose_out_never_overwrites_the_source_or_a_link_to_it(qbr, tmp_path):
    before = qbr.read_bytes()
    alias = tmp_path / "alias.pptx"
    alias.symlink_to(qbr)
    hard = tmp_path / "hard.pptx"
    os.link(qbr, hard)
    for out in (qbr, alias, hard):
        code, res = run("office_template_extract.py", "propose", str(qbr), *FIELDS,
                        "--notes", "strip", "--out", str(out))
        assert code == 2 and "is the source document" in res["error"], res
        assert qbr.read_bytes() == before


def test_original_saved_mid_run_publishes_nothing(qbr, tmp_path, monkeypatch):
    proposal, home = tmp_path / "p.json", tmp_path / "home"
    code, p = run("office_template_extract.py", "propose", str(qbr), *FIELDS,
                  "--notes", "strip", "--title", "QBR", "--out", str(proposal))
    assert code == 0, p["findings"]
    prs = pptx.Presentation(str(qbr))
    prs.slides[0].placeholders[1].text = "Q3 2026 results, unapproved draft"
    edited = io.BytesIO()
    prs.save(edited)

    sys.path.insert(0, SCRIPTS)
    import office_template_extract as ote
    real_sha = ote._sha

    def sha_then_user_saves(path):
        digest = real_sha(path)
        qbr.write_bytes(edited.getvalue())  # another program saves the original
        return digest
    monkeypatch.setattr(ote, "_sha", sha_then_user_saves)
    with pytest.raises(ote.Refused):
        ote.save(proposal, "qbr", p["approval_token"], str(home), False)
    assert os.listdir(home / "office-templates") == []


def test_master_text_and_overlapping_examples_fill_into_the_right_fields(tmp_path):
    prs = pptx.Presentation()
    scratch = prs.slides.add_slide(prs.slide_layouts[6])
    box = scratch.shapes.add_textbox(Inches(0.3), Inches(7), Inches(5), Inches(0.4))
    box.text_frame.text = "Prepared for Acme Corp"
    prs.slide_masters[0].shapes._spTree.append(copy.deepcopy(box._element))
    sld = prs.slides._sldIdLst[0]
    prs.part.drop_rel(sld.rId)
    prs.slides._sldIdLst.remove(sld)
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Renewal"
    s.placeholders[1].text_frame.text = "Contact Jane, signed by Jane Doe"
    src = tmp_path / "renewal.pptx"
    prs.save(src)
    proposal, home = tmp_path / "p.json", tmp_path / "home"
    code, out = run("office_template_extract.py", "propose", str(src), "--field", "a=Jane",
                    "--field", "b=Jane")
    assert code == 2 and "both" in out["error"]
    code, p = run("office_template_extract.py", "propose", str(src), "--field",
                  "customer=Acme Corp", "--field", "contact=Jane", "--field",
                  "signer=Jane Doe", "--title", "Renewal", "--out", str(proposal))
    assert code == 0, p["findings"]
    code, out = run("office_template_extract.py", "save", str(proposal), "--slug", "renewal",
                    "--home", str(home), "--approve", p["approval_token"])
    assert code == 0, out
    bundle = home / "office-templates" / "renewal"
    text = all_parts_text((bundle / "renewal.pptx").read_bytes())
    assert "Prepared for {{customer}}" in text
    assert "Contact {{contact}}, signed by {{signer}}" in text
    values = tmp_path / "v.json"
    values.write_text(json.dumps({"customer": "Globex", "contact": "Hank",
                                  "signer": "Hank Scorpio"}), encoding="utf-8")
    filled = tmp_path / "globex.pptx"
    assert run("pptx_from_template.py", str(bundle / "renewal.pptx"), str(filled),
               "--values", str(values))[0] == 0
    text = all_parts_text(filled.read_bytes())
    assert "Prepared for Globex" in text and "Contact Hank, signed by Hank Scorpio" in text
    assert "{{" not in text
    assert run("office_template_extract.py", "check", str(bundle), str(filled)) == (
        0, {"ok": True, "problems": []})


def test_tokens_outside_fillable_text_block_save_and_fail_check(tmp_path):
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    prs = pptx.Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "Acme Corp results"
    data = CategoryChartData()
    data.categories = ["a", "b"]
    data.add_series("{{quarter}} revenue", (1, 2))
    s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(2), Inches(4),
                       Inches(3), data)
    src = tmp_path / "chart.pptx"
    prs.save(src)
    code, p = run("office_template_extract.py", "propose", str(src), "--field",
                  "customer=Acme Corp", "--title", "Results")
    assert code == 1
    assert any(f["kind"] == "unfillable_token" and "quarter" in f["detail"]
               for f in p["findings"] if f["blocking"])
    # A bundle built by hand around such a copy: check sees the chart token.
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps(
        {"version": 1, "title": "R", "format": "pptx", "template": "chart.pptx",
         "fields": [], "instructions": ""}), encoding="utf-8")
    (bundle / "chart.pptx").write_bytes(src.read_bytes())
    code, report = run("office_template_extract.py", "check", str(bundle), str(src))
    assert code == 1
    assert {(q["token"], q["kind"]) for q in report["problems"]} == {
        ("{{quarter}}", "unfilled_token")}
    assert any("charts/" in q["location"] for q in report["problems"])
