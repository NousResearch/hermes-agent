"""Contract tests for report_export.py: one cited report, several formats.

Runs offline. The PDF leg needs LibreOffice and is skipped without it; the
missing-converter leg hides LibreOffice by running with an empty PATH.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

SKILL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(SKILL, "scripts", "report_export.py")
sys.path.insert(0, os.path.join(SKILL, "scripts"))

REPORT = """# Support automation review

Ticket handling time fell 32% during the six-week pilot.[1] The same pilot
reported higher first-contact resolution.[1][2]

| Metric | Value | Source |
| --- | --- | --- |
| Handling time | -32% | [1] |
| First-contact resolution | +9 pts | [2] |

Production rollout has **not** started; see the [rollout plan](https://example.org/rollout).

## Sources

[1] https://example.com/pilot-results — Pilot results
[2] https://example.net/fcr-study — FCR study
"""
SOURCES = {"https://example.com/pilot-results", "https://example.net/fcr-study"}
LINK = "https://example.org/rollout"


def run(tmp_path, report_text, *args, path_env=None):
    src = tmp_path / "report.md"
    src.write_text(report_text, encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if path_env is not None:
        env["PATH"] = path_env
    proc = subprocess.run([sys.executable, SCRIPT, str(src), "--out-dir", str(tmp_path / "out"), *args],
                          capture_output=True, text=True, encoding="utf-8", env=env, check=False)
    return proc.returncode, json.loads(proc.stdout)


def test_word_keeps_table_links_and_repeated_citation(tmp_path):
    from report_export import read_docx_links
    code, result = run(tmp_path, REPORT, "--formats", "md,docx")
    assert code == 0, result
    links = read_docx_links(result["outputs"]["docx"]["path"])
    assert links["external"] == SOURCES | {LINK}
    assert links["anchors"] == {"source_1", "source_2"} <= links["bookmarks"]
    assert links["tables"] == 1
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert md == REPORT
    record = json.loads((tmp_path / "out" / "report.export.json").read_text(encoding="utf-8"))
    assert record["source"] == "report.md" and record["outputs"]["docx"]["path"] == "report.docx"


@pytest.mark.skipif(not (shutil.which("soffice") or shutil.which("libreoffice")),
                    reason="LibreOffice not installed")
def test_pdf_reopens_with_every_link_target(tmp_path):
    from report_export import read_pdf_links
    code, result = run(tmp_path, REPORT)
    assert code == 0, result
    uris, internal, _ = read_pdf_links(result["outputs"]["pdf"]["path"])
    assert uris == SOURCES | {LINK}
    assert internal >= 5  # [1] twice, [2] twice, [1] in the table: each jumps to Sources


@pytest.mark.parametrize("placement", ["paragraph", "blockquote", "source"])
def test_word_preserves_numeric_significance_markers(tmp_path, placement):
    from docx import Document
    from report_export import read_docx_links

    estimates = "Group A: 2.1** (n=50); group B: 1.9*; group C: 1.5***."
    report = "**Estimates** [1]\n\n"
    if placement == "paragraph":
        report += f"{estimates}\n\n"
    elif placement == "blockquote":
        report += f"> {estimates}\n\n"
    report += "## Sources\n\n[1] https://example.org/study — Study\n"
    if placement == "source":
        report += f'    <!--hermes-evidence:1--> > "{estimates}"\n    <!--/hermes-evidence-->\n'

    code, result = run(tmp_path, report, "--formats", "md,docx", "--require-all")
    assert code == 0 and result["outputs"]["docx"]["verified"], result
    path = result["outputs"]["docx"]["path"]
    assert estimates in read_docx_links(path)["text"]
    assert any(run.text == "Estimates" and run.bold
               for paragraph in Document(path).paragraphs for run in paragraph.runs)


def test_missing_converter_keeps_markdown_and_explains(tmp_path):
    code, result = run(tmp_path, REPORT, path_env="")
    assert code == 0, result
    assert "LibreOffice" in result["unavailable"]["pdf"]
    assert set(result["outputs"]) == {"md", "docx"}
    assert (tmp_path / "out" / "report.md").exists()

    (tmp_path / "strict").mkdir()
    code, result = run(tmp_path / "strict", REPORT, "--require-all", path_env="")
    assert code == 3 and "pdf" in result["unavailable"]
    assert not (tmp_path / "strict" / "out").exists()


def test_emphasis_parens_pipes_and_evidence_quotes_survive_word(tmp_path):
    from report_export import read_docx_links
    report = REPORT.replace(
        "Production rollout", "*See the [plan](https://example.com/plan) and [study]"
        "(https://example.com/Study_(pilot)).* Production rollout").replace(
        "| Handling time |", "| Handling time \\| pilot |").replace(
        "Pilot results\n", "Pilot results\n    > \"Handling time fell 32%.\"\n"
        "    > See [study](https://example.org/study)\n")
    code, result = run(tmp_path, report, "--formats", "md,docx")
    assert code == 0 and result["outputs"]["docx"]["verified"], result
    links = read_docx_links(result["outputs"]["docx"]["path"])
    assert {"https://example.com/plan", "https://example.com/Study_(pilot)",
            "https://example.org/study"} <= links["external"]
    assert "Handling time | pilot" in links["text"] and '"Handling time fell 32%."' in links["text"]
    assert "See study" in links["text"] and "[study]" not in links["text"]
    from docx import Document
    assert len(Document(result["outputs"]["docx"]["path"]).tables[0].columns) == 3


def test_citation_without_source_stops_before_writing(tmp_path):
    code, result = run(tmp_path, REPORT.replace("[1][2]", "[1][3]"))
    assert code == 2 and "[3]" in result["error"]
    assert not (tmp_path / "out").exists()


def _png(path):
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 4 for _ in range(4))  # 4x4 red
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def test_report_images_are_embedded_or_refused_before_writing(tmp_path):
    from report_export import read_docx_links
    _png(tmp_path / "charts" / "uptime.png")
    text = REPORT.replace("## Sources", "![Uptime chart](charts/uptime.png)\n\nAgain: ![same](charts/uptime.png)\n\n## Sources")
    formats = "md,docx,pdf" if shutil.which("soffice") else "md,docx"
    code, result = run(tmp_path, text, "--formats", formats)
    assert code == 0 and result["ok"], result
    assert read_docx_links(result["outputs"]["docx"]["path"])["images"] == 2  # reopened, both kept
    assert result["outputs"]["docx"]["images"] == 2 and result["outputs"]["md"]["images"] == 2
    assert (tmp_path / "out" / "charts" / "uptime.png").read_bytes() == (tmp_path / "charts" / "uptime.png").read_bytes()
    if "pdf" in formats:
        assert result["outputs"]["pdf"]["images"] >= 1, result["outputs"]["pdf"]

    shutil.rmtree(tmp_path / "out")
    for bad in ("https://example.com/c.png", "../c.png", "charts/missing.png", "charts/c.svg"):
        code, result = run(tmp_path, text.replace("charts/uptime.png", bad, 1), "--formats", "md,docx")
        assert code == 2 and "images that cannot be exported" in result["error"] and bad in result["error"], result
        assert not (tmp_path / "out").exists()  # nothing written
    plan = subprocess.run([sys.executable, SCRIPT, str(tmp_path / "report.md"), "--plan", "--formats", "md,pdf"],
                          capture_output=True, text=True, encoding="utf-8", check=False)
    planned = json.loads(plan.stdout)
    assert planned["ok"] is False and planned["writes"] == []


def test_image_sources_must_be_plain_image_files_and_quote_images_count(tmp_path):
    from report_export import read_docx_links
    _png(tmp_path / "charts" / "uptime.png")
    (tmp_path / "notes.txt").write_text("synthetic text, not a picture\n", encoding="utf-8")
    (tmp_path / "charts" / "renamed.png").write_text("synthetic text, not a picture\n", encoding="utf-8")
    (tmp_path / "charts" / "linked.png").symlink_to(tmp_path / "notes.txt")
    base = REPORT.replace("## Sources", "![chart](charts/uptime.png)\n\n## Sources")
    for bad, why in (("charts/renamed.png", "is not a PNG image"), ("charts/linked.png", "is a link")):
        for formats in ("md", "md,docx"):
            code, result = run(tmp_path, base.replace("charts/uptime.png", bad), "--formats", formats)
            assert code == 2 and why in result["error"], result
            assert not (tmp_path / "out").exists()  # nothing written, Markdown-only included
    quoted = base.replace('[2] https://example.net/fcr-study — FCR study',
                          '[2] https://example.net/fcr-study — FCR study\n    > "Weekly trend: ![w](charts/renamed.png)"')
    code, result = run(tmp_path, quoted, "--formats", "md,docx")
    assert code == 2 and "is not a PNG image" in result["error"], result  # a quote's image is checked too
    code, result = run(tmp_path, quoted.replace("charts/renamed.png", "charts/uptime.png"), "--formats", "md,docx")
    assert code == 0 and result["ok"], result  # good charts still export, the quote's one included
    assert read_docx_links(result["outputs"]["docx"]["path"])["images"] == 2


def test_ledger_keeps_multiline_evidence_caveats_and_literal_code(tmp_path):
    from report_export import read_docx_links
    text = ('# Results\n\nSee [1] and `data[0]`.\n\n```python\nrows[9] = "![literal](not.png)"\n```\n\n'
            '## Sources\n[1] https://example.org/a — Study\n'
            '    <!--hermes-evidence:2--> > "Costs fell 40%.\n'
            '    <!--hermes-evidence-line-->This excludes start-up costs. [7]"\n'
            '    <!--/hermes-evidence-->\n'
            'Pilot only.\n\n## References\n- https://example.org/more\nDo not extrapolate.\n')
    code, result = run(tmp_path, text, '--formats', 'docx')
    assert code == 0, result
    links = read_docx_links(result['outputs']['docx']['path'])
    assert links['anchors'] == {'source_1'}
    for piece in ('data[0]', 'rows[9]', 'Costs fell 40%.', 'This excludes start-up costs. [7]',
                  'Pilot only.', 'https://example.org/more', 'Do not extrapolate.'):
        assert piece in links['text']


def test_conflicting_source_ids_refuse_before_writing(tmp_path):
    code, result = run(tmp_path, REPORT + '[1] https://example.org/other — Different\n')
    assert code == 2 and 'duplicate' in result['error']
    assert not (tmp_path / 'out').exists()


@pytest.mark.skipif(not shutil.which('soffice'), reason='LibreOffice not installed')
def test_checked_links_and_charts_survive_word_and_pdf(tmp_path):
    from report_export import read_docx_links, read_pdf_links
    for name in ('chart_(1).png', 'copy.png'):
        _png(tmp_path / name)
    text = ('[Home](https://example.com "Main") and [Study](<https://example.org/study>)\n\n'
            '![Chart](chart_(1).png) ![Copy](copy.png)\n\n'
            'Metric | Result\n--- | ---\nTime | [report](https://example.org/q_(1))\n\n'
            'See <https://example.org/more> and https://example.org/extra.\n\n'
            '```\n[not a link](https://example.org/code)\n```')
    code, result = run(tmp_path, text)
    assert code == 0, result
    word = read_docx_links(result['outputs']['docx']['path'])
    pdf, _, _ = read_pdf_links(result['outputs']['pdf']['path'])
    assert word['tables'] == 1 and word['images'] == 2
    assert {s.rstrip('/') for s in pdf} == word['external'] == {
        'https://example.com', 'https://example.org/study', 'https://example.org/q_(1)',
        'https://example.org/more', 'https://example.org/extra'}
    assert (tmp_path / 'out' / 'chart_(1).png').read_bytes() == (tmp_path / 'chart_(1).png').read_bytes()


def test_unrepresentable_links_and_images_never_report_success(tmp_path):
    for body in ('![Remote](https://example.org/chart_(1).png)', '![Plot][img]\n\n[img]: plot.png',
                 '[Appendix](appendix.md)', '[Section](#details)', '![Chart](bad image.png)',
                 '<img src="plot.png">', '[Reference][source]\n\n[source]: https://example.org/report'):
        code, result = run(tmp_path, body, '--formats', 'md,docx')
        assert code == 2 and result.get('error'), (body, result)
        assert not (tmp_path / 'out').exists()


@pytest.mark.skipif(not shutil.which('soffice'), reason='LibreOffice not installed')
def test_selected_formats_are_the_only_files_published(tmp_path):
    from pathlib import Path
    from pypdf import PdfReader
    _png(tmp_path / 'plot.png')
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'report.docx').write_bytes(b'manually edited')
    text = REPORT + '\n## Appendix\n![plot](plot.png)\n'
    code, result = run(tmp_path, text, '--formats', 'pdf')
    assert code == 0 and set(result['outputs']) == {'pdf'}
    pdf = Path(result['outputs']['pdf']['path'])
    assert len(PdfReader(pdf).pages[0].images) == 1
    assert {p.name for p in pdf.parent.iterdir()} == {'report.pdf', 'report.export.json'}
    assert (out / 'report.docx').read_bytes() == b'manually edited'
    code, result = run(tmp_path, text, '--formats', 'pdf', path_env='')
    assert code == 3 and result['unavailable_codes']['pdf'] == 'libreoffice_missing'
    assert not (out / 'report.md').exists()


def test_incomplete_export_never_changes_previous_snapshot(tmp_path):
    from pathlib import Path
    code, first = run(tmp_path, REPORT, '--formats', 'md,docx')
    assert code == 0, first
    out = tmp_path / 'out'
    before = {p: p.read_bytes() for p in out.iterdir()}
    (tmp_path / 'broken.png').write_bytes(b'\x89PNG\r\n\x1a\n')
    for formats in ('md', 'md,docx'):
        code, result = run(tmp_path, 'Updated ![plot](broken.png)', '--formats', formats)
        assert code == 2 and result['error']
        assert {p: p.read_bytes() for p in out.iterdir()} == before
    # Complete signature and end marker, corrupt payload: fail inside the writer.
    (tmp_path / 'broken.png').write_bytes(b'\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDRxxxxIEND')
    code, result = run(tmp_path, 'Updated ![plot](broken.png)', '--formats', 'md,docx')
    assert code == 2 and result['error']
    assert {p: p.read_bytes() for p in out.iterdir()} == before
    code, result = run(tmp_path, 'Updated', '--formats', 'md')
    assert code == 0
    assert Path(result['outputs']['md']['path']).read_text() == 'Updated'
    assert all(p.read_bytes() == data for p, data in before.items())


def test_source_titles_cannot_hide_unchecked_images_or_links(tmp_path):
    from report_export import read_docx_links
    _png(tmp_path / 'plot.png')
    text = 'Study [1].\n## Sources\n[1] https://example.org/a — [Paper](https://example.org/b) ![Plot](plot.png)\n'
    code, result = run(tmp_path, text, '--formats', 'docx')
    assert code == 0, result
    links = read_docx_links(result['outputs']['docx']['path'])
    assert links['external'] == {'https://example.org/a', 'https://example.org/b'}
    assert links['images'] == 1
    code, result = run(tmp_path, text.replace('plot.png', '../plot.png'), '--formats', 'md')
    assert code == 2 and result.get('error')

@pytest.mark.skipif(not shutil.which('soffice'), reason='LibreOffice not installed')
def test_reopen_detects_missing_caveat_and_missing_repeated_citation(tmp_path):
    from report_md import parse_report
    from report_export import verify_pdf, verify_docx
    code, result = run(tmp_path, REPORT)
    assert code == 0, result
    expected = REPORT + '    > "Small sample. Do not extrapolate."\n'
    pdf = verify_pdf(parse_report(expected), result['outputs']['pdf']['path'], expected)
    assert not pdf['verified'] and 'Do not extrapolate.' in pdf['missing_quotes'][0]
    repeated = REPORT.replace('six-week pilot.[1]', 'six-week pilot.[1][1]')
    word = verify_docx(parse_report(repeated), result['outputs']['docx']['path'], repeated)
    assert not word['verified']
    code, result = run(tmp_path, expected, '--formats', 'pdf')
    assert code == 0 and result['outputs']['pdf']['supporting_quotes'] == 1


def test_broken_optional_import_still_publishes_only_selected_available_formats(tmp_path, monkeypatch):
    # A present but unusable package must not turn a Markdown fallback into a crash.
    (tmp_path / 'docx.py').write_text('raise ImportError("missing dependency")')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    code, result = run(tmp_path, REPORT)
    assert code == 0 and set(result['outputs']) == {'md'}
    assert result['unavailable_codes'] == {'docx': 'python_docx_missing', 'pdf': 'needs_word'}


def test_chart_with_valid_chunks_but_broken_pixels_never_publishes(tmp_path):
    import struct
    import zlib
    graph = tmp_path / 'graph.png'
    _png(graph)
    data = bytearray(graph.read_bytes())
    start = data.index(b'IDAT')
    end = start + 4 + int.from_bytes(data[start - 4:start], 'big')
    data[start + 4] = 0  # break the zlib stream but retain a valid chunk CRC
    data[end:end + 4] = struct.pack('>I', zlib.crc32(data[start:end]))
    graph.write_bytes(data)
    for formats in ('md', 'md,docx,pdf'):
        code, result = run(tmp_path, '![Graph](graph.png)', '--formats', formats)
        assert code == 2 and 'graph.png' in result['error'], result
        assert not (tmp_path / 'out').exists()


def test_chart_budget_and_all_supported_formats(tmp_path, monkeypatch):
    import report_export
    from PIL import Image
    names = ['graph.' + ext for ext in ('png', 'gif', 'bmp', 'jpeg', 'jpg')]
    for name in names:
        Image.new('RGB', (16, 16), 'blue').save(tmp_path / name)
    code, result = run(tmp_path, ' '.join(f'![chart]({name})' for name in names), '--formats', 'md,docx')
    assert code == 0 and result['outputs']['docx']['images'] == len(names), result
    monkeypatch.setattr(report_export, '_MAX_CHART_PIXELS', 255)
    with pytest.raises(ValueError, match='pixel'):
        report_export._snapshot_image(tmp_path / names[0], tmp_path / 'bounded.png')


def test_chart_frame_and_byte_limits_and_truncated_streams(tmp_path, monkeypatch):
    import report_export
    from PIL import Image
    frame = Image.new('RGB', (10, 10), 'blue')
    for ext in ('gif', 'png'):
        graph = tmp_path / ('chart.' + ext)
        frame.save(graph)
        graph.write_bytes(graph.read_bytes()[:-1])
        with pytest.raises(ValueError, match='incomplete'):
            report_export._snapshot_image(graph, tmp_path / ('copy.' + ext))
    gif = tmp_path / 'chart.gif'
    frame.save(gif, save_all=True, append_images=[Image.new('RGB', frame.size, 'red')])
    monkeypatch.setattr(report_export, '_MAX_CHART_FRAMES', 1)
    with pytest.raises(ValueError, match='frame'):
        report_export._snapshot_image(gif, tmp_path / 'two.gif')
    monkeypatch.setattr(report_export, '_MAX_CHART_BYTES', gif.stat().st_size - 1)
    with pytest.raises(ValueError, match='size'):
        report_export._snapshot_image(gif, tmp_path / 'large.gif')
    assert not (tmp_path / 'large.gif').exists()


@pytest.mark.parametrize('fmt', ['docx', 'pdf'])
def test_source_sections_quotes_caveats_and_appendix_stay_in_order(tmp_path, fmt):
    from report_export import read_docx_links, read_pdf_links
    if fmt == 'pdf' and not shutil.which('soffice'):
        pytest.skip('LibreOffice not installed')
    text = """Results [2][1].

## Sources
[2] https://example.org/b — Beta
    > "Pilot [data](https://example.org/evidence)."
Pilot only. Do not extrapolate.
    > "After caveat."

## Appendix
See [details](https://example.org/detail) [2].

## Sources
[1] https://example.org/a — Alpha
    > "Second section."
Final qualification.

## Appendix
Closing text.
"""
    code, result = run(tmp_path, text, '--formats', fmt)
    assert code == 0, result
    path = result['outputs'][fmt]['path']
    if fmt == 'docx':
        doc = read_docx_links(path)
        rendered, targets = doc['text'], doc['external']
        assert doc['anchor_counts'] == {'source_2': 2, 'source_1': 1}
    else:
        from pypdf import PdfReader
        rendered = ' '.join(p.extract_text() for p in PdfReader(path).pages)
        targets, internal, _ = read_pdf_links(path)
        assert internal == 3
    assert targets == {'https://example.org/' + suffix for suffix in ('a', 'b', 'evidence', 'detail')}
    assert result['outputs'][fmt]['supporting_quotes'] == 3
    rest = ' '.join(rendered.split())
    for marker in ('Results', 'Sources', 'Beta', 'Pilot data.', 'Pilot only.', 'After caveat.',
                   'Appendix', 'See details', 'Sources', 'Alpha', 'Second section.',
                   'Final qualification.', 'Appendix', 'Closing text.'):
        assert marker in rest, (marker, rendered)
        rest = rest.split(marker, 1)[1]


@pytest.mark.parametrize('fmt', ['docx', 'pdf'])
@pytest.mark.parametrize('separator', ['', '---\n'])
def test_table_ends_before_heading_with_pipe(tmp_path, fmt, separator):
    if fmt == 'pdf' and not shutil.which('soffice'):
        pytest.skip('LibreOffice not installed')
    text = f'| Phase | Time |\n| --- | --- |\nPilot | 2d\n## Pilot | production\n{separator}Next step.\n'
    code, result = run(tmp_path, text, '--formats', fmt)
    assert code == 0, result
    path = result['outputs'][fmt]['path']
    if fmt == 'docx':
        from docx import Document
        doc = Document(path)
        assert len(doc.tables) == 1 and len(doc.tables[0].rows) == 2
        assert [(p.style.name, p.text) for p in doc.paragraphs if p.style.name.startswith('Heading')] == [
            ('Heading 2', 'Pilot | production')]
        assert [p.text for p in doc.paragraphs if 'Next step.' in p.text] == ['Next step.']
        assert len(doc.element.body.xpath('.//w:pBdr/w:bottom')) == int(bool(separator))
    else:
        from pypdf import PdfReader
        rendered = ' '.join(p.extract_text() for p in PdfReader(path).pages)
        assert 'Pilot | production' in rendered and '## Pilot' not in rendered and '---' not in rendered


def test_table_does_not_swallow_piped_list_quote_or_fenced_example():
    from report_md import parse_report
    for following in ('- X | Y', '1. X | Y', '> X | Y', '```sh | example\na | b\n```'):
        report = parse_report('X | Y\n---|---\n-5 | 6\n' + following)
        assert len(report.blocks[0].rows) == 2, following
        assert len(report.blocks) == 2, following


FOOTNOTE_QUOTE = """# Pilot

Finding [^1].

[^1]: https://example.org/study — Pilot

Limits of these findings:

> Excludes rollout costs [^2].

[^2]: https://example.org/costs — Cost appendix
"""


@pytest.mark.parametrize('fmt', ['docx', 'pdf'])
def test_blockquote_after_footnote_keeps_its_own_citation(tmp_path, fmt):
    from report_export import read_docx_links, read_pdf_links
    if fmt == 'pdf' and not shutil.which('soffice'):
        pytest.skip('LibreOffice not installed')
    code, result = run(tmp_path, FOOTNOTE_QUOTE, '--formats', fmt)
    assert code == 0, result
    output = result['outputs'][fmt]
    if fmt == 'docx':
        doc = read_docx_links(output['path'])
        assert doc['anchor_counts'] == {'source_1': 1, 'source_2': 1}
        assert 'Excludes rollout costs [2].' in doc['text']
    else:
        _, internal, _ = read_pdf_links(output['path'])
        assert internal == 2
    assert output['supporting_quotes'] == 0


def test_unresolved_citation_in_ordinary_blockquote_refuses_publication(tmp_path):
    code, result = run(tmp_path, FOOTNOTE_QUOTE.replace('costs [^2]', 'costs [37]'))
    assert code == 2 and '[37]' in result['error']
    assert not (tmp_path / 'out').exists()


def test_only_ledger_evidence_suppresses_literal_citations():
    from report_md import parse_report
    report = parse_report('## Sources\n[1] https://example.org/study\n'
                          '    > "Verbatim [7]."\nCaveat.\n> See [2].\n'
                          '[2] https://example.org/costs\n')
    assert report.sources[1]['quotes'] == ['"Verbatim [7]."']
    assert report.cited_ids() == [2]


def test_table_header_cannot_override_a_markdown_block_start():
    from report_md import parse_report
    for line, kind in (('## X | Y', 'heading'), ('- X | Y', 'bullet'), ('1. X | Y', 'numbered'),
                       ('> X | Y', 'quote')):
        report = parse_report(line + '\n--- | ---\n')
        assert report.blocks[0].kind == kind, line
    assert parse_report('X | Y\n--- | ---\n').blocks[0].kind == 'table'
    assert parse_report('X | Y\n---\n').blocks[0].kind != 'table'


@pytest.mark.parametrize('literal', [2, 17])
@pytest.mark.parametrize('first', ['In the pilot subgroup,', 'The evaluator reported: "', 'The screen measured 17"'])
def test_multiline_ledger_quote_never_links_a_literal_reference(tmp_path, literal, first):
    from docx import Document
    from report_export import read_docx_links, read_pdf_links
    quote = f'{first}\n> 90% completed the course [{literal}].'
    framed = quote.replace('\n', '\n    <!--hermes-evidence-line-->')
    text = ('Pilot [1]. Budget [2].\n\n## Sources\n\n[1] https://example.org/pilot — Pilot\n'
            f'    <!--hermes-evidence:2--> > "{framed}"\n    <!--/hermes-evidence-->\n[2] https://example.org/budget — Venue budget\n'
            '    > "The venue cost was capped."\n')
    formats = 'docx,pdf' if shutil.which('soffice') else 'docx'
    code, result = run(tmp_path, text, '--formats', formats)
    assert code == 0, result
    word = result['outputs']['docx']
    assert read_docx_links(word['path'])['anchor_counts'] == {'source_1': 1, 'source_2': 1}
    assert word['verified'] and word['supporting_quotes'] == 2
    assert f'"{quote}"' in [p.text for p in Document(word['path']).paragraphs]
    if 'pdf' in formats:
        pdf = result['outputs']['pdf']
        assert pdf['verified'] and read_pdf_links(pdf['path'])[1] == 2


def test_evidence_frame_preserves_blank_lines_and_inner_quotes_then_resumes_citations():
    from report_md import parse_report, missing_sources
    quote = '"They called it "complete"\n\n> 90% [17].\n# Literal [3].\nThen said "done.""'
    framed = quote.replace('\n', '\n    <!--hermes-evidence-line-->')
    report = parse_report('## Sources\n[1] https://example.org/pilot\n    <!--hermes-evidence:5--> > ' + framed +
                          '\n    <!--/hermes-evidence-->\n> Actual caveat [37].\n')
    assert report.sources[1]['quotes'] == [quote]
    assert missing_sources(report) == [37]


def test_incomplete_evidence_cannot_hide_a_caveat_or_consume_the_next_source():
    from report_md import parse_report, missing_sources
    report = parse_report('## Sources\n[1] https://example.org/a\n    > "Unclosed excerpt.\n'
                          '> Ordinary caveat [37].\n[2] https://example.org/b — Another "study"\n'
                          '    > "Another quote [42]."\n')
    assert missing_sources(report) == [37]
    assert report.problems and 'unterminated' in report.problems[0]
    assert report.sources[2]['quotes'] == ['"Another quote [42]."']


def test_unframed_indented_quote_does_not_suppress_a_caveat_citation():
    from report_md import parse_report, missing_sources
    report = parse_report('## Sources\n[1] https://example.org/a\n    > "Exact quote [8]."\n'
                          '    > A separate qualification [37].\n')
    assert report.sources[1]['quotes'] == ['"Exact quote [8]."']
    assert missing_sources(report) == [37]


@pytest.mark.parametrize('first', ['In the pilot subgroup,', 'The evaluator reported: "', 'The screen measured 17"'])
def test_legacy_end_of_line_quote_must_not_publish_a_wrong_link(tmp_path, first):
    text = ('Pilot [1]. Budget [2].\n\n## Sources\n[1] https://example.org/pilot\n'
            f'    > "{first}\n> 90% completed the course [2]."\n[2] https://example.org/budget\n')
    code, result = run(tmp_path, text, '--formats', 'md,docx')
    assert code == 2 and 'ambiguous' in result['error']
    assert not (tmp_path / 'out').exists()


def test_inch_mark_is_not_a_delimiter_and_a_caveat_is_not_evidence(tmp_path):
    text = 'Pilot [1].\n\n## Sources\n[1] https://example.org/pilot\n'
    code, result = run(tmp_path, text + '    > "The panel measured 6" wide and sold well."\n', '--formats', 'docx')
    assert code == 0, result
    bad = text + '    > "Unclosed evidence\n> Ordinary caveat [37]: screen sizes <= 17"\n'
    before = set((tmp_path / 'out').iterdir())
    code, result = run(tmp_path, bad, '--formats', 'md')
    assert code == 2 and set((tmp_path / 'out').iterdir()) == before


def test_marked_evidence_does_not_claim_an_indented_pipe_caveat():
    from report_md import parse_report, missing_sources
    text = ('## Sources\n[1] https://example.org/a\n    <!--hermes-evidence:1--> > "Study [2]."\n    <!--/hermes-evidence-->\n'
            '    > | Separate qualification [37] | 17"\n')
    report = parse_report(text)
    assert not report.problems and report.sources[1]['quotes'] == ['"Study [2]."']
    assert missing_sources(report) == [37]


@pytest.mark.parametrize('count', ['0', '2', 'not-a-count', '9999999999999999999999999'])
def test_invalid_evidence_frame_never_consumes_unmarked_caveat(count):
    from report_md import parse_report, missing_sources
    text = ('## Sources\n[1] https://example.org/a\n'
            f'    <!--hermes-evidence:{count}--> > "Study."\n> Caveat [37].\n')
    report = parse_report(text)
    assert report.problems and missing_sources(report) == [37]


@pytest.mark.parametrize('fragment', [
    '    > [evidence:1] > "17"\n    > |> Completed [2]."',
    '    > [evidence:2] > "Cost cap."\n    > | Qualification [37] | 17"',
    '    > |> Completed [2]."',
])
def test_unbounded_count_or_orphan_must_not_publish(tmp_path, fragment):
    text = ('Pilot [1]. Budget [2].\n## Sources\n[1] https://example.org/pilot\n'
            f'{fragment}\n[2] https://example.org/budget\n')
    code, result = run(tmp_path, text, '--formats', 'md,docx')
    assert code == 2 and 'evidence' in result['error'] and not (tmp_path / 'out').exists()


def test_legacy_evidence_scan_stops_before_the_appendix():
    from report_md import parse_report
    text = ('Pilot [1].\n## Sources\n[1] https://example.org/pilot\n    > "Latency fell."\n'
            '## Appendix\nStatus: "done"\n> Qualification [1].\n')
    report = parse_report(text)
    assert not report.problems and report.sources[1]['quotes'] == ['"Latency fell."']
    assert [run.cite for run in report.all_runs() if run.cite] == [1, 1]


@pytest.mark.parametrize('change', ['short', 'over', 'missing-end', 'orphan', 'extra-end', 'missing-line'])
def test_framed_evidence_needs_both_boundaries_and_exact_count(tmp_path, change):
    text = ('Pilot [1]. Budget [2].\n## Sources\n[1] https://example.org/pilot\n'
            '    <!--hermes-evidence:2--> > "17"\n'
            '    <!--hermes-evidence-line-->> Completed [2]."\n'
            '    <!--/hermes-evidence-->\n'
            '    > | Ordinary qualification [1] | 17"\n[2] https://example.org/budget\n')
    close = '    <!--/hermes-evidence-->\n'
    before, after = {
        'short': ('evidence:2', 'evidence:1'),
        'over': ('evidence:2', 'evidence:3'),
        'missing-end': (close, ''),
        'orphan': (close, close + '    <!--hermes-evidence-line-->[2]\n'),
        'extra-end': (close, close + close),
        'missing-line': ('<!--hermes-evidence-line-->', ''),
    }[change]
    code, result = run(tmp_path, text.replace(before, after), '--formats', 'md')
    assert code == 2 and 'evidence' in result['error'] and not (tmp_path / 'out').exists()


def test_orphan_evidence_marker_cannot_hide_in_a_pipe_table():
    from report_md import parse_report
    marker = '    <!--hermes-evidence-line-->Part | [2]'
    text = ('## Sources\n[1] https://example.org/pilot\n[2] https://example.org/budget\n'
            'Phase | Result\n--- | ---\n' + marker + '\n')
    assert parse_report(text).problems
    assert not parse_report('```md\n' + marker + '\n```').problems
