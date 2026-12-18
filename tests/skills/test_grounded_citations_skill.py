"""Tests for the grounded-citations bundled skill.

Covers the behavior of ``scripts/sources.py`` — the citation ledger
that assigns stable ``url -> [n]`` ids, renders Sources blocks, and verifies a
draft's citations. The verify path is the load-bearing piece: it is what
catches a hallucinated or renumbered citation before delivery.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

SKILL_DIR = Path(__file__).resolve().parents[2] / "skills" / "research" / "grounded-citations"
SCRIPT = SKILL_DIR / "scripts" / "sources.py"


@pytest.fixture(scope="module")
def sources_mod():
    spec = importlib.util.spec_from_file_location("gc_sources", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "ledger.json"










# ---------------------------------------------------------------------------
# Ledger identity
# ---------------------------------------------------------------------------


def test_ids_are_stable_and_sequential(sources_mod, ledger: Path) -> None:
    first = sources_mod.add_sources(ledger, ["https://a.example"])
    second = sources_mod.add_sources(ledger, ["https://b.example"])
    assert (first[0]["id"], second[0]["id"]) == (1, 2)
    again = sources_mod.add_sources(ledger, ["https://a.example"])
    assert again[0]["id"] == 1


def test_url_normalization_collapses_fragment_and_trailing_slash(sources_mod, ledger: Path) -> None:
    base = sources_mod.add_sources(ledger, ["https://x.example/page"])[0]["id"]
    for variant in ("https://x.example/page/", "https://x.example/page#part"):
        assert sources_mod.add_sources(ledger, [variant])[0]["id"] == base


def test_query_string_is_significant(sources_mod, ledger: Path) -> None:
    a = sources_mod.add_sources(ledger, ["https://x.example/s?q=1"])[0]["id"]
    b = sources_mod.add_sources(ledger, ["https://x.example/s?q=2"])[0]["id"]
    assert a != b


def test_title_backfills_without_changing_id(sources_mod, ledger: Path) -> None:
    first = sources_mod.add_sources(ledger, ["https://t.example"])[0]
    assert first["title"] == ""
    second = sources_mod.add_sources(ledger, ["https://t.example"], title="Later title")[0]
    assert (second["id"], second["title"]) == (first["id"], "Later title")


def test_ingest_walks_search_and_extract_payloads(sources_mod) -> None:
    payload = {
        "data": {"web": [{"title": "One", "url": "https://n.example/1"}]},
        "results": [
            {"url": "https://n.example/1", "title": "One again"},
            {"url": "https://n.example/2", "title": "Two"},
        ],
    }
    pairs = sources_mod.urls_from_json(payload)
    assert [u for u, _ in pairs] == ["https://n.example/1", "https://n.example/2"]


def test_ingest_ignores_non_http_values(sources_mod) -> None:
    payload = {"url": "file:///etc/passwd", "nested": {"link": "mailto:a@b.c"}}
    assert sources_mod.urls_from_json(payload) == []


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _seed(sources_mod, ledger: Path) -> list[dict]:
    sources_mod.add_sources(ledger, ["https://a.example"], title="Alpha")
    sources_mod.add_sources(ledger, ["https://b.example"])
    sources_mod.add_sources(ledger, ["https://c.example"], title="Gamma")
    return json.loads(ledger.read_text(encoding="utf-8"))["sources"]


def test_render_markdown_lists_ids_and_urls(sources_mod, ledger: Path) -> None:
    block = sources_mod.render_sources(_seed(sources_mod, ledger))
    assert block.startswith("## Sources")
    assert "[1] https://a.example — Alpha" in block
    assert "[2] https://b.example" in block


def test_render_only_subset_and_ordering(sources_mod, ledger: Path) -> None:
    block = sources_mod.render_sources(_seed(sources_mod, ledger), style="plain", only={3, 1})
    lines = [ln for ln in block.splitlines() if ln.startswith("[")]
    assert lines[0].startswith("[1]") and lines[1].startswith("[3]")
    assert not any(ln.startswith("[2]") for ln in lines)


def test_render_bibtex_keys_match_ids(sources_mod, ledger: Path) -> None:
    block = sources_mod.render_sources(_seed(sources_mod, ledger), style="bibtex", only={1})
    assert "@misc{source1," in block
    assert r"\url{https://a.example}" in block


def test_render_empty_selection_is_empty_string(sources_mod, ledger: Path) -> None:
    assert sources_mod.render_sources(_seed(sources_mod, ledger), only=set()) == ""


# ---------------------------------------------------------------------------
# Verification — the guarantee
# ---------------------------------------------------------------------------


def _verify(sources_mod, ledger: Path, tmp_path: Path, text: str, **kw):
    draft = tmp_path / "draft.md"
    draft.write_text(text, encoding="utf-8")
    sources = json.loads(ledger.read_text(encoding="utf-8"))["sources"]
    return sources_mod.verify_draft(draft, sources, **kw)


def test_well_formed_draft_passes(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = (
        "Ice is less dense than liquid water and floats.[1][2]\n\n"
        "Sources:\n[1] https://a.example\n[2] https://b.example\n"
    )
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text)
    assert (code, errors) == (0, [])


def test_unknown_citation_id_fails(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = "A claim with an invented source id here.[42]\n\nSources:\n[42] https://fake.example\n"
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text)
    assert code == 1
    # Must be flagged as an inline citation the ledger never issued — not merely
    # as a stray Sources-block line, which is a separate (weaker) error.
    assert any("hallucinated or renumbered" in e for e in errors), errors


def test_sources_block_url_must_match_ledger(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = "A real claim carrying a real id.[1]\n\nSources:\n[1] https://wrong.example\n"
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text)
    assert code == 1
    assert any("does not match the ledger" in e for e in errors)


def test_missing_sources_block_fails(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, "A real claim carrying an id.[1]\n")
    assert code == 1
    assert any("no `Sources:` block" in e for e in errors)


def test_cited_but_absent_from_block_fails(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = (
        "First claim about the topic at hand.[1]\n"
        "Second claim about the topic at hand.[2]\n\n"
        "Sources:\n[1] https://a.example\n"
    )
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text)
    assert code == 1
    assert any("absent from the Sources block" in e for e in errors)


def test_brackets_inside_code_fences_are_not_citations(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = "Prose with no external claims in it.\n\n```python\nvalue = arr[42]\n```\n"
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text)
    assert (code, errors) == (0, [])


def test_markdown_links_are_not_citations(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = "See the [docs](https://x.example) for the full option list.\n"
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text)
    assert (code, errors) == (0, [])


def test_min_coverage_gate(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = (
        "A cited claim about the subject matter.[1]\n"
        "An uncited claim about the subject matter.\n"
        "Another uncited claim about the subject matter.\n"
        "A third uncited claim about the subject matter.\n\n"
        "Sources:\n[1] https://a.example\n"
    )
    ok_code, _, _ = _verify(sources_mod, ledger, tmp_path, text)
    assert ok_code == 0
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text, min_coverage=0.5)
    assert code == 1
    assert any("coverage" in e for e in errors)


def test_over_citation_warns_without_failing(sources_mod, ledger: Path, tmp_path: Path) -> None:
    sources_mod.add_sources(
        ledger, [f"https://s{i}.example" for i in range(1, 5)]
    )
    text = (
        "One sentence leaning on far too many sources at once.[1][2][3][4]\n\n"
        "Sources:\n"
        + "".join(f"[{i}] https://s{i}.example\n" for i in range(1, 5))
    )
    code, errors, warnings = _verify(sources_mod, ledger, tmp_path, text)
    assert (code, errors) == (0, [])
    assert any("more than 3 citations" in w for w in warnings)


def test_strict_mode_promotes_warnings_to_failure(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = "A cited claim about the subject.[1]\n\nSources:\n[1] https://a.example\n"
    assert _verify(sources_mod, ledger, tmp_path, text)[0] == 0
    assert _verify(sources_mod, ledger, tmp_path, text, strict=True)[0] == 1


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


def test_cli_add_render_verify_roundtrip(sources_mod, tmp_path: Path, capsys) -> None:
    ledger = tmp_path / "cli.json"
    args = ["--ledger", str(ledger)]
    assert sources_mod.main(args + ["add", "https://a.example", "https://b.example"]) == 0
    assert "[1] https://a.example" in capsys.readouterr().out

    draft = tmp_path / "d.md"
    draft.write_text("Only the first source is used here.[1]\n", encoding="utf-8")
    assert sources_mod.main(args + ["render", "--cited-in", str(draft)]) == 0
    block = capsys.readouterr().out
    assert "[1] https://a.example" in block and "[2]" not in block

    with draft.open("a", encoding="utf-8") as fh:
        fh.write("\n" + block)
    assert sources_mod.main(args + ["verify", str(draft)]) == 0


def test_cli_reset_empties_the_ledger(sources_mod, tmp_path: Path, capsys) -> None:
    ledger = tmp_path / "r.json"
    args = ["--ledger", str(ledger)]
    sources_mod.main(args + ["add", "https://a.example"])
    capsys.readouterr()
    assert sources_mod.main(args + ["reset"]) == 0
    capsys.readouterr()
    assert sources_mod.main(args + ["add", "https://z.example"]) == 0
    assert "[1] https://z.example" in capsys.readouterr().out


def test_cli_verify_missing_draft_returns_2(sources_mod, tmp_path: Path) -> None:
    ledger = tmp_path / "m.json"
    code = sources_mod.main(["--ledger", str(ledger), "verify", str(tmp_path / "nope.md")])
    assert code == 2


def test_cli_ledger_path_prefers_flag_over_env(sources_mod, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HERMES_CITATION_LEDGER", str(tmp_path / "env.json"))
    flagged = tmp_path / "flag.json"
    assert sources_mod.resolve_ledger_path(str(flagged)) == flagged
    assert sources_mod.resolve_ledger_path(None) == tmp_path / "env.json"


def test_cli_ledger_path_defaults_under_hermes_home(sources_mod, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HERMES_CITATION_LEDGER", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    path = sources_mod.resolve_ledger_path(None)
    assert path.parts[-3:] == ("cache", "citations", "ledger.json")
    assert str(tmp_path) in str(path)


def test_corrupt_ledger_raises_actionable_error(sources_mod, tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        sources_mod.load_ledger(bad)
    assert "reset" in str(exc.value)


# ---------------------------------------------------------------------------
# Fact-checking: evidence quotes and [unverified] markers
# ---------------------------------------------------------------------------

_PAGE = (
    "Water expands when it freezes.\n"
    "Ice is about 9% less   dense than liquid water,\n"
    "which is why icebergs float.\n"
)


def test_quote_verbatim_match_is_whitespace_and_case_insensitive(sources_mod, ledger: Path) -> None:
    sources_mod.add_sources(ledger, ["https://a.example"])
    entry = sources_mod.attach_quote(
        ledger, 1, "ice is about 9% less dense than liquid water,", _PAGE
    )
    assert len(entry["quotes"]) == 1


def test_quote_rejects_paraphrase(sources_mod, ledger: Path) -> None:
    sources_mod.add_sources(ledger, ["https://a.example"])
    with pytest.raises(SystemExit) as exc:
        sources_mod.attach_quote(ledger, 1, "Frozen water is roughly 9% lighter", _PAGE)
    assert "not found verbatim" in str(exc.value)


def test_quote_rejects_unknown_id_and_short_text(sources_mod, ledger: Path) -> None:
    sources_mod.add_sources(ledger, ["https://a.example"])
    with pytest.raises(SystemExit) as exc:
        sources_mod.attach_quote(ledger, 7, "which is why icebergs float.", _PAGE)
    assert "no source [7]" in str(exc.value)
    with pytest.raises(SystemExit) as exc:
        sources_mod.attach_quote(ledger, 1, "icebergs float.", _PAGE)
    assert "too short" in str(exc.value)


def test_quote_is_idempotent(sources_mod, ledger: Path) -> None:
    sources_mod.add_sources(ledger, ["https://a.example"])
    sources_mod.attach_quote(ledger, 1, "Water expands when it freezes.", _PAGE)
    entry = sources_mod.attach_quote(ledger, 1, "water  expands when it freezes.", _PAGE)
    assert len(entry["quotes"]) == 1


def test_verify_evidence_gate_requires_quotes(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = (
        "A claim supported by the first source.[1]\n\n"
        "Sources:\n[1] https://a.example\n"
    )
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text, require_evidence=True)
    assert code == 1
    assert any("no verbatim evidence quote" in e for e in errors)

    sources_mod.attach_quote(ledger, 1, "Water expands when it freezes.", _PAGE)
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text, require_evidence=True)
    assert (code, errors) == (0, [])


def test_evidence_gate_only_applies_to_cited_sources(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    sources_mod.attach_quote(ledger, 1, "Water expands when it freezes.", _PAGE)
    # [2] and [3] have no quotes but are not cited — the gate must not fail on them.
    text = "A claim supported by the first source.[1]\n\nSources:\n[1] https://a.example\n"
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text, require_evidence=True)
    assert (code, errors) == (0, [])


def test_unverified_marker_counts_toward_coverage(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = (
        "A cited claim about the subject matter.[1]\n"
        "A model-knowledge claim declared as such.[unverified]\n\n"
        "Sources:\n[1] https://a.example\n"
    )
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text, min_coverage=0.9)
    assert (code, errors) == (0, [])


def test_unverified_marker_does_not_hide_uncited_sentences(sources_mod, ledger: Path, tmp_path: Path) -> None:
    _seed(sources_mod, ledger)
    text = (
        "A cited claim about the subject matter.[1]\n"
        "An uncited, unmarked claim about the subject.\n"
        "Another uncited, unmarked claim about the subject.\n\n"
        "Sources:\n[1] https://a.example\n"
    )
    code, errors, _ = _verify(sources_mod, ledger, tmp_path, text, min_coverage=0.9)
    assert code == 1
    assert any("coverage" in e for e in errors)


def test_render_evidence_style_includes_quotes(sources_mod, ledger: Path) -> None:
    _seed(sources_mod, ledger)
    sources_mod.attach_quote(ledger, 1, "Water expands when it freezes.", _PAGE)
    sources = json.loads(ledger.read_text(encoding="utf-8"))["sources"]
    block = sources_mod.render_sources(sources, style="evidence", only={1})
    assert "[1] https://a.example" in block
    assert '> "Water expands when it freezes."' in block
    plain = sources_mod.render_sources(sources, style="markdown", only={1})
    assert "Water expands" not in plain


def test_evidence_renderer_marks_every_continuation_including_empty_lines(sources_mod):
    quote = 'The screen measured 17"\n\n> 90% [2].\n    > "literal"'
    block = sources_mod.render_sources(
        [{"id": 1, "url": "https://example.org/pilot", "quotes": [{"text": quote}]}], style="evidence",
    )
    assert block.splitlines()[-5:] == [
        '    <!--hermes-evidence:4--> > "The screen measured 17"', '    <!--hermes-evidence-line-->',
        '    <!--hermes-evidence-line-->> 90% [2].', '    <!--hermes-evidence-line-->    > "literal""',
        '    <!--/hermes-evidence-->',
    ]


def test_evidence_roundtrip_preserves_literal_references_but_not_following_caveat(sources_mod, monkeypatch):
    # Exercise the actual producer and consumer; neither skill imports the other.
    office = SKILL_DIR.parents[1] / "productivity" / "microsoft-office" / "scripts"
    monkeypatch.syspath_prepend(str(office))
    from report_md import parse_report, missing_sources

    for first in ('The evaluator reported: "', 'Display size 17"', 'She called it "complete"'):
        for literal in (2, 17):
            quote = f'{first}\n\n> 90% completed [{literal}]."'
            block = sources_mod.render_sources([
                {"id": 1, "url": "https://example.org/pilot", "quotes": [{"text": quote}]},
                {"id": 2, "url": "https://example.org/budget"},
            ], style="evidence")
            report = parse_report(block + '\n> Ordinary caveat [37]: 17"\n')
            assert not report.problems and report.sources[1]["quotes"] == [f'"{quote}"']
            assert report.cited_ids() == [37] and missing_sources(report) == [37]


def test_cli_quote_and_evidence_verify_roundtrip(sources_mod, tmp_path: Path, capsys) -> None:
    ledger = tmp_path / "ev.json"
    page = tmp_path / "page.txt"
    page.write_text(_PAGE, encoding="utf-8")
    args = ["--ledger", str(ledger)]
    assert sources_mod.main(args + ["add", "https://a.example"]) == 0
    capsys.readouterr()

    assert (
        sources_mod.main(
            args + ["quote", "1", "--text", "Water expands when it freezes.", "--from", str(page)]
        )
        == 0
    )
    assert "evidence attached" in capsys.readouterr().out

    draft = tmp_path / "d.md"
    draft.write_text(
        "A claim resting on the source page.[1]\n\nSources:\n[1] https://a.example\n",
        encoding="utf-8",
    )
    assert sources_mod.main(args + ["verify", str(draft), "--evidence"]) == 0
    capsys.readouterr()
    assert sources_mod.main(args + ["render", "--style", "evidence"]) == 0
    assert '> "Water expands when it freezes."' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Markdown-markup tolerance in the verbatim check
#
# Retrieval returns markdown, so the most citation-worthy sentences are the
# ones carrying inline links and emphasis around terms.  Requiring the agent to
# reproduce that markup pushed a real live run toward a weaker evidence
# fragment, which is the opposite of the skill's purpose.
# ---------------------------------------------------------------------------

# Verbatim shape of the MedlinePlus sentence as web_extract returns it.
_MD_PAGE = (
    "Variations in several additional genes, including "
    "_[ERAP1](https://medlineplus.gov/genetics/gene/erap1/)_, "
    "_[IL1A](https://medlineplus.gov/genetics/gene/il1a/)_, and "
    "_[IL23R](https://medlineplus.gov/genetics/gene/il23r/)_, have also been\n"
    "associated with ankylosing spondylitis.\n"
    "While over 90% of AS patients have an HLA-B\\*27 haplotype, only around 5% develop AS.\n"
)


def test_quote_matches_through_inline_links_and_emphasis(sources_mod, ledger: Path) -> None:
    sources_mod.add_sources(ledger, ["https://medlineplus.gov/x"])
    entry = sources_mod.attach_quote(
        ledger,
        1,
        "Variations in several additional genes, including ERAP1, IL1A, and IL23R, "
        "have also been associated with ankylosing spondylitis.",
        _MD_PAGE,
    )
    assert len(entry["quotes"]) == 1
    # The stored quote keeps the caller's clean prose — no extractor artifacts
    # leak into the rendered deliverable.
    assert "medlineplus.gov/genetics/gene" not in entry["quotes"][0]["text"]


def test_quote_matches_through_escaped_asterisks(sources_mod, ledger: Path) -> None:
    sources_mod.add_sources(ledger, ["https://frontiersin.org/x"])
    entry = sources_mod.attach_quote(
        ledger, 1, "over 90% of AS patients have an HLA-B*27 haplotype", _MD_PAGE
    )
    assert entry["quotes"][0]["text"] == "over 90% of AS patients have an HLA-B*27 haplotype"


def test_markup_tolerance_does_not_admit_paraphrase(sources_mod, ledger: Path) -> None:
    """Seeing through markup must not weaken the substantive check."""
    sources_mod.add_sources(ledger, ["https://medlineplus.gov/x"])
    with pytest.raises(SystemExit) as exc:
        sources_mod.attach_quote(
            ledger, 1, "Several other immune genes are also linked to the disease.", _MD_PAGE
        )
    assert "not found verbatim" in str(exc.value)


# ---------------------------------------------------------------------------
# render --replace-in
# ---------------------------------------------------------------------------


def test_render_replace_in_rewrites_block_idempotently(sources_mod, tmp_path: Path, capsys) -> None:
    ledger = tmp_path / "rp.json"
    page = tmp_path / "p.txt"
    page.write_text(_PAGE, encoding="utf-8")
    args = ["--ledger", str(ledger)]
    sources_mod.main(args + ["add", "https://a.example", "https://b.example"])
    sources_mod.main(
        args + ["quote", "1", "--text", "Water expands when it freezes.", "--from", str(page)]
    )
    capsys.readouterr()

    draft = tmp_path / "d.md"
    draft.write_text(
        "A claim resting on the first source.[1]\n\n## Sources\n\n[1] https://stale.example\n",
        encoding="utf-8",
    )
    assert sources_mod.main(args + ["render", "--style", "evidence", "--replace-in", str(draft)]) == 0
    first = draft.read_text(encoding="utf-8")
    assert "stale.example" not in first
    assert first.count("## Sources") == 1
    assert '> "Water expands when it freezes."' in first
    # [2] is registered but uncited — --replace-in filters to cited ids.
    assert "b.example" not in first

    assert sources_mod.main(args + ["render", "--style", "evidence", "--replace-in", str(draft)]) == 0
    assert draft.read_text(encoding="utf-8") == first, "second run must be a no-op"
    capsys.readouterr()
    assert sources_mod.main(args + ["verify", str(draft), "--evidence"]) == 0


def test_render_replace_in_appends_when_no_block_exists(sources_mod, tmp_path: Path, capsys) -> None:
    ledger = tmp_path / "ap.json"
    args = ["--ledger", str(ledger)]
    sources_mod.main(args + ["add", "https://a.example"])
    draft = tmp_path / "d.md"
    draft.write_text("A claim resting on the first source.[1]\n", encoding="utf-8")
    assert sources_mod.main(args + ["render", "--replace-in", str(draft)]) == 0
    body = draft.read_text(encoding="utf-8")
    assert body.startswith("A claim resting on the first source.[1]")
    assert "## Sources" in body and "[1] https://a.example" in body
    capsys.readouterr()


# ---------------------------------------------------------------------------
# Output legibility
# ---------------------------------------------------------------------------




def test_stats_reports_provenance_total_matching_coverage(sources_mod, ledger: Path, tmp_path: Path) -> None:
    """The stats line's counts must reconcile with the percentage it prints."""
    _seed(sources_mod, ledger)
    text = (
        "A cited claim about the subject matter.[1]\n"
        "A claim both cited and hedged as uncertain.[2][unverified]\n"
        "A model-knowledge claim declared as such.[unverified]\n"
        "An uncited, unmarked claim about the subject.\n\n"
        "Sources:\n[1] https://a.example\n[2] https://b.example\n"
    )
    _code, _errors, warnings = _verify(sources_mod, ledger, tmp_path, text)
    stats = warnings[0]
    # 4 sentences, 3 with provenance (the both-marked sentence counts once).
    assert "4 prose sentence(s), 3 with declared provenance (75%)" in stats


# ---------------------------------------------------------------------------
# Report scope, read state, source limitations, input receipt
# ---------------------------------------------------------------------------


def _cli(sources_mod, capsys, *argv: str) -> tuple[int, str]:
    code = sources_mod.main(list(argv))
    return code, capsys.readouterr().out


def test_worker_rewrite_preserves_fenced_examples(sources_mod, tmp_path: Path) -> None:
    report = ["--report", str(tmp_path)]
    sources_mod.main([*report, "add", "https://one.example"])
    sources_mod.main([*report, "--worker", "w", "add", "https://two.example"])
    draft = tmp_path / "section.md"
    code = (
        "````md\n```py\nprint(data[1])\n```\n~~~~\nx[99]\n```` not closing\ny[42]\n`````  \n"
        "~~~md\n```\nz[1]\n~~~\n"
    )
    draft.write_text(code + "Finding [1].\n", encoding="utf-8")
    assert sources_mod.main([*report, "merge", "--rewrite", f"w={draft}"]) == 0
    assert draft.read_text(encoding="utf-8") == code + "Finding [2].\n"
    assert sources_mod.cited_ids(code + "Finding [2].") == {2}


def test_worker_annotations_use_report_ids_but_quotes_stay_verbatim(sources_mod, tmp_path: Path) -> None:
    report = ["--report", str(tmp_path)]
    lane = [*report, "--worker", "w"]
    sources_mod.main([*report, "add", "https://other.example"])
    sources_mod.main([*lane, "add", "https://origin.example", "https://copy.example", "https://context.example"])
    sources_mod.main([*lane, "origin", "2", "--same-as", "1", "--reason", "reprint of [1]"])
    sources_mod.main([*lane, "read", "2", "--state", "partial", "--note", "compare with [3]"])
    sources_mod.main([*lane, "classify", "1", "--class", "vendor", "--reason", "published by [1]"])
    sources_mod.main([*lane, "claim", "According to [1]", "--accounts", "1,2", "--reason", "disputed by [2]"])
    quote = "Table [1] on the page"
    sources_mod.attach_quote(sources_mod.resolve_ledger_path(report=str(tmp_path), worker="w"), 2, quote, quote)
    sources_mod.main([*report, "merge"])
    draft, out = tmp_path / "draft.md", tmp_path / "published.md"
    draft.write_text("The copy [3].", encoding="utf-8")
    assert sources_mod.main([*report, "publish", str(draft), "--out", str(out), "--limitations", "--style", "evidence"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "reprint of [2]" in text and "compare with [4]" in text and "[4] https://context.example" in text
    assert "According to [2]" in text and "disputed by [3]" in text and quote in text
    data = sources_mod.load_ledger(sources_mod.resolve_ledger_path(report=str(tmp_path)))
    assert data["sources"][1]["class"]["reason"] == "published by [2]"


def test_worker_resolution_advances_open_claim_but_not_parent_decision(sources_mod, tmp_path: Path) -> None:
    report = ["--report", str(tmp_path)]
    lane = [*report, "--worker", "w"]
    sources_mod.main([*report, "add", "https://other.example"])
    sources_mod.main([*lane, "add", "https://a.example", "https://b.example"])
    sources_mod.main([*lane, "claim", "Actual price", "--accounts", "1,2", "--reason", "different prices"])
    path = sources_mod.resolve_ledger_path(report=str(tmp_path))
    sources_mod.main([*report, "merge"])
    assert sources_mod.load_ledger(path)["claims"][0]["status"] == "unresolved"
    sources_mod.main([*lane, "resolve", "C1", "--by", "2", "--reason", "confirmed by [2]"])
    sources_mod.main([*report, "merge"])
    claim, = sources_mod.load_ledger(path)["claims"]
    assert (claim["status"], claim.get("resolved_by"), claim.get("resolution")) == ("resolved", 3, "confirmed by [3]")
    sources_mod.main([*report, "resolve", "C1", "--by", "2", "--reason", "later correction"])
    sources_mod.main([*report, "merge"])
    claim, = sources_mod.load_ledger(path)["claims"]
    assert claim["resolved_by"] == 2 and claim["resolution"] == "later correction"


def test_overlapping_origin_groups_merge_transitively_without_cycles(sources_mod, tmp_path: Path, capsys) -> None:
    report = ["--report", str(tmp_path)]
    for worker, copy, root in (("a", "2", "1"), ("b", "1", "2"), ("c", "2", "3")):
        lane = [*report, "--worker", worker]
        sources_mod.main([*lane, "add", "https://a.example", "https://b.example", "https://c.example"])
        sources_mod.main([*lane, "origin", copy, "--same-as", root, "--reason", "syndicated story"])
        sources_mod.main([*report, "merge"])
        _, text = _cli(sources_mod, capsys, *report, "limitations")
        expected = 1 if worker == "c" else 2
        assert f"Independent origins: {expected} across 3" in text
    sources_mod.main([*report, "merge"])
    _, repeated = _cli(sources_mod, capsys, *report, "limitations")
    assert repeated.split("## Source limitations")[-1] == text.split("## Source limitations")[-1]


def test_concurrent_merges_rewrite_each_draft_once(sources_mod, tmp_path: Path) -> None:
    report = ["--report", str(tmp_path)]
    sources_mod.main([*report, "add", "https://one.example", "https://two.example"])
    sources_mod.main([*report, "--worker", "w", "add", "https://two.example", "https://one.example"])
    drafts = [tmp_path / f"section-{i}.md" for i in range(6)]
    for draft in drafts:
        draft.write_text("Two [1]. One [2].\n" * 2000, encoding="utf-8")

    def merge(draft: Path) -> None:
        subprocess.run(
            [sys.executable, str(SCRIPT), *report, "merge", "--rewrite", f"w={draft}"],
            stdin=subprocess.DEVNULL, check=True, timeout=30,
        )

    with ThreadPoolExecutor(max_workers=len(drafts)) as pool:
        list(pool.map(merge, drafts))
    for draft in drafts:
        sources_mod.main([*report, "merge", "--rewrite", f"w={draft}"])
        assert draft.read_text(encoding="utf-8") == "Two [2]. One [1].\n" * 2000


@pytest.mark.parametrize("worker_only", [False, True])
def test_reset_starts_a_fresh_rewrite_generation_without_touching_drafts(sources_mod, tmp_path: Path, worker_only) -> None:
    report = ["--report", str(tmp_path)]
    lane = [*report, "--worker", "w"]
    other = [*report, "--worker", "other"]
    draft = tmp_path / "section.md"
    sources_mod.main([*report, "add", "https://first.example"])
    sources_mod.main([*lane, "add", "https://second.example"])
    draft.write_text("Original [1].", encoding="utf-8")
    sources_mod.main([*report, "merge", "--rewrite", f"w={draft}"])
    sources_mod.main([*other, "add", "https://pending.example"])
    assert sources_mod.main([*(lane if worker_only else report), "reset"]) == 0
    assert draft.read_text(encoding="utf-8") == "Original [2]."
    sources_mod.main([*report, "merge"])
    path = sources_mod.resolve_ledger_path(report=str(tmp_path))
    urls = [e["url"] for e in sources_mod.load_ledger(path)["sources"]]
    assert urls == (["https://first.example", "https://second.example", "https://pending.example"] if worker_only else [])
    sources_mod.main([*report, "add", "https://anchor.example"])
    sources_mod.main([*lane, "add", "https://new.example"])
    draft.write_text("New [1].", encoding="utf-8")
    sources_mod.main([*report, "merge", "--rewrite", f"w={draft}"])
    assert draft.read_text(encoding="utf-8") == f"New [{len(urls) + 2}]."


def test_report_reset_does_not_overwrite_unrecognized_json(sources_mod, tmp_path: Path) -> None:
    report = ["--report", str(tmp_path)]
    sources_mod.main([*report, "add", "https://a.example"])
    unrelated = tmp_path / ".citations" / "fragments" / "draft.json"
    unrelated.write_text('{"draft": "notes"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="draft.json"):
        sources_mod.main([*report, "reset"])
    assert unrelated.read_text(encoding="utf-8") == '{"draft": "notes"}'
    assert sources_mod.main([*report, "list"]) == 0
    assert sources_mod.load_ledger(sources_mod.resolve_ledger_path(report=str(tmp_path)))["sources"]


@pytest.mark.parametrize("legacy", [False, True])
def test_worker_tool_errors_are_literal_not_citations(sources_mod, tmp_path: Path, legacy) -> None:
    report = ["--report", str(tmp_path)]
    lane = [*report, "--worker", "w"]
    sources_mod.main([*report, "add", "https://unrelated.example"])
    raw = tmp_path / "fetch.json"
    url = "https://failed.example"
    errors = ["HTTP [403] Forbidden", "attempt [1]"]
    raw.write_text(json.dumps({"results": [{"url": url, "error": e} for e in errors]}), encoding="utf-8")
    sources_mod.main([*lane, "ingest", str(raw), "--via", "custom"])
    if legacy:
        fragment = sources_mod.resolve_ledger_path(report=str(tmp_path), worker="w")
        data = sources_mod.load_ledger(fragment)
        for event in data["sources"][0]["reads"]:
            event.pop("note_kind", None)
        sources_mod.save_ledger(fragment, data)
    sources_mod.main([*lane, "read", "1", "--state", "unavailable", "--via", "custom", "--note", "attempt [1]"])
    sources_mod.main([*lane, "read", "1", "--state", "partial", "--note", "see https://x.example/?filter[1]=X and [1]"])
    assert sources_mod.main([*report, "merge"]) == 0
    sources_mod.main([*report, "merge"])
    data = sources_mod.load_ledger(sources_mod.resolve_ledger_path(report=str(tmp_path)))
    notes = [event["note"] for event in data["sources"][1]["reads"]]
    assert notes == [*errors, "attempt [2]", "see https://x.example/?filter[1]=X and [2]"]
    draft, out = tmp_path / "draft.md", tmp_path / "out.md"
    draft.write_text("Failed [2].", encoding="utf-8")
    assert sources_mod.main([*report, "publish", str(draft), "--out", str(out), "--limitations"]) == 0
    assert "unrelated.example" not in out.read_text(encoding="utf-8")


def test_appendix_lists_claim_citations_before_rendering_punctuation(sources_mod, tmp_path: Path) -> None:
    report = ["--report", str(tmp_path)]
    lane = [*report, "--worker", "w"]
    sources_mod.main([*report, "add", "https://anchor.example"])
    sources_mod.main([*lane, "add", "https://a.example", "https://b.example", "https://context.example"])
    sources_mod.main([*lane, "claim", "Price according to [3]", "--accounts", "1,2", "--reason", "different prices"])
    sources_mod.main([*report, "merge"])
    draft, out = tmp_path / "draft.md", tmp_path / "out.md"
    draft.write_text("Source A [2].", encoding="utf-8")
    assert sources_mod.main([*report, "publish", str(draft), "--out", str(out), "--limitations"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "Price according to [4]:" in text and "[4] https://context.example" in text


def test_failed_manifest_write_cannot_double_convert_a_draft(sources_mod, tmp_path: Path) -> None:
    report = ["--report", str(tmp_path)]
    sources_mod.main([*report, "add", "https://one.example", "https://two.example"])
    sources_mod.main([*report, "--worker", "w", "add", "https://two.example", "https://one.example"])
    mapping = sources_mod.merge_fragments(tmp_path)["w"]
    draft = tmp_path / "draft.md"
    draft.write_text("Two [1]. One [2].", encoding="utf-8")
    blocker = tmp_path / ".citations" / f".manifest.json.tmp{os.getpid()}"
    blocker.mkdir()
    try:
        with pytest.raises(OSError):
            sources_mod.rewrite_worker_draft(tmp_path, "w", draft, mapping)
    finally:
        blocker.rmdir()
    sources_mod.main([*report, "merge", "--rewrite", f"w={draft}"])
    assert draft.read_text(encoding="utf-8") == "Two [2]. One [1]."


@pytest.mark.platforms("posix")
def test_worker_rewrite_tracks_the_same_target_through_a_symlink(sources_mod, tmp_path: Path) -> None:
    report = ["--report", str(tmp_path)]
    sources_mod.main([*report, "add", "https://one.example", "https://two.example"])
    sources_mod.main([*report, "--worker", "w", "add", "https://two.example", "https://one.example"])
    target, alias = tmp_path / "draft.md", tmp_path / "alias.md"
    target.write_text("Two [1]. One [2].", encoding="utf-8")
    alias.symlink_to(target)
    for path in (alias, target, alias):
        assert sources_mod.main([*report, "merge", "--rewrite", f"w={path}"]) == 0
        assert alias.is_symlink() and target.read_text(encoding="utf-8") == "Two [2]. One [1]."


def test_unrendered_origin_reason_cannot_publish_a_private_input(sources_mod, tmp_path: Path) -> None:
    report = ["--report", str(tmp_path)]
    sources_mod.main([*report, "add", "https://a.example", "https://b.example", "https://c.example"])
    sources_mod.main([*report, "input", "private-data", "--alias", "Confidential input", "--state", "discovered"])
    sources_mod.main([*report, "origin", "2", "--same-as", "1", "--reason", "same author"])
    sources_mod.main([*report, "origin", "3", "--same-as", "1", "--reason", "compare [4]"])
    draft, out = tmp_path / "draft.md", tmp_path / "out.md"
    draft.write_text("Copies [2] and [3].", encoding="utf-8")
    assert sources_mod.main([*report, "publish", str(draft), "--out", str(out), "--limitations", "--receipt"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "same author" in text and "Listed but not read: 1" in text
    assert "Confidential input" not in text and "[4]" not in text


@pytest.mark.parametrize("literal", [
    "Read https://example.org/results?filter[1]=X and [results](https://example.org/?filter[99]=Y)",
    "> ```py\n> x[1] = a[99]\n> ```",
    "> > ~~~\n> > x[1] = a[99]\n> Prose resumes here.",
])
def test_worker_draft_literals_are_neither_rewritten_nor_counted(sources_mod, tmp_path: Path, literal: str) -> None:
    report = ["--report", str(tmp_path)]
    sources_mod.main([*report, "add", "https://anchor.example"])
    sources_mod.main([*report, "--worker", "w", "add", "https://worker.example"])
    draft, out = tmp_path / "draft.md", tmp_path / "out.md"
    draft.write_text(f"{literal}\nProse [1].", encoding="utf-8")
    assert sources_mod.main([*report, "merge", "--rewrite", f"w={draft}"]) == 0
    text = draft.read_text(encoding="utf-8")
    assert text == f"{literal}\nProse [2]."
    assert sources_mod.cited_ids(text) == {2}
    assert sources_mod.main([*report, "publish", str(draft), "--out", str(out)]) == 0
    assert "anchor.example" not in out.read_text(encoding="utf-8")


def test_report_ledgers_and_worker_fragments_stay_isolated(sources_mod, tmp_path: Path, monkeypatch, capsys) -> None:
    """Concurrent reports never share ids, a profile reset cannot reach them,
    and merged worker drafts resolve to the report's own ids."""
    a, b, c = (str(tmp_path / n) for n in ("a", "b", "c"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile-a"))
    _cli(sources_mod, capsys, "--report", a, "add", "https://shared.example/s")
    _cli(sources_mod, capsys, "--report", a, "add", "https://a.example/only")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile-b"))
    _cli(sources_mod, capsys, "--report", b, "add", "https://b.example/only")
    _cli(sources_mod, capsys, "--report", b, "add", "https://shared.example/s")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile-a"))
    _cli(sources_mod, capsys, "add", "https://third.example")
    _cli(sources_mod, capsys, "reset")
    for report, ids in ((a, ("https://shared.example/s", "https://a.example/only")),
                        (b, ("https://b.example/only", "https://shared.example/s"))):
        entries = sources_mod.load_ledger(sources_mod.resolve_ledger_path(report=report))["sources"]
        assert [e["url"] for e in entries] == list(ids)

    for worker, urls in (("lane1", ["https://x.example", "https://shared.example/s"]),
                         ("lane2", ["https://shared.example/s", "https://y.example"])):
        for url in urls:
            _cli(sources_mod, capsys, "--report", c, "--worker", worker, "add", url)
    draft = tmp_path / "lane2.md"
    draft.write_text("Lane two shared finding here.[1] Lane two extra point.[2]\n", encoding="utf-8")
    code, _ = _cli(sources_mod, capsys, "--report", c, "merge", "--rewrite", f"lane2={draft}")
    assert code == 0
    assert draft.read_text(encoding="utf-8") == "Lane two shared finding here.[2] Lane two extra point.[3]\n"
    # A later merge must not remap already-rewritten ids again, even after the
    # worker edits the draft ({1: 2, 2: 3} would turn [2] into [3]).
    edited = "Lane two shared finding here.[2] Lane two extra point, now longer.[3]\n"
    draft.write_text(edited, encoding="utf-8")
    code, out = _cli(sources_mod, capsys, "--report", c, "merge", "--rewrite", f"lane2={draft}")
    assert code == 0 and "already rewritten" in out
    assert draft.read_text(encoding="utf-8") == edited

    # A third report starting later leaves both earlier reports resolvable.
    _cli(sources_mod, capsys, "--report", str(tmp_path / "d"), "add", "https://b.example/only")
    for report, text in ((a, "Shared point here today.[1] A-only point here.[2]\n"),
                         (b, "B-only point here today.[1] Shared point here.[2]\n")):
        d = tmp_path / f"{Path(report).name}.md"
        d.write_text(text, encoding="utf-8")
        _cli(sources_mod, capsys, "--report", report, "render", "--replace-in", str(d))
        code, out = _cli(sources_mod, capsys, "--report", report, "verify", str(d), "--strict")
        assert code == 0, out

    # Claims merge with their resolving account remapped alongside the accounts.
    for url in ("https://p.example", "https://q.example"):
        _cli(sources_mod, capsys, "--report", c, "--worker", "lane3", "add", url)
    _cli(sources_mod, capsys, "--report", c, "--worker", "lane3", "claim", "Range is 300 km",
         "--accounts", "1,2", "--reason", "two reviews disagree")
    _cli(sources_mod, capsys, "--report", c, "--worker", "lane3", "resolve", "C1", "--by", "2",
         "--reason", "newer measurement wins")
    _cli(sources_mod, capsys, "--report", c, "merge")
    claim = sources_mod.load_ledger(sources_mod.resolve_ledger_path(report=c))["claims"][0]
    assert claim["resolved_by"] in claim["accounts"] and claim["resolved_by"] == max(claim["accounts"])


def test_snippet_failed_fetch_and_truncation_are_never_full_reads(sources_mod, tmp_path: Path, capsys) -> None:
    ledger = str(tmp_path / "l.json")
    search = {"data": {"web": [{"url": "https://s.example", "title": "S", "description": "snippet"},
                               {"url": "https://t.example", "title": "T", "description": "snippet"}]}}
    extract = {"results": [
        {"url": "https://s.example", "content": "", "error": "redirect target refused"},
        {"url": "https://t.example", "content": "head\n[... middle omitted — see footer ...]\ntail\n[TRUNCATED]", "error": None},
    ]}
    for i, payload in enumerate((search, extract)):
        p = tmp_path / f"{i}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        _cli(sources_mod, capsys, "--ledger", ledger, "ingest", str(p))
    draft = tmp_path / "d.md"
    draft.write_text("The figure comes from the snippet page.[1] More detail is on the long page.[2]\n", encoding="utf-8")
    _cli(sources_mod, capsys, "--ledger", ledger, "render", "--replace-in", str(draft))
    by_id = {s["id"]: s for s in sources_mod.load_ledger(Path(ledger))["sources"]}
    assert sources_mod.provenance.read_badge(by_id[1]) == "unavailable — search result only"
    assert sources_mod.provenance.read_badge(by_id[2]) == "read in part"
    code, out = _cli(sources_mod, capsys, "--ledger", ledger, "verify", str(draft), "--strict")
    assert code == 1 and "cited but not read in full" in out


def test_syndicated_copies_are_one_origin_and_disputes_stay_open(sources_mod, tmp_path: Path, capsys) -> None:
    ledger = str(tmp_path / "l.json")
    for url in ("https://vendor.example/pr", "https://n1.example/copy", "https://n2.example/copy", "https://lab.example/t"):
        _cli(sources_mod, capsys, "--ledger", ledger, "add", url, "--state", "retrieved")
    with pytest.raises(SystemExit):
        sources_mod.main(["--ledger", ledger, "classify", "1", "--class", "vendor", "--reason", "x"])
    _cli(sources_mod, capsys, "--ledger", ledger, "classify", "1", "3", "--class", "vendor", "--reason", "vendor's own release")
    # A reprint classed as news is still the vendor's one origin, not news evidence.
    _cli(sources_mod, capsys, "--ledger", ledger, "classify", "2", "--class", "news", "--reason", "runs on a news site")
    _cli(sources_mod, capsys, "--ledger", ledger, "origin", "2", "3", "--same-as", "1", "--reason", "verbatim reprint")
    _cli(sources_mod, capsys, "--ledger", ledger, "claim", "Battery lasts 12 hours", "--accounts", "1,4", "--reason", "lab measured nine")
    _code, out = _cli(sources_mod, capsys, "--ledger", ledger, "limitations")
    assert "Independent origins: 2 across 4 source(s)." in out
    assert "Evidence classes: vendor 1 origin(s)." in out and "news" not in out.split("Evidence classes:")[1].split("\n")[0]
    assert "All classified evidence comes from vendors" in out
    assert "- C1 Battery lasts 12 hours: [1] (vendor) vs [4]." in out

    # Published with prose citing only the vendor copy, the appendix's
    # references to the origin [1] and the other account [4] still resolve.
    draft = tmp_path / "d.md"
    draft.write_text("A news story repeats the battery figure.[2]\n", encoding="utf-8")
    shared = tmp_path / "shared.md"
    code, _ = _cli(sources_mod, capsys, "--ledger", ledger, "publish", str(draft), "--out", str(shared), "--limitations")
    text = shared.read_text(encoding="utf-8")
    block = text.split("## Sources", 1)[1].split("## Source limitations", 1)[0]
    assert code == 0 and all(f"[{i}] https://" in block for i in (1, 2, 4))


def test_published_copy_names_only_authorized_inputs(sources_mod, tmp_path: Path, capsys) -> None:
    report = str(tmp_path / "r")
    deck = tmp_path / "secret-dir" / "board.md"
    deck.parent.mkdir()
    deck.write_text("numbers\n", encoding="utf-8")
    listed = tmp_path / "secret-dir" / "unrelated.md"
    listed.write_text("other\n", encoding="utf-8")
    _cli(sources_mod, capsys, "--report", report, "input", str(deck), "--alias", "Board deck /home/alice/q3.md", "--state", "retrieved")
    _cli(sources_mod, capsys, "--report", report, "input", str(listed), "--alias", "Unrelated", "--state", "discovered")
    _cli(sources_mod, capsys, "--report", report, "add", "https://api.example/r?id=7&token=s3cret", "--state", "retrieved",
         "--title", "Export C:/Users/bob/export.csv")
    draft = tmp_path / "d.md"
    draft.write_text(
        "Revenue grew per the board deck.[1] The public report agrees on it.[3]\n"
        "Notes came from /workspace/client/test.md and D:\\clients\\acme\\notes.txt today.[1]\n"
        "See https://api.example/r?id=7&token=s3cret for the raw export.[3]\n"
        "The [deck](/home/alice/private.md) and ![chart](~/charts/q3.png) and file:///home/alice/private.md agree.[1]\n"
        "Mirror HTTPS://api.example/?token=TEST and https://api.example/?token=s3cret[3] too.[3]\n",
        encoding="utf-8",
    )
    out = tmp_path / "shared.md"
    out.write_text("previous shared copy\n", encoding="utf-8")
    bad = tmp_path / "bad.md"
    bad.write_text("This cites a source that was never registered.[9]\n", encoding="utf-8")
    code, _ = _cli(sources_mod, capsys, "--report", report, "publish", str(bad), "--out", str(out), "--receipt")
    assert code == 1 and out.read_text(encoding="utf-8") == "previous shared copy\n"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".shared")) == []

    code, _ = _cli(sources_mod, capsys, "--report", report, "publish", str(draft), "--out", str(out), "--receipt")
    shared = out.read_text(encoding="utf-8")
    assert code == 0 and "- [1] Board deck [local path]: read (cited)" in shared
    assert "Listed but not read: 1 private input(s)." in shared
    for leak in (str(tmp_path), "secret-dir", "s3cret", "Unrelated", "/home/alice", "/workspace/client",
                 "clients\\acme", "C:/Users/bob", "file:", "private.md", "~/charts", "TEST"):
        assert leak not in shared, leak
    assert "and [local path] today.[1]" in shared
    assert "The deck and chart and [local path] agree.[1]" in shared
    assert "https://api.example/?token=REDACTED[3] too.[3]" in shared


def test_publication_keeps_public_links_whole_and_masks_their_secrets(sources_mod, tmp_path: Path, capsys) -> None:
    report = str(tmp_path / "r")
    _cli(sources_mod, capsys, "--report", report, "add", "https://example.com/report", "--state", "retrieved")
    draft = tmp_path / "d.md"
    draft.write_text(
        "Path:/home/alice/private.md and (see /home/alice/notes.md) and `/home/alice/x.md` hold it.[1]\n"
        "Rows at https://api.example/a(b)?token=TEST and //cdn.example.com/f?sig=abc match.[1]\n"
        "See https://api.example/r?filter[]=a&token=TEST[1] and [file](files/item?token=TEST).[1]\n"
        "The [report](//example.com/report) and [wiki](https://en.wikipedia.org/wiki/Foo_(bar)) agree.[1]\n"
        "Search https://example.com/search?q=file:report.pdf or https://app.example/cb#access_token=abc.[1]\n",
        encoding="utf-8",
    )
    out = tmp_path / "shared.md"
    code, _ = _cli(sources_mod, capsys, "--report", report, "publish", str(draft), "--out", str(out))
    shared = out.read_text(encoding="utf-8")
    assert code == 0
    for leak in ("/home/alice", "private.md", "notes.md", "TEST", "abc"):
        assert leak not in shared, leak
    assert "Path:[local path] and (see [local path]) and `[local path]` hold it.[1]" in shared
    assert "https://api.example/a(b)?token=REDACTED and //cdn.example.com/f?sig=REDACTED match.[1]" in shared
    assert "&token=REDACTED[1] and [file](files/item?token=REDACTED).[1]" in shared
    assert "[report](//example.com/report) and [wiki](https://en.wikipedia.org/wiki/Foo_(bar)) agree.[1]" in shared
    assert "https://example.com/search?q=file:report.pdf or https://app.example/cb#access_token=REDACTED.[1]" in shared


def test_publish_masks_internal_apostrophes_in_body_source_and_receipt(sources_mod, tmp_path, capsys):
    report = str(tmp_path / "r")
    url = "https://api.example/O'Reilly?token=CANARY"
    _cli(sources_mod, capsys, "--report", report, "add", "https://example.com/report",
         "--title", f"Catalog {url}", "--state", "retrieved")
    draft, out = tmp_path / "draft.md", tmp_path / "out.md"
    draft.write_text(f"From '{url}'[1] and {url}[1] and [book]({url}).[1]\n", encoding="utf-8")
    code, _ = _cli(sources_mod, capsys, "--report", report, "publish", str(draft), "--out", str(out), "--receipt")
    assert code == 0
    shared = out.read_text(encoding="utf-8")
    safe = url.replace("CANARY", "REDACTED")
    assert "CANARY" not in shared
    assert f"From '{safe}'[1] and {safe}[1] and [book]({safe}).[1]" in shared
    assert shared.count(f"Catalog {safe}") == 2


def test_markdown_redacts_destinations_and_titles(sources_mod) -> None:
    redact = sources_mod.provenance.redact_text
    assert redact('[a](https://user:private@localhost:8000/x?token=secret "/home/alice/doc.pdf")[1]') == (
        '[a](https://localhost:8000/x?token=REDACTED "[local path]")[1]'
    )
    assert redact('![chart](http://127.0.0.1/i?sig=hidden "see https://a.example/f?token=private")[2]') == (
        '![chart](http://127.0.0.1/i?sig=REDACTED "see https://a.example/f?token=REDACTED")[2]'
    )
    assert redact('http://[::1]/f?token=x[4]') == 'http://[::1]/f?token=REDACTED[4]'
    assert redact('[file](<https://u:p@[::1]:8080/a?token=x> "public title")[3]') == (
        '[file](<https://[::1]:8080/a?token=REDACTED> "public title")[3]'
    )


_PATHS = st.sampled_from([
    "/workspace/c/a.md", "~/n/x", "C:\\U\\b.txt", "C:/U/b.csv", "\\\\srv\\s\\f", "/home/a/b",
    "file:///home/a/b.md", "FILE:/srv/x", "https://h.example/?token=sec", "HTTP://h.example/p?key=k",
    "https://h.example/O'Reilly?token=sec",
    "Path:/home/a/b", "https://h.example/a(b)?token=sec", "//cdn.example.com/f?sig=sec", "//srv/share/f.txt",
])
_PUBLIC = st.sampled_from([
    "https://example.com/search?q=file:report.pdf", "//example.com/report", "[r](//example.com/r)",
    "https://en.wikipedia.org/wiki/Foo_(bar)", "[w](https://en.wikipedia.org/wiki/A_(b))", "HTTPS://h.example/a/b",
])


@given(st.lists(st.tuples(_PUBLIC, st.sampled_from(["", ".", ",", " ", ") ", "; "]), st.integers(1, 99)), min_size=1, max_size=5))
def test_redaction_keeps_public_links_verbatim(sources_mod, parts) -> None:
    text = " ".join(f"(at {u}{g}[{n}]" for u, g, n in parts)
    assert sources_mod.provenance.redact_text(text) == text
_GLUE = st.sampled_from(["", ".", ",", " ", ") ", "/"])


@given(st.lists(st.tuples(_PATHS, _GLUE, st.integers(1, 99), st.sampled_from(["", ".", " and"])), min_size=1, max_size=6))
def test_redaction_never_moves_a_citation(sources_mod, parts) -> None:
    text = " ".join(f"from {p}{g}[{n}]{tail}" for p, g, n, tail in parts)
    redacted = sources_mod.provenance.redact_text(text)
    cite = re.compile(r"\[(\d{1,4})\](?![(:])")
    assert cite.findall(redacted) == cite.findall(text)
    assert all(p not in redacted for p, *_ in parts)


def test_brief_amendment_quarantines_late_results_and_queues_only_affected_sections(
    sources_mod, tmp_path: Path, capsys
) -> None:
    """Removing a source mid-run retires its citations, quarantines a late
    worker result from it, and requeues only the sections that relied on it."""
    report = tmp_path / "report"
    r = ["--report", str(report)]
    _cli(sources_mod, capsys, *r, "add", "https://keep.example/a")       # [1]
    _cli(sources_mod, capsys, *r, "add", "https://drop.example/b")       # [2]
    draft = tmp_path / "draft.md"
    draft.write_text(
        "# Findings\n\nKept finding stands on its own.[1]\n\n"
        "## Pricing\n\nPricing claim rests on the dropped site.[2]\n",
        encoding="utf-8",
    )
    # A worker fetched the dropped site before the brief changed.
    _cli(sources_mod, capsys, *r, "--worker", "lane1", "add", "https://drop.example/late")

    code, out = _cli(sources_mod, capsys, *r, "brief", "--exclude", "drop.example",
                     "--reason", "user removed this site", "--draft", str(draft))
    assert code == 0 and "revision 2" in out
    assert "Pricing" in out and "Findings" not in out  # only the affected section

    # New retrieval is paused until the amendment is applied.
    with pytest.raises(SystemExit, match="paused"):
        sources_mod.main([*r, "add", "https://keep.example/new"])

    # The late result merges but is quarantined, never citable.
    code, out = _cli(sources_mod, capsys, *r, "merge")
    assert code == 0 and "quarantined" in out
    ledger = sources_mod.load_ledger(sources_mod.resolve_ledger_path(report=str(report)))
    retired = {s["url"] for s in ledger["sources"] if s.get("retired")}
    assert retired == {"https://drop.example/b", "https://drop.example/late"}

    code, _ = _cli(sources_mod, capsys, *r, "verify", str(draft))
    assert code == 1
    code, out = _cli(sources_mod, capsys, *r, "resume")
    assert code == 1 and "Pricing" in out

    draft.write_text(
        "# Findings\n\nKept finding stands on its own.[1]\n\n"
        "## Pricing\n\nPricing is not covered by the remaining sources.[unverified]\n",
        encoding="utf-8",
    )
    code, out = _cli(sources_mod, capsys, *r, "resume")
    assert code == 0 and "revision 2" in out
    _cli(sources_mod, capsys, *r, "add", "https://keep.example/new")
    _cli(sources_mod, capsys, *r, "render", "--replace-in", str(draft))
    code, out = _cli(sources_mod, capsys, *r, "verify", str(draft))
    assert code == 0, out

def test_report_follows_approved_chat_research_brief_and_leaves_unbound_reports_alone(
    sources_mod, tmp_path: Path, capsys, monkeypatch
) -> None:
    """An approved /research revision dropping a domain retires and quarantines it in the bound
    report and requeues only the affected section; a brief under review pauses retrieval; a report
    not bound to the session is untouched."""
    import json

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    store = home / "research" / "briefs" / "chat-1.json"  # tools/research_brief.py store format
    store.parent.mkdir(parents=True)

    def chat_brief(status: str, revision: int, avoid: list[str]) -> None:
        store.write_text(json.dumps({"question": "q", "only": [], "prefer": [], "avoid": avoid,
                                     "status": status, "revision": revision, "history": []}))

    chat_brief("approved", 1, [])
    bound, control = ["--report", str(tmp_path / "bound")], ["--report", str(tmp_path / "control")]
    draft = tmp_path / "draft.md"
    draft.write_text("# Findings\n\nKept finding.[1]\n\n## Pricing\n\nPricing claim.[2]\n", encoding="utf-8")
    for r in (bound, control):
        _cli(sources_mod, capsys, *r, "add", "https://keep.example/a")
        _cli(sources_mod, capsys, *r, "add", "https://drop.example/b")
    _cli(sources_mod, capsys, *bound, "brief", "--session", "chat-1", "--draft", str(draft))
    _cli(sources_mod, capsys, *bound, "--worker", "lane1", "add", "https://drop.example/late")

    chat_brief("draft", 1, ["drop.example"])  # the user is editing the brief: retrieval waits
    with pytest.raises(SystemExit, match="review"):
        sources_mod.main([*bound, "add", "https://keep.example/c"])

    chat_brief("approved", 2, ["drop.example"])
    code, out = _cli(sources_mod, capsys, *bound, "merge")
    assert code == 0 and "revision 2 approved in the chat" in out and "quarantined" in out
    assert "Pricing" in out and "Findings" not in out
    path = sources_mod.resolve_ledger_path(report=str(tmp_path / "bound"))
    assert {s["url"] for s in sources_mod.load_ledger(path)["sources"] if s.get("retired")} == {
        "https://drop.example/b", "https://drop.example/late"}

    draft.write_text("# Findings\n\nKept finding.[1]\n\n## Pricing\n\nNot covered.[unverified]\n", encoding="utf-8")
    assert _cli(sources_mod, capsys, *bound, "resume")[0] == 0

    path = sources_mod.resolve_ledger_path(report=str(tmp_path / "control"))
    assert not any(s.get("retired") for s in sources_mod.load_ledger(path)["sources"])
    assert "brief" not in json.loads((tmp_path / "control" / ".citations" / "manifest.json").read_text())
