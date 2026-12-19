"""Behaviour contracts for the competitor-news-monitor documentation-drift recipe.

``scripts/docs_drift.py`` joins an approved release list to the headings of exported help
content and reports stale passages for review. It never edits the export. An announced but
unreleased change must not produce a rewrite, every page citing a stale value must appear, and a
rerun must not repeat findings the reviewer has already seen.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "skills" / "research" / "competitor-news-monitor" / "scripts" / "docs_drift.py"
)

RELEASES = {
    "releases": [
        {"id": "R-12", "status": "released", "date": "2026-11-20", "source": "https://example.com/changelog#r12",
         "changes": [{"id": "upload-limit", "summary": "Upload limit raised", "old": "100 MB", "new": "250 MB"}]},
        {"id": "R-13", "status": "announced", "date": "2027-01-15", "source": "https://example.com/blog/roadmap",
         "changes": [{"id": "legacy-api", "summary": "Legacy API retired", "old": "v1 API", "new": "v2 API"}]},
    ]
}


@pytest.fixture(scope="module")
def drift():
    spec = importlib.util.spec_from_file_location("docs_drift", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def help_dir(tmp_path: Path) -> Path:
    root = tmp_path / "help"
    root.mkdir()
    (root / "uploads.md").write_text(
        "# Uploads\n\n## Limits\n\nEach file can be up to 100 MB.\n\nUse the v1 API for batch uploads.\n",
        encoding="utf-8",
    )
    (root / "faq.html").write_text(
        "<h1>FAQ</h1><h2>How big can attachments be?</h2><p>Attachments are capped at 100 MB per file.</p>",
        encoding="utf-8",
    )
    (root / "billing.md").write_text("# Billing\n\nInvoices are monthly.\n", encoding="utf-8")
    return root


def test_announced_change_is_watch_item_and_every_stale_page_appears(drift, help_dir: Path) -> None:
    before = {p: p.read_bytes() for p in help_dir.iterdir()}
    report = drift.audit(RELEASES, help_dir, owners={"faq.*": "support-docs"})

    stale = [f for f in report["findings"] if f["change"] == "upload-limit"]
    assert sorted((f["page"], f["heading"]) for f in stale) == [
        ("faq.html", "FAQ > How big can attachments be?"),
        ("uploads.md", "Uploads > Limits"),
    ]
    assert all(f["kind"] == "rewrite" and "250 MB" in f["after"] and "100 MB" in f["before"] for f in stale)
    assert {f["page"]: f["owner"] for f in stale} == {"faq.html": "support-docs", "uploads.md": "unassigned"}
    assert all(f["evidence"] == "https://example.com/changelog#r12" for f in stale)

    watch = [f for f in report["findings"] if f["change"] == "legacy-api"]
    assert len(watch) == 1 and watch[0]["kind"] == "watch" and watch[0]["after"] is None
    assert {p: p.read_bytes() for p in help_dir.iterdir()} == before


def test_rerun_suppresses_unchanged_findings_but_reports_edited_passage(drift, help_dir: Path, tmp_path: Path) -> None:
    state = tmp_path / "drift-state.json"
    first = drift.audit(RELEASES, help_dir, state_path=state)
    assert len(first["findings"]) == 3 and first["suppressed"] == 0

    second = drift.audit(RELEASES, help_dir, state_path=state)
    assert second["findings"] == [] and second["suppressed"] == 3

    page = help_dir / "uploads.md"
    page.write_text(page.read_text(encoding="utf-8").replace("up to 100 MB", "at most 100 MB"), encoding="utf-8")
    third = drift.audit(RELEASES, help_dir, state_path=state)
    assert [(f["page"], f["change"]) for f in third["findings"]] == [("uploads.md", "upload-limit")]
    assert third["suppressed"] == 2
