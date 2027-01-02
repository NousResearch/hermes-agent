"""google-workspace watchlist brief: group findings by monitored entity and keep dates honest.

Contracts: two outlets covering one launch render as ONE event with both citations; an undated page
never becomes a new event dated today; a re-run with the saved state marks what changed since the
last brief; promotional-looking sources are flagged as uncertain, not dropped.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[2]
          / "optional-skills/productivity/google-workspace/scripts/watchlist_brief.py")

WATCHLIST = {"entities": [
    {"name": "Acme Robotics", "aliases": ["Acme", "ACME Corp"], "domains": ["acme.example"]},
    {"name": "Borealis Labs", "aliases": ["Borealis"], "domains": ["borealis.example"]},
]}


def _finding(entity, title, url, event_date, kind="launch", **extra):
    return {"entity": entity, "title": title, "url": url, "event_date": event_date, "kind": kind,
            "retrieved_at": "2026-12-14", **extra}


@pytest.fixture
def brief(tmp_path):
    spec = importlib.util.spec_from_file_location("watchlist_brief_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_one_launch_two_outlets_and_an_undated_pricing_page(brief):
    findings = [
        _finding("Acme", "Acme launches the R2 arm", "https://news-one.example/acme-r2", "2026-12-12"),
        _finding("ACME Corp", "R2 robotic arm goes on sale", "https://news-two.example/r2?utm_source=x", "2026-12-12"),
        _finding("", "Pricing", "https://acme.example/pricing", None, kind="pricing"),
        _finding("Borealis", "Borealis raises a Series B", "https://news-one.example/borealis-b", "2026-12-10",
                 kind="funding"),
    ]

    result = brief.build(WATCHLIST, findings, previous=None)
    acme = result["entities"]["Acme Robotics"]

    launches = [e for e in acme["events"] if e["kind"] == "launch"]
    assert len(launches) == 1 and len(launches[0]["sources"]) == 2
    assert launches[0]["event_date"] == "2026-12-12" and launches[0]["change"] == "new"
    undated = [e for e in acme["events"] if e["kind"] == "pricing"]
    assert undated and undated[0]["event_date"] is None and undated[0]["change"] == "undated"
    assert undated[0]["promotion"] and launches[0]["promotion"]  # pricing page / utm link: uncertain
    assert result["entities"]["Borealis Labs"]["events"][0]["change"] == "new"

    text = brief.render_markdown(result)
    assert text.index("## Acme Robotics") < text.index("## Borealis Labs")
    assert "news-one.example/acme-r2" in text and "news-two.example/r2" in text
    assert "date unknown (retrieved 2026-12-14)" in text and "launch · 2026-12-12" in text

    again = brief.build(WATCHLIST, [*findings, _finding("Acme", "R2 review", "https://news-three.example/r2",
                                                         "2026-12-12")], previous=result["state"])
    relaunch = next(e for e in again["entities"]["Acme Robotics"]["events"] if e["kind"] == "launch")
    assert relaunch["change"] == "updated" and len(relaunch["sources"]) == 3
    borealis = again["entities"]["Borealis Labs"]["events"][0]
    assert borealis["change"] == "unchanged"


def test_cli_writes_state_and_optional_sheet_rows(tmp_path):
    (tmp_path / "watchlist.json").write_text(json.dumps(WATCHLIST))
    (tmp_path / "findings.json").write_text(json.dumps([
        _finding("Acme", "Acme launches the R2 arm", "https://news-one.example/acme-r2", "2026-12-12"),
        _finding("Nobody Inc", "Unrelated", "https://elsewhere.example/x", "2026-12-11", kind="news"),
    ]))
    state, rows = tmp_path / "state.json", tmp_path / "rows.json"
    cmd = [sys.executable, "-I", str(SCRIPT), "--watchlist", str(tmp_path / "watchlist.json"),
           "--findings", str(tmp_path / "findings.json"), "--state", str(state), "--sheet-rows", str(rows)]

    first = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    second = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout

    assert "Not on the watchlist" in first and "Nobody Inc" in first
    assert "new" in first and "unchanged" in second
    table = json.loads(rows.read_text())
    assert table[0][:4] == ["Entity", "Kind", "Event date", "Retrieved"]
    assert table[1][0] == "Acme Robotics"
