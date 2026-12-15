"""Behaviour contracts for the portfolio-review packet helper.

The helper is offline and read-only: one snapshot feeds both the workbook and
the deck, stale or unidentified holdings are excluded with their value and
price date, and nothing is written when the host or output folder is not
approved for private data.
"""

import importlib.util
import io
import json
import re
import shutil
import socket
import zipfile
from decimal import Decimal
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[2] / "optional-skills" / "finance" / "portfolio-review"
FIXTURE = SKILL / "templates"


def _load():
    spec = importlib.util.spec_from_file_location("portfolio_packet", SKILL / "scripts" / "portfolio_packet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _policy(tmp_path: Path, host: str | None = None) -> Path:
    policy = json.loads((FIXTURE / "policy.json").read_text(encoding="utf-8-sig"))
    policy["approved_hosts"] = [host or socket.gethostname()]
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    return path


def _build(mod, tmp_path: Path, out: Path, host: str | None = None) -> int:
    return mod.main([
        "build", "--holdings", str(FIXTURE / "holdings.csv"), "--prices", str(FIXTURE / "prices.csv"),
        "--policy", str(_policy(tmp_path, host)), "--out-dir", str(out),
    ])


def test_snapshot_excludes_stale_and_unidentified_with_value_and_date(tmp_path):
    mod = _load()
    policy = json.loads(_policy(tmp_path).read_text(encoding="utf-8-sig"))
    snap = mod.compute_snapshot(FIXTURE / "holdings.csv", FIXTURE / "prices.csv", policy)
    again = mod.compute_snapshot(FIXTURE / "holdings.csv", FIXTURE / "prices.csv", policy)
    assert snap == again

    excluded = {h["symbol"]: h for h in snap["excluded"]}
    assert excluded["GLDM"]["reason"].startswith("stale price: 21 days old")
    assert (excluded["GLDM"]["value"], excluded["GLDM"]["price_date"]) == ("3138.00", "2026-11-20")
    assert excluded["ZZQX"]["reason"].startswith("unidentified")
    assert excluded["ZZQX"]["value"] == "1350.00"
    assert all("asset_class" in h for h in snap["holdings"])

    t = snap["totals"]
    assert Decimal(t["gross_value_priced"]) == Decimal(t["included_value"]) + Decimal(t["excluded_value_priced"])
    assert sum(Decimal(a["value"]) for a in snap["allocation"]) == Decimal(t["included_value"])
    flagged = {a["asset_class"] for a in snap["allocation"] if a["outside_band"]}
    assert flagged == {"US equity", "International equity"}


def test_unapproved_host_stops_before_writing(tmp_path, capsys):
    mod = _load()
    out = tmp_path / "out"
    assert _build(mod, tmp_path, out, host="some-other-machine") == mod.EXIT_HOST
    assert "approved_hosts" in capsys.readouterr().err
    assert not out.exists()

    synced = tmp_path / "Dropbox" / "review"
    assert _build(mod, tmp_path, synced) == mod.EXIT_HOST
    assert not synced.exists()


def test_workbook_and_deck_reconcile_offline_and_tampering_is_caught(tmp_path, monkeypatch, capsys):
    pytest.importorskip("openpyxl")
    pptx = pytest.importorskip("pptx")
    mod = _load()

    def _no_network(*_a, **_k):
        raise AssertionError("portfolio packet attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)

    a, b = tmp_path / "a", tmp_path / "b"
    assert _build(mod, tmp_path, a) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["reconciled"] and summary["totals"]["excluded_value_priced"] == "4488.00"
    assert _build(mod, tmp_path, b) == 0
    for name in ("snapshot.json", "review.xlsx", "review.pptx"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    # Same bytes across runs on different days: every stamped time, the deck
    # chart's embedded workbook included, is the snapshot date, never the clock.
    with zipfile.ZipFile(a / "review.pptx") as deck_zip:
        embedded = [n for n in deck_zip.namelist() if n.endswith(".xlsx")]
        assert embedded
        for inner in embedded:
            with zipfile.ZipFile(io.BytesIO(deck_zip.read(inner))) as inner_zip:
                times = re.findall(rb"<dcterms:(?:created|modified)[^>]*>([^<]*)<", inner_zip.read("docProps/core.xml"))
                assert times and set(times) == {b"2026-12-11T00:00:00Z"}, (inner, times)

    missing = pptx.Presentation(str(b / "review.pptx"))
    for slide in missing.slides:
        for shape in slide.shapes:
            if shape.name == "AllocationChart":
                shape.name = "NotTheReviewedChart"
    missing.save(str(b / "review.pptx"))
    assert any("AllocationChart" in issue for issue in mod.reconcile(b))

    tampered = tmp_path / "tampered"
    shutil.copytree(a, tampered)
    deck = pptx.Presentation(str(tampered / "review.pptx"))
    for slide in deck.slides:
        for shape in slide.shapes:
            if shape.name == "AllocationTable":
                grid = shape.table
                grid.cell(len(grid.rows) - 1, 1).text = "90000.00"
    deck.save(str(tampered / "review.pptx"))
    capsys.readouterr()
    assert mod.main(["verify", "--out-dir", str(tampered)]) == mod.EXIT_MISMATCH
    problems = json.loads(capsys.readouterr().out)["problems"]
    assert any("deck: table total 90000.00" in p for p in problems)
