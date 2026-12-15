"""maps table_availability.py: real CLI runs over a SYNTHETIC request (invented venues, example.org links)."""

import json
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[2] / "skills" / "productivity" / "maps"
SCRIPT = SKILL / "scripts" / "table_availability.py"
NOW = "2026-12-18T18:00:00-05:00"


def _run(tmp_path, request, *args):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(path), "--now", NOW, *args],
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )


def _example():
    return json.loads((SKILL / "templates" / "availability-example.json").read_text(encoding="utf-8-sig"))


def test_open_without_tables_is_never_a_fabricated_slot(tmp_path):
    proc = _run(tmp_path, _example(), "--format", "json")
    assert proc.returncode == 0, proc.stderr
    card = json.loads(proc.stdout)
    assert card["read_only"] is True and card["booked"] is False
    v = {x["id"]: x for x in card["venues"]}
    # Slots inside ±60 min only, in the venue zone.
    assert v["trattoria"]["inventory"]["slots"] == ["2026-12-18T19:45:00-05:00", "2026-12-18T20:30:00-05:00"]
    # Open, provider answered with no tables -> unavailable, not a slot.
    assert v["noodle-bar"]["hours"] == "open"
    assert v["noodle-bar"]["inventory"]["state"] == "none" and v["noodle-bar"]["inventory"]["slots"] == []
    # Open, no provider inventory at all -> unknown, and open hours are called out as not availability.
    assert v["bistro"]["hours"] == "open" and v["bistro"]["inventory"]["state"] == "unknown"
    assert any("not table availability" in n for n in v["bistro"]["notes"])
    # Closed by hours and walk-in only.
    assert v["brasserie"]["hours"] == "closed" and v["brasserie"]["inventory"]["state"] == "closed"
    assert v["brasserie"]["reservation_policy"].startswith("does NOT take reservations")
    # Stale observation keeps its last-seen slot but needs a refresh.
    assert v["oyster"]["inventory"]["state"] == "stale"
    # Identity in a supplied link is stripped before handoff.
    assert "email" not in v["trattoria"]["confirmation_url"]
    assert any("email" in n for n in v["trattoria"]["notes"])


def test_handoff_refuses_stale_and_wrong_party_and_requires_explicit_location(tmp_path):
    ok = _run(tmp_path, _example(), "--handoff", "trattoria")
    assert ok.returncode == 0, ok.stderr
    assert "covers=4" in ok.stdout and "someone@example.org" not in ok.stdout
    assert "not a reservation" in ok.stdout

    stale = _run(tmp_path, _example(), "--handoff", "oyster")
    assert stale.returncode == 3 and "REFRESH REQUIRED" in stale.stderr

    request = _example()
    request["party_size"] = 6
    card = json.loads(_run(tmp_path, request, "--format", "json").stdout)
    trattoria = next(x for x in card["venues"] if x["id"] == "trattoria")
    assert trattoria["inventory"]["state"] == "unknown" and trattoria["inventory"]["slots"] == []

    del request["venues"][0]["lat"]
    bad = _run(tmp_path, request)
    assert bad.returncode == 2 and "supplied explicitly" in bad.stderr
