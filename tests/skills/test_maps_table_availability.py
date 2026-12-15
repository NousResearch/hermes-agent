"""maps table_availability.py: real CLI runs over a SYNTHETIC request (invented venues, example.org links)."""

import json
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[2] / "skills" / "productivity" / "maps"
SCRIPT = SKILL / "scripts" / "table_availability.py"
NOW = "2026-12-18T18:00:00-05:00"


def _run(tmp_path, request, *args, now=NOW):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(path), "--now", now, *args],
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )


def _example():
    return json.loads((SKILL / "templates" / "availability-example.json").read_text(encoding="utf-8-sig"))


def _venues(tmp_path, request, now=NOW):
    proc = _run(tmp_path, request, "--format", "json", now=now)
    assert proc.returncode == 0, proc.stderr
    return {x["id"]: x for x in json.loads(proc.stdout)["venues"]}


def test_open_without_tables_is_never_a_fabricated_slot(tmp_path):
    proc = _run(tmp_path, _example(), "--format", "json")
    assert proc.returncode == 0, proc.stderr
    card = json.loads(proc.stdout)
    assert card["read_only"] is True and card["booked"] is False
    v = {x["id"]: x for x in card["venues"]}
    assert all(row["confirmation_url"] is None for row in v.values() if row["inventory"]["state"] != "slots")
    assert _run(tmp_path, _example()).stdout.count("- Confirm at:") == 1
    # Slots inside ±60 min only, in the venue zone.
    assert v["trattoria"]["inventory"]["slots"] == ["2026-12-18T19:45:00-05:00", "2026-12-18T20:30:00-05:00"]
    # Open, provider answered with an explicit empty list -> unavailable, not a slot.
    assert v["noodle-bar"]["hours"] == "open"
    assert v["noodle-bar"]["inventory"]["state"] == "none" and v["noodle-bar"]["inventory"]["slots"] == []
    # Open, no provider inventory at all -> unknown, and open hours are called out as not availability.
    assert v["bistro"]["hours"] == "open" and v["bistro"]["inventory"]["state"] == "unknown"
    assert any("not table availability" in n for n in v["bistro"]["notes"])
    # Closed by hours and walk-in only.
    assert v["brasserie"]["hours"] == "closed" and v["brasserie"]["inventory"]["state"] == "unknown"
    assert v["brasserie"]["reservation_policy"].startswith("does NOT take reservations")
    # Stale observation keeps its last-seen slot but needs a refresh.
    assert v["oyster"]["inventory"]["state"] == "stale"


def test_only_matching_fresh_evidence_counts_and_hands_off(tmp_path):
    ok = _run(tmp_path, _example(), "--handoff", "trattoria")
    assert ok.returncode == 0, ok.stderr
    assert "covers=4" in ok.stdout and "not a reservation" in ok.stdout

    for venue in ("oyster", "noodle-bar", "bistro"):  # stale, no tables, nobody checked
        refused = _run(tmp_path, _example(), "--handoff", venue)
        assert refused.returncode == 3 and not refused.stdout, venue

    def mutate(edit):
        request = _example()
        edit(request["venues"][0]["inventory"])
        return _venues(tmp_path, request)["trattoria"]["inventory"]

    # Missing slots key is "unknown", unlike an explicit [] (noodle-bar above).
    gaps = {
        "no slots key": lambda inv: inv.pop("slots"),
        "other party": lambda inv: inv.update(party_size=6),
        "party unstated": lambda inv: inv.pop("party_size"),
        "other date": lambda inv: inv.update(date="2026-12-19"),
        "date unstated": lambda inv: inv.pop("date"),
        "future observation": lambda inv: inv.update(observed_at="2026-12-18T18:00:30-05:00"),
        "unsafe source": lambda inv: inv.update(source_url="javascript:alert(1)"),
    }
    for label, edit in gaps.items():
        inv = mutate(edit)
        assert inv["state"] == "unknown" and inv["slots"] == [], label

    # Slots already past at "now" are not offered.
    request = _example()
    request["requested"]["time"] = "20:00"
    request["venues"][0]["inventory"]["observed_at"] = "2026-12-18T19:48:00-05:00"
    late = _venues(tmp_path, request, now="2026-12-18T19:50:00-05:00")["trattoria"]["inventory"]
    assert late["slots"] == ["2026-12-18T20:30:00-05:00"]
    link = _run(tmp_path, request, "--handoff", "trattoria", now="2026-12-18T19:50:00-05:00")
    assert link.returncode == 0 and "time=19:45" not in link.stdout


def test_hours_are_checked_at_each_slot_not_the_requested_time(tmp_path):
    request = _example()
    venue = request["venues"][0]
    venue["inventory"]["slots"] = ["20:30"]
    venue["osm"]["opening_hours"] = "Fr 17:00-20:00"
    assert any("CONFLICT" in note and "20:30" in note for note in _venues(tmp_path, request)["trattoria"]["notes"])
    venue["osm"]["opening_hours"] = "Fr 20:00-23:00"
    assert not any("CONFLICT" in note for note in _venues(tmp_path, request)["trattoria"]["notes"])
    venue["inventory"].update(slots=[], observed_at="2026-12-18T17:00:00-05:00")
    assert _venues(tmp_path, request)["trattoria"]["inventory"]["state"] == "stale"
    del venue["inventory"]
    assert _venues(tmp_path, request)["trattoria"]["inventory"]["state"] == "unknown"


def test_links_keep_only_party_date_time_over_plain_http(tmp_path):
    request = _example()
    inv = request["venues"][0]["inventory"]
    inv["source_url"] = "https://agent:secret@tables.example.org/r/trattoria?covers=4&session=abc#frag"
    inv["booking_url"] = ("https://u:p@tables.example.org/book?covers=4&date=2026-12-18&time=19:45"
                          "&email=a@example.org&phone=555&name=Ann&utm_source=x&covers=6#pay")
    request["venues"][2]["osm"]["website"] = "ftp://bistro.example.org/"
    v = _venues(tmp_path, request)
    assert v["trattoria"]["confirmation_url"] == "https://tables.example.org/book?covers=4&date=2026-12-18&time=19:45"
    assert v["trattoria"]["inventory"]["source_url"] == "https://tables.example.org/r/trattoria?covers=4"
    assert v["bistro"]["confirmation_url"] is None
    handoff = _run(tmp_path, request, "--handoff", "trattoria").stdout
    for leaked in ("secret", "agent:", "u:p@", "a@example.org", "555", "Ann", "utm", "#", "session"):
        assert leaked not in handoff, leaked


def test_refuses_past_and_dst_invalid_times_and_inferred_location(tmp_path):
    past = _run(tmp_path, _example(), now="2026-12-18T19:31:00-05:00")
    assert past.returncode == 2 and "already passed" in past.stderr

    request = _example()
    request["requested"] = {"date": "2027-03-14", "time": "02:30", "flex_min": 60}  # spring-forward gap
    gap = _run(tmp_path, request)
    assert gap.returncode == 2 and "does not exist" in gap.stderr
    request["requested"] = {"date": "2027-11-07", "time": "01:30", "flex_min": 60}  # fall-back repeat
    twice = _run(tmp_path, request)
    assert twice.returncode == 2 and "twice" in twice.stderr

    request = _example()
    del request["venues"][0]["lat"]
    bad = _run(tmp_path, request)
    assert bad.returncode == 2 and "supplied explicitly" in bad.stderr
