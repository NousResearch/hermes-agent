"""maps outing_plan.py: real CLI runs over SYNTHETIC event plans (invented venues, example.org links)."""

import json
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[2] / "skills" / "productivity" / "maps"
SCRIPT = SKILL / "scripts" / "outing_plan.py"


def _run(tmp_path, plan, *args):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(path), *args],
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )


def test_late_screening_and_unknown_runtime_are_flagged_not_guessed(tmp_path):
    # SYNTHETIC: the bundled example plan, run through the real CLI.
    plan = json.loads((SKILL / "templates" / "outing-example.json").read_text(encoding="utf-8"))
    proc = _run(tmp_path, plan, "--format", "json")
    assert proc.returncode == 0, proc.stderr
    card = json.loads(proc.stdout)
    assert card["draft"] is True and card["booked"] is False
    events = {e["id"]: e for e in card["events"]}
    # Past midnight keeps the local next-day date, in the venue's zone.
    assert events["film"]["end"] == "2026-11-01T01:15:00-04:00"
    # Unknown runtime stays unknown; omitted availability is not "sold out".
    assert events["comedy"]["end"] is None
    assert events["comedy"]["availability"] == "availability not stated by source"
    assert events["concert"]["availability"] == "listed as SOLD OUT by source"
    schedule = {s["id"]: s["notes"] for s in card["schedule"]}
    assert "concert" not in schedule and "afterparty" not in schedule
    assert card["unsourced_skipped"] == ["afterparty"]
    assert any(n.startswith("CONFLICT UNKNOWN: comedy") for n in schedule["film"])
    assert any("ends after the window closes" in n for n in schedule["film"])

    # Removing comedy also invalidates the travel estimate from comedy to the film.
    subset = _run(tmp_path, plan, "--pick", "jazz,film")
    assert "travel time unknown" in subset.stdout and "fits after jazz" not in subset.stdout
    assert _run(tmp_path, plan, "--pick", "concert").returncode == 2
    plan["events"][2].update(travel_from="jazz", travel_min=130)
    assert "CONFLICT: starts 10 min before" in _run(tmp_path, plan, "--pick", "jazz,film").stdout

    md = _run(tmp_path, plan, "--pick", "jazz,film").stdout
    assert "DRAFT schedule: not sent, nothing booked" in md
    assert "reserv" not in md.replace("is not a reservation", "")
    assert "Sun 2026-11-01 01:15 EDT (+1 day)" in md


def test_dst_gap_repeat_and_travel_conflict(tmp_path):
    # SYNTHETIC: spring-forward gap (02:30 does not exist) and a too-tight hop.
    plan = {
        "timezone": "America/New_York",
        "window": {"start": "2026-03-07T20:00", "end": "2026-03-08T04:00"},
        "default_buffer_min": 10,
        "events": [
            {"id": "a", "title": "A", "start": "2026-03-07T22:00", "end": "2026-03-07T23:30",
             "source_url": "https://example.org/a", "availability": "reserved"},
            {"id": "b", "title": "B", "start": "2026-03-07T23:40", "duration_min": 60, "travel_min": 15,
             "source_url": "https://example.org/b"},
            {"id": "c", "title": "C", "start": "2026-03-08T02:30", "duration_min": 30,
             "source_url": "https://example.org/c"},
        ],
    }
    card = json.loads(_run(tmp_path, plan, "--format", "json").stdout)
    events = {e["id"]: e for e in card["events"]}
    # "reserved" is not a status this planner records.
    assert events["a"]["availability"] == "availability not stated by source"
    assert any("does not exist on 2026-03-08" in f for f in events["c"]["flags"])
    notes = {s["id"]: s["notes"] for s in card["schedule"]}
    assert any(n.startswith("CONFLICT: starts 15 min before") for n in notes["b"])

    assert events["c"]["end"] is None and "c" not in notes

    plan["events"][2].pop("duration_min")
    plan["events"][2].update(start="2026-03-08T01:30", end="2026-03-08T02:30")
    event = next(e for e in json.loads(_run(tmp_path, plan, "--format", "json").stdout)["events"] if e["id"] == "c")
    assert event["end"] is None and "confirm the real end" in " ".join(event["flags"])
    assert "not given" not in " ".join(event["flags"])

    bad = _run(tmp_path, {**plan, "timezone": "Mars/Base"})
    assert bad.returncode == 2 and "IANA zone" in bad.stderr


def test_earlier_overlap_and_provable_conflicts_with_unknown_runtime(tmp_path):
    events = [{"id": key, "start": f"2027-01-07T{time}", "duration_min": duration,
               "travel_min": 10, "source_url": "https://example.org/" + key}
              for key, time, duration in [("a", "18:00", 240), ("b", "19:00", 15), ("c", "20:00", None),
                                          ("d", "20:05", 5), ("e", "23:00", None), ("f", "23:05", 5)]]
    events[-1]["source_url"] = "N/A"
    plan = {"timezone": "UTC", "events": events,
            "window": {"start": "2027-01-07T17:00", "end": "2027-01-07T22:00"}}
    card = json.loads(_run(tmp_path, plan, "--format", "json").stdout)
    notes = {s["id"]: " ".join(s["notes"]) for s in card["schedule"]}
    assert "overlaps a" in notes["c"] and "fits" not in notes["c"]
    assert "20 min before" in notes["d"]
    assert "starts after" in notes["e"] and "f" not in notes
