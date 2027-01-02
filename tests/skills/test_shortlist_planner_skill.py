"""Behaviour contracts for the shortlist-planner optional skill's helper scripts.

The scripts are the skill's real surface: the agent runs them through `terminal`
on a worksheet it wrote. They run offline here, as a subprocess, on synthetic data.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[2] / "optional-skills" / "productivity" / "shortlist-planner"


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SKILL / "scripts" / script), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _write(tmp_path: Path, name: str, data: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


BIKES = {
    "goal": "Used e-bike for commuting",
    "origin": {"label": "Home (approximate)", "lat": 37.7749, "lon": -122.4194},
    "constraints": [
        {"id": "radius", "attribute": "distance_km", "op": "<=", "value": 25, "kind": "required"},
        {"id": "budget", "attribute": "price", "op": "<=", "value": 1200, "kind": "required", "unit": "USD"},
        {"id": "battery", "attribute": "battery_health", "op": "in", "value": ["good", "excellent"], "kind": "required"},
    ],
    "preferences": [{"attribute": "frame_size", "op": "==", "value": "M", "weight": 2}],
    "candidates": [
        {"id": "a", "title": "Commuter e-bike, size M", "seller": "pat", "price": 950,
         "lat": 37.80, "lon": -122.27, "posted_at": "2026-12-01",
         "attributes": {"frame_size": "M"}, "url": "https://example.test/a"},
        {"id": "b", "title": "Commuter E-Bike size M!", "seller": "Pat", "price": 900,
         "lat": 37.80, "lon": -122.27, "posted_at": "2026-12-09",
         "attributes": {"frame_size": "M"}, "url": "https://example.test/b"},
        {"id": "c", "title": "Cargo e-bike", "seller": "lee", "price": 800,
         "lat": 38.58, "lon": -121.49, "attributes": {"battery_health": "good"}},
        {"id": "d", "title": "Folding e-bike", "seller": "sam", "price": 1100,
         "lat": 37.76, "lon": -122.45,
         "attributes": {"battery_health": "excellent", "frame_size": "S"},
         "evidence": {"battery_health": "photo of the charger's cycle-count readout"}},
    ],
}


def test_listing_repost_and_out_of_radius_are_excluded_and_unknown_battery_stays_unknown(tmp_path):
    sheet = _write(tmp_path, "bikes.json", BIKES)
    before = sheet.read_bytes()

    proc = _run("shortlist.py", "evaluate", str(sheet), "--format", "json")
    assert proc.returncode == 0, proc.stderr
    out = {c["id"]: c for c in json.loads(proc.stdout)["candidates"]}

    assert out["b"]["status"] == "duplicate" and out["b"]["duplicate_of"] == "a"
    assert out["c"]["status"] == "excluded"
    assert any("radius" in r and "km" in r for r in out["c"]["reasons"])
    # Unknown battery is neither a pass nor a fail: the listing waits on a question.
    assert out["a"]["status"] == "needs-info"
    assert out["a"]["checks"]["battery"] == "unknown"
    assert out["d"]["status"] == "exact"
    assert sheet.read_bytes() == before

    md = _run("shortlist.py", "evaluate", str(sheet))
    assert md.returncode == 0 and "straight-line" in md.stdout

    draft = _run("shortlist.py", "inquiry", str(sheet), "a")
    assert draft.returncode == 0, draft.stderr
    text = draft.stdout.lower()
    assert "battery" in text and "?" in text
    assert "not sent" in text and "no offer" in text
    assert "i'll take it" not in text and "deposit" not in text


def test_duplicate_identity_keeps_unicode_follows_linked_keys_and_earliest_utc_post(tmp_path):
    sheet = {
        "goal": "Used items",
        "constraints": [{"id": "budget", "attribute": "price", "op": "<=", "value": 1000, "kind": "required"}],
        # A text value against a numeric preference ranks nothing; it must not stop the report.
        "preferences": [{"attribute": "mileage", "op": "<=", "value": 100}],
        "candidates": [
            {"id": "bike", "title": "自行车", "seller": "李", "price": 300, "attributes": {"mileage": "not stated"}},
            {"id": "flat", "title": "公寓", "seller": "李", "price": 900},
            # 10:00+02:00 is 08:00 UTC, an hour before first's 09:00 UTC: it is the original.
            {"id": "first", "title": "Road bike", "seller": "kim", "price": 400, "fingerprint": "IMG-1",
             "posted_at": "2027-01-01T09:00:00+00:00"},
            {"id": "early", "title": "Road bike (photo)", "price": 400, "fingerprint": "IMG-1",
             "posted_at": "2027-01-01T10:00:00+02:00"},
            {"id": "relist", "title": "Road bike!", "seller": "Kim", "price": 380,
             "posted_at": "2027-01-02T09:00:00+00:00"},
        ],
    }
    proc = _run("shortlist.py", "evaluate", str(_write(tmp_path, "s.json", sheet)), "--format", "json")
    assert proc.returncode == 0, proc.stderr
    out = {c["id"]: c for c in json.loads(proc.stdout)["candidates"]}
    assert out["bike"]["status"] == "exact" and out["flat"]["status"] == "exact"
    assert out["bike"]["score"] == 0
    assert out["early"]["status"] == "exact"
    assert out["first"]["duplicate_of"] == "early"
    # relist shares only first's seller+title; first is itself a repost of early.
    assert out["relist"]["duplicate_of"] == "early"


def test_hard_radius_compares_the_unrounded_distance(tmp_path):
    sheet = {
        "goal": "Nearby bike",
        "origin": {"lat": 0, "lon": 0},
        "constraints": [{"id": "radius", "attribute": "distance_km", "op": "<=", "value": 25, "kind": "required"}],
        "candidates": [
            {"id": "edge", "title": "Just outside", "lat": 0, "lon": 0.2251},  # 25.03 km
            {"id": "near", "title": "Inside", "lat": 0, "lon": 0.2},  # 22.2 km
        ],
    }
    report = json.loads(_run("shortlist.py", "evaluate", str(_write(tmp_path, "s.json", sheet)),
                             "--format", "json").stdout)
    out = {c["id"]: c for c in report["candidates"]}
    assert out["near"]["status"] == "exact"
    assert out["edge"]["status"] == "excluded"
    assert "25.03 km" in out["edge"]["reasons"][0]


def test_alternative_with_a_missing_required_fact_is_not_a_qualified_alternative(tmp_path):
    trip = {
        "goal": "Family weekend cabin",
        "constraints": [
            {"id": "refundable", "attribute": "refundable", "op": "==", "value": True, "kind": "required"},
            {"id": "budget", "attribute": "total_price", "op": "<=", "value": 900, "kind": "flexible", "unit": "USD"},
        ],
        "candidates": [{"id": "pines", "title": "Pines cabin", "attributes": {"total_price": 1040}}],
    }
    sheet = _write(tmp_path, "trip.json", trip)
    report = json.loads(_run("shortlist.py", "evaluate", str(sheet), "--format", "json").stdout)
    assert report["alternatives"]["budget"] == []
    assert report["needs_info"] == ["pines"]
    row = report["candidates"][0]
    assert row["unknown"] and "refundable" in row["unknown"][0]
    assert "140 USD over the limit" in row["gap"]
    md = _run("shortlist.py", "evaluate", str(sheet)).stdout
    needs = md.split("## Needs information")[1].split("##")[0]
    assert "pines" in needs and "refundable" in needs and "140 USD over the limit" in needs


def test_travel_exact_set_stays_empty_and_alternatives_relax_one_constraint(tmp_path):
    watch = tmp_path / "price-watches" / "cabin.json"
    watch.parent.mkdir()
    watch.write_text('{"item": "Lakeside cabin", "max_price": 900}', encoding="utf-8")
    watch_before = (watch.read_bytes(), watch.stat().st_mtime_ns)

    trip = {
        "goal": "Family weekend cabin",
        "constraints": [
            {"id": "refundable", "attribute": "refundable", "op": "==", "value": True, "kind": "required"},
            {"id": "budget", "attribute": "total_price", "op": "<=", "value": 900, "kind": "flexible", "unit": "USD"},
            {"id": "drive", "attribute": "drive_km", "op": "<=", "value": 200, "kind": "flexible", "unit": "km"},
        ],
        "candidates": [
            {"id": "pines", "title": "Pines cabin", "attributes": {"refundable": True, "total_price": 1040, "drive_km": 150}},
            {"id": "ridge", "title": "Ridge cabin", "attributes": {"refundable": True, "total_price": 860, "drive_km": 265}},
            {"id": "far", "title": "Far cabin", "attributes": {"refundable": True, "total_price": 1500, "drive_km": 400}},
            {"id": "cheap", "title": "Cheap cabin", "attributes": {"refundable": False, "total_price": 500, "drive_km": 80}},
        ],
    }
    sheet = _write(tmp_path, "trip.json", trip)

    proc = _run("shortlist.py", "evaluate", str(sheet), "--format", "json")
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["exact"] == []
    assert report["constraints"] == trip["constraints"]  # the original budget is echoed untouched
    alts = report["alternatives"]
    assert [a["id"] for a in alts["budget"]] == ["pines"]
    assert "140" in alts["budget"][0]["gap"] and "USD" in alts["budget"][0]["gap"]
    assert [a["id"] for a in alts["drive"]] == ["ridge"]
    assert "65" in alts["drive"][0]["gap"] and "km" in alts["drive"][0]["gap"]
    by_id = {c["id"]: c for c in report["candidates"]}
    assert by_id["far"]["status"] == "excluded"  # misses two flexible limits at once
    assert by_id["cheap"]["status"] == "excluded"  # a non-negotiable is never relaxed

    only = json.loads(_run("shortlist.py", "evaluate", str(sheet), "--format", "json", "--relax", "drive").stdout)
    assert list(only["alternatives"]) == ["drive"]
    assert _run("shortlist.py", "evaluate", str(sheet), "--relax", "refundable").returncode != 0
    assert (watch.read_bytes(), watch.stat().st_mtime_ns) == watch_before


def test_fingerprints_keep_identifier_punctuation(tmp_path):
    sheet = {
        "goal": "Used items",
        "constraints": [{"id": "budget", "attribute": "price", "op": "<=", "value": 1000, "kind": "required"}],
        "candidates": [
            {"id": "bike", "title": "Bike", "seller": "ann", "price": 300, "fingerprint": "AB/12"},
            {"id": "car", "title": "Car", "seller": "bo", "price": 900, "fingerprint": "AB+12"},
            # The same serial with different case and padding is still the same item.
            {"id": "bike2", "title": "Cycle", "seller": "cy", "price": 280, "fingerprint": " ab/12 "},
        ],
    }
    proc = _run("shortlist.py", "evaluate", str(_write(tmp_path, "fp.json", sheet)), "--format", "json")
    assert proc.returncode == 0, proc.stderr
    out = {c["id"]: c for c in json.loads(proc.stdout)["candidates"]}
    assert out["bike"]["status"] == "exact" and out["car"]["status"] == "exact"
    assert out["bike2"]["duplicate_of"] == "bike"



TRIP = {
    "currency": "USD",
    "items": [
        {"id": "out", "kind": "flight", "title": "SFO to JFK", "status": "confirmed",
         "start": "2027-03-05T22:30", "start_tz": "America/Los_Angeles",
         "end": "2027-03-06T06:55", "end_tz": "America/New_York",
         "price": {"amount": 310, "fees": 42, "currency": "USD"},
         "receipt": {"reference": "ZX81Q", "source": "airline confirmation email"},
         "verify_url": "https://example.test/trips/ZX81Q"},
        {"id": "hotel", "kind": "stay", "title": "Midtown hotel", "status": "quoted",
         "start": "2027-03-06T15:00", "start_tz": "America/New_York",
         "end": "2027-03-08T11:00", "end_tz": "America/New_York",
         "price": {"amount": 420, "fees": 61, "currency": "USD"},
         "quote_expires": "2027-03-01T12:00:00+00:00", "refund_deadline": "2027-03-04T23:59:00-05:00"},
        {"id": "show", "kind": "event", "title": "Theatre", "status": "confirmed",
         "start": "2027-03-06T19:30", "start_tz": "America/New_York",
         "end": "2027-03-06T22:00", "end_tz": "America/New_York",
         "price": {"amount": 120, "fees": 0, "currency": "USD"}},
    ],
}


def test_itinerary_refreshes_totals_keeps_unconfirmed_status_and_blocks_false_confirmed_events(tmp_path):
    sheet = _write(tmp_path, "trip.json", TRIP)
    ics = tmp_path / "trip.ics"

    proc = _run("itinerary.py", str(sheet), "--now", "2027-03-02T09:00:00+00:00",
                "--format", "json", "--ics", str(ics))
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    items = {i["id"]: i for i in report["items"]}

    assert items["hotel"]["effective_status"] == "quote-expired"
    assert items["show"]["effective_status"] == "unverified"  # "confirmed" with no receipt
    assert items["out"]["effective_status"] == "confirmed"
    assert items["out"]["day_offset"] == 1
    assert items["out"]["duration_minutes"] == 325
    totals = report["totals"]["USD"]
    assert totals["confirmed"] == 352 and totals["unconfirmed"] == 120
    assert totals["excluded_expired"] == 481

    cal = ics.read_text(encoding="utf-8")
    events = cal.split("BEGIN:VEVENT")[1:]
    confirmed = [e for e in events if "STATUS:CONFIRMED" in e]
    assert len(confirmed) == 1 and "ZX81Q" in confirmed[0]
    assert all("Midtown" not in e for e in events)  # an expired quote is not a calendar entry
    theatre = next(e for e in events if "Theatre" in e)
    assert "STATUS:TENTATIVE" in theatre and "NOT CONFIRMED" in theatre

    TRIP_WITH_CARD = json.loads(json.dumps(TRIP))
    TRIP_WITH_CARD["items"][1]["payment"] = {"card_number": "4111111111111111"}
    refused = _run("itinerary.py", str(_write(tmp_path, "card.json", TRIP_WITH_CARD)),
                   "--now", "2027-03-02T09:00:00+00:00")
    assert refused.returncode == 2 and "card_number" in refused.stderr
    assert "4111" not in refused.stdout + refused.stderr


def test_blank_receipt_stays_unverified_and_dst_night_uses_elapsed_time(tmp_path):
    trip = {"items": [
        {"id": "show", "kind": "event", "title": "Theatre", "status": "confirmed",
         "start": "2027-03-06T19:30", "start_tz": "America/New_York",
         "end": "2027-03-06T22:00", "end_tz": "America/New_York",
         "receipt": {"reference": "   ", "source": "email"}},
        {"id": "pending", "kind": "event", "title": "Tour", "status": "confirmed",
         "start": "2027-03-07T10:00", "start_tz": "America/New_York",
         "end": "2027-03-07T12:00", "end_tz": "America/New_York",
         "receipt": {"reference": "n/a"}},
        # Clocks jump 02:00 -> 03:00 that night: 01:30 -> 03:30 local is 60 minutes.
        {"id": "night", "kind": "transfer", "title": "Night bus", "status": "quoted",
         "start": "2027-03-14T01:30", "start_tz": "America/New_York",
         "end": "2027-03-14T03:30", "end_tz": "America/New_York"},
    ]}
    ics = tmp_path / "c.ics"
    proc = _run("itinerary.py", str(_write(tmp_path, "t.json", trip)), "--now", "2027-03-01T00:00:00+00:00",
                "--format", "json", "--ics", str(ics), "--confirmed-only")
    assert proc.returncode == 0, proc.stderr
    items = {i["id"]: i for i in json.loads(proc.stdout)["items"]}
    assert items["show"]["effective_status"] == "unverified" and items["show"]["receipt"] is None
    assert items["pending"]["effective_status"] == "unverified"
    assert "STATUS:CONFIRMED" not in ics.read_text(encoding="utf-8")
    assert items["night"]["duration_minutes"] == 60

    trip["items"] = [dict(trip["items"][2], end="2027-03-14T01:20")]
    bad = _run("itinerary.py", str(_write(tmp_path, "bad.json", trip)), "--now", "2027-03-01T00:00:00+00:00")
    assert bad.returncode == 2 and "ends before it starts" in bad.stderr


def test_negative_or_unsourced_receipt_never_confirms(tmp_path):
    trip = json.loads(json.dumps(TRIP))
    show = trip["items"][2]
    ics, tentative = tmp_path / "c.ics", tmp_path / "all.ics"
    for receipt in ({"reference": "not received"},
                    {"reference": "not received", "source": "email"},
                    {"reference": "TH-4471", "source": "still awaiting the email"},
                    {"reference": "TH-4471"}):
        show["receipt"] = receipt
        sheet = _write(tmp_path, "t.json", trip)
        proc = _run("itinerary.py", str(sheet), "--now", "2027-03-02T09:00:00+00:00",
                    "--format", "json", "--ics", str(ics), "--confirmed-only")
        assert proc.returncode == 0, proc.stderr
        report = json.loads(proc.stdout)
        items = {i["id"]: i for i in report["items"]}
        assert items["show"]["effective_status"] == "unverified", receipt
        assert report["totals"]["USD"]["confirmed"] == 352, receipt
        assert "Theatre" not in ics.read_text(encoding="utf-8"), receipt
        _run("itinerary.py", str(sheet), "--now", "2027-03-02T09:00:00+00:00", "--ics", str(tentative))
        theatre = next(e for e in tentative.read_text(encoding="utf-8").split("BEGIN:VEVENT") if "Theatre" in e)
        assert "STATUS:TENTATIVE" in theatre and "NOT CONFIRMED" in theatre, receipt

    show["receipt"] = {"reference": "TH-4471", "source": "box office email"}
    report = json.loads(_run("itinerary.py", str(_write(tmp_path, "t.json", trip)),
                             "--now", "2027-03-02T09:00:00+00:00", "--format", "json").stdout)
    assert {i["id"]: i for i in report["items"]}["show"]["effective_status"] == "confirmed"
    assert report["totals"]["USD"]["confirmed"] == 472
