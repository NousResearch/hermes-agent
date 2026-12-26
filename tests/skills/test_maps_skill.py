"""Tests for skills/productivity/maps/scripts/maps_client.py"""

import json
import re
import sys
import urllib.parse
from pathlib import Path
from unittest import mock

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "skills" / "productivity" / "maps" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import maps_client


def _run(capsys, argv: list[str]) -> dict:
    with mock.patch("sys.argv", ["maps_client", *argv]):
        maps_client.main()
    return json.loads(capsys.readouterr().out)


def _overpass(elements: list[dict]):
    """A stand-in server: ``out ... <N>;`` keeps the first N elements in its own order, not the nearest N."""
    def post(url, data, retries=1):
        query = urllib.parse.unquote(data.removeprefix("data="))
        cap = re.search(r"out[^;]*?(\d+)\s*;", query)
        return {"elements": elements[:int(cap.group(1))] if cap else elements}
    return post


def test_nearby_limit_keeps_the_nearest_places(capsys):
    far = [{"type": "node", "id": i, "lat": 0.004, "lon": 0.0, "tags": {"name": f"far {i}"}} for i in range(1, 6)]
    # Ways come after every node, so a mapped building was the first thing the server's cap dropped.
    near = {"type": "way", "id": 99, "center": {"lat": 0.0001, "lon": 0.0}, "tags": {"name": "next door"}}
    with mock.patch.object(maps_client, "http_post", _overpass([*far, near])):
        out = _run(capsys, ["nearby", "0", "0", "cafe", "--limit", "2"])
    assert out["count"] == 2
    assert out["results"][0]["name"] == "next door"


def test_bbox_limit_keeps_the_places_nearest_the_center(capsys):
    far = [{"type": "node", "id": i, "lat": 0.9, "lon": 0.9, "tags": {"name": f"far {i}"}} for i in range(1, 6)]
    central = {"type": "way", "id": 99, "center": {"lat": 0.5, "lon": 0.5}, "tags": {"name": "central"}}
    with mock.patch.object(maps_client, "http_post", _overpass([*far, central])):
        out = _run(capsys, ["bbox", "0", "0", "1", "1", "cafe", "--limit", "2"])
    assert out["count"] == 2
    assert out["results"][0]["name"] == "central"


@pytest.mark.parametrize("seconds, expected", [(19800, "+05:30"), (-12600, "-03:30"), (-1800, "-00:30"), (0, "+00:00")])
def test_timezone_offset_from_timeapi_seconds(capsys, seconds, expected):
    # The live TimeAPI offset object: a signed total in several units, with no hours or minutes.
    offset = {"seconds": seconds, "milliseconds": seconds * 1000}
    reply = {"timeZone": "Some/Zone", "currentLocalTime": "2026-12-22T23:38:03", "currentUtcOffset": offset}
    with mock.patch.object(maps_client, "http_get", return_value=reply):
        out = _run(capsys, ["timezone", "28.61", "77.2"])
    assert out["utc_offset"] == expected


@pytest.mark.parametrize("seconds, expected", [(59.7, "1.0 min"), (3599, "1h 0min"), (7185, "2h 0min"), (5400, "1h 30min")])
def test_duration_never_shows_sixty_of_a_unit(seconds, expected):
    assert maps_client._format_duration(seconds) == expected
