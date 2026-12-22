"""Tests for skills/productivity/maps/scripts/maps_client.py"""

import json
import re
import sys
import urllib.parse
from pathlib import Path
from unittest import mock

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
