#!/usr/bin/env python3
"""Render a place shortlist as one offline HTML page: numbered pins + matching list.

Every pin and every list row comes from the same venue row in a shortlist JSON
file, so a revision (a venue closes, a location gets confirmed) updates both by
re-running this script. Nothing here geocodes or fetches anything: coordinates
come from the shortlist file. Map tiles are off by default; pass ``--tiles`` to
draw a tile background from a server you are allowed to use.

Usage:
    python shortlist_map.py shortlist.json --out shortlist.html
    python shortlist_map.py shortlist.json --out shortlist.html \\
        --tiles "https://tile.openstreetmap.org/{z}/{x}/{y}.png" \\
        --tile-attribution "(c) OpenStreetMap contributors"

Prints a JSON summary (placed / unplaced / hidden ids) on stdout.
"""

import argparse
import html
import json
import math
import sys
from pathlib import Path

WIDTH, HEIGHT, PAD = 640, 420, 36
TILE = 256
HIDDEN_STATUSES = {"closed", "permanently_closed", "removed"}


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coords(location):
    """(lat, lon) when the location is confirmed and valid, else None."""
    if not isinstance(location, dict) or location.get("confirmed") is False:
        return None
    lat, lon = _number(location.get("lat")), _number(location.get("lon"))
    if lat is None or lon is None or not (-85 <= lat <= 85 and -180 <= lon <= 180):
        return None
    return lat, lon


def _unplaced_reason(location):
    if not isinstance(location, dict) or not location:
        return "No location yet."
    candidates = location.get("candidates") or []
    if len(candidates) > 1:
        labels = "; ".join(str(c.get("label", "?")) for c in candidates if isinstance(c, dict))
        return f"Ambiguous: {len(candidates)} matches ({labels}). Confirm one to place it."
    if location.get("confirmed") is False:
        return "Location not confirmed yet."
    return "Coordinates missing or out of range."


def classify(shortlist):
    """Split venues into placed, unplaced and hidden (closed) rows, keeping order."""
    placed, unplaced, hidden = [], [], []
    for venue in shortlist.get("venues", []):
        if str(venue.get("status", "open")).lower() in HIDDEN_STATUSES:
            hidden.append(venue)
            continue
        point = _coords(venue.get("location"))
        if point is None:
            unplaced.append({**venue, "_reason": _unplaced_reason(venue.get("location"))})
        else:
            placed.append({**venue, "_point": point})
    return placed, unplaced, hidden


def _mercator(lat, lon, zoom):
    scale = TILE * (2 ** zoom)
    x = (lon + 180.0) / 360.0 * scale
    sin = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + sin) / (1 - sin)) / (4 * math.pi)) * scale
    return x, y


def _viewport(points):
    """Pick the deepest zoom that fits every point, and the pixel origin."""
    zoom = 18
    while zoom > 0:
        xs, ys = zip(*(_mercator(lat, lon, zoom) for lat, lon in points))
        if max(xs) - min(xs) <= WIDTH - 2 * PAD and max(ys) - min(ys) <= HEIGHT - 2 * PAD:
            break
        zoom -= 1
    xs, ys = zip(*(_mercator(lat, lon, zoom) for lat, lon in points))
    origin = ((max(xs) + min(xs) - WIDTH) / 2, (max(ys) + min(ys) - HEIGHT) / 2)
    return zoom, origin


def _tile_layer(template, zoom, origin):
    ox, oy = origin
    count = 2 ** zoom
    images = []
    for ty in range(int(oy // TILE), int((oy + HEIGHT) // TILE) + 1):
        for tx in range(int(ox // TILE), int((ox + WIDTH) // TILE) + 1):
            if not 0 <= ty < count:
                continue
            url = template.format(z=zoom, x=tx % count, y=ty)
            images.append(
                f'<image href="{html.escape(url)}" x="{tx * TILE - ox:.1f}" '
                f'y="{ty * TILE - oy:.1f}" width="{TILE}" height="{TILE}"/>'
            )
    return "".join(images)


def _pins_svg(placed, tiles):
    if not placed:
        return '<p class="empty">No confirmed locations to place yet.</p>'
    zoom, origin = _viewport([v["_point"] for v in placed])
    layer = _tile_layer(tiles, zoom, origin) if tiles else ""
    pins = []
    for index, venue in enumerate(placed, 1):
        x, y = _mercator(*venue["_point"], zoom)
        vid, name = html.escape(str(venue["id"])), html.escape(str(venue.get("name", venue["id"])))
        pins.append(
            f'<a class="pin" id="pin-{vid}" href="#row-{vid}" data-row="row-{vid}" '
            f'aria-label="{index}. {name}"><title>{index}. {name}</title>'
            f'<circle cx="{x - origin[0]:.1f}" cy="{y - origin[1]:.1f}" r="13"/>'
            f'<text x="{x - origin[0]:.1f}" y="{y - origin[1] + 5:.1f}">{index}</text></a>'
        )
    return (
        f'<svg role="group" aria-label="Map of shortlisted places" viewBox="0 0 {WIDTH} {HEIGHT}">'
        f'<rect class="sea" width="{WIDTH}" height="{HEIGHT}"/>{layer}{"".join(pins)}</svg>'
    )


def _facts(venue):
    travel = venue.get("travel") or {}
    parts = []
    if travel.get("minutes") is not None:
        parts.append(f"{travel['minutes']} min {travel.get('mode', 'travel')}")
    elif travel.get("mode"):
        parts.append(str(travel["mode"]))
    parts.append(f"Hours: {venue.get('hours') or 'unknown'}")
    parts.append(f"Checked: {venue.get('last_lookup') or 'never'}")
    if venue.get("source"):
        parts.append(f"Source: {venue['source']}")
    return " · ".join(html.escape(str(p)) for p in parts)


def _rows(placed, unplaced):
    rows = []
    for index, venue in enumerate(placed, 1):
        vid = html.escape(str(venue["id"]))
        rows.append(
            f'<li id="row-{vid}" tabindex="-1"><strong>{index}. '
            f'{html.escape(str(venue.get("name", venue["id"])))}</strong>'
            f'<span>{_facts(venue)}</span><a href="#pin-{vid}">Show on map</a></li>'
        )
    pending = [
        f'<li id="row-{html.escape(str(v["id"]))}" tabindex="-1" class="unplaced">'
        f'<strong>{html.escape(str(v.get("name", v["id"])))}</strong>'
        f'<span>{html.escape(v["_reason"])}</span><span>{_facts(v)}</span></li>'
        for v in unplaced
    ]
    return "".join(rows), "".join(pending)


SCRIPT = """
function select(id){document.querySelectorAll('[aria-current]').forEach(e=>e.removeAttribute('aria-current'));
var row=document.getElementById(id);if(!row)return;row.setAttribute('aria-current','true');row.focus();}
document.querySelectorAll('a.pin').forEach(function(pin){
pin.addEventListener('click',function(e){e.preventDefault();history.replaceState(null,'','#'+pin.dataset.row);select(pin.dataset.row);});
pin.addEventListener('keydown',function(e){if(e.key===' '){e.preventDefault();pin.dispatchEvent(new MouseEvent('click'));}});});
if(location.hash)select(location.hash.slice(1));
"""

STYLE = """
body{font:15px/1.45 system-ui,sans-serif;margin:24px;color:#1d232b;background:#f7f7f4}
h1{font-size:20px;margin:0 0 4px}.meta{color:#5b6570;margin:0 0 16px}
svg{width:100%;max-width:640px;border:1px solid #c9ccd1;border-radius:8px;display:block}
.sea{fill:#e8eef2}.pin circle{fill:#c2410c;stroke:#fff;stroke-width:2}
.pin text{fill:#fff;font:700 13px system-ui;text-anchor:middle;pointer-events:none}
.pin:focus{outline:none}.pin:focus circle,.pin:hover circle{fill:#1d4ed8;stroke:#111;stroke-width:3}
ol,ul{padding:0;list-style:none;max-width:640px}li{padding:8px 10px;border-bottom:1px solid #dcdfe3}
li span{display:block;color:#4b5563;font-size:13px}li[aria-current],li:target{background:#fde9c8;outline:2px solid #c2410c}
.unplaced{background:#f1f1ee}.attr,.hidden{color:#5b6570;font-size:12px}
"""


def render(shortlist, tiles=None, attribution=None):
    placed, unplaced, hidden = classify(shortlist)
    title = html.escape(str(shortlist.get("title") or "Shortlist"))
    rows, pending = _rows(placed, unplaced)
    parts = [
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{STYLE}</style></head><body>',
        f'<h1>{title}</h1><p class="meta">{len(placed)} on the map · {len(unplaced)} waiting for a location'
        f'{" · revision " + html.escape(str(shortlist["revision"])) if shortlist.get("revision") else ""}</p>',
        _pins_svg(placed, tiles),
    ]
    if tiles:
        parts.append(f'<p class="attr">Map tiles: {html.escape(attribution or tiles)}</p>')
    parts.append(f'<h2>Places</h2><ol id="places">{rows}</ol>')
    if pending:
        parts.append(f'<h2>Not placed yet</h2><ul id="unplaced">{pending}</ul>')
    if hidden:
        names = ", ".join(html.escape(str(v.get("name", v.get("id")))) for v in hidden)
        parts.append(f'<p class="hidden">Left off because closed: {names}</p>')
    parts.append(f"<script>{SCRIPT}</script></body></html>")
    summary = {
        "placed": [v["id"] for v in placed],
        "unplaced": [v["id"] for v in unplaced],
        "hidden_closed": [v.get("id") for v in hidden],
    }
    return "".join(parts), summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("shortlist", help="Shortlist JSON file (see templates/shortlist-example.json)")
    parser.add_argument("--out", required=True, help="HTML file to write")
    parser.add_argument("--tiles", help="Optional tile URL template with {z} {x} {y}; off by default")
    parser.add_argument("--tile-attribution", help="Attribution text the tile provider requires")
    args = parser.parse_args(argv)
    shortlist = json.loads(Path(args.shortlist).read_text(encoding="utf-8-sig"))
    page, summary = render(shortlist, args.tiles, args.tile_attribution)
    Path(args.out).write_text(page, encoding="utf-8")
    print(json.dumps({"out": str(args.out), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
