#!/usr/bin/env python3
"""Read-only table availability card: venue facts from OpenStreetMap plus provider slot observations.

  table_availability.py REQUEST.json [--format md|json] [--osm-lookup] [--handoff VENUE_ID] [--now ISO]

It never books, holds, signs in or sends anything about the user. Two inputs:

1. Venue facts from OpenStreetMap (documented, public, keyless, read-only):
   opening_hours, reservation, wheelchair, website. Put the tags under
   venues[].osm, or pass --osm-lookup to read them live from Nominatim
   (extratags) bounded around each venue's explicitly supplied lat/lon (the
   user's own location is never inferred).
2. Slot inventory: no supported provider exposes a documented keyless
   availability API, so slots only come from what the agent read on a
   provider's public page, recorded as venues[].inventory with source_url and
   observed_at. Missing inventory stays "availability unknown".

REQUEST fields:
  timezone        venue IANA zone (maps_client.py timezone LAT LON)
  party_size      integer
  requested       {"date": "YYYY-MM-DD", "time": "HH:MM", "flex_min": 60}
  freshness_min   inventory older than this must be refreshed (default 15)
  venues[]        id, name, lat, lon, optional osm{}, accessibility_note,
                  inventory{provider, source_url, booking_url, observed_at
                  (ISO with offset), party_size, slots: ["HH:MM", ...]}
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DAYS = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]
IDENTITY_KEYS = {"name", "first_name", "firstname", "last_name", "lastname", "email", "phone", "tel",
                 "mobile", "guest", "guest_name", "customer", "user", "user_id", "userid", "account"}
RESERVATION_POLICY = {
    "yes": "takes reservations (OSM)",
    "required": "reservation required (OSM)",
    "recommended": "reservation recommended (OSM)",
    "only": "reservations only (OSM)",
    "no": "does NOT take reservations (OSM): walk-in only",
}
NOTICE = "Read-only: nothing booked or held, no name, phone or email sent. Confirm on the provider's page."


class RequestError(ValueError):
    """A request file the card cannot be computed from."""


def _parse_days(spec: str) -> set[int] | None:
    out: set[int] = set()
    for part in spec.split(","):
        bounds = part.split("-")
        if not all(b in DAYS for b in bounds) or len(bounds) > 2:
            return None
        lo, hi = DAYS.index(bounds[0]), DAYS.index(bounds[-1])
        out.update(range(lo, hi + 1) if lo <= hi else [*range(lo, 7), *range(hi + 1)])
    return out


def _parse_spans(spec: str) -> list[tuple[int, int]] | None:
    spans = []
    for part in spec.split(","):
        m = re.fullmatch(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", part.strip())
        if not m:
            return None
        a, b = int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4])
        spans.append((a, b if b > a else b + 1440))
    return spans


def parse_hours(text: str | None) -> dict[int, list[tuple[int, int]]] | None:
    """Simple OSM opening_hours subset -> {weekday: [(start_min, end_min)]}; None = not understood."""
    if not text:
        return None
    text = text.strip()
    if text == "24/7":
        return {d: [(0, 1440)] for d in range(7)}
    table: dict[int, list[tuple[int, int]]] = {}
    for rule in filter(None, (r.strip() for r in text.split(";"))):
        days_spec, _, rest = rule.partition(" ")
        days = _parse_days(days_spec)
        if days is None:
            return None
        rest = rest.strip()
        spans = [] if rest in ("off", "closed") else _parse_spans(rest)
        if spans is None:
            return None
        for d in days:
            table[d] = spans
    return table


def hours_status(osm: dict, when: datetime) -> str:
    """open | closed | unknown at local wall time ``when``."""
    table = parse_hours(osm.get("opening_hours"))
    if table is None:
        return "unknown"
    minute = when.hour * 60 + when.minute
    today, yesterday = when.weekday(), (when.weekday() - 1) % 7
    if any(a <= minute < b for a, b in table.get(today, [])):
        return "open"
    if any(b > 1440 and minute < b - 1440 for _, b in table.get(yesterday, [])):
        return "open"
    return "closed"


def strip_identity(url: str | None) -> tuple[str | None, list[str]]:
    if not url:
        return None, []
    parts = urlsplit(url)
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    kept = [(k, v) for k, v in pairs if k.lower() not in IDENTITY_KEYS]
    dropped = [k for k, _ in pairs if k.lower() in IDENTITY_KEYS]
    return urlunsplit(parts._replace(query=urlencode(kept))), dropped


def _local(day: date, hhmm: str, zone: ZoneInfo, where: str) -> datetime:
    try:
        return datetime.fromisoformat(f"{day.isoformat()}T{hhmm}").replace(tzinfo=zone)
    except ValueError as exc:
        raise RequestError(f"{where}: expected HH:MM, got {hhmm!r}") from exc


def _inventory(inv: dict | None, req: dict, now: datetime) -> dict:
    """Classify one provider observation; never invents a slot."""
    if not inv:
        return {"state": "unknown", "text": "availability unknown: no supported provider returned inventory", "slots": []}
    if not inv.get("source_url") or not inv.get("observed_at"):
        raise RequestError(f"{req['vid']}: inventory needs source_url and observed_at")
    observed = datetime.fromisoformat(inv["observed_at"])
    if observed.tzinfo is None:
        raise RequestError(f"{req['vid']}: observed_at needs a UTC offset")
    age = (now - observed).total_seconds() / 60
    base = {"provider": inv.get("provider") or "provider not named", "source_url": inv["source_url"],
            "observed_at": observed.isoformat(), "age_min": round(age, 1)}
    if inv.get("party_size") not in (None, req["party_size"]):
        return {**base, "state": "unknown", "slots": [],
                "text": f"availability unknown: provider was checked for party of {inv['party_size']}, not {req['party_size']}"}
    slots = sorted(_local(req["day"], s, req["zone"], req["vid"]) for s in inv.get("slots") or [])
    in_window = [s for s in slots if abs((s - req["target"]).total_seconds()) <= req["flex_min"] * 60]
    if age > req["freshness_min"]:
        return {**base, "state": "stale", "slots": in_window,
                "text": f"STALE: observed {age:.0f} min ago (limit {req['freshness_min']:g}); refresh before handoff"}
    if not in_window:
        return {**base, "state": "none", "slots": [],
                "text": f"unavailable at {base['provider']}: no tables returned for party of {req['party_size']} "
                        f"within {req['flex_min']:g} min of {req['target']:%H:%M}"}
    return {**base, "state": "slots", "slots": in_window,
            "text": f"{len(in_window)} slot(s) listed by {base['provider']}"}


def _venue(raw: dict, req: dict, now: datetime) -> dict:
    vid = str(raw.get("id") or raw.get("name") or "venue")
    if raw.get("lat") in (None, "") or raw.get("lon") in (None, ""):
        raise RequestError(f"{vid}: lat/lon must be supplied explicitly (location is never inferred)")
    osm = raw.get("osm") or {}
    hours = hours_status(osm, req["target"])
    inv = _inventory(raw.get("inventory"), {**req, "vid": vid}, now)
    notes = []
    if hours == "closed" and not inv["slots"]:
        inv = {**inv, "state": "closed", "text": f"unavailable: closed at {req['target']:%H:%M} per OSM opening_hours"}
    if hours == "closed" and inv["slots"]:
        notes.append("CONFLICT: OSM hours say closed but the provider lists slots; trust the provider page, confirm there")
    if hours == "open" and inv["state"] == "unknown":
        notes.append("open per OSM hours, but opening hours are not table availability")
    if hours == "unknown":
        notes.append("opening hours " + ("not understood: " + osm["opening_hours"] if osm.get("opening_hours") else "not in OSM"))
    booking, dropped = strip_identity((raw.get("inventory") or {}).get("booking_url") or osm.get("website"))
    if dropped:
        notes.append(f"removed identity fields from the link: {', '.join(dropped)}")
    access = raw.get("accessibility_note") or (f"wheelchair={osm['wheelchair']} (OSM)" if osm.get("wheelchair") else "not stated")
    return {"id": vid, "name": str(raw.get("name") or vid), "lat": raw["lat"], "lon": raw["lon"],
            "hours": hours, "opening_hours": osm.get("opening_hours"),
            "reservation_policy": RESERVATION_POLICY.get(str(osm.get("reservation", "")).lower(), "not stated"),
            "accessibility": access, "inventory": inv, "confirmation_url": booking, "notes": notes}


def build(request: dict, now: datetime) -> dict:
    try:
        zone = ZoneInfo(str(request.get("timezone") or ""))
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise RequestError(f"timezone must be an IANA zone, got {request.get('timezone')!r}") from exc
    asked = request.get("requested") or {}
    party = request.get("party_size")
    if not isinstance(party, int) or party < 1:
        raise RequestError("party_size must be a positive integer")
    try:
        day = date.fromisoformat(str(asked.get("date")))
    except ValueError as exc:
        raise RequestError("requested.date must be YYYY-MM-DD") from exc
    req = {"zone": zone, "day": day, "party_size": party, "target": _local(day, str(asked.get("time")), zone, "requested"),
           "flex_min": float(asked.get("flex_min", 60)), "freshness_min": float(request.get("freshness_min", 15))}
    venues = [_venue(v, req, now.astimezone(zone)) for v in request.get("venues") or []]
    return {"timezone": zone.key, "party_size": party, "target": req["target"], "flex_min": req["flex_min"],
            "now": now.astimezone(zone), "venues": venues}


def handoff(card: dict, venue_id: str) -> tuple[int, str]:
    venue = next((v for v in card["venues"] if v["id"] == venue_id), None)
    if venue is None:
        return 2, f"error: no venue {venue_id!r}"
    inv = venue["inventory"]
    if inv["state"] == "stale":
        return 3, f"REFRESH REQUIRED: {venue['name']} inventory is {inv['age_min']:g} min old. Re-read {inv['source_url']} first."
    if not venue["confirmation_url"]:
        return 3, f"No provider link for {venue['name']}; nothing to hand off."
    lead = "Slots listed: " + ", ".join(f"{s:%H:%M}" for s in inv["slots"]) if inv["state"] == "slots" else inv["text"]
    return 0, (f"Handoff for {venue['name']} (party of {card['party_size']}, {card['target']:%a %Y-%m-%d %H:%M %Z})\n"
               f"{lead}\nOpen to confirm: {venue['confirmation_url']}\n{NOTICE} Opening this link is not a reservation.")


def osm_lookup(venue: dict) -> dict:
    """Read a venue's OSM tags via Nominatim search (extratags=1), bounded to a box
    around its explicit lat/lon. Read-only; https://nominatim.org/release-docs/latest/api/Search/"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import maps_client  # sibling stdlib helper, only needed for live lookups

    lat, lon = float(venue["lat"]), float(venue["lon"])
    pad = float(venue.get("radius_m", 120)) / 111_000
    box = f"{lon - pad},{lat + pad},{lon + pad},{lat - pad}"
    params = {"q": str(venue.get("name") or ""), "format": "jsonv2", "extratags": 1, "limit": 1,
              "viewbox": box, "bounded": 1}
    time.sleep(maps_client.NOMINATIM_RATE_LIMIT)
    results = maps_client.http_get(maps_client.NOMINATIM_SEARCH, params=params) or []
    tags = (results[0].get("extratags") or {}) if results else {}
    keep = ("name", "opening_hours", "reservation", "wheelchair", "website", "contact:website", "cuisine")
    found = {k: tags[k] for k in keep if k in tags}
    if "website" not in found and "contact:website" in found:
        found["website"] = found["contact:website"]
    return found


def to_json(card: dict) -> dict:
    def slot_list(v):
        return [s.isoformat() for s in v["inventory"]["slots"]]
    return {"read_only": True, "booked": False, "notice": NOTICE, "timezone": card["timezone"],
            "party_size": card["party_size"], "requested": card["target"].isoformat(), "checked_at": card["now"].isoformat(),
            "venues": [{**v, "inventory": {**v["inventory"], "slots": slot_list(v)}} for v in card["venues"]]}


def to_markdown(card: dict) -> str:
    lines = ["# Table availability (read-only)", "",
             f"Party of {card['party_size']}, {card['target']:%a %Y-%m-%d %H:%M %Z} ±{card['flex_min']:g} min "
             f"[{card['timezone']}]; checked {card['now']:%H:%M %Z}", f"> {NOTICE}"]
    for v in card["venues"]:
        inv = v["inventory"]
        slots = ", ".join(f"{s:%H:%M}" for s in inv["slots"]) or "none"
        lines += ["", f"## {v['name']} ({v['id']})",
                  f"- Hours at that time: {v['hours'].upper()} ({v['opening_hours'] or 'no OSM opening_hours'})",
                  f"- Reservations: {v['reservation_policy']}", f"- Accessibility: {v['accessibility']}",
                  f"- Tables: {inv['text']}"]
        if inv["state"] in ("slots", "stale"):
            lines.append(f"- {'Last seen' if inv['state'] == 'stale' else 'Slots'}: {slots}")
        if inv.get("source_url"):
            lines.append(f"- Source: {inv['source_url']} (observed {inv['observed_at']})")
        lines.append(f"- Confirm at: {v['confirmation_url'] or 'no provider link'}")
        lines += [f"- Note: {n}" for n in v["notes"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("request", type=Path)
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--osm-lookup", action="store_true", help="read venue OSM tags live from Nominatim (read-only)")
    parser.add_argument("--handoff", metavar="VENUE_ID", help="print the confirmation link if inventory is fresh")
    parser.add_argument("--now", help="ISO time with offset (default: current time)")
    args = parser.parse_args(argv)
    try:
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
        now = datetime.fromisoformat(args.now) if args.now else datetime.now(UTC)
        if now.tzinfo is None:
            raise RequestError("--now needs a UTC offset")
        if args.osm_lookup:
            for venue in request.get("venues") or []:
                venue["osm"] = {**(venue.get("osm") or {}), **osm_lookup(venue)}
        card = build(request, now)
    except (OSError, json.JSONDecodeError, RequestError, KeyError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.handoff:
        code, text = handoff(card, args.handoff)
        print(text, file=sys.stdout if code == 0 else sys.stderr)
        return code
    print(json.dumps(to_json(card), indent=2, default=str) if args.format == "json" else to_markdown(card), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
