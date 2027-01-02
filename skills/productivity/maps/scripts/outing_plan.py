#!/usr/bin/env python3
"""Turn sourced event search results into a local outing card and a draft schedule.

  outing_plan.py PLAN.json [--format md|json] [--pick ID,ID,...]

It reads results you already found (web search, venue pages, ticket sites) and
checks which showings fit an evening. It never searches, books, buys, holds or
sends anything: the schedule it prints is an unsent draft.

PLAN fields:
  timezone            IANA zone of the venues, not just a UTC offset
  window              {"start": "YYYY-MM-DDTHH:MM", "end": ...}  local wall times
  default_buffer_min  minutes added between events (default 15)
  events[]            id, title, venue, start (local wall time), source_url,
                      optional: timezone, duration_min, end, ticket_url,
                      availability (available | sold_out; anything else = not stated),
                      travel_min (minutes from the preceding eligible venue in time order, e.g. from
                      maps_client.py distance), travel_from (explicit origin event id)

Rules: an event without a source_url is listed but never scheduled. An unknown
runtime stays unknown (no guessed end). A provider that omits availability is
"not stated by source", never "sold out". A local time that a DST change skips
or repeats is flagged instead of silently shifted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

AVAILABILITY = {
    "available": "tickets listed as available by source",
    "sold_out": "listed as SOLD OUT by source",
}
NOT_STATED = "availability not stated by source"
DRAFT_BANNER = "DRAFT schedule: not sent, nothing booked or purchased. Confirm each showing with its source."


class PlanError(ValueError):
    """A plan file the card cannot be computed from."""


def _zone(name, where: str) -> ZoneInfo:
    try:
        return ZoneInfo(str(name or ""))
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise PlanError(f"{where}: timezone must be an IANA zone, got {name!r}") from exc


def _local(text, zone: ZoneInfo, where: str) -> tuple[datetime, list[str]]:
    """Parse a local wall time in ``zone`` and flag DST gaps or repeats."""
    try:
        naive = datetime.fromisoformat(str(text))
    except ValueError as exc:
        raise PlanError(f"{where}: expected local time YYYY-MM-DDTHH:MM, got {text!r}") from exc
    if naive.tzinfo is not None:
        return naive.astimezone(zone), []
    early, late = naive.replace(tzinfo=zone, fold=0), naive.replace(tzinfo=zone, fold=1)
    flags = []
    if early.utcoffset() != late.utcoffset():
        round_trip = early.astimezone(UTC).astimezone(zone).replace(tzinfo=None)
        if round_trip != naive:
            flags.append(f"{naive:%H:%M} does not exist on {naive:%Y-%m-%d} (clocks skip it); confirm the real {where.rsplit('.', 1)[-1]}")
        else:
            flags.append(f"{naive:%H:%M} occurs twice on {naive:%Y-%m-%d} (clocks repeat it); assumed the first")
    return early, flags


def _fmt(moment: datetime, anchor: datetime) -> str:
    days = (moment.date() - anchor.date()).days
    suffix = f" (+{days} day)" if days == 1 else f" (+{days} days)" if days else ""
    return f"{moment:%a %Y-%m-%d %H:%M %Z}{suffix}"


def _source(value) -> str | None:
    url = str(value or "").strip()
    try:
        parts = urlsplit(url)
        if parts.scheme in ("https", "http") and parts.hostname and not any(c.isspace() for c in url):
            return url
    except ValueError:
        pass
    return None


def _gap(moment: datetime) -> bool:
    return moment.astimezone(UTC).astimezone(moment.tzinfo).replace(tzinfo=None) != moment.replace(tzinfo=None)


def _event(raw: dict, plan_zone: ZoneInfo, index: int) -> dict:
    eid = str(raw.get("id") or f"event-{index + 1}")
    zone = _zone(raw["timezone"], eid) if raw.get("timezone") else plan_zone
    if not raw.get("start"):
        raise PlanError(f"{eid}: start is required")
    start, flags = _local(raw["start"], zone, f"{eid}.start")
    end = None
    if _gap(start):
        flags.append("not scheduled: confirm a valid local time")
    elif raw.get("duration_min") not in (None, ""):
        minutes = float(raw["duration_min"])
        if not math.isfinite(minutes) or minutes <= 0:
            raise PlanError(f"{eid}: duration_min must be positive")
        end = (start.astimezone(UTC) + timedelta(minutes=minutes)).astimezone(zone)
    elif raw.get("end"):
        end, end_flags = _local(raw["end"], zone, f"{eid}.end")
        flags += end_flags
        if _gap(end):
            end = None
        elif end.astimezone(UTC) <= start.astimezone(UTC):
            raise PlanError(f"{eid}: end is not after start")
    if end is None and not _gap(start):
        flags.append("runtime unknown: invalid local end time" if raw.get("end")
                     else "runtime unknown: end time not given by source")
    availability = AVAILABILITY.get(str(raw.get("availability") or "").strip().lower(), NOT_STATED)
    source = _source(raw.get("source_url"))
    sourced = bool(source)
    if not sourced:
        flags.append("no source_url: listed only, never scheduled")
    travel = raw.get("travel_min")
    return {
        "id": eid,
        "title": str(raw.get("title") or eid),
        "venue": str(raw.get("venue") or "venue not stated"),
        "timezone": zone.key,
        "start": start,
        "end": end,
        "availability": availability,
        "sold_out": availability == AVAILABILITY["sold_out"],
        "source_url": source,
        "travel_from": raw.get("travel_from"),
        "ticket_url": _source(raw.get("ticket_url")),
        "travel_min": None if travel in (None, "") else float(travel),
        "sourced": sourced,
        "flags": flags,
    }


def _hop(previous, event, buffer_min):
    travel = event["travel_min"] if event["travel_from"] == previous["id"] else None
    basis = (f"{travel:g} min travel + {buffer_min:g} min buffer" if travel is not None
             else f"{buffer_min:g} min buffer, travel time unknown")
    earliest = (previous["end"] or previous["start"]).astimezone(UTC)
    slack = (event["start"].astimezone(UTC) - earliest).total_seconds() / 60 - buffer_min - (travel or 0)
    if slack < 0:
        qualifier = "at least " if previous["end"] is None or travel is None else ""
        return f"CONFLICT: starts {qualifier}{-slack:g} min before you can arrive from {previous['id']} ({basis})"
    if previous["end"] is None:
        return f"CONFLICT UNKNOWN: {previous['id']} has no runtime, so the gap to this one cannot be checked"
    if travel is None:
        return f"CONFLICT UNKNOWN: travel time unknown from {previous['id']} ({buffer_min:g} min buffer)"
    return f"fits after {previous['id']} with {slack:g} min spare ({basis})"


def _schedule(picked: list[dict], buffer_min: float, window: tuple[datetime, datetime]) -> list[dict]:
    steps = []
    win_start, win_end = window
    longest = None
    for i, event in enumerate(picked):
        notes = []
        start = event["start"].astimezone(UTC)
        if start < win_start.astimezone(UTC):
            notes.append("starts before the available window")
        if start > win_end.astimezone(UTC):
            notes.append("CONFLICT: starts after the window closes")
        elif event["end"] is None:
            notes.append("cannot confirm it ends inside the window (runtime unknown)")
        elif event["end"].astimezone(UTC) > win_end.astimezone(UTC):
            notes.append(f"ends after the window closes ({_fmt(win_end, win_start)})")
        if i:
            previous = picked[i - 1]
            hop = _hop(previous, event, buffer_min)
            if longest and longest is not previous and longest["end"].astimezone(UTC) > start:
                notes.append(f"CONFLICT: overlaps {longest['id']}")
                if not hop.startswith("fits"):
                    notes.append(hop)
            else:
                notes.append(hop)
        if event["end"] and (not longest or event["end"].astimezone(UTC) > longest["end"].astimezone(UTC)):
            longest = event
        steps.append({"event": event, "notes": notes})
    return steps


def build(plan: dict, pick: list[str] | None = None) -> dict:
    plan_zone = _zone(plan.get("timezone"), "plan")
    window_raw = plan.get("window") or {}
    if not window_raw.get("start") or not window_raw.get("end"):
        raise PlanError("plan: window.start and window.end are required")
    win_start, w1 = _local(window_raw["start"], plan_zone, "window.start")
    win_end, w2 = _local(window_raw["end"], plan_zone, "window.end")
    if _gap(win_start) or _gap(win_end):
        raise PlanError("window boundary does not exist in this timezone")
    if win_end.astimezone(UTC) <= win_start.astimezone(UTC):
        raise PlanError("plan: window.end is not after window.start")
    events = [_event(raw, plan_zone, i) for i, raw in enumerate(plan.get("events") or [])]
    ids = {e["id"] for e in events}
    if len(ids) != len(events):
        raise PlanError("event ids must be unique")
    if pick:
        unknown = [p for p in pick if p not in ids]
        if unknown:
            raise PlanError(f"--pick names unknown event ids: {', '.join(unknown)}")
        chosen = [e for e in events if e["id"] in pick]
        if any(e["sold_out"] for e in chosen):
            raise PlanError("cannot schedule a sold-out event")
    else:
        chosen = [e for e in events if not e["sold_out"]]
    skipped = [e for e in chosen if not e["sourced"]]
    eligible = sorted((e for e in events if e["sourced"] and not e["sold_out"]), key=lambda e: e["start"].astimezone(UTC))
    picked = []
    for index, event in enumerate(eligible):
        if event["travel_from"] is None and index:
            event["travel_from"] = eligible[index - 1]["id"]
        if (not pick or event["id"] in pick) and not _gap(event["start"]):
            picked.append(event)
    buffer_min = float(plan.get("default_buffer_min", 15))
    times = [buffer_min, *(e["travel_min"] for e in picked if e["travel_min"] is not None)]
    if any(not math.isfinite(n) or n < 0 for n in times):
        raise PlanError("travel and buffer minutes must be finite and nonnegative")
    return {
        "events": events,
        "window": (win_start, win_end),
        "window_flags": w1 + w2,
        "steps": _schedule(picked, buffer_min, (win_start, win_end)),
        "unsourced_skipped": [e["id"] for e in skipped],
    }


def _event_json(e: dict) -> dict:
    out = {k: v for k, v in e.items() if k not in ("start", "end")}
    out["start"] = e["start"].isoformat()
    out["end"] = e["end"].isoformat() if e["end"] else None
    return out


def to_json(result: dict) -> dict:
    return {
        "draft": True,
        "booked": False,
        "notice": DRAFT_BANNER,
        "window": [m.isoformat() for m in result["window"]],
        "window_flags": result["window_flags"],
        "events": [_event_json(e) for e in result["events"]],
        "schedule": [{"id": s["event"]["id"], "notes": s["notes"]} for s in result["steps"]],
        "unsourced_skipped": result["unsourced_skipped"],
    }


def to_markdown(result: dict) -> str:
    win_start, win_end = result["window"]
    lines = ["# Outing card", "", f"Window: {_fmt(win_start, win_start)} to {_fmt(win_end, win_start)}"]
    lines += [f"- {flag}" for flag in result["window_flags"]]
    lines += ["", "## Options found"]
    for e in result["events"]:
        end = _fmt(e["end"], e["start"]) if e["end"] else "unknown"
        lines += [
            "",
            f"### {e['title']} ({e['id']})",
            f"- Venue: {e['venue']} [{e['timezone']}]",
            f"- Starts: {_fmt(e['start'], win_start)}",
            f"- Ends: {end}",
            f"- Tickets: {e['availability']}",
            f"- Source: {e['source_url'] or 'NONE'}",
            f"- Ticket link: {e['ticket_url'] or 'not given'} (opening it is not a reservation)",
        ]
        lines += [f"- Note: {flag}" for flag in e["flags"]]
    lines += ["", "## Draft schedule", "", f"> {DRAFT_BANNER}", ""]
    if not result["steps"]:
        lines.append("No sourced events picked.")
    for n, step in enumerate(result["steps"], 1):
        e = step["event"]
        end = _fmt(e["end"], e["start"]) if e["end"] else "??:?? (runtime unknown)"
        lines.append(f"{n}. {e['start']:%a %Y-%m-%d %H:%M} to {end}  {e['title']} at {e['venue']}")
        lines += [f"   - {note}" for note in step["notes"]]
    if result["unsourced_skipped"]:
        lines += ["", f"Not scheduled (no source): {', '.join(result['unsourced_skipped'])}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--pick", help="comma-separated event ids to schedule (default: all not sold out)")
    args = parser.parse_args(argv)
    try:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        result = build(plan, [p.strip() for p in args.pick.split(",") if p.strip()] if args.pick else None)
    except (OSError, ValueError, OverflowError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(to_json(result), indent=2))
    else:
        sys.stdout.write(to_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
