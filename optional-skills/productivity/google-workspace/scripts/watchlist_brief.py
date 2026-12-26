#!/usr/bin/env python3
"""Group watchlist findings by monitored entity, with honest dates and change since the last brief.

Input is what the agent gathered (one JSON object per source: entity text, title, url, event_date
or null, retrieved_at, kind, optional promotional flag) plus a watchlist of canonical entities with
aliases and domains. Output is a Markdown brief grouped by entity:

- sources reporting the same entity + kind + event date merge into ONE event listing every citation;
- an undated source is never dated today: it is shown as "date unknown (retrieved <day>)" and is
  never announced as new;
- with ``--state``, each event is marked new / updated (more sources) / unchanged against the last
  brief, and the state file is updated;
- promotional-looking sources (marked by the agent, tracking links, pricing/sponsored pages) are
  flagged as possibly promotional, not dropped.

``--sheet-rows`` writes a header + rows JSON array for ``google_api.py sheets append`` (optional).
Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

PROMO_SEGMENTS = {"pricing": "pricing page", "sponsored": "sponsored page", "advertorial": "advertorial",
                  "partner": "partner page", "affiliate": "affiliate page", "promo": "promo page",
                  "press-release": "press release", "press-releases": "press release"}
SHEET_HEADER = ["Entity", "Kind", "Event date", "Retrieved", "Change", "Title", "Sources", "Possibly promotional"]


def _host(url: str) -> str:
    host = urlsplit(url).hostname or ""
    return host.removeprefix("www.")


def _clean_url(url: str) -> str:
    """The URL without tracking parameters, for de-duplicating the same article."""
    parts = urlsplit(url.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path.rstrip("/"), urlencode(query), ""))


def _resolve(text: str, url: str, entities: list[dict]) -> Optional[str]:
    needle, host = " ".join(str(text or "").lower().split()), _host(url)
    for entity in entities:
        names = [entity["name"], *entity.get("aliases", [])]
        if needle and needle in (n.lower() for n in names):
            return entity["name"]
        if any(host == d or host.endswith("." + d) for d in entity.get("domains", [])):
            return entity["name"]
    return None


def _promotion(finding: dict) -> list[str]:
    reasons = []
    if finding.get("promotional"):
        reasons.append(str(finding["promotional"]) if isinstance(finding["promotional"], str) else "marked promotional")
    parts = urlsplit(finding.get("url", ""))
    if any(k.lower().startswith("utm_") for k, _ in parse_qsl(parts.query)):
        reasons.append("tracking link")
    reasons.extend(PROMO_SEGMENTS[s] for s in parts.path.lower().split("/") if s in PROMO_SEGMENTS)
    return [f"{r} ({_host(finding.get('url', ''))})" for r in dict.fromkeys(reasons)]


def _key(entity: str, finding: dict) -> str:
    when = finding.get("event_date") or f"undated:{_clean_url(finding.get('url', ''))}"
    return f"{entity}|{finding.get('kind') or 'news'}|{when}"


def _change(event: dict, seen: Optional[list[str]]) -> str:
    if event["event_date"] is None:
        return "undated"
    if seen is None:
        return "new"
    return "updated" if set(event["source_keys"]) - set(seen) else "unchanged"


def build(watchlist: dict, findings: list[dict], previous: Optional[dict]) -> dict:
    """Group ``findings`` under the watchlist's canonical entities; ``previous`` is the last state."""
    entities = watchlist.get("entities", [])
    grouped: dict[str, dict[str, dict]] = {e["name"]: {} for e in entities}
    unassigned: list[dict] = []
    for finding in findings:
        name = _resolve(finding.get("entity", ""), finding.get("url", ""), entities)
        if name is None:
            unassigned.append(finding)
            continue
        event = grouped[name].setdefault(_key(name, finding), {
            "kind": finding.get("kind") or "news", "title": finding.get("title", ""),
            "event_date": finding.get("event_date") or None, "retrieved": "", "sources": [], "source_keys": [],
            "promotion": []})
        clean = _clean_url(finding.get("url", ""))
        if clean not in event["source_keys"]:
            event["source_keys"].append(clean)
            event["sources"].append({"url": finding.get("url", ""), "title": finding.get("title", ""),
                                     "outlet": _host(finding.get("url", ""))})
        event["retrieved"] = max(event["retrieved"], str(finding.get("retrieved_at") or date.today().isoformat()))
        event["promotion"].extend(r for r in _promotion(finding) if r not in event["promotion"])
    seen = (previous or {}).get("events", {})
    state = {"events": dict(seen)}
    result: dict = {"entities": {}, "unassigned": unassigned, "state": state}
    for name, events in grouped.items():
        dated = sorted((kv for kv in events.items() if kv[1]["event_date"]), key=lambda kv: kv[1]["event_date"],
                       reverse=True)
        out = []
        for key, event in [*dated, *(kv for kv in events.items() if not kv[1]["event_date"])]:
            event["change"] = _change(event, seen.get(key) if previous is not None else None)
            if event["event_date"]:
                state["events"][key] = sorted(set(seen.get(key, [])) | set(event["source_keys"]))
            out.append(event)
        result["entities"][name] = {"events": out}
    return result


def _event_line(event: dict) -> list[str]:
    when = event["event_date"] or f"date unknown (retrieved {event['retrieved']})"
    lines = [f"- [{event['change']}] {event['kind']} · {when} — {event['title']}"]
    lines.append("  - Sources: " + ", ".join(f"[{s['outlet'] or s['url']}]({s['url']})" for s in event["sources"]))
    if event["promotion"]:
        lines.append("  - Possibly promotional: " + "; ".join(event["promotion"]))
    return lines


def render_markdown(result: dict) -> str:
    lines = ["# Watchlist brief", "",
             "Grouped by entity. Dates are when the event happened, not when it was retrieved; "
             "undated sources are never counted as new.", ""]
    for name, block in result["entities"].items():
        lines.append(f"## {name}")
        lines.extend(line for event in block["events"] for line in _event_line(event))
        if not block["events"]:
            lines.append("- Nothing found this time.")
        lines.append("")
    if result["unassigned"]:
        lines.append("## Not on the watchlist")
        lines.extend(f"- {f.get('entity') or 'unknown'}: {f.get('title', '')} ({f.get('url', '')})"
                     for f in result["unassigned"])
        lines.append("")
    return "\n".join(lines)


def sheet_rows(result: dict) -> list[list[str]]:
    rows = [SHEET_HEADER]
    for name, block in result["entities"].items():
        rows.extend([name, e["kind"], e["event_date"] or "", e["retrieved"], e["change"], e["title"],
                     " ".join(s["url"] for s in e["sources"]), "; ".join(e["promotion"])] for e in block["events"])
    return rows


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--watchlist", required=True, help="JSON: {entities: [{name, aliases, domains}]}")
    parser.add_argument("--findings", required=True, help="JSON list of sources gathered for this brief")
    parser.add_argument("--state", help="State file from the last brief; read if present, then updated")
    parser.add_argument("--sheet-rows", help="Also write header + rows JSON for a Sheets append")
    parser.add_argument("--json", action="store_true", help="Print the grouped result as JSON")
    args = parser.parse_args(argv)
    watchlist = json.loads(Path(args.watchlist).read_text(encoding="utf-8"))
    findings = json.loads(Path(args.findings).read_text(encoding="utf-8"))
    state_path = Path(args.state) if args.state else None
    previous = json.loads(state_path.read_text(encoding="utf-8")) if state_path and state_path.exists() else None
    result = build(watchlist, findings, previous)
    if state_path:
        state_path.write_text(json.dumps(result["state"], indent=2), encoding="utf-8")
    if args.sheet_rows:
        Path(args.sheet_rows).write_text(json.dumps(sheet_rows(result)), encoding="utf-8")
    print(json.dumps(result, indent=2) if args.json else render_markdown(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
