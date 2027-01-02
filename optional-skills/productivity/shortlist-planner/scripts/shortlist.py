#!/usr/bin/env python3
"""Check candidate listings or trips against a constraint worksheet.

Read-only: reads one worksheet JSON file and prints a report. It never writes
files, contacts sellers, submits offers, books anything or changes a price watch.

  shortlist.py evaluate WORKSHEET [--format md|json] [--relax CONSTRAINT_ID]
  shortlist.py inquiry WORKSHEET CANDIDATE_ID

Worksheet shape (see the skill's templates/ for full examples):

  {"goal": "...",
   "origin": {"label": "...", "lat": 0.0, "lon": 0.0},          # optional
   "constraints": [{"id", "attribute", "op", "value", "kind": "required"|"flexible", "unit"?}],
   "preferences": [{"attribute", "op", "value", "weight"?}],    # optional, ranking only
   "candidates": [{"id", "title", "seller"?, "price"?, "lat"?, "lon"?, "posted_at"?,
                   "url"?, "fingerprint"?, "attributes": {...}, "evidence": {...}}]}

"required" constraints are non-negotiable. "flexible" constraints must hold for an
exact match but an alternative may miss exactly one of them, with the gap quoted.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

UNKNOWN_VALUES = {None, "", "unknown", "?", "n/a", "unverified"}
OPS = {
    "<=": lambda v, lim: v <= lim,
    ">=": lambda v, lim: v >= lim,
    "<": lambda v, lim: v < lim,
    ">": lambda v, lim: v > lim,
    "==": lambda v, lim: v == lim,
    "!=": lambda v, lim: v != lim,
    "in": lambda v, lim: v in lim,
    "not in": lambda v, lim: v not in lim,
}
NUMERIC_OPS = {"<=", ">=", "<", ">"}
DERIVED_DISTANCE = "distance_km"


class WorksheetError(ValueError):
    """A worksheet the report cannot be computed from."""


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _value(candidate: dict, attribute: str, origin: dict | None):
    """Return (value, note). A missing or 'unknown' value is (None, ...)."""
    attrs = candidate.get("attributes") or {}
    if attribute in attrs:
        raw = attrs[attribute]
    elif attribute in candidate and attribute not in {"attributes", "evidence"}:
        raw = candidate[attribute]
    elif attribute == DERIVED_DISTANCE and origin and "lat" in candidate and "lon" in candidate:
        # Unrounded: a limit is compared against the real distance, rounding is display only.
        return _haversine_km(origin["lat"], origin["lon"], candidate["lat"], candidate["lon"]), "straight-line"
    else:
        raw = None
    if isinstance(raw, str) and raw.strip().lower() in UNKNOWN_VALUES:
        raw = None
    return raw, ""


def _fmt(value, unit: str | None) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, list):
        value = " or ".join(str(v) for v in value)
    return f"{value} {unit}".strip() if unit else str(value)


def _comparable(value, op: str) -> bool:
    """A missing value, or text against a numeric limit, cannot be compared."""
    if value is None:
        return False
    return op not in NUMERIC_OPS or (isinstance(value, (int, float)) and not isinstance(value, bool))


def _check(candidate: dict, constraint: dict, origin: dict | None) -> dict:
    op = constraint["op"]
    value, note = _value(candidate, constraint["attribute"], origin)
    unit = constraint.get("unit") or ("km" if constraint["attribute"] == DERIVED_DISTANCE else None)
    if value is None:
        return {"result": "unknown", "value": None, "reason": f"{constraint['id']}: {constraint['attribute']} unknown"}
    if not _comparable(value, op):
        return {"result": "unknown", "value": value,
                "reason": f"{constraint['id']}: {constraint['attribute']} is not a number ({value!r})"}
    ok = OPS[op](value, constraint["value"])
    display = value
    if isinstance(value, float):
        # One decimal reads well; keep more where one decimal would print the limit itself.
        display = round(value, 1) if round(value, 1) != constraint["value"] else round(value, 3)
    shown = _fmt(display, unit) + (f" ({note})" if note else "")
    if ok:
        return {"result": "pass", "value": value, "reason": ""}
    reason = f"{constraint['id']}: {shown}, limit {op} {_fmt(constraint['value'], unit)}"
    gap = ""
    if op in NUMERIC_OPS:
        gap = f"{_fmt(round(abs(value - constraint['value']), 2), unit)} {'over' if op in {'<=', '<'} else 'under'} the limit"
    return {"result": "fail", "value": value, "reason": reason, "gap": gap}


def _norm_text(text) -> str:
    # Letters and digits of any script count; punctuation, case and spacing do not.
    return re.sub(r"[\W_]+", " ", str(text or "").casefold()).strip()


def _duplicate_key(candidate: dict) -> tuple[str, ...]:
    """Identity keys; a key whose text normalises to nothing identifies nothing."""
    keys = []
    # A serial or hash is opaque: its punctuation can be what tells two items apart
    # (AB/12 vs AB+12), so only case and surrounding space are ignored.
    fingerprint = " ".join(str(candidate.get("fingerprint") or "").split()).casefold()
    if re.search(r"\w", fingerprint):
        keys.append("fp:" + fingerprint)
    seller, title = _norm_text(candidate.get("seller")), _norm_text(candidate.get("title"))
    if seller and title:
        keys.append("st:" + seller + "|" + title)
    description = _norm_text(candidate.get("description"))
    if description:
        keys.append("d:" + description)
    return tuple(keys)


def _posted_order(candidate: dict) -> tuple:
    """Sort key: parseable times by their UTC instant, then the rest in file order."""
    try:
        moment = datetime.fromisoformat(str(candidate.get("posted_at")))
    except ValueError:
        return (1, 0.0)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return (0, moment.timestamp())


def _find_duplicates(candidates: list[dict]) -> dict[str, str]:
    """Map a repost's id to the id of the earliest listing it repeats.

    Every key a repost carries is linked to its original, so a later post that
    shares only the repost's seller and title still resolves to that original.
    """
    ordered = sorted(enumerate(candidates), key=lambda p: (_posted_order(p[1]), p[0]))
    seen: dict[str, str] = {}
    dupes: dict[str, str] = {}
    for _, cand in ordered:
        keys = _duplicate_key(cand)
        original = next((seen[k] for k in keys if k in seen), None)
        if original:
            dupes[cand["id"]] = original
        for k in keys:
            seen.setdefault(k, original or cand["id"])
    return dupes


def _preference_score(candidate: dict, preferences: list[dict], origin: dict | None) -> float:
    score = 0.0
    for pref in preferences:
        value, _ = _value(candidate, pref["attribute"], origin)
        if _comparable(value, pref["op"]) and OPS[pref["op"]](value, pref["value"]):
            score += float(pref.get("weight", 1))
    return score


def _classify(checks: dict[str, dict], kinds: dict[str, str]) -> tuple[str, str | None]:
    """An unchecked constraint keeps a row in needs-info, even one that also misses a
    flexible limit: an alternative only ever relaxes one limit with everything else verified."""
    failed = [cid for cid, c in checks.items() if c["result"] == "fail"]
    unknown = [cid for cid, c in checks.items() if c["result"] == "unknown"]
    if not failed:
        return ("needs-info" if unknown else "exact"), None
    if len(failed) == 1 and kinds[failed[0]] == "flexible":
        return ("needs-info" if unknown else "alternative"), failed[0]
    return "excluded", None


def load_worksheet(path: Path) -> dict:
    try:
        sheet = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorksheetError(f"cannot read worksheet {path}: {exc}") from exc
    ids = [c.get("id") for c in sheet.get("constraints", [])]
    if len(set(ids)) != len(ids) or None in ids:
        raise WorksheetError("every constraint needs a unique id")
    for c in sheet.get("constraints", []) + sheet.get("preferences", []):
        if c.get("op") not in OPS:
            raise WorksheetError(f"unsupported op {c.get('op')!r}; use one of {sorted(OPS)}")
    for c in sheet.get("constraints", []):
        if c.get("kind") not in {"required", "flexible"}:
            raise WorksheetError(f"constraint {c['id']}: kind must be 'required' or 'flexible'")
    cand_ids = [c.get("id") for c in sheet.get("candidates", [])]
    if len(set(cand_ids)) != len(cand_ids) or None in cand_ids:
        raise WorksheetError("every candidate needs a unique id")
    return sheet


def evaluate(sheet: dict, relax: str | None = None) -> dict:
    constraints = sheet.get("constraints", [])
    kinds = {c["id"]: c["kind"] for c in constraints}
    if relax is not None and kinds.get(relax) != "flexible":
        raise WorksheetError(f"--relax {relax}: only a flexible constraint can be relaxed")
    origin = sheet.get("origin")
    dupes = _find_duplicates(sheet.get("candidates", []))
    rows = []
    for cand in sheet.get("candidates", []):
        checks = {c["id"]: _check(cand, c, origin) for c in constraints}
        row = {"id": cand["id"], "title": cand.get("title", ""), "url": cand.get("url"),
               "checks": {cid: c["result"] for cid, c in checks.items()},
               "score": _preference_score(cand, sheet.get("preferences", []), origin)}
        if cand["id"] in dupes:
            original = next(c for c in sheet["candidates"] if c["id"] == dupes[cand["id"]])
            row.update(status="duplicate", duplicate_of=original["id"],
                       reasons=[f"repost of {original['id']} ({original.get('title', '')})"])
        else:
            status, relaxed = _classify(checks, kinds)
            if relaxed and relax is not None and relaxed != relax:
                status = "excluded"
            row["status"] = status
            row["reasons"] = [c["reason"] for c in checks.values() if c["result"] == "fail"]
            row["unknown"] = [c["reason"] for c in checks.values() if c["result"] == "unknown"]
            if relaxed and status != "excluded":
                row["relaxes"] = relaxed
                row["gap"] = checks[relaxed].get("gap") or checks[relaxed]["reason"]
        rows.append(row)

    def rank(row: dict):
        return (-row["score"], row["id"])

    exact = sorted((r for r in rows if r["status"] == "exact"), key=rank)
    alternatives: dict[str, list] = {}
    for cid, kind in kinds.items():
        if kind == "flexible" and (relax is None or cid == relax):
            alternatives[cid] = sorted(
                (r for r in rows if r["status"] == "alternative" and r.get("relaxes") == cid), key=rank)
    return {
        "goal": sheet.get("goal", ""),
        "constraints": constraints,
        "distance_assumption": (
            f"straight-line distance from {origin.get('label', 'the origin')}; travel distance is longer"
            if origin else None
        ),
        "exact": [r["id"] for r in exact],
        "needs_info": [r["id"] for r in sorted((r for r in rows if r["status"] == "needs-info"), key=rank)],
        "alternatives": {cid: [{"id": r["id"], "gap": r["gap"]} for r in lst] for cid, lst in alternatives.items()},
        "candidates": rows,
    }


def render_markdown(report: dict) -> str:
    by_id = {r["id"]: r for r in report["candidates"]}
    lines = [f"# Shortlist: {report['goal']}", "", "Constraints (as given, unchanged):"]
    for c in report["constraints"]:
        lines.append(f"- {c['id']} [{c['kind']}]: {c['attribute']} {c['op']} {_fmt(c['value'], c.get('unit'))}")
    if report["distance_assumption"]:
        lines.append(f"- distance: {report['distance_assumption']}")
    lines += ["", f"## Exact matches ({len(report['exact'])})"]
    lines += [f"- {cid}: {by_id[cid]['title']}" for cid in report["exact"]] or ["- none"]
    lines += ["", f"## Needs information ({len(report['needs_info'])})"]
    for cid in report["needs_info"]:
        row = by_id[cid]
        also = f"; also misses {row['relaxes']}: {row['gap']}" if row.get("relaxes") else ""
        lines.append(f"- {cid}: {row['title']} (still unknown: {'; '.join(row['unknown'])}{also})")
    if not report["needs_info"]:
        lines.append("- none")
    for cid, alts in report["alternatives"].items():
        lines += ["", f"## Alternatives relaxing only '{cid}' ({len(alts)})"]
        lines += [f"- {a['id']}: {by_id[a['id']]['title']} ({a['gap']})" for a in alts] or ["- none"]
    excluded = [r for r in report["candidates"] if r["status"] in {"excluded", "duplicate"}]
    lines += ["", f"## Excluded ({len(excluded)})"]
    for r in excluded:
        lines.append(f"- {r['id']}: {r['title']} ({'; '.join(r['reasons'])})")
    if not excluded:
        lines.append("- none")
    lines += ["", "Read-only report: nothing was contacted, offered, booked or watched."]
    return "\n".join(lines) + "\n"


def draft_inquiry(sheet: dict, candidate_id: str) -> str:
    report = evaluate(sheet)
    row = next((r for r in report["candidates"] if r["id"] == candidate_id), None)
    if row is None:
        raise WorksheetError(f"no candidate with id {candidate_id!r}")
    cand = next(c for c in sheet["candidates"] if c["id"] == candidate_id)
    origin = sheet.get("origin")
    evidence = cand.get("evidence") or {}
    questions = []
    for c in sheet.get("constraints", []):
        value, _ = _value(cand, c["attribute"], origin)
        label = c["attribute"].replace("_", " ")
        if not _comparable(value, c["op"]):
            questions.append(f"Could you tell me the {label}? How was it checked?")
        elif c["attribute"] not in evidence and c["attribute"] not in {"price", DERIVED_DISTANCE}:
            questions.append(f"The listing says {label} is {_fmt(value, c.get('unit'))}. Do you have a photo or record that shows it?")
    for p in sheet.get("preferences", []):
        if not _comparable(_value(cand, p["attribute"], origin)[0], p["op"]):
            questions.append(f"What is the {p['attribute'].replace('_', ' ')}?")
    questions.append("Is it still available, and is the listed price the full price?")
    lines = [f"Draft inquiry for {candidate_id}: {cand.get('title', '')}"]
    if cand.get("url"):
        lines.append(f"Listing: {cand['url']}")
    if row["status"] in {"excluded", "duplicate"}:
        lines.append(f"Warning: this candidate is {row['status']} ({'; '.join(row['reasons'])}).")
    lines += ["", "Hi, I'm interested in this listing and have a few questions before deciding:"]
    lines += [f"{i}. {q}" for i, q in enumerate(questions, 1)]
    lines += ["", "Thanks!", "",
              "-- Draft only, not sent. It asks questions and makes no offer, reservation or commitment."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("worksheet", type=Path)
    ev.add_argument("--format", choices=["md", "json"], default="md")
    ev.add_argument("--relax", help="show alternatives for this one flexible constraint only")
    inq = sub.add_parser("inquiry")
    inq.add_argument("worksheet", type=Path)
    inq.add_argument("candidate")
    args = parser.parse_args(argv)
    try:
        sheet = load_worksheet(args.worksheet)
        if args.cmd == "inquiry":
            sys.stdout.write(draft_inquiry(sheet, args.candidate))
            return 0
        report = evaluate(sheet, args.relax)
    except WorksheetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(report, indent=2) + "\n" if args.format == "json" else render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
