#!/usr/bin/env python3
"""Build a dated, internal renewal review note from exported account records.

Reads one JSON worksheet (account ID, sources, accounts, agreements, usage, issues,
conversations), keeps only the target account's records inside the lookback window, and
prints a Markdown review note (or JSON with --json). It flags account mergers and conflicting
renewal dates instead of resolving them, lists missing exports as coverage gaps, and never
drafts customer-facing copy. Stdlib only; no network; writes only the --out file.

Usage:
  renewal_brief.py build worksheet.json [--as-of YYYY-MM-DD] [--out note.md] [--json]
  renewal_brief.py template
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

LIVE_AGREEMENT = {"current", "active", "signed"}
CLOSED_ISSUE = {"closed", "resolved", "done", "cancelled", "canceled"}
SECTIONS = ("agreements", "usage", "issues", "conversations")
# The one field that dates each section's rows, for both the window filter and ordering. An edit
# stamp such as ``updated`` never stands in: a usage row corrected later still belongs to its period.
DATE_FIELD = {"usage": "period", "issues": "opened", "conversations": "date"}
TEMPLATE = {
    "account_id": "ACME-1",
    "owner": "Renewal owner",
    "as_of": "2027-02-01",
    "lookback_days": 90,
    "sources": [
        {"id": "crm", "label": "CRM company and deal export"},
        {"id": "tickets", "label": "Support ticket export"},
        {"id": "usage", "label": "Usage export (monthly)"},
        {"id": "notes", "label": "Meeting notes"},
    ],
    "accounts": [{"account_id": "ACME-1", "name": "Acme", "source": "crm"}],
    "agreements": [{"account_id": "ACME-1", "agreement_id": "MSA-7", "status": "current",
                    "renewal_date": "2027-03-31", "terms": {"seats": 50}, "source": "crm"}],
    "usage": [{"account_id": "ACME-1", "period": "2027-01", "metric": "active_seats",
               "value": 42, "source": "usage"}],
    "issues": [{"account_id": "ACME-1", "id": "T-1", "title": "SSO login loop",
                "status": "open", "opened": "2027-01-10", "source": "tickets"}],
    "conversations": [{"account_id": "ACME-1", "date": "2027-01-15",
                       "summary": "Asked about volume pricing", "source": "notes"}],
}


class WorksheetError(ValueError):
    """The worksheet cannot be read as a renewal worksheet."""


@dataclass(frozen=True)
class Window:
    start: date
    end: date

    def holds(self, value: date | None) -> bool:
        return value is not None and self.start <= value <= self.end


def _day(value) -> date | None:
    """Parse YYYY-MM-DD, or YYYY-MM as the last day of that month; anything else is None.

    Month-end makes a monthly usage row count when its month closes inside the window, and keeps
    a month still in progress at as_of out of the trend.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    try:
        if len(text) == 7:
            first = date.fromisoformat(text + "-01")
            return (first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        return date.fromisoformat(text)
    except ValueError:
        return None


def _records(sheet: dict, key: str) -> list[dict]:
    rows = sheet.get(key, [])
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise WorksheetError(f"'{key}' must be a list of objects")
    return rows


def _linked_ids(account_id: str, accounts: list[dict]) -> dict[str, str]:
    """Accounts tied to the target by a merger, mapped to a plain relation label."""
    linked: dict[str, str] = {}
    for row in accounts:
        rid = str(row.get("account_id"))
        if rid == account_id:
            for other in row.get("merged_from") or []:
                linked.setdefault(str(other), f"merged into {account_id}")
            if row.get("merged_into"):
                linked.setdefault(str(row["merged_into"]), f"{account_id} was merged into it")
        elif row.get("merged_into") == account_id:
            linked.setdefault(rid, f"merged into {account_id}")
        elif account_id in (row.get("merged_from") or []):
            linked.setdefault(rid, f"{account_id} was merged into it")
    return linked


def _in_scope(rows: list[dict], account_id: str, window: Window, field: str | None) -> tuple[list[dict], int]:
    kept, outside = [], 0
    for row in rows:
        if row.get("account_id") != account_id:
            continue
        if field and not window.holds(_day(row.get(field))):
            outside += 1
            continue
        kept.append(row)
    return kept, outside


def _usable_value(row: dict) -> bool:
    value = row.get("value")
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _usage_trends(rows: list[dict]) -> dict[str, dict]:
    by_metric: dict[str, list[dict]] = {}
    for row in sorted(rows, key=lambda r: _day(r.get("period")) or date.min):
        if _usable_value(row):
            by_metric.setdefault(str(row.get("metric", "value")), []).append(row)
    trends = {}
    for metric, series in by_metric.items():
        first, last = series[0]["value"], series[-1]["value"]
        direction = "flat" if len(series) < 2 or first == last else ("up" if last > first else "down")
        change = None if not first else round((last - first) * 100.0 / abs(first), 1)
        trends[metric] = {"values": [r["value"] for r in series],
                          "periods": [r.get("period") for r in series],
                          "direction": direction if len(series) > 1 else "single point",
                          "change_pct": change if len(series) > 1 else None,
                          "sources": sorted({str(r.get("source")) for r in series})}
    return trends


def _agreement_view(row: dict) -> dict:
    terms = row.get("terms")
    if not isinstance(terms, dict):
        terms = {}
    return {"agreement_id": row.get("agreement_id"), "status": row.get("status"),
            "renewal_date": row.get("renewal_date"), "source": row.get("source"),
            "terms": [{"name": k, "value": v, "state": "recorded, unconfirmed"} for k, v in terms.items()]}


def _label(row: dict) -> str:
    return f"{row.get('agreement_id')} ({row.get('account_id')})"


def _renewal_dates(agreements: list[dict]) -> tuple[dict[str, list[str]], list[str]]:
    """Live agreements grouped by renewal date, plus the live ones with no readable date."""
    dates: dict[str, list[str]] = {}
    undated: list[str] = []
    for row in agreements:
        if str(row.get("status", "")).lower() not in LIVE_AGREEMENT:
            continue
        if _day(row.get("renewal_date")):
            dates.setdefault(row["renewal_date"], []).append(_label(row))
        else:
            undated.append(_label(row))
    return dates, undated


def _coverage_gaps(rows: dict, ids: list[str], supplied: dict, scoped: dict, sources: set[str],
                   undated: list[str]) -> list[dict]:
    """Missing or unusable evidence for the target (ids[0]) and the linked accounts after it.

    Whether an export was supplied is judged on its in-window rows before closed issues or
    nonnumeric usage are dropped, so a fully resolved ticket export is not reported as missing.
    """
    account_id = ids[0]
    gaps = []
    for area, label in (("usage", "usage export"), ("issues", "issue/ticket export"),
                        ("conversations", "conversation or meeting notes")):
        if not supplied[area]:
            gaps.append({"area": area, "detail": f"no {label} rows for {account_id} in the window"})
    unusable = [r for r in supplied["usage"] if not _usable_value(r)]
    if unusable:
        rows_text = ", ".join(f"{r.get('metric', 'value')} {r.get('period')}={r.get('value')!r}" for r in unusable)
        gaps.append({"area": "usage", "detail": f"{len(unusable)} usage row(s) without a numeric value, "
                     f"left out of the trend: {rows_text}"})
    if not scoped["agreements"]:
        gaps.append({"area": "agreements", "detail": f"no current agreement rows for {account_id}"})
    for label in undated:
        gaps.append({"area": "renewal_date", "detail": f"{label} is current but has no readable renewal_date"})
    for key in ("accounts",) + SECTIONS:
        for row in rows[key]:
            if row.get("account_id") in ids and row.get("source") not in sources:
                gaps.append({"area": "sources", "detail": f"{key} row for {row.get('account_id')} cites "
                             f"unknown source {row.get('source')!r}"})
    return gaps


def _questions(ambiguities: list[dict], gaps: list[dict], usage: dict, issues: list[dict]) -> list[str]:
    asks = []
    kinds = {a["kind"] for a in ambiguities}
    areas = {g["area"] for g in gaps}
    if "renewal-date-conflict" in kinds:
        asks.append("Which renewal date governs, and does the merger consolidate or keep both agreements?")
    if "renewal_date" in areas:
        asks.append("What is the renewal date for each current agreement listed without one? Confirm it from the "
                    "signed agreement.")
    if "account-merger" in kinds:
        asks.append("Should the merged account's usage and issues count toward this renewal? (Kept separate here.)")
    if "usage" in areas:
        asks.append("Can a usage export with numeric values for the lookback window be pulled before the review?")
    if "sources" in areas:
        asks.append("Where did the rows citing an unknown source come from? Add that export to the sources list.")
    if any(t["direction"] == "down" for t in usage.values()):
        asks.append("What explains the usage decline, and is it seasonal, a team change, or a product problem?")
    if issues:
        asks.append(f"Which of the {len(issues)} unresolved issue(s) must be fixed or scheduled before renewal?")
    asks.append("Which recorded terms are still accurate? Confirm with the signed agreement before any offer.")
    return asks


def build(sheet: dict, as_of: str | None = None) -> dict:
    account_id = sheet.get("account_id")
    if not isinstance(account_id, str) or not account_id:
        raise WorksheetError("'account_id' is required")
    end = _day(as_of or sheet.get("as_of"))
    if end is None:
        raise WorksheetError("'as_of' (YYYY-MM-DD) is required")
    days = sheet.get("lookback_days", 90)
    if not isinstance(days, int) or isinstance(days, bool) or not 1 <= days <= 730:
        raise WorksheetError("'lookback_days' must be a whole number from 1 to 730")
    window = Window(end - timedelta(days=days), end)
    rows = {key: _records(sheet, key) for key in ("sources", "accounts") + SECTIONS}
    sources = {str(s.get("id")) for s in rows["sources"]}

    supplied, excluded = {}, {}
    for key in SECTIONS:
        supplied[key], excluded[key] = _in_scope(rows[key], account_id, window, DATE_FIELD.get(key))
    scoped = dict(supplied)
    scoped["agreements"] = [r for r in supplied["agreements"] if str(r.get("status", "")).lower() in LIVE_AGREEMENT]
    scoped["issues"] = [r for r in supplied["issues"] if str(r.get("status", "")).lower() not in CLOSED_ISSUE]

    linked = _linked_ids(account_id, rows["accounts"])
    linked_view = [{"account_id": lid, "relation": rel,
                    "issues": sum(r.get("account_id") == lid for r in rows["issues"]
                                  if str(r.get("status", "")).lower() not in CLOSED_ISSUE),
                    "usage_rows": sum(r.get("account_id") == lid for r in rows["usage"]),
                    "agreements": sum(r.get("account_id") == lid for r in rows["agreements"])}
                   for lid, rel in sorted(linked.items())]

    ambiguities = []
    if linked:
        ambiguities.append({"kind": "account-merger", "detail": "linked account(s) "
                            + ", ".join(f"{k} ({v})" for k, v in sorted(linked.items()))
                            + "; their records are listed separately, not combined"})
    dates, undated = _renewal_dates(scoped["agreements"]
                                    + [r for r in rows["agreements"] if r.get("account_id") in linked])
    if len(dates) > 1:
        ambiguities.append({"kind": "renewal-date-conflict", "detail": "; ".join(
            f"{d}: {', '.join(ids)}" for d, ids in sorted(dates.items()))})
    target_dates = sorted(_renewal_dates(scoped["agreements"])[0])
    settled = len(target_dates) == 1 and len(dates) <= 1 and not undated
    usage = _usage_trends(scoped["usage"])
    gaps = _coverage_gaps(rows, [account_id, *sorted(linked)], supplied, scoped, sources, undated)
    return {
        "account_id": account_id,
        "owner": sheet.get("owner"),
        "as_of": end.isoformat(),
        "window": {"start": window.start.isoformat(), "end": window.end.isoformat(), "days": days},
        "status": "needs-review" if ambiguities or gaps else "ready-for-review",
        "renewal_date": target_dates[0] if settled else None,
        "agreements": [_agreement_view(r) for r in scoped["agreements"]],
        "usage": usage,
        "issues": [{k: r.get(k) for k in ("id", "title", "status", "severity", "opened", "source")}
                   for r in scoped["issues"]],
        "conversations": [{k: r.get(k) for k in ("date", "summary", "source")} for r in scoped["conversations"]],
        "linked_accounts": linked_view,
        "ambiguities": ambiguities,
        "coverage_gaps": gaps,
        "excluded_outside_window": {k: v for k, v in excluded.items() if v},
        "questions": _questions(ambiguities, gaps, usage, scoped["issues"]),
        "sources": [{"id": s.get("id"), "label": s.get("label")} for s in rows["sources"]],
    }


def _usage_lines(brief: dict) -> list[str]:
    if not brief["usage"]:
        unusable = any(g["area"] == "usage" and "numeric" in g["detail"] for g in brief["coverage_gaps"])
        why = "no numeric usage values" if unusable else "no usage export rows"
        return [f"Usage trend: unknown ({why} for {brief['account_id']} in the window)."]
    lines = []
    for metric, t in brief["usage"].items():
        change = "" if t["change_pct"] is None else f", {t['change_pct']:+}%"
        series = ", ".join(f"{p}={v}" for p, v in zip(t["periods"], t["values"]))
        lines.append(f"- {metric}: {t['direction']}{change} ({series}) [{', '.join(t['sources'])}]")
    return lines


def _agreement_lines(brief: dict) -> list[str]:
    if not brief["agreements"]:
        return ["- none recorded for this account"]
    lines = []
    for a in brief["agreements"]:
        on_record = a["renewal_date"] or "MISSING"
        lines.append(f"- {a['agreement_id']} ({a['status']}), renewal date on record {on_record} [{a['source']}]")
        lines += [f"  - {t['name']}: {t['value']} ({t['state']})" for t in a["terms"]]
    return lines


def render(brief: dict) -> str:
    renewal = brief["renewal_date"] or "UNRESOLVED (see ambiguities and coverage gaps)"
    out = [f"# Renewal review note: {brief['account_id']} (as of {brief['as_of']})", "",
           "INTERNAL REVIEW NOTE. Not for the customer. Nothing here is an offer or a commitment.", "",
           f"Status: {brief['status']}  |  Owner: {brief['owner'] or 'unassigned'}  |  "
           f"Window: {brief['window']['start']} to {brief['window']['end']}  |  Renewal date: {renewal}", ""]
    if brief["ambiguities"]:
        out += ["## Ambiguities (resolve before relying on this note)", ""]
        out += [f"- {a['kind']}: {a['detail']}" for a in brief["ambiguities"]] + [""]
    out += ["## Current agreement (recorded terms, unconfirmed)", ""] + _agreement_lines(brief) + [""]
    out += ["## Usage trend", ""] + _usage_lines(brief) + [""]
    out += ["## Unresolved issues", ""]
    out += [f"- {i['id']} {i['title']} ({i['status']}, opened {i['opened']}) [{i['source']}]"
            for i in brief["issues"]] or ["- none in the window"]
    out += ["", "## Conversations", ""]
    out += [f"- {c['date']}: {c['summary']} [{c['source']}]" for c in brief["conversations"]] or ["- none in the window"]
    if brief["linked_accounts"]:
        out += ["", "## Linked accounts (not combined into the sections above)", ""]
        out += [f"- {la['account_id']} ({la['relation']}): {la['agreements']} agreement(s), {la['issues']} "
                f"unresolved issue(s), {la['usage_rows']} usage row(s)" for la in brief["linked_accounts"]]
    if brief["coverage_gaps"]:
        out += ["", "## Coverage gaps", ""] + [f"- {g['area']}: {g['detail']}" for g in brief["coverage_gaps"]]
    if brief["excluded_outside_window"]:
        out += ["", "Outside the window (left out): "
                + ", ".join(f"{k} {v}" for k, v in brief["excluded_outside_window"].items())]
    out += ["", "## Questions for the renewal owner", ""] + [f"- {q}" for q in brief["questions"]]
    out += ["", "## Sources", ""] + [f"- [{s['id']}] {s['label']}" for s in brief["sources"]]
    out += ["", "Customer-facing copy: none drafted. Write it separately once the questions above are answered."]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the review note from a worksheet")
    b.add_argument("worksheet", type=Path)
    b.add_argument("--as-of", help="override the worksheet's as_of date (YYYY-MM-DD)")
    b.add_argument("--out", type=Path, help="also write the note to this file")
    b.add_argument("--json", action="store_true", help="print the structured brief instead of Markdown")
    sub.add_parser("template", help="print an example worksheet")
    args = parser.parse_args(argv)
    if args.command == "template":
        print(json.dumps(TEMPLATE, indent=2))
        return 0
    try:
        sheet = json.loads(args.worksheet.read_text(encoding="utf-8"))
        if not isinstance(sheet, dict):
            raise WorksheetError("the worksheet must be a JSON object")
        brief = build(sheet, args.as_of)
    except (OSError, json.JSONDecodeError, WorksheetError) as exc:
        print(f"renewal_brief: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(brief, indent=2) if args.json else render(brief)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
