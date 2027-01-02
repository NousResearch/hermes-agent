#!/usr/bin/env python3
"""Turn selected travel offers into a dated itinerary with honest booking status.

Reads one itinerary JSON file, prints a report and optionally writes a calendar
(.ics) file. It never books, pays, holds or submits anything.

  itinerary.py ITINERARY [--now ISO8601] [--format md|json] [--ics OUT.ics] [--confirmed-only]

Item fields: id, kind, title, status (quoted | held | confirmed), start, start_tz,
end, end_tz (local wall times + IANA zones), price {amount, fees, currency},
quote_expires / hold_expires / refund_deadline (ISO 8601 with offset),
verify_url, receipt {reference, source}.

Status rules: "confirmed" counts only with affirmative receipt evidence: a
reference shaped like a confirmation code (one token such as "ZX81Q", or any
reference with a digit) and a source saying where it came from. Blank,
placeholder ("n/a", "pending") or negative ("not received", "awaiting email")
evidence is reported as "unverified". An expired quote or lapsed hold leaves the totals and
the calendar until refreshed. Only receipt-backed items become STATUS:CONFIRMED
calendar events; the rest are TENTATIVE and say so in their title.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

STATUSES = {"quoted", "held", "confirmed"}
# Payment and identity details have no place in a planning file.
FORBIDDEN_KEY = re.compile(
    r"^(card|card_?number|pan|cvv|cvc|security_code|expiry|passport|passport_?number|ssn|"
    r"national_id|date_of_birth|dob|iban|account_number|password)$",
    re.IGNORECASE,
)
# Receipt evidence that names nothing (whole value) or says no booking exists (any word).
PLACEHOLDER_EVIDENCE = {"n a", "na", "none", "null", "nil", "unknown", "tbd", "tba", "tbc", "todo", "x"}
NEGATIVE_EVIDENCE_WORDS = {
    "not", "no", "never", "pending", "awaiting", "waiting", "missing", "unconfirmed", "unpaid",
    "requested", "cancelled", "canceled", "declined", "failed", "refunded", "void", "voided", "invalid",
}
TITLE_PREFIX = {
    "unverified": "[NOT CONFIRMED - no receipt] ",
    "quoted": "[QUOTED - not booked] ",
    "held": "[HELD - not paid] ",
}


class ItineraryError(ValueError):
    """An itinerary the report cannot be computed from."""


def _forbidden_keys(node, path: str = "") -> list[str]:
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}" if path else key
            if FORBIDDEN_KEY.match(str(key)):
                found.append(here)
            found += _forbidden_keys(value, here)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            found += _forbidden_keys(value, f"{path}[{i}]")
    return found


def _instant(value: str, field: str) -> datetime:
    try:
        moment = datetime.fromisoformat(value)
    except (AttributeError, ValueError) as exc:
        raise ItineraryError(f"{field}: not an ISO 8601 time: {value!r}") from exc
    if moment.tzinfo is None:
        raise ItineraryError(f"{field}: needs a UTC offset, got {value!r}")
    return moment


def _local(item: dict, which: str) -> datetime:
    tz_name = item.get(f"{which}_tz")
    try:
        zone = ZoneInfo(str(tz_name or ""))
    except (ZoneInfoNotFoundError, TypeError, ValueError) as exc:
        raise ItineraryError(f"{item['id']}: {which}_tz must be an IANA zone, got {tz_name!r}") from exc
    try:
        naive = datetime.fromisoformat(item[which])
    except (KeyError, ValueError) as exc:
        raise ItineraryError(f"{item['id']}: {which} must be a local ISO date-time") from exc
    return naive.replace(tzinfo=zone)


def _states_evidence(text) -> bool:
    words = re.findall(r"\w+", text.casefold()) if isinstance(text, str) else []
    return (bool(words) and " ".join(words) not in PLACEHOLDER_EVIDENCE
            and not NEGATIVE_EVIDENCE_WORDS.intersection(words))


def _receipt_reference(item: dict) -> str | None:
    """The confirmation code, when the receipt affirmatively proves a booking.

    Proof is a code-shaped reference (one token, or one carrying a digit) plus a
    source naming where it came from; blank, placeholder or negative wording in
    either field is no evidence.
    """
    receipt = item.get("receipt")
    if not isinstance(receipt, dict):
        return None
    reference = receipt.get("reference")
    if not (_states_evidence(reference) and _states_evidence(receipt.get("source"))):
        return None
    reference = reference.strip()
    if len(reference.split()) > 1 and not re.search(r"\d", reference):
        return None
    return reference


def _effective_status(item: dict, now: datetime) -> tuple[str, list[str]]:
    status = item.get("status")
    if status not in STATUSES:
        raise ItineraryError(f"{item['id']}: status must be one of {sorted(STATUSES)}")
    notes = []
    if status == "confirmed":
        if _receipt_reference(item) is None:
            return "unverified", ["marked confirmed without receipt evidence (a confirmation code and its source): treat as unbooked until one is shown"]
        return "confirmed", notes
    if status == "quoted" and item.get("quote_expires"):
        if _instant(item["quote_expires"], f"{item['id']}.quote_expires") <= now:
            return "quote-expired", ["quote expired: refresh the price before relying on it"]
    if status == "held" and item.get("hold_expires"):
        if _instant(item["hold_expires"], f"{item['id']}.hold_expires") <= now:
            return "hold-lapsed", ["hold lapsed: the rate is no longer reserved"]
    return status, notes


def build(itinerary: dict, now: datetime) -> dict:
    bad = _forbidden_keys(itinerary)
    if bad:
        raise ItineraryError("remove payment or identity fields before planning: " + ", ".join(bad))
    rows, totals = [], {}
    for item in itinerary.get("items", []):
        if "id" not in item:
            raise ItineraryError("every item needs an id")
        start, end = _local(item, "start"), _local(item, "end")
        # Same-zone aware datetimes compare by wall clock; elapsed time needs UTC.
        start_utc, end_utc = start.astimezone(UTC), end.astimezone(UTC)
        if end_utc <= start_utc:
            raise ItineraryError(f"{item['id']}: ends before it starts (check end_tz and the date)")
        status, notes = _effective_status(item, now)
        price = item.get("price") or {}
        currency = price.get("currency") or itinerary.get("currency") or "?"
        amount = price.get("amount")
        all_in = None if amount is None else round(float(amount) + float(price.get("fees") or 0), 2)
        bucket = totals.setdefault(currency, {"confirmed": 0, "held": 0, "unconfirmed": 0, "excluded_expired": 0})
        key = {"confirmed": "confirmed", "held": "held", "quote-expired": "excluded_expired",
               "hold-lapsed": "excluded_expired"}.get(status, "unconfirmed")
        if all_in is None:
            notes.append("no price recorded: totals omit this item")
        else:
            bucket[key] = round(bucket[key] + all_in, 2)
        if item.get("refund_deadline"):
            deadline = _instant(item["refund_deadline"], f"{item['id']}.refund_deadline")
            if deadline <= now:
                notes.append("refund deadline passed: no longer refundable")
        rows.append({
            "id": item["id"], "kind": item.get("kind", ""), "title": item.get("title", ""),
            "status": item["status"], "effective_status": status,
            "start_local": start.strftime("%a %d %b %Y %H:%M %Z"),
            "end_local": end.strftime("%a %d %b %Y %H:%M %Z"),
            "start_utc": start_utc.isoformat(),
            "end_utc": end_utc.isoformat(),
            "day_offset": (end.date() - start.date()).days,
            "duration_minutes": int((end_utc - start_utc).total_seconds() // 60),
            "all_in": all_in, "currency": currency,
            "refund_deadline": item.get("refund_deadline"),
            "verify_url": item.get("verify_url"),
            "receipt": _receipt_reference(item),
            "notes": notes,
        })
    rows.sort(key=lambda r: r["start_utc"])
    return {"checked_at": now.isoformat(), "items": rows, "totals": totals}


def render_markdown(report: dict) -> str:
    lines = [f"# Itinerary (checked {report['checked_at']})", ""]
    for r in report["items"]:
        offset = f" (+{r['day_offset']} day)" if r["day_offset"] == 1 else (
            f" (+{r['day_offset']} days)" if r["day_offset"] > 1 else "")
        price = "price unknown" if r["all_in"] is None else f"{r['all_in']:.2f} {r['currency']} all-in"
        lines.append(f"- [{r['effective_status'].upper()}] {r['title']} ({r['kind']})")
        lines.append(f"  {r['start_local']} -> {r['end_local']}{offset}, {r['duration_minutes'] // 60}h{r['duration_minutes'] % 60:02d}m")
        lines.append(f"  {price}" + (f"; receipt {r['receipt']}" if r["receipt"] else ""))
        if r["refund_deadline"]:
            lines.append(f"  refund deadline: {r['refund_deadline']}")
        if r["verify_url"]:
            lines.append(f"  verify: {r['verify_url']}")
        lines += [f"  ! {n}" for n in r["notes"]]
    lines += ["", "Totals (fees included, no currency conversion):"]
    for cur, t in report["totals"].items():
        lines.append(f"- {cur}: confirmed {t['confirmed']:.2f}, held {t['held']:.2f}, "
                     f"quoted or unverified {t['unconfirmed']:.2f}; left out (expired) {t['excluded_expired']:.2f}")
    lines += ["", "Planning only: nothing was booked, held, paid or submitted."]
    return "\n".join(lines) + "\n"


def _ics_text(value: str) -> str:
    return value.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _ics_time(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def render_ics(report: dict, confirmed_only: bool) -> str:
    stamp = _ics_time(report["checked_at"])
    out = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Hermes Agent//shortlist-planner//EN"]
    for r in report["items"]:
        status = r["effective_status"]
        if status in {"quote-expired", "hold-lapsed"} or (confirmed_only and status != "confirmed"):
            continue
        desc = [f"Status: {status}"]
        if r["receipt"]:
            desc.append(f"Receipt: {r['receipt']}")
        if r["verify_url"]:
            desc.append(f"Verify: {r['verify_url']}")
        desc += r["notes"]
        out += [
            "BEGIN:VEVENT",
            f"UID:{r['id']}-{_ics_time(r['start_utc'])}@shortlist-planner.hermes",
            f"DTSTAMP:{stamp}",
            f"DTSTART:{_ics_time(r['start_utc'])}",
            f"DTEND:{_ics_time(r['end_utc'])}",
            f"SUMMARY:{_ics_text(TITLE_PREFIX.get(status, '') + r['title'])}",
            f"STATUS:{'CONFIRMED' if status == 'confirmed' else 'TENTATIVE'}",
            f"DESCRIPTION:{_ics_text(chr(10).join(desc))}",
            "END:VEVENT",
        ]
    out.append("END:VCALENDAR")
    return "\r\n".join(out) + "\r\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("itinerary", type=Path)
    parser.add_argument("--now", help="check time as ISO 8601 with offset (default: current time)")
    parser.add_argument("--format", choices=["md", "json"], default="md")
    parser.add_argument("--ics", type=Path, help="write a calendar file here")
    parser.add_argument("--confirmed-only", action="store_true", help="calendar gets receipt-backed items only")
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.itinerary.read_text(encoding="utf-8"))
        now = _instant(args.now, "--now") if args.now else datetime.now(UTC)
        report = build(data, now)
    except (OSError, json.JSONDecodeError, ItineraryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.ics:
        args.ics.write_text(render_ics(report, args.confirmed_only), encoding="utf-8", newline="")
    sys.stdout.write(json.dumps(report, indent=2) + "\n" if args.format == "json" else render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
