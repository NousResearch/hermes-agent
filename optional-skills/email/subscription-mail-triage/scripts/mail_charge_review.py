#!/usr/bin/env python3
"""Separate paid obligations from mail clutter, offline.

Joins user-approved mail metadata (sender, subject, date, link, List-Unsubscribe presence) with an
approved subscription export (for example a Ghost Subscriptions cancellation-pack CSV) and prints two
independent review tables:

* Paid obligations: keep / review-cancellation, decided only from the subscription export.
* Mail streams: keep / mute / unsubscribe / review, decided per sender AND per kind, so a merchant's
  receipts and its promotions are separate streams.

A mail decision never changes a charge. The helper reads local files only: it opens no links, sends no
mail, cancels nothing and imports no networking module. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

RECEIPT_WORDS = re.compile(
    r"\b(receipt|invoice|payment|paid|charged|renewal|renews|billing|order confirmation|your order|subscription confirmed)\b",
    re.IGNORECASE,
)
PROMO_WORDS = re.compile(
    r"\b(newsletter|digest|% off|sale|deal|offer|discount|new arrivals|don't miss|last chance|weekly|webinar)\b",
    re.IGNORECASE,
)
REVIEW_FLAGS = {"price_increase", "duplicate", "overlap", "unused", "trial_ending"}
STREAM_ORDER = {"receipts": 0, "promotions": 1, "unknown": 2}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_DOMAIN = re.compile(rf"{_LABEL}(?:\.{_LABEL})+")
_ATOM = r"[a-zA-Z0-9!#$%&'*+/=?^_`{|}~-]+"


def sender_domain(address: str) -> str:
    # Only the common single-mailbox forms. Ambiguous exports require review.
    value = str(address or "").strip()
    named = re.fullmatch(r'(?:"(?:[^"\\\r\n]|\\[^\r\n])*"|[^"@,;<>:\r\n]*)[ \t]*<([^<>]+)>', value)
    local, _, domain = (named[1] if named else value).partition("@")
    if not re.fullmatch(rf"{_ATOM}(?:\.{_ATOM})*", local):
        return ""
    return domain.lower() if _DOMAIN.fullmatch(domain.lower()) else ""


def _message_id(row: dict) -> str:
    value = str(row["id"]) if row.get("id") is not None else ""
    return value if re.fullmatch(r"[A-Za-z0-9_-]+", value) else row["_source"]


def _status(sub: dict) -> str:
    return str(sub.get("status") or "").strip().lower() or "active"


def _truthy(value) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def load_rows(path: Path, *, position: int = 0) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        rows = data.get("rows", data) if isinstance(data, dict) else data
    elif path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = list(csv.DictReader(text.splitlines()))
    filename = path.name if re.fullmatch(r"[A-Za-z0-9_-]+[.](?:jsonl?|ndjson|csv)", path.name, re.IGNORECASE) else "export"
    if position:
        filename = f"mail-{position}-{filename}"
    for n, row in enumerate(rows, start=1):
        row["_source"] = f"{filename}#{n}"
    return rows


class MerchantIndex:
    """Map sender domains to merchants from the subscription export plus approved aliases."""

    def __init__(self, subscriptions: list[dict], aliases: dict[str, str]):
        self.by_domain: dict[str, str] = {}
        self.names: dict[str, str] = {}
        self.canonical = {}
        for sub in subscriptions:
            merchant = self.canonical.setdefault(sub["merchant"].strip().casefold(), sub["merchant"].strip())
            self.names[_norm(merchant)] = merchant
            for dom in re.split(r"[;,\s]+", sub.get("domains") or ""):
                if _DOMAIN.fullmatch(dom.lower()):
                    self.by_domain[dom.lower()] = merchant
        for dom, merchant in aliases.items():
            merchant = self.canonical.setdefault(merchant.strip().casefold(), merchant.strip())
            if _DOMAIN.fullmatch(dom.strip().lower()):
                self.by_domain[dom.strip().lower()] = merchant
            self.names.setdefault(_norm(merchant), merchant)

    def match(self, sender: str) -> str | None:
        # Exact approved domains only: a name match would let a lookalike domain inherit trust.
        return self.by_domain.get(sender_domain(sender))

    def claimed(self, display_name: str) -> str | None:
        key = _norm(display_name)
        return next((name for n, name in self.names.items() if n and n in key), None)


def classify(message: dict) -> str:
    kind = (message.get("kind") or "").strip().lower()
    if kind in {"receipt", "receipts", "transactional"}:
        return "receipts"
    if kind in {"promotion", "promotions", "newsletter", "marketing"}:
        return "promotions"
    subject = message.get("subject") or ""
    if RECEIPT_WORDS.search(subject):
        return "receipts"
    if _truthy(message.get("list_unsubscribe")) or PROMO_WORDS.search(subject):
        return "promotions"
    return "receipts" if not _truthy(message.get("bulk")) else "promotions"


def _charge_decision(sub: dict) -> tuple[str, str]:
    flags = sorted(f for f in re.split(r"[;,\s]+", (sub.get("flags") or "").lower()) if f in REVIEW_FLAGS)
    status = _status(sub)
    if status != "active":
        return "keep", f"export says {status}; nothing to decide"
    if flags:
        return "review-cancellation", "export flags: " + ", ".join(flags) + " (draft only, user decides)"
    return "keep", "active, no review flag in the export"


def build_review(messages: list[dict], subscriptions: list[dict], aliases: dict[str, str] | None = None,
                 decisions: dict[tuple[str, str], str] | None = None) -> dict:
    index = MerchantIndex(subscriptions, aliases or {})
    subscriptions = [dict(sub, merchant=index.canonical[sub["merchant"].strip().casefold()]) for sub in subscriptions]
    paid = {sub["merchant"] for sub in subscriptions if _status(sub) == "active"}
    streams: dict[tuple[str, str], dict] = {}
    for msg in messages:
        sender = msg.get("from") or ""
        merchant = index.match(sender)
        stream = classify(msg) if merchant else "unknown"
        label = merchant or sender_domain(sender) or "(no sender)"
        entry = streams.setdefault((label, stream), {
            "sender": label, "stream": stream, "merchant": merchant, "messages": [], "links_not_opened": 0,
            "has_unsubscribe": False, "warnings": [],
        })
        entry["messages"].append({"id": _message_id(msg), "date": msg.get("date", ""),
                                  "subject": msg.get("subject", "") if merchant else "",
                                  "link": msg.get("link", "") if merchant else "",
                                  "source": msg["_source"]})
        entry["links_not_opened"] += int(msg.get("link_count") or 0)
        entry["has_unsubscribe"] |= _truthy(msg.get("list_unsubscribe"))
        claimed = index.claimed(msg.get("display_name") or "")
        if not merchant and claimed:
            entry["warnings"].append(f"display name claims {claimed} but the domain is not theirs")

    unmatched = set(decisions or {}) - {(label.casefold(), stream) for label, stream in streams}
    if unmatched:
        raise SystemExit("unmatched --decide: " + ", ".join(f"{k}:{v}" for k, v in sorted(unmatched)))
    mail = []
    for (label, stream), entry in sorted(streams.items(), key=lambda kv: (kv[0][0].casefold(), STREAM_ORDER[kv[0][1]])):
        if stream == "receipts":
            rec, why = "keep", "receipts are the record of a paid obligation"
        elif stream == "unknown":
            rec, why = "review", "sender not in the approved export or alias list; links left unopened"
        elif label in paid:
            rec, why = "mute", "promotions from a merchant you pay; muting leaves receipts and the plan alone"
        else:
            rec, why = ("unsubscribe", "promotions from a known sender with no paid plan") if entry["has_unsubscribe"] \
                else ("mute", "known sender, no unsubscribe header")
        chosen = (decisions or {}).get((label.casefold(), stream))
        entry.update(recommendation=rec, why=why, decision=chosen)
        mail.append(entry)

    charges = []
    for sub in subscriptions:
        merchant = sub["merchant"].strip()
        rec, why = _charge_decision(sub)
        receipts = [m for e in mail if e["sender"] == merchant and e["stream"] == "receipts" for m in e["messages"]]
        charges.append({
            "merchant": merchant, "amount": sub.get("amount", ""), "currency": sub.get("currency", ""),
            "cadence": sub.get("cadence", ""), "next_charge": sub.get("next_charge", ""),
            "status": _status(sub), "recommendation": rec, "why": why,
            "source": sub["_source"], "receipts": [m["id"] for m in receipts],
            "mail_streams_muted": [e["stream"] for e in mail if e["sender"] == merchant and e["decision"] in {"mute", "unsubscribe"}],
        })

    rules = [{"sender": e["sender"], "stream": e["stream"], "action": e["decision"],
              "matches": [m["id"] for m in e["messages"]]}
             for e in mail if e["decision"] in {"mute", "unsubscribe"}]
    return {"charges": charges, "mail": mail, "mail_rules": rules}


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(review: dict) -> str:
    out = ["# Recurring charges and mail review", "",
           "Two separate decisions. Mail choices never cancel, pause or change a paid plan.", "",
           "## Paid obligations (from the approved subscription export)", "",
           "| Merchant | Amount | Cadence | Next charge | Status | Recommendation | Why | Sources |",
           "|---|---|---|---|---|---|---|---|"]
    for c in review["charges"]:
        sources = ", ".join([c["source"], *c["receipts"]])
        out.append("| " + " | ".join(_cell(v) for v in (
            c["merchant"], f"{c['amount']} {c['currency']}".strip(), c["cadence"], c["next_charge"], c["status"],
            c["recommendation"], c["why"], sources)) + " |")
        if c["mail_streams_muted"]:
            out.append(f"|  | | | | | | Mail {', '.join(c['mail_streams_muted'])} would be filtered; charge still {c['status']} | |")
    out += ["", "## Mail streams (per sender and kind)", "",
            "| Sender | Stream | Messages | Recommendation | Decision | Why | Sources |",
            "|---|---|---|---|---|---|---|"]
    for e in review["mail"]:
        why = e["why"] + "".join(f"; WARNING: {w}" for w in dict.fromkeys(e["warnings"]))
        if e["stream"] == "unknown" and e["links_not_opened"]:
            why += f"; {e['links_not_opened']} link(s) not opened"
        sources = ", ".join(m["link"] or m["id"] for m in e["messages"]) if e["stream"] != "unknown" \
            else ", ".join(m["id"] for m in e["messages"])
        out.append("| " + " | ".join(_cell(v) for v in (
            e["sender"], e["stream"], len(e["messages"]), e["recommendation"], e["decision"] or "-", why, sources)) + " |")
    if review["mail_rules"]:
        out += ["", "## Mail filter preview (not applied)", ""]
        for r in review["mail_rules"]:
            out.append(f"- {r['action']} {r['sender']} {r['stream']}: matches {', '.join(r['matches'])} only")
    out += ["", "Nothing was opened, sent, unsubscribed or cancelled. Unsubscribe and cancellation are user actions."]
    return "\n".join(out) + "\n"


def parse_decision(text: str) -> tuple[tuple[str, str], str]:
    target, _, action = text.partition("=")
    sender, _, stream = target.partition(":")
    action = action.strip().lower()
    if action not in {"keep", "mute", "unsubscribe"} or not stream:
        raise SystemExit(f"bad --decide {text!r}: use SENDER:STREAM=keep|mute|unsubscribe")
    if action != "keep" and stream.strip().lower() != "promotions":
        raise SystemExit("Only promotions can be muted or unsubscribed from in this preview.")
    return (sender.strip().casefold(), stream.strip().lower()), action


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mail", type=Path, action="append", required=True, help="approved mail metadata export")
    ap.add_argument("--subscriptions", type=Path, required=True, help="approved subscription export")
    ap.add_argument("--aliases", type=Path, help="JSON {sender domain: merchant} the user approved")
    ap.add_argument("--decide", action="append", default=[], help="SENDER:STREAM=keep|mute|unsubscribe")
    ap.add_argument("--format", choices=["markdown", "json"], default="markdown")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    messages = [row for i, path in enumerate(args.mail, 1)
                for row in load_rows(path, position=i if len(args.mail) > 1 else 0)]
    aliases = json.loads(args.aliases.read_text(encoding="utf-8")) if args.aliases else {}
    decisions = dict(parse_decision(d) for d in args.decide)
    review = build_review(messages, load_rows(args.subscriptions), aliases, decisions)
    text = json.dumps(review, indent=2) + "\n" if args.format == "json" else render_markdown(review)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
