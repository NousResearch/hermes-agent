#!/usr/bin/env python3
"""Build a customer-feedback review matrix from approved ticket/call exports.

Inputs
  records  One or more exports (JSON list, JSON Lines, or CSV) normalised to the fields
           id, source, account_id, account_name, confidential, contact, date, url, text,
           forwarded_from (optional). See references/input-schema.md.
  clusters JSON written by the agent after reading the records:
           {"proposals": [{"id", "title", "route_hint", "members": [
               {"record", "excerpt", "stance": "supports"|"contradicts",
                "urgency": "blocker"|"high"|"normal"|"low", "why"}]}]}

What the script guarantees (the agent decides the clusters; the script keeps them honest):
  * every excerpt is an exact quote of its source record, or it is listed under "rejected";
  * forwarded and re-sent copies of one message count once (explicit forwarded_from chains and
    identical quoted bodies from the same or an unattributed account);
  * account counts are distinct accounts, never message counts;
  * contradicting customers stay in their own column and are never dropped;
  * --shareable replaces confidential accounts with "Confidential account N", removes their
    names and contacts from excerpts and drops their record links;
  * routing is a hint only: nothing is assigned, sent, or written anywhere but --out.

Usage
  python3 feedback_matrix.py --records tickets.csv --records calls.json \
      --clusters clusters.json [--shareable] [--format md|json] [--out matrix.md]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

URGENCY_RANK = {"blocker": 3, "high": 2, "normal": 1, "low": 0}
STANCES = ("supports", "contradicts")
_FORWARD_LINE = re.compile(
    r"^\s*(fwd?|fw|re)\s*:.*$|^\s*-+\s*(original|forwarded) message\s*-+\s*$|^\s*(from|sent|to|cc|subject|date)\s*:.*$",
    re.IGNORECASE,
)
_TRUE = {"1", "true", "yes", "y", "confidential"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_records(path: Path) -> list[dict]:
    """Read one export. CSV, JSON list, {"records": [...]} or JSON Lines."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".csv":
        # StringIO keeps newlines inside quoted cells; multi-line ticket bodies stay intact.
        return [dict(row) for row in csv.DictReader(io.StringIO(text, newline=""))]
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(text)
    if stripped.startswith("{") and "\n{" not in stripped:
        data = json.loads(text)
        return data.get("records", [data])
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _norm(value: object) -> str:
    return " ".join(str(value or "").split())


def _account_key(record: dict) -> str:
    return _norm(record.get("account_id")).lower() or _norm(record.get("account_name")).lower()


def _fingerprint(text: object) -> str:
    """Body of a message with forward headers, quote markers and whitespace removed."""
    lines = []
    for line in str(text or "").splitlines():
        line = line.lstrip("> \t")
        if not line or _FORWARD_LINE.match(line):
            continue
        lines.append(line)
    body = " ".join(" ".join(lines).lower().split())
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Deduplication: map every record id to the earliest copy of the same message
# ---------------------------------------------------------------------------


def _forward_root(rid: str, by_id: dict[str, dict]) -> str:
    seen = set()
    while rid not in seen:
        seen.add(rid)
        parent = _norm(by_id[rid].get("forwarded_from"))
        if not parent or parent not in by_id:
            return rid
        rid = parent
    return rid


def _sort_key(record: dict) -> tuple[str, str]:
    return (_norm(record.get("date")), _norm(record.get("id")))


def canonical_ids(by_id: dict[str, dict]) -> dict[str, str]:
    """record id -> id of the original message it copies (itself when original)."""
    roots = {rid: _forward_root(rid, by_id) for rid in by_id}
    groups: dict[str, list[str]] = {}
    for rid in sorted(by_id, key=lambda r: _sort_key(by_id[r])):
        groups.setdefault(_fingerprint(by_id[roots[rid]].get("text")), []).append(rid)
    for members in groups.values():
        # Same body from the same account, or from an unattributed forwarder, is one message.
        # Identical text from two different named accounts stays two voices.
        anchors: list[tuple[str, str]] = []
        for rid in members:
            account = _account_key(by_id[roots[rid]])
            match = next((root for acc, root in anchors if acc == account or not acc or not account), None)
            if match is None:
                anchors.append((account, roots[rid]))
            else:
                roots[rid] = match
    return roots


# ---------------------------------------------------------------------------
# Matrix
# ---------------------------------------------------------------------------


def _is_confidential(record: dict) -> bool:
    return _norm(record.get("confidential")).lower() in _TRUE


class _Aliases:
    """Stable "Confidential account N" labels in order of first appearance."""

    def __init__(self, records: list[dict]):
        self.labels: dict[str, str] = {}
        self.secrets: list[str] = []
        for record in records:
            if not _is_confidential(record):
                continue
            key = _account_key(record)
            if key and key not in self.labels:
                self.labels[key] = f"Confidential account {len(self.labels) + 1}"
            for field in ("account_name", "account_id", "contact"):
                value = _norm(record.get(field))
                if len(value) > 2:
                    self.secrets.append(value)
        self.secrets.sort(key=len, reverse=True)

    def scrub(self, text: str) -> str:
        for secret in self.secrets:
            text = re.sub(re.escape(secret), "[redacted]", text, flags=re.IGNORECASE)
        return text


def _evidence(record: dict, member: dict, shareable: bool, aliases: _Aliases) -> dict:
    confidential = _is_confidential(record)
    account = _norm(record.get("account_name")) or _account_key(record) or "unattributed"
    item = {
        "record": _norm(record.get("id")),
        "source": _norm(record.get("source")) or "record",
        "date": _norm(record.get("date")),
        "account": account,
        "url": _norm(record.get("url")),
        "excerpt": _norm(member.get("excerpt")),
        "urgency": _norm(member.get("urgency")).lower() or "normal",
        "why": _norm(member.get("why")),
        "collapsed": [],
    }
    if shareable and confidential:
        item["account"] = aliases.labels.get(_account_key(record), "Confidential account (unattributed)")
        item["url"] = ""
        item["excerpt"] = aliases.scrub(item["excerpt"])
        item["why"] = aliases.scrub(item["why"])
    return item


def _check_member(member: dict, by_id: dict[str, dict]) -> str | None:
    rid = _norm(member.get("record"))
    if rid not in by_id:
        return "record not in the approved exports"
    if _norm(member.get("stance")).lower() not in STANCES:
        return "stance must be supports or contradicts"
    excerpt = _norm(member.get("excerpt"))
    if not excerpt or excerpt not in _norm(by_id[rid].get("text")):
        return "excerpt not found in source record"
    return None


def _urgency_rationale(supporting: list[dict]) -> str:
    if not supporting:
        return "no supporting evidence"
    top = max(supporting, key=lambda e: URGENCY_RANK.get(e["urgency"], 1))["urgency"]
    cited = [e for e in supporting if e["urgency"] == top]
    accounts = len({e["account"] for e in cited})
    reasons = "; ".join(f"{e['record']}: {e['why']}" for e in cited if e["why"]) or "no reason given"
    return f"{top} from {accounts} account(s) ({reasons})"


def _proposal(spec: dict, by_id: dict, roots: dict, shareable: bool, aliases: _Aliases, rejected: list) -> dict:
    columns: dict[str, dict[str, dict]] = {stance: {} for stance in STANCES}
    for member in spec.get("members", []):
        reason = _check_member(member, by_id)
        if reason:
            rejected.append({"record": _norm(member.get("record")), "excerpt": _norm(member.get("excerpt")),
                             "reason": reason})
            continue
        rid = _norm(member["record"])
        column = columns[_norm(member["stance"]).lower()]
        root = roots[rid]
        if root in column:
            if rid != column[root]["record"]:
                column[root]["collapsed"].append(rid)
            continue
        column[root] = _evidence(by_id[rid], member, shareable, aliases)
    supporting, contradicting = list(columns["supports"].values()), list(columns["contradicts"].values())
    return {
        "id": _norm(spec.get("id")),
        "title": _norm(spec.get("title")),
        "route_hint": _norm(spec.get("route_hint")) or "none",
        "supporting": supporting,
        "contradicting": contradicting,
        "supporting_accounts": len({e["account"] for e in supporting}),
        "contradicting_accounts": len({e["account"] for e in contradicting}),
        "latest": max((e["date"] for e in supporting + contradicting), default=""),
        "urgency_rationale": _urgency_rationale(supporting),
    }


def build_matrix(records: list[dict], clusters: dict, shareable: bool = False) -> dict:
    by_id: dict[str, dict] = {}
    for record in records:
        by_id.setdefault(_norm(record.get("id")), record)
    by_id.pop("", None)
    roots = canonical_ids(by_id)
    aliases = _Aliases(sorted(by_id.values(), key=_sort_key))
    rejected: list[dict] = []
    proposals = [_proposal(p, by_id, roots, shareable, aliases, rejected) for p in clusters.get("proposals", [])]
    # Rank: highest supporting urgency, then distinct accounts, then most recent evidence.
    proposals.sort(key=lambda p: p["id"])
    proposals.sort(key=lambda p: p["latest"], reverse=True)
    proposals.sort(key=lambda p: (
        -max((URGENCY_RANK.get(e["urgency"], 1) for e in p["supporting"]), default=-1),
        -p["supporting_accounts"],
    ))
    return {"shareable": shareable, "records": len(by_id), "proposals": proposals, "rejected": rejected}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _evidence_line(e: dict) -> str:
    ref = f"[{e['record']}]({e['url']})" if e["url"] else e["record"]
    extra = f" (+{len(e['collapsed'])} forwarded copies: {', '.join(e['collapsed'])})" if e["collapsed"] else ""
    return f"- {ref} · {e['source']} · {e['date']} · {e['account']} · {e['urgency']}: \"{e['excerpt']}\"{extra}"


def render_markdown(matrix: dict) -> str:
    version = "shareable (confidential accounts aliased)" if matrix["shareable"] else "internal"
    out = [
        f"# Customer feedback review matrix ({version})",
        "",
        f"{matrix['records']} approved source records. Routing is advisory: nothing was assigned or sent.",
        "",
        "| Proposal | Supporting accounts | Contradicting accounts | Urgency rationale | Suggested route (advisory) |",
        "|---|---|---|---|---|",
    ]
    for p in matrix["proposals"]:
        out.append(f"| {_cell(p['id'])} {_cell(p['title'])} | {p['supporting_accounts']} | "
                   f"{p['contradicting_accounts']} | {_cell(p['urgency_rationale'])} | {_cell(p['route_hint'])} |")
    for p in matrix["proposals"]:
        out += ["", f"## {p['id']} {p['title']}", "", "Supporting:"]
        out += [_evidence_line(e) for e in p["supporting"]] or ["- none"]
        out += ["", "Contradicting:"]
        out += [_evidence_line(e) for e in p["contradicting"]] or ["- none"]
    if matrix["rejected"]:
        out += ["", "## Rejected cluster entries", ""]
        out += [f"- {r['record']}: {r['reason']} (\"{r['excerpt']}\")" for r in matrix["rejected"]]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--records", action="append", required=True, type=Path, help="approved export (repeatable)")
    parser.add_argument("--clusters", required=True, type=Path)
    parser.add_argument("--shareable", action="store_true", help="alias confidential accounts")
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    records = [r for path in args.records for r in load_records(path)]
    matrix = build_matrix(records, json.loads(args.clusters.read_text(encoding="utf-8")), args.shareable)
    text = render_markdown(matrix) if args.format == "md" else json.dumps(matrix, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 1 if matrix["rejected"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
