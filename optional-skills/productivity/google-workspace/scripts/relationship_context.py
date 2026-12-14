#!/usr/bin/env python3
"""Relationship context for one incoming email, from lookups the user authorized.

Runs each lookup command the user listed (CRM export, Drive search, a connector
read), links the records it returns to the sender only through a confirmed
identity, and prints that context apart from the new message. A lookup that
fails is dropped and named; with nothing linked the result is "email only".

Usage:
  python relationship_context.py --message msg.json --sources sources.json [--json]

msg.json is the output of `google_api.py gmail get MESSAGE_ID`. sources.json:

  {"sources": [
    {"name": "crm", "argv": ["hermes", "connectors", "call", "...", "--args", "{\\"email\\": \\"{sender}\\"}"]},
    {"name": "drive", "argv": ["python", "google_api.py", "drive", "search", "{sender}"],
     "keyed_by": "sender"}
  ]}

`{sender}` in argv becomes the sender's bare address. Commands run without a
shell and must print a JSON list of records (or {"records": [...]}). Record
fields: account, emails, domains, kind (deal | commitment | interaction | doc),
title, status, date (ISO), url. Drive files (name, modifiedTime, webViewLink)
are read as kind "doc". A source marked "keyed_by": "sender" is a search for
the address: its records are listed as search hits that mention the address,
never as verified context.

Linking rule: a record joins the sender only when its own emails list the
sender's exact address. A shared or unique company domain, a display name, or a
company named in the body never links; accounts on the sender's domain that do
not list the address are named under "not linked". Only records of kind
"interaction" set the last interaction date.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from email.utils import parseaddr
from pathlib import Path

LOOKUP_TIMEOUT_S = 60
FREE_MAIL_DOMAINS = frozenset({
    "gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com", "yahoo.com",
    "icloud.com", "me.com", "aol.com", "proton.me", "protonmail.com", "gmx.com", "fastmail.com",
})
# Failure text that means the lookup lost its authorization rather than erring.
_REVOKED_MARKERS = ("401", "403", "unauthor", "revoked", "not authenticated", "invalid_grant",
                    "reconnect", "not signed in", "permission denied", "forbidden")
# `hermes connectors call` exits 3 when the app is not signed in.
_NOT_SIGNED_IN_EXIT = 3


def _sender(message: dict) -> tuple[str, str]:
    _, address = parseaddr(str(message.get("from") or ""))
    address = address.strip().lower()
    return address, address.rpartition("@")[2]


def _record(raw: dict) -> dict:
    if "webViewLink" in raw or "modifiedTime" in raw:
        return {"account": "", "emails": [], "domains": [], "kind": "doc", "title": str(raw.get("name") or ""),
                "status": "", "date": str(raw.get("modifiedTime") or "")[:10], "url": str(raw.get("webViewLink") or "")}
    return {
        "account": str(raw.get("account") or ""),
        "emails": [str(e).strip().lower() for e in raw.get("emails") or []],
        "domains": [str(d).strip().lower() for d in raw.get("domains") or []],
        "kind": str(raw.get("kind") or "interaction"),
        "title": str(raw.get("title") or ""),
        "status": str(raw.get("status") or ""),
        "date": str(raw.get("date") or "")[:10],
        "url": str(raw.get("url") or ""),
    }


def _failure_status(returncode: int, stderr: str) -> str:
    text = stderr.lower()
    if returncode == _NOT_SIGNED_IN_EXIT or any(marker in text for marker in _REVOKED_MARKERS):
        return "access_revoked"
    return "failed"


def run_lookup(source: dict, sender: str) -> tuple[dict, list[dict]]:
    """Run one lookup; return its coverage row and its records (none when it failed)."""
    name = str(source.get("name") or "source")
    argv = [str(part).replace("{sender}", sender) for part in source.get("argv") or []]
    if not argv:
        return {"source": name, "status": "failed", "detail": "no command"}, []
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=LOOKUP_TIMEOUT_S, check=False, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"source": name, "status": "failed", "detail": type(exc).__name__}, []
    if proc.returncode != 0:
        # stdout of a failed lookup may still carry records; neither they nor their text are shown.
        reason = (proc.stderr or "").strip().splitlines()[:1]
        return {"source": name, "status": _failure_status(proc.returncode, proc.stderr),
                "detail": f"exit {proc.returncode}" + (f": {reason[0][:200]}" if reason else "")}, []
    try:
        payload = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError:
        return {"source": name, "status": "failed", "detail": "output was not JSON"}, []
    raw = payload.get("records", []) if isinstance(payload, dict) else payload
    records = [_record(item) for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []
    return {"source": name, "status": "ok", "detail": f"{len(records)} records"}, records


def link(sender: str, domain: str, sourced: list[tuple[dict, list[dict]]]) -> tuple[list[dict], list[dict], list[str]]:
    """Split records into verified context, address search hits, and named non-links."""
    linked, mentions, others = [], [], set()
    for source, records in sourced:
        for record in records:
            if sender and sender in record["emails"]:
                linked.append({**record, "source": source["name"], "matched_by": "exact address"})
            elif source.get("keyed_by") == "sender" and not record["emails"]:
                mentions.append({**record, "source": source["name"], "matched_by": "search for this address"})
            elif record["account"] and domain in record["domains"]:
                others.add(record["account"])
    not_linked = []
    if others and domain not in FREE_MAIL_DOMAINS:
        not_linked.append(f"{domain} is used by {', '.join(sorted(others))}, but no record lists {sender}; "
                          "none linked without your confirmation")
    return linked, mentions, not_linked


def build(message: dict, sources: list[dict]) -> dict:
    sender, domain = _sender(message)
    coverage, sourced = [], []
    for source in sources:
        row, records = run_lookup(source, sender)
        coverage.append(row)
        sourced.append(({"name": row["source"], "keyed_by": source.get("keyed_by")}, records))
    context, mentions, not_linked = link(sender, domain, sourced)
    talks = sorted((item for item in context if item["kind"] == "interaction" and item["date"]),
                   key=lambda item: item["date"], reverse=True)
    last = {"date": talks[0]["date"], "source": talks[0]["source"], "url": talks[0]["url"]} if talks else None
    return {
        "message": {key: message.get(key, "") for key in ("id", "from", "subject", "date")},
        "mode": "with_context" if context else "email_only",
        "context": context,
        "last_interaction": last,
        "mentions": mentions,
        "not_linked": not_linked,
        "coverage": coverage,
    }


def render(result: dict) -> str:
    msg = result["message"]
    lines = ["New message", f"  From: {msg['from']}", f"  Subject: {msg['subject']}", f"  Date: {msg['date']}", ""]
    if result["context"]:
        lines.append("Relationship context (from your records, not from this email)")
        for item in result["context"]:
            label = {"deal": "Deal", "commitment": "Prior commitment", "doc": "Document"}.get(item["kind"], "Interaction")
            status = f" ({item['status']})" if item["status"] else ""
            account = f"{item['account']}: " if item["account"] else ""
            lines.append(f"  {label}: {account}{item['title']}{status}")
            lines.append(f"    source {item['source']}, {item['date'] or 'undated'}, matched by {item['matched_by']}"
                         + (f" - {item['url']}" if item["url"] else ""))
        last = result["last_interaction"]
        if last:
            lines.append(f"  Last interaction: {last['date']} ({last['source']})" + (f" - {last['url']}" if last["url"] else ""))
    else:
        lines.append("Relationship context: none linked - treat this as email only")
    if result["mentions"]:
        lines.append("Search hits that mention this address (not verified as this sender's records)")
        for item in result["mentions"]:
            lines.append(f"  {item['title']} - source {item['source']}, {item['date'] or 'undated'}"
                         + (f" - {item['url']}" if item["url"] else ""))
    for note in result["not_linked"]:
        lines.append(f"  Not linked: {note}")
    lines += ["", "Sources"]
    for row in result["coverage"]:
        state = {"ok": "ok", "access_revoked": "NO ACCESS (signed out or revoked) - context removed", "failed": "FAILED"}[row["status"]]
        lines.append(f"  {row['source']}: {state} ({row['detail']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--message", required=True, help="gmail get output (JSON file)")
    parser.add_argument("--sources", required=True, help="authorized lookups (JSON file)")
    parser.add_argument("--json", action="store_true", help="print the structured result")
    args = parser.parse_args(argv)
    message = json.loads(Path(args.message).read_text(encoding="utf-8"))
    sources = json.loads(Path(args.sources).read_text(encoding="utf-8")).get("sources") or []
    result = build(message, sources)
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
