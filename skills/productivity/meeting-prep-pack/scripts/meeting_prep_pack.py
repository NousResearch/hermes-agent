#!/usr/bin/env python3
"""Assemble a prep pack for ONE meeting from an evidence bundle the agent gathered.

Input: a JSON bundle ``{"event": {...}, "sources": [...]}`` (see the skill's
``references/bundle-format.md``). Output: Markdown (default) or JSON.

The script owns the parts that must never be left to judgment:

* attendees are resolved to an identity key (email, else CRM id) BEFORE any record is attached,
  and a record attaches only through that key, so two attendees who share a display name never
  merge and a name-only record attaches to nobody;
* records marked ``private`` are counted, never shown;
* a person with no matching record has an UNKNOWN history (with the sources checked), never
  "no prior contact";
* facts carry a source ref; suggested questions are a separate, labelled section.

Read-only: it reads one file and prints. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_FACT_KINDS = ("contact", "open_item", "minutes", "note")
_CONTACT_KINDS = frozenset({"contact", "minutes"})


def _identity(person: dict[str, Any]) -> str | None:
    email = str(person.get("email") or "").strip().lower()
    if email:
        return f"email:{email}"
    crm_id = str(person.get("crm_id") or "").strip()
    return f"crm:{crm_id}" if crm_id else None


def _lookup_keys(person: dict[str, Any]) -> set[str]:
    return {key for field in ("email", "crm_id") if (key := _identity({field: person.get(field)}))}


def _label(attendee: dict[str, Any]) -> str:
    name = attendee.get("name") or attendee.get("email") or "unnamed attendee"
    email = attendee.get("email")
    return f"{name} <{email}>" if email and email != name else str(name)


def _resolve_attendees(event: dict[str, Any]) -> list[dict[str, Any]]:
    raws = list(event.get("attendees") or [])
    folded = [str(raw.get("name") or "").strip().lower() for raw in raws]
    names = Counter(name for name in folded if name)
    attendees = []
    for index, raw in enumerate(raws):
        twins = [
            _identity(other) or _label(other) for j, other in enumerate(raws)
            if j != index and folded[index] and folded[j] == folded[index]
        ] if names[folded[index]] > 1 else []
        attendees.append({
            "name": str(raw.get("name") or ""), "email": str(raw.get("email") or ""),
            "lookup_keys": _lookup_keys(raw), "key": _identity(raw), "label": _label(raw), "facts": [],
            "withheld_private": 0, "same_name_as": twins,
        })
    return attendees


def _attach_records(attendees: list[dict[str, Any]], sources: list[dict[str, Any]]) -> list[dict]:
    by_key: dict[str, set[int]] = {}
    for index, attendee in enumerate(attendees):
        for key in attendee.pop("lookup_keys"):
            by_key.setdefault(key, set()).add(index)
    unattributed = []
    for source in sources:
        for record in source.get("records") or []:
            keys = _lookup_keys(record.get("person") or {})
            matches = {i for key in keys for i in by_key.get(key, ())}
            attendee = attendees[next(iter(matches))] if len(matches) == 1 else None
            if record.get("private"):
                if attendee is not None:
                    attendee["withheld_private"] += 1
                else:
                    unattributed.append({"ref": "private item", "reason": "withheld"})
                continue
            ref = record.get("ref") or f"{source.get('name', 'source')}:?"
            if attendee is None:
                if not keys or matches:
                    reason = "conflicting identifiers" if keys else "no email or CRM id"
                    unattributed.append({"ref": ref, "reason": reason})
                continue
            attendee["facts"].append({
                "kind": record.get("kind") if record.get("kind") in _FACT_KINDS else "note",
                "date": record.get("date") or "", "text": str(record.get("text") or "").strip(),
                "ref": ref, "status": record.get("status") or "",
            })
    for attendee in attendees:
        attendee["facts"].sort(key=lambda fact: (fact["date"], fact["ref"]))
    return unattributed


def _last_contact(attendee: dict[str, Any], searched: list[str], skipped: list[str]) -> dict:
    dated = [f for f in attendee["facts"] if f["kind"] in _CONTACT_KINDS and f["date"]]
    if dated:
        latest = max(dated, key=lambda fact: fact["date"])
        return {"status": "known", "date": latest["date"], "ref": latest["ref"]}
    return {"status": "unknown", "searched": searched, "not_checked": skipped}


def _open_items(attendees: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for attendee in attendees:
        for fact in attendee["facts"]:
            if fact["kind"] == "open_item" and fact["status"] not in ("done", "closed"):
                items.append({"text": fact["text"], "ref": fact["ref"], "who": attendee["label"]})
    return items


def build_pack(bundle: dict[str, Any]) -> dict[str, Any]:
    event = bundle.get("event") or {}
    sources = bundle.get("sources") or []
    searched = [str(s.get("name")) for s in sources if s.get("searched")]
    skipped = [str(s.get("name")) for s in sources if not s.get("searched")]
    attendees = _resolve_attendees(event)
    unattributed = _attach_records(attendees, [s for s in sources if s.get("searched")])
    for attendee in attendees:
        attendee["last_contact"] = (
            _last_contact(attendee, searched, skipped) if attendee["key"]
            else {"status": "unknown", "reason": "identity unresolved"}
        )
    open_items = _open_items(attendees)
    questions = [f"Is \"{item['text']}\" still open, and who owns it now?" for item in open_items]
    questions += [
        f"Confirm who {a['label']} is and how they relate to this meeting."
        for a in attendees if a["last_contact"]["status"] == "unknown"
    ]
    return {
        "event": {k: event.get(k) for k in ("id", "title", "start", "description") if event.get(k)},
        "sources": {"searched": searched, "not_checked": skipped},
        "attendees": attendees, "open_items": open_items, "unattributed": unattributed,
        "suggested_questions": questions,
    }


def _history_line(attendee: dict[str, Any]) -> str:
    last = attendee["last_contact"]
    if last["status"] == "known":
        return f"last contact {last['date']} [{last['ref']}]"
    if last.get("reason"):
        return f"history unknown ({last['reason']}: no email or CRM id, context not collected)"
    checked = ", ".join(last["searched"]) or "no source"
    line = f"history unknown (nothing found in {checked}"
    if last["not_checked"]:
        line += f"; {', '.join(last['not_checked'])} not checked"
    return line + ")"


def render_markdown(pack: dict[str, Any]) -> str:
    event = pack["event"]
    lines = [f"# Prep pack: {event.get('title', 'meeting')}"]
    if event.get("start"):
        lines.append(f"When: {event['start']}")
    lines += ["", "## Attendees"]
    for attendee in pack["attendees"]:
        line = f"- {attendee['label']}: {_history_line(attendee)}"
        if attendee["same_name_as"]:
            line += "; shares a name with another attendee, matched by identity only"
        if attendee["withheld_private"]:
            line += f"; {attendee['withheld_private']} private item(s) withheld"
        lines.append(line)
    lines += ["", "## Facts"]
    facts = [(a, f) for a in pack["attendees"] for f in a["facts"]]
    lines += [
        f"- {a['label']}, {f['date'] or 'undated'}: {f['text']} [{f['ref']}]"
        for a, f in facts
    ] or ["- None found in the sources checked."]
    lines += ["", "## Open items"]
    lines += [f"- {i['text']} ({i['who']}) [{i['ref']}]" for i in pack["open_items"]] or ["- None recorded."]
    lines += ["", "## Suggested questions (suggestions, not facts)"]
    lines += [f"- {q}" for q in pack["suggested_questions"]] or ["- None."]
    if pack["unattributed"]:
        lines += ["", "## Needs confirmation"]
        lines += [f"- {u['ref']}: not attached ({u['reason']})" for u in pack["unattributed"]]
    sources = pack["sources"]
    lines += ["", f"Sources checked: {', '.join(sources['searched']) or 'none'}"]
    if sources["not_checked"]:
        lines.append(f"Not checked: {', '.join(sources['not_checked'])}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path, help="evidence bundle JSON")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args(argv)
    pack = build_pack(json.loads(args.bundle.read_text(encoding="utf-8")))
    out = json.dumps(pack, indent=2) + "\n" if args.format == "json" else render_markdown(pack)
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
