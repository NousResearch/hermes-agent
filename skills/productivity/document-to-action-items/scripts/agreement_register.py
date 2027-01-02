#!/usr/bin/env python3
"""Agreement review register: one row per agreement revision, grouped into a stage queue.

Input is a JSON list of document records the agent extracted (or ``{"documents": [...]}``);
see ``references/agreement-register.md`` for the record shape. The helper is read-only and
makes no legal determination: it lists which revisions the documents themselves present as
executed, merges repeated obligations so one deadline is never listed twice, and routes every
unclear precedence or conflicting date to ``review_flags`` for a human.

    python agreement_register.py records.json [--as-of 2026-12-14] [--format md|json] [--out F]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _records import emit, load_json, markdown_table, normalize_text, parse_date

EXECUTED = frozenset({"signed", "executed", "countersigned"})
STAGE_BY_STATUS = {
    "draft": "drafting", "redline": "negotiation", "in_review": "review",
    "out_for_signature": "signature", "signed": "executed", "executed": "executed",
    "countersigned": "executed",
}
STAGE_ORDER = ("drafting", "negotiation", "review", "signature", "executed", "unknown")
_PARTY_SUFFIXES = frozenset({"inc", "ltd", "llc", "limited", "corp", "corporation", "co",
                             "gmbh", "plc", "sa", "bv", "ag"})


def _party_key(name) -> str:
    words = normalize_text(name).split()
    return " ".join(w for w in words if w not in _PARTY_SUFFIXES)


def _doc_date(doc) -> date | None:
    return parse_date(doc.get("signed_date")) or parse_date(doc.get("date"))


def _is_executed(doc) -> bool:
    return str(doc.get("status", "")).lower() in EXECUTED


def _revision_row(doc) -> dict:
    return {
        "doc_id": doc["doc_id"], "revision": doc.get("revision", ""),
        "kind": doc.get("kind", ""), "status": doc.get("status", ""),
        "date": str(_doc_date(doc) or ""), "reviewer": doc.get("reviewer", ""),
        "amends": doc.get("amends") or doc.get("supersedes") or "",
        "open_questions": list(doc.get("open_questions") or []),
        "citation": doc.get("citation", ""),
    }


def _precedence(docs: list[dict]) -> tuple[list[str], list[str]]:
    """Return (operative candidate ids, precedence review reasons)."""
    ids = {d["doc_id"] for d in docs}
    executed = sorted((d for d in docs if _is_executed(d)), key=lambda d: str(_doc_date(d) or ""))
    reasons = []
    if not executed:
        reasons.append("no signed revision in the set; nothing here is presented as executed")
    for doc in executed:
        ref = doc.get("amends") or doc.get("supersedes")
        if ref and ref not in ids:
            reasons.append(f"{doc['doc_id']} amends {ref}, which is not in the document set; "
                           "the operative text is incomplete")
    roots = [d["doc_id"] for d in executed if not (d.get("amends") or d.get("supersedes"))]
    if len(roots) > 1:
        reasons.append("several signed base documents with no stated supersession: "
                       + ", ".join(roots))
    replaced = {d["supersedes"] for d in executed if d.get("supersedes")}
    latest = max((when for d in executed if (when := _doc_date(d))), default=None)
    for doc in docs:
        if _is_executed(doc):
            continue
        when = _doc_date(doc)
        if latest is None or when is None or when >= latest:
            reasons.append(f"unsigned {doc['doc_id']} ({doc.get('revision', '')}) is dated on or "
                           "after the latest signed revision; confirm whether it is meant to "
                           "replace it")
    candidates = [d["doc_id"] for d in executed if d["doc_id"] not in replaced]
    return candidates, reasons


def _obligation_key(item) -> str:
    return f"clause {item['clause']}" if item.get("clause") else normalize_text(item.get("text"))


def _collect_obligations(docs, operative: set[str]) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for doc in docs:
        for item in doc.get("obligations") or []:
            entry = merged.setdefault(_obligation_key(item), {
                "clause": item.get("clause", ""), "text": item.get("text", ""),
                "modality": set(), "citations": [], "sources": [],
                "operative_dues": set(), "draft_dues": set()})
            entry["modality"].add(item.get("modality") or "unstated")
            entry["citations"].append(item.get("citation") or doc.get("citation", ""))
            entry["sources"].append(doc["doc_id"])
            due = parse_date(item.get("due"))
            if due:
                bucket = "operative_dues" if doc["doc_id"] in operative else "draft_dues"
                entry[bucket].add(str(due))
    return merged


def _finish_obligation(key: str, entry: dict, operative: bool, flags: list[dict]) -> dict:
    dues, drafts = sorted(entry["operative_dues"]), sorted(entry["draft_dues"])
    if len(dues) > 1:
        flags.append({"kind": "due_conflict", "reason": f"{key}: signed revisions give "
                      f"different due dates ({', '.join(dues)}); confirm which governs"})
    if len(entry["modality"]) > 1:
        flags.append({"kind": "modality_conflict", "reason": f"{key}: revisions differ in "
                      f"modality ({', '.join(sorted(entry['modality']))})"})
    return {
        "clause": entry["clause"], "text": entry["text"],
        "modality": ", ".join(sorted(entry["modality"])),
        "due": dues[0] if len(dues) == 1 else None,
        "due_candidates": dues if len(dues) > 1 else [],
        "proposed_due": [d for d in drafts if d not in dues],
        "operative": operative, "sources": entry["sources"],
        "citations": list(dict.fromkeys(entry["citations"])),
    }


def _stage(docs: list[dict]) -> str:
    newest = max(docs, key=lambda d: str(_doc_date(d) or ""))
    if newest.get("stage"):
        return str(newest["stage"])
    return STAGE_BY_STATUS.get(str(newest.get("status", "")).lower(), "unknown")


def _counterparty_flags(docs) -> list[dict]:
    parties = {_party_key(d.get("counterparty")) for d in docs if d.get("counterparty")}
    if len(parties) > 1:
        return [{"kind": "counterparty_mismatch",
                 "reason": "revisions name different counterparties: " + ", ".join(sorted(parties))}]
    return []


def _agreement_entry(key: str, docs: list[dict], as_of: date) -> dict:
    candidates, reasons = _precedence(docs)
    flags = [{"kind": "precedence", "reason": r} for r in reasons] + _counterparty_flags(docs)
    merged = _collect_obligations(docs, set(candidates))
    obligations = [_finish_obligation(k, e, any(s in candidates for s in e["sources"]), flags)
                   for k, e in merged.items()]
    upcoming = sorted((o for o in obligations if o["operative"] and o["due"]
                       and o["due"] >= str(as_of)), key=lambda o: o["due"])
    revisions = sorted((_revision_row(d) for d in docs), key=lambda r: (r["date"], r["doc_id"]))
    questions = [q for r in revisions for q in r["open_questions"]]
    owners = list(dict.fromkeys(r["reviewer"] for r in revisions if r["reviewer"]))
    return {
        "agreement": key, "counterparty": docs[0].get("counterparty", ""),
        "stage": _stage(docs), "owners": owners, "revisions": revisions,
        "operative_candidates": candidates,
        "precedence": "needs_human_review" if reasons else ("chain" if len(candidates) > 1
                                                            else "single"),
        "obligations": obligations, "next_obligation": upcoming[0] if upcoming else None,
        "open_questions": questions, "review_flags": flags,
        "blocked": bool(questions or flags),
    }


def build_register(documents: list[dict], as_of: str | None = None) -> dict:
    """Group revisions by agreement id and build one queue entry per agreement."""
    today = parse_date(as_of) or date.today()
    groups: dict[str, list[dict]] = {}
    for doc in documents:
        groups.setdefault(doc.get("agreement") or f"unassigned:{doc['doc_id']}", []).append(doc)
    entries = [_agreement_entry(k, v, today) for k, v in groups.items()]
    rank = {s: i for i, s in enumerate(STAGE_ORDER)}
    entries.sort(key=lambda e: (rank.get(e["stage"], len(rank)), e["agreement"]))
    return {"as_of": str(today), "agreements": entries}


def render_markdown(register: dict) -> str:
    out = [f"# Agreement review queue (as of {register['as_of']})",
           "", "Read-only register. Precedence notes describe the documents, not their legal effect."]
    for entry in register["agreements"]:
        nxt = entry["next_obligation"]
        out += ["", f"## [{entry['stage']}] {entry['agreement']} — {entry['counterparty']}",
                f"- Owner: {', '.join(entry['owners']) or 'unassigned'}",
                f"- Precedence: {entry['precedence']}; presented as executed: "
                f"{', '.join(entry['operative_candidates']) or 'none'}",
                f"- Next dated obligation: {nxt['due'] + ' ' + _label(nxt) if nxt else 'none'}",
                f"- Blocked: {'yes' if entry['blocked'] else 'no'}"]
        out += [f"  - open question: {q}" for q in entry["open_questions"]]
        out += [f"  - review: {f['reason']}" for f in entry["review_flags"]]
        out += ["", markdown_table(entry["revisions"], ["doc_id", "revision", "kind", "status",
                                                        "date", "reviewer", "amends", "citation"]),
                "", markdown_table(entry["obligations"], ["clause", "text", "modality", "due",
                                                          "due_candidates", "proposed_due",
                                                          "operative", "citations"])]
    return "\n".join(out)


def _label(obligation: dict) -> str:
    return f"({obligation['clause'] or obligation['text']})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records")
    parser.add_argument("--as-of")
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    data = load_json(args.records)
    register = build_register(data["documents"] if isinstance(data, dict) else data, args.as_of)
    text = json.dumps(register, indent=2) if args.format == "json" else render_markdown(register)
    emit(text, args.out)
    return 1 if any(e["review_flags"] for e in register["agreements"]) else 0


if __name__ == "__main__":
    sys.exit(main())
