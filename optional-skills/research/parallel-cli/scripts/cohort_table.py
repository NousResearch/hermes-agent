#!/usr/bin/env python3
"""Reconcile wide-study worker results into one coverage table per cohort.

A wide study asks the same questions about a fixed list of entities (companies,
products, papers) and fans the work out to many workers: `parallel-cli` runs,
`delegate_task` children, or plain `web_search` passes. Each worker returns
its own record; this script turns those records into one row per entity
before anything is counted:

* aliases fold into the entity's stable ID, so "ACME Inc" and "Acme Corp"
  are one row, not two;
* every cohort entity gets a row, including ones no worker returned;
* a row is ``complete`` only when it has a successful result, every required
  field, a maturity level from the rubric and at least ``evidence_floor``
  distinct source URLs; anything else is unresolved, with the reason;
* totals are computed after that reconciliation, and unresolved rows are
  written to a retry cohort that can be fed back to the same workers.

Cohort file (JSON)::

    {"intent": "Find pricing tier and release maturity",
     "required_fields": ["pricing"],
     "maturity_levels": ["announced", "beta", "ga"],
     "evidence_floor": 2,
     "entities": [{"id": "acme", "name": "Acme Corp", "aliases": ["ACME Inc"]}]}

Result records (JSON array or JSONL, one object per worker result)::

    {"entity": "ACME Inc", "status": "ok", "maturity": "beta",
     "fields": {"pricing": "$20/mo"}, "sources": ["https://acme.example/pricing"]}

    {"entity": "Globex", "status": "failed", "error": "timeout"}

Stdlib only; no network access.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

COMPLETE = "complete"
UNRESOLVED_REASONS = ("not-run", "failed", "missing-data", "below-evidence-floor", "unrated")


class CohortError(ValueError):
    """The cohort or a result file cannot be reconciled as given."""


def normalize(name: str) -> str:
    """Case-, punctuation- and whitespace-insensitive matching key."""
    return re.sub(r"[^a-z0-9]+", " ", str(name).casefold()).strip()


@dataclass(frozen=True)
class Entity:
    id: str
    name: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Cohort:
    entities: tuple[Entity, ...]
    required_fields: tuple[str, ...] = ()
    maturity_levels: tuple[str, ...] = ()
    evidence_floor: int = 1
    intent: str = ""


@dataclass
class Row:
    entity: Entity
    ok: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)
    fields: dict[str, str] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    maturity: str = ""
    matched_as: set[str] = field(default_factory=set)
    status: str = "not-run"
    missing: list[str] = field(default_factory=list)


def load_cohort(path: Path) -> Cohort:
    raw = json.loads(path.read_text(encoding="utf-8"))
    entities = []
    for item in raw.get("entities") or []:
        if not item.get("id") or not item.get("name"):
            raise CohortError(f"cohort entity needs a stable id and a name: {item!r}")
        entities.append(Entity(str(item["id"]), str(item["name"]), tuple(map(str, item.get("aliases") or ()))))
    if not entities:
        raise CohortError("cohort has no entities")
    floor = int(raw.get("evidence_floor", 1))
    if floor < 0:
        raise CohortError("evidence_floor must be zero or more")
    return Cohort(
        entities=tuple(entities),
        required_fields=tuple(raw.get("required_fields") or ()),
        maturity_levels=tuple(normalize(level) for level in raw.get("maturity_levels") or ()),
        evidence_floor=floor,
        intent=str(raw.get("intent") or ""),
    )


def build_index(cohort: Cohort) -> dict[str, str]:
    """Map every normalized id, name and alias to one stable entity id."""
    index: dict[str, str] = {}
    for entity in cohort.entities:
        for label in (entity.id, entity.name, *entity.aliases):
            key = normalize(label)
            owner = index.setdefault(key, entity.id)
            if owner != entity.id:
                raise CohortError(f"label {label!r} names both {owner!r} and {entity.id!r}")
    return index


def load_results(paths: list[Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if text.startswith("["):
            records.extend(json.loads(text))
        else:
            records.extend(json.loads(line) for line in text.splitlines() if line.strip())
    return records


def _merge_ok(row: Row, record: dict) -> None:
    row.ok += 1
    for name, value in (record.get("fields") or {}).items():
        if value in (None, ""):
            continue
        value = str(value)
        previous = row.fields.setdefault(name, value)
        if normalize(previous) != normalize(value):
            row.conflicts.append(f"{name}: {previous!r} vs {value!r}")
    for url in record.get("sources") or []:
        if url and url not in row.sources:
            row.sources.append(str(url))
    if record.get("maturity") and not row.maturity:
        row.maturity = str(record["maturity"])


def _classify(row: Row, cohort: Cohort) -> None:
    row.missing = [name for name in cohort.required_fields if name not in row.fields]
    if not row.ok:
        row.status = "failed" if row.failed else "not-run"
    elif row.missing:
        row.status = "missing-data"
    elif len(row.sources) < cohort.evidence_floor:
        row.status = "below-evidence-floor"
    elif cohort.maturity_levels and normalize(row.maturity) not in cohort.maturity_levels:
        row.status = "unrated"
    else:
        row.status = COMPLETE


def reconcile(cohort: Cohort, records: list[dict]) -> tuple[list[Row], list[dict]]:
    """Fold worker records into one row per cohort entity; return (rows, off-cohort records)."""
    index = build_index(cohort)
    rows = {entity.id: Row(entity) for entity in cohort.entities}
    unmatched = []
    for record in records:
        label = str(record.get("entity") or record.get("id") or "")
        entity_id = index.get(normalize(label))
        if entity_id is None:
            unmatched.append(record)
            continue
        row = rows[entity_id]
        row.matched_as.add(label)
        if str(record.get("status", "ok")).lower() in ("ok", "success", "completed", "complete"):
            _merge_ok(row, record)
        else:
            row.failed += 1
            row.errors.append(str(record.get("error") or record.get("status") or "failed"))
    for row in rows.values():
        _classify(row, cohort)
    return list(rows.values()), unmatched


def totals(rows: list[Row], records: list[dict], unmatched: list[dict]) -> dict:
    counts = {reason: sum(row.status == reason for row in rows) for reason in UNRESOLVED_REASONS}
    return {
        "entities": len(rows),
        "results": len(records),
        "complete": sum(row.status == COMPLETE for row in rows),
        "unresolved": sum(counts.values()),
        "by_reason": {reason: n for reason, n in counts.items() if n},
        "alias_merges": sum(max(len(row.matched_as) - 1, 0) for row in rows),
        "off_cohort": len(unmatched),
    }


def _note(row: Row, cohort: Cohort) -> str:
    notes = []
    if row.status == "failed":
        notes.append("error: " + "; ".join(dict.fromkeys(row.errors)))
    if row.status == "below-evidence-floor":
        notes.append(f"{len(row.sources)}/{cohort.evidence_floor} sources")
    if row.status == "unrated":
        notes.append(f"maturity {row.maturity or 'missing'!r} not in rubric")
    if len(row.matched_as) > 1:
        notes.append("merged: " + ", ".join(sorted(row.matched_as)))
    if row.conflicts:
        notes.append("conflict: " + "; ".join(row.conflicts))
    return " · ".join(notes)


def render_markdown(rows: list[Row], summary: dict, cohort: Cohort, unmatched: list[dict]) -> str:
    reasons = ", ".join(f"{n} {reason}" for reason, n in summary["by_reason"].items()) or "none"
    lines = [
        f"**{summary['complete']}/{summary['entities']} entities complete** · "
        f"{summary['unresolved']} unresolved ({reasons}) · "
        f"{summary['results']} worker results, {summary['alias_merges']} alias merge(s), "
        f"{summary['off_cohort']} off-cohort",
        "",
        "| ID | Entity | Status | Maturity | Sources | Missing | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        status = "✅ complete" if row.status == COMPLETE else f"⚠️ {row.status}"
        lines.append(
            f"| {row.entity.id} | {row.entity.name} | {status} | {row.maturity or '—'} | "
            f"{len(row.sources)} | {', '.join(row.missing) or '—'} | {_note(row, cohort) or '—'} |"
        )
    if unmatched:
        labels = ", ".join(sorted({str(r.get('entity') or r.get('id') or '?') for r in unmatched}))
        lines += ["", f"Off-cohort results (not counted): {labels}"]
    return "\n".join(lines)


def retry_cohort(rows: list[Row], source: dict) -> dict | None:
    """The original cohort narrowed to unresolved entities, each tagged with why."""
    pending = {row.entity.id: row for row in rows if row.status != COMPLETE}
    if not pending:
        return None
    entities = []
    for item in source["entities"]:
        row = pending.get(str(item["id"]))
        if row is not None:
            entities.append({**item, "retry_reason": row.status, "missing": row.missing})
    return {**source, "entities": entities}


def retry_hint(retry: dict, retry_path: Path, cohort: Cohort) -> str:
    names = [item["name"] for item in retry["entities"]]
    lines = ["", f"Targeted retry: {len(names)} entit{'y' if len(names) == 1 else 'ies'} → {retry_path}"]
    if cohort.intent:
        data = json.dumps([{"entity": name} for name in names])
        lines.append(f"  parallel-cli enrich run --data {shlex.quote(data)} --intent {shlex.quote(cohort.intent)} --json")
    lines.append("  Re-run the same workers on the retry cohort only, then rebuild the table with every results file.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort", type=Path, required=True, help="cohort JSON with stable ids and aliases")
    parser.add_argument("--results", type=Path, action="append", required=True,
                        help="worker results (JSON array or JSONL); repeat for each batch, retries included")
    parser.add_argument("--retry-out", type=Path, help="write unresolved entities here as a retry cohort")
    parser.add_argument("--json", action="store_true", help="print the reconciled table as JSON")
    args = parser.parse_args(argv)
    try:
        source = json.loads(args.cohort.read_text(encoding="utf-8"))
        cohort = load_cohort(args.cohort)
        records = load_results(args.results)
        rows, unmatched = reconcile(cohort, records)
    except (CohortError, OSError, json.JSONDecodeError) as exc:
        print(f"cohort_table: {exc}", file=sys.stderr)
        return 2
    summary = totals(rows, records, unmatched)
    retry = retry_cohort(rows, source)
    if args.json:
        payload = {"totals": summary, "rows": [
            {"id": r.entity.id, "name": r.entity.name, "status": r.status, "maturity": r.maturity,
             "sources": r.sources, "missing": r.missing, "fields": r.fields, "note": _note(r, cohort)}
            for r in rows]}
        print(json.dumps(payload, indent=2))
    else:
        print(render_markdown(rows, summary, cohort, unmatched))
    if retry and args.retry_out:
        args.retry_out.write_text(json.dumps(retry, indent=2) + "\n", encoding="utf-8")
        if not args.json:
            print(retry_hint(retry, args.retry_out, cohort))
    return 0


if __name__ == "__main__":
    sys.exit(main())
