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
  written to a retry cohort that can be fed back to the same workers (the
  file is rewritten on every run, so it is empty once nothing is left).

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
import ipaddress
import json
import re
import shlex
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

COMPLETE = "complete"
UNRESOLVED_REASONS = ("not-run", "failed", "missing-data", "below-evidence-floor", "unrated")


class CohortError(ValueError):
    """The cohort or a result file cannot be reconciled as given."""


def normalize(name: str) -> str:
    """Case-, punctuation- and whitespace-insensitive matching key (Unicode letters and digits kept)."""
    # Marks attached to a letter can change its sound and identity (सोनी vs सैनी).
    key = []
    for char in unicodedata.normalize("NFC", str(name).casefold()):
        if char.isalnum() or (key and key[-1] != " " and unicodedata.category(char).startswith("M")):
            key.append(char)
        elif key and key[-1] != " ":
            key.append(" ")
    return "".join(key).rstrip()


def same_value(a: str, b: str) -> bool:
    """Field values differ unless equal up to case and spacing: signs and symbols are facts."""
    return " ".join(a.casefold().split()) == " ".join(b.casefold().split())


def cell(value: object) -> str:
    """One Markdown table cell: pipes escaped, line breaks folded to spaces."""
    return " ".join(str(value).split()).replace("|", "\\|")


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
    sources: dict[tuple[str, str, int, str, str], str] = field(default_factory=dict)
    maturity: str = ""
    matched_as: set[str] = field(default_factory=set)
    status: str = "not-run"
    missing: list[str] = field(default_factory=list)


def _strings(item: dict, key: str) -> tuple[str, ...]:
    values = item.get(key, [])
    if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
        raise CohortError(f"{key} must be a list of nonblank strings")
    return tuple(values)


def load_cohort(path: Path) -> Cohort:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("entities"), list):
        raise CohortError("cohort needs a list of entities")
    levels = tuple(normalize(level) for level in _strings(raw, "maturity_levels"))
    if "" in levels:
        raise CohortError("each maturity level needs letters or digits")
    entities = []
    seen: set[str] = set()
    for item in raw["entities"]:
        if not isinstance(item, dict) or not item.get("id") or not item.get("name"):
            raise CohortError(f"cohort entity needs a stable id and a name: {item!r}")
        if str(item["id"]) in seen:
            raise CohortError(f"duplicate entity id {item['id']!r}: every entity needs its own stable id")
        seen.add(str(item["id"]))
        entities.append(Entity(str(item["id"]), str(item["name"]), _strings(item, "aliases")))
    if not entities:
        raise CohortError("cohort has no entities")
    floor = raw.get("evidence_floor", 1)
    if type(floor) is not int or floor < 0:
        raise CohortError("evidence_floor must be a nonnegative integer")
    return Cohort(
        entities=tuple(entities),
        required_fields=_strings(raw, "required_fields"),
        maturity_levels=levels,
        evidence_floor=floor,
        intent=str(raw.get("intent") or ""),
    )


def build_index(cohort: Cohort) -> dict[str, str]:
    """Map every normalized id, name and alias to one stable entity id."""
    index: dict[str, str] = {}
    for entity in cohort.entities:
        for label in (entity.id, entity.name, *entity.aliases):
            key = normalize(label)
            if not key:
                raise CohortError(f"label {label!r} of {entity.id!r} has no letters or digits to match on")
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
            records.extend(json.loads(line) for line in text.split("\n") if line.strip())
    for number, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise CohortError(f"result {number} must be an object")
        if not isinstance(record.get("fields", {}), dict):
            raise CohortError(f"fields for result {number} must be an object")
        if not isinstance(record.get("sources", []), list):
            raise CohortError(f"sources for result {number} must be a list of URLs")
    return records


def _resource_path(path: str) -> str:
    """Remove literal dot segments, keeping empty segments (repeated slashes)."""
    segments = []
    for part in path.split("/")[1:]:  # HTTP authority paths are absolute or empty.
        if part == "..":
            if segments:
                segments.pop()
        elif part != ".":
            segments.append(part)
    if path.endswith(("/.", "/..")):
        segments.append("")
    return "/" + "/".join(segments)


def _resource_key(url: str) -> tuple[str, str, int, str, str]:
    """RFC 3986 syntax normalization, without decoding reserved delimiters."""
    def escape(match: re.Match) -> str:
        char = chr(int(match[1], 16))
        if char.isascii() and (char.isalnum() or char in "-._~"):
            return char
        return match[0].upper()

    # Check before urlsplit: it silently strips tabs and newlines.
    if not url.isprintable() or any(c.isspace() for c in url) or re.search(r"%(?![0-9a-fA-F]{2})", url):
        raise ValueError("invalid URL characters")
    parts = urlsplit(url)
    port = parts.port  # Validate the original port before normalizing any escapes.
    if parts.scheme not in ("http", "https"):
        raise ValueError("invalid scheme")
    escapes = re.compile(r"%([0-9a-fA-F]{2})")
    host = parts.hostname or ""
    if ":" not in host:
        host = escapes.sub(escape, host).encode("idna").decode("ascii").removesuffix(".")
    if ":" in host or re.fullmatch(r"[0-9.]+", host):
        host = ipaddress.ip_address(host).compressed
    elif len(host) > 253 or not all(
        re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?", label) for label in host.split(".")
    ):
        raise ValueError("invalid host")
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    path = _resource_path(escapes.sub(escape, parts.path))
    return parts.scheme, host.lower(), port, path, escapes.sub(escape, parts.query)


def _merge_sources(row: Row, record: dict) -> None:
    """One vote per resource across aliases and retries; display its first spelling."""
    for url in record.get("sources", []):
        trimmed = url.strip() if isinstance(url, str) else ""
        try:
            key = _resource_key(trimmed)
        except ValueError as exc:
            raise CohortError(f"source {url!r} for {record.get('entity')!r} is not an http(s) URL") from exc
        row.sources.setdefault(key, trimmed)


def _blank(value: object) -> bool:
    """No answer: None, whitespace-only text or an empty container. Zero and False are answers."""
    if isinstance(value, str):
        return not value.strip()
    return value is None or (isinstance(value, (list, tuple, dict, set)) and not value)


def _merge_ok(row: Row, record: dict, cohort: Cohort) -> None:
    row.ok += 1
    for name, value in record.get("fields", {}).items():
        if _blank(value):
            continue
        value = str(value).strip()
        previous = row.fields.setdefault(name, value)
        if not same_value(previous, value):
            row.conflicts.append(f"{name}: {previous!r} vs {value!r}")
    _merge_sources(row, record)
    maturity = str(record.get("maturity") or "")
    # A rubric level from a later result (a retry) replaces a missing or off-rubric one.
    if maturity and (not row.maturity or (_rated(maturity, cohort) and not _rated(row.maturity, cohort))):
        row.maturity = maturity


def _rated(maturity: str, cohort: Cohort) -> bool:
    return not cohort.maturity_levels or normalize(maturity) in cohort.maturity_levels


def _classify(row: Row, cohort: Cohort) -> None:
    row.missing = [name for name in cohort.required_fields if name not in row.fields]
    if not row.ok:
        row.status = "failed" if row.failed else "not-run"
    elif row.missing:
        row.status = "missing-data"
    elif len(row.sources) < cohort.evidence_floor:
        row.status = "below-evidence-floor"
    elif not _rated(row.maturity, cohort):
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
            _merge_ok(row, record, cohort)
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
        cells = (row.entity.id, row.entity.name, status, row.maturity or "—", len(row.sources),
                 ", ".join(row.missing) or "—", _note(row, cohort) or "—")
        lines.append("| " + " | ".join(cell(value) for value in cells) + " |")
    if unmatched:
        lines += ["", f"Off-cohort results (not counted): {', '.join(_unmatched_labels(unmatched))}"]
    return "\n".join(lines)


def _unmatched_labels(unmatched: list[dict]) -> list[str]:
    return sorted({str(r.get("entity") or r.get("id") or "?") for r in unmatched})


def retry_cohort(rows: list[Row], source: dict) -> dict:
    """The original cohort narrowed to unresolved entities, each tagged with why (empty when all complete)."""
    pending = {row.entity.id: row for row in rows if row.status != COMPLETE}
    entities = []
    for item in source["entities"]:
        row = pending.get(str(item["id"]))
        if row is not None:
            entities.append({**item, "retry_reason": row.status, "missing": row.missing})
    return {**source, "entities": entities}


def retry_hint(retry: dict, retry_path: Path, cohort: Cohort) -> str:
    names = [item["name"] for item in retry["entities"]]
    if not names:
        return f"\nTargeted retry: none, every entity is complete ({retry_path} cleared)"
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
    except (OSError, ValueError) as exc:  # CohortError and JSONDecodeError are ValueErrors
        print(f"cohort_table: {exc}", file=sys.stderr)
        return 2
    summary = totals(rows, records, unmatched)
    retry = retry_cohort(rows, source)
    if args.json:
        payload = {"totals": summary, "rows": [
            {"id": r.entity.id, "name": r.entity.name, "status": r.status, "maturity": r.maturity,
             "sources": list(r.sources.values()), "missing": r.missing, "fields": r.fields, "note": _note(r, cohort)}
            for r in rows], "off_cohort": _unmatched_labels(unmatched)}
        print(json.dumps(payload, indent=2))
    else:
        print(render_markdown(rows, summary, cohort, unmatched))
    if args.retry_out:
        args.retry_out.write_text(json.dumps(retry, indent=2) + "\n", encoding="utf-8")
        if not args.json:
            print(retry_hint(retry, args.retry_out, cohort))
    return 0


if __name__ == "__main__":
    sys.exit(main())
