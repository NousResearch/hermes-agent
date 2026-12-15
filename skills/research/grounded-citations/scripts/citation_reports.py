"""Report scope for the grounded-citations ledger.

A report keeps its ledger and a private manifest in ``DIR/.citations/``.
Parallel writers get their own fragment ledgers there; ``merge_fragments``
folds them into the report ledger by normalized source, ``rewrite_worker_draft``
converts a worker draft to the merged ids exactly once, and ``publish`` writes
one reader-safe document after verifying it privately.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import citation_provenance as provenance
from citation_ledger import (
    CITE_RE,
    SCHEMA_VERSION,
    LedgerLock,
    add_sources,
    cited_ids,
    draft_lines,
    load_ledger,
    match_key,
    render_sources,
    save_ledger,
    strip_sources_block,
    update_entries,
    verify_text,
    write_atomic,
)

_REPORT_DIR = ".citations"
_WORKER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def report_store(report: str | Path) -> Path:
    """The private per-report directory holding ledger, manifest and fragments."""
    return Path(report).expanduser() / _REPORT_DIR


def report_ledger_path(report: str | Path, worker: str | None = None) -> Path:
    if worker is None:
        return report_store(report) / "ledger.json"
    if not _WORKER_RE.match(worker):
        raise SystemExit("error: --worker takes letters, digits, '.', '_' or '-'")
    return report_store(report) / "fragments" / f"{worker}.json"


def _manifest_path(report: str | Path) -> Path:
    return report_store(report) / "manifest.json"


def report_lock(report: str | Path) -> LedgerLock:
    """Serialize the entire command, including manifest creation and draft publication.

    Always acquire this before individual ledger locks. Other reports and the
    profile ledger have independent locks.
    """
    store = report_store(report)
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    store.chmod(0o700)
    return LedgerLock(_manifest_path(report))


def ensure_report(report: str | Path) -> dict[str, Any]:
    """Create the report's private store on first use; return its manifest."""
    store = report_store(report)
    (store / "fragments").mkdir(parents=True, exist_ok=True)
    path = _manifest_path(report)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if "pending_reset" in manifest:
            _finish_reset(report, manifest)
        return manifest
    manifest = {"version": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "merges": {}, "rewritten": {}}
    save_ledger(path, manifest)
    return manifest


def reset_report(report: str | Path, worker: str | None) -> None:
    """Start a new generation under the report lock. Never touch a draft."""
    manifest = ensure_report(report)
    # Persist intent first: after an interruption, the next command completes
    # the reset before it can reuse ids or merge a previous generation.
    fragments = []
    if worker is None:
        for frag in (report_store(report) / "fragments").glob("*.json"):
            # Do not treat an unrelated JSON document as a disposable ledger.
            report_ledger_path(report, frag.stem)
            load_ledger(frag)
            fragments.append(frag.stem)
    manifest["pending_reset"] = {"worker": worker, "fragments": fragments}
    save_ledger(_manifest_path(report), manifest)
    _finish_reset(report, manifest)


def _finish_reset(report: str | Path, manifest: dict[str, Any]) -> None:
    pending = manifest.pop("pending_reset")
    worker = pending["worker"]
    paths = [report_ledger_path(report, worker)]
    if worker is None:
        paths.extend(report_ledger_path(report, name) for name in pending["fragments"])
        manifest.update(generation=manifest.get("generation", 0) + 1, merges={}, rewritten={})
    else:
        manifest["merges"].pop(worker, None)
        manifest["rewritten"] = {
            k: v for k, v in manifest["rewritten"].items() if v["worker"] != worker
        }
    for path in paths:
        with LedgerLock(path):
            save_ledger(path, {"version": SCHEMA_VERSION, "sources": []})
    save_ledger(_manifest_path(report), manifest)


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def _merge_list(target: dict[str, Any], key: str, items: list[dict[str, Any]], ident: Callable[[dict[str, Any]], Any]) -> None:
    have = {ident(x) for x in target.get(key, [])}
    for item in items:
        if ident(item) not in have:
            target.setdefault(key, []).append(item)
            have.add(ident(item))


def _annotations(record: dict[str, Any], local_map: dict[int, int], *fields: str) -> dict[str, Any]:
    """Only worker-authored annotations contain local ids, never source text or quotes."""
    result = record.copy()
    for field in fields:
        if record.get(field):
            parts = []
            for prose, url in provenance.annotation_parts(record[field]):
                rewritten, unknown = rewrite_citations(prose, local_map)
                if unknown:
                    raise SystemExit(f"error: worker {field} cites unassigned ids: {unknown}")
                parts.extend((rewritten, url))
            result[field] = "".join(parts)
    return result


def _merge_entry(by_id: dict[int, dict[str, Any]], src: dict[str, Any], local_map: dict[int, int]) -> None:
    target = by_id[local_map[src["id"]]]
    src = _annotations(src, local_map, "origin_reason")
    if src.get("class"):
        src["class"] = _annotations(src["class"], local_map, "reason")
    reads = [
        _annotations(event, local_map, "note") if provenance.authored_note(event) else event
        for event in src.get("reads", [])
    ]
    _merge_list(target, "reads", reads, provenance.read_identity)
    _merge_list(target, "quotes", src.get("quotes", []), lambda q: match_key(q.get("text", "")))
    for key in ("class", "kind", "alias", "path"):
        if key in src and key not in target:
            target[key] = src[key]
    origin = src.get("origin")
    if origin is not None:
        # Join whole groups, not individual edges. A reversed pair is already
        # connected, and reparenting just the copy would split its old group.
        copy_root = provenance.origin_root(by_id, target["id"])
        root = provenance.origin_root(by_id, local_map[origin])
        if root != copy_root:
            provenance.set_origin(by_id, [copy_root], root, src["origin_reason"])


def _merge_claims(data: dict[str, Any], claims: list[dict[str, Any]], local_map: dict[int, int]) -> None:
    existing = data.setdefault("claims", [])
    seen = {(c["text"], tuple(c["accounts"])): c for c in existing}
    for raw in claims:
        claim = _annotations(raw, local_map, "text", "reason", "resolution")
        accounts = sorted({local_map[a] for a in claim.get("accounts", []) if a in local_map})
        key = (claim["text"], tuple(accounts))
        if claim.get("resolved_by") is not None:
            claim["resolved_by"] = local_map[claim["resolved_by"]]
        current = seen.get(key)
        if current is None:
            seen[key] = {**claim, "id": f"C{len(existing) + 1}", "accounts": accounts}
            existing.append(seen[key])
        elif current["status"] == "unresolved" and claim["status"] == "resolved":
            # Replaying a fragment must not override a decision already made in the report.
            current.update(status="resolved", resolved_by=claim["resolved_by"], resolution=claim["resolution"])


def merge_fragments(report: str | Path) -> dict[str, dict[int, int]]:
    """Fold every worker fragment into the report ledger by normalized source.

    Returns ``{worker: {local id: report id}}``.  Re-running is a no-op: the
    same URL always lands on the same report id.
    """
    ensure_report(report)
    canonical = report_ledger_path(report)
    mapping: dict[str, dict[int, int]] = {}
    for frag in sorted((report_store(report) / "fragments").glob("*.json")):
        fdata = load_ledger(frag)
        if not fdata["sources"]:
            continue
        frag_sources = sorted(fdata["sources"], key=lambda s: s["id"])
        local_map: dict[int, int] = {}
        for s in frag_sources:
            entry = add_sources(canonical, [s["url"]], title=s.get("title") or None, accessed=s.get("accessed"))[0]
            local_map[s["id"]] = entry["id"]

        def mutate(data: dict[str, Any], frag_sources=frag_sources, fdata=fdata, local_map=local_map) -> None:
            by_id = {e["id"]: e for e in data["sources"]}
            for s in frag_sources:
                _merge_entry(by_id, s, local_map)
            _merge_claims(data, fdata.get("claims", []), local_map)

        update_entries(canonical, mutate)
        mapping[frag.stem] = local_map
    manifest = ensure_report(report)
    manifest["merges"] = {w: {str(k): v for k, v in m.items()} for w, m in mapping.items()}
    save_ledger(_manifest_path(report), manifest)
    return mapping


def rewrite_citations(text: str, local_map: dict[int, int]) -> tuple[str, list[int]]:
    """Map every ``[n]`` to its merged id in one pass (no chained remaps)."""
    unknown: set[int] = set()

    def sub(m: re.Match[str]) -> str:
        local = int(m.group(1))
        if local not in local_map:
            unknown.add(local)
            return m.group(0)
        return f"[{local_map[local]}]"

    lines = draft_lines(text.splitlines(keepends=True))
    rewritten = "".join(CITE_RE.sub(sub, line) if visible else line for line, visible in lines)
    return rewritten, sorted(unknown)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rewrite_worker_draft(report: str | Path, worker: str, draft: Path, local_map: dict[int, int]) -> str:
    """Rewrite one worker draft in place, once per draft path.

    The manifest records the draft itself, not its contents: after the first
    conversion its ``[n]`` are report ids, and converting again (edited or
    not) would remap them a second time onto other sources.
    """
    manifest = ensure_report(report)
    # Use one identity for the manifest, the read and the atomic replace. Replacing
    # a symlink itself would give the very next call a different manifest key.
    target = draft.resolve(strict=True)
    key = str(target)
    records = manifest.setdefault("rewritten", {})
    record = records.get(key)
    if record and "pending" not in record:
        return f"{draft.name}: already rewritten to report ids ({record['worker']}, {record['at']}); left unchanged"
    text = target.read_text(encoding="utf-8")
    before = _digest(text)
    if record:
        pending = record["pending"]
        if before == pending["after"]:
            del record["pending"]
            save_ledger(_manifest_path(report), manifest)
            return f"{draft.name}: already rewritten to report ids; recovered interrupted save"
        if before != pending["before"] or worker != record["worker"]:
            raise SystemExit(f"error: {draft.name}: interrupted rewrite; check the draft's citation ids before retrying")
    new_text, unknown = rewrite_citations(text, local_map)
    if unknown:
        raise SystemExit(
            f"error: {draft.name} cites ids that {worker}'s fragment never assigned: "
            + ", ".join(f"[{i}]" for i in unknown)
        )
    # Journal intent before replacing the draft. Hashes distinguish the two
    # crash windows only; after commit even edited drafts are never renumbered.
    intent = {"before": before, "after": _digest(new_text)}
    if record and record["pending"] != intent:
        raise SystemExit(f"error: {draft.name}: id mapping changed during interrupted rewrite")
    records[key] = {"worker": worker, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "pending": intent}
    save_ledger(_manifest_path(report), manifest)
    write_atomic(target, new_text)
    del records[key]["pending"]
    save_ledger(_manifest_path(report), manifest)
    return f"{draft.name}: citations rewritten to report ids"


# ---------------------------------------------------------------------------
# Publication
# ---------------------------------------------------------------------------


def _appendix_refs(data: dict[str, Any], cited: set[int]) -> set[int]:
    """Ids the limitations appendix names beyond the prose: origins and open-claim accounts."""
    by_id = {s["id"]: s for s in data["sources"]}
    refs = {provenance.origin_root(by_id, i) for i in cited if i in by_id}
    # Read the authored fields, not formatted output: a trailing [n] becomes
    # [n]: in a claim heading, and error diagnostics can contain literal [n].
    annotations = []
    for sid in cited & by_id.keys():
        source = by_id[sid]
        if source.get("origin_reason"):
            annotations.append(source["origin_reason"])
        if not provenance.fully_read(source):
            annotations.extend(e["note"] for e in source.get("reads", []) if e.get("note") and provenance.authored_note(e))
    for claim in data.get("claims", []):
        if claim.get("status") != "resolved":
            refs.update(claim["accounts"])
            annotations.extend((claim["text"], claim["reason"]))
    for annotation in annotations:
        for prose, _ in provenance.annotation_parts(annotation):
            refs.update(cited_ids(prose))
    return refs


def _reader_safe(source: dict[str, Any]) -> dict[str, Any]:
    safe = {**source, "url": provenance.redact_url(source["url"]), "title": provenance.redact_text(source.get("title") or "")}
    if source.get("alias"):
        safe["alias"] = provenance.redact_text(source["alias"])
    safe["quotes"] = [{**q, "text": provenance.redact_text(q.get("text", ""))} for q in source.get("quotes", [])]
    return safe


def compose_publication(
    data: dict[str, Any], draft_text: str, style: str, limitations: bool, receipt: bool, redact: bool = True
) -> str:
    """The shareable document; ``redact=False`` keeps ledger values for verification."""
    cited = cited_ids(draft_text)
    appendix = provenance.render_limitations(data, only=cited) if limitations else ""
    listed = cited | (_appendix_refs(data, cited) if appendix else set())
    sources = sorted(data["sources"], key=lambda s: s["id"])
    body = strip_sources_block(draft_text).rstrip("\n")
    if redact:
        sources = [_reader_safe(s) for s in sources]
        body = provenance.redact_text(body)
    parts = [body]
    if block := render_sources(sources, style=style, only=listed):
        parts.append(block)
    if appendix:
        parts.append(appendix)
    if receipt and (page := provenance.render_receipt(data, cited=cited)):
        parts.append(page)
    return "\n\n".join(parts) + "\n"


def publish(
    data: dict[str, Any], draft_text: str, out: Path, style: str, limitations: bool, receipt: bool
) -> list[str]:
    """Verify the document privately, then atomically replace ``out`` with its
    reader-safe form.  Returns the verification errors; on any, ``out`` is untouched."""
    sources = sorted(data["sources"], key=lambda s: s["id"])
    private = compose_publication(data, draft_text, style, limitations, receipt, redact=False)
    code, errors, _ = verify_text(private, sources)
    if code:
        return errors
    shared = compose_publication(data, draft_text, style, limitations, receipt)
    if CITE_RE.findall(strip_sources_block(shared)) != CITE_RE.findall(strip_sources_block(private)):
        return ["redaction would change the draft's citations; move the citation away from the local path"]
    write_atomic(out, shared)
    return []
