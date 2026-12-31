"""The ratchet's Python findings as one JSON object: a full scan of the tree, or what a diff adds.

Both modes measure with the engine behind ``scripts/check --only health``. A diff scan is that gate's
own comparison, so the two agree about a pull request. A full scan lists every standing
violation instead, plus one signal only the whole tree shows: functions that are copies of each other.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import os
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.code_health import gitio
from scripts.code_health.cli import diff_findings, enforcement
from scripts.code_health.config import METRIC_FIX, REDUNDANT_WAIVER, RULES_BY_ID, TARGETS, TESTS, _matches, in_scope
from scripts.code_health.measure import Measurer
from scripts.code_health.model import MODULE_SCOPE, FileMeasure, Finding
from scripts.code_health.report import apply_allows, without_waiver
from scripts.code_health.ruff_runner import resolve_ruff

DUPLICATE = "DUPLICATE_FUNCTION"
_DUPLICATE_FIX = "keep one definition in the lowest module both callers import, and import it from there"
# Shorter bodies repeat by coincidence (accessors, one-call wrappers).
_DUPLICATE_LINES = 15
# Tests stay independent on purpose, and a skill's scripts ship as a folder that cannot import another's.
_DUPLICATE_EXCLUDE = TESTS + ("skills/*", "optional-skills/*")
_CHUNK = 100
_MAX_WORKERS = 16

Copies = list[tuple[str, Finding]]  # (body hash, the finding to report if another body has it)


def _record(finding: Finding, fm: FileMeasure, seen: Counter[tuple[str, ...]]) -> dict:
    """One finding in the published shape. ``fingerprint`` has no line number, so it survives edits
    elsewhere in the file; identical violations in one function are numbered in source order."""
    comment = fm.comments.get(finding.line, "") if finding.rule == REDUNDANT_WAIVER else ""
    identity = (finding.rule, finding.path, finding.scope, fm.code_line(finding.line), comment)
    if finding.rule in METRIC_FIX or finding.rule == DUPLICATE:
        identity = (finding.rule, finding.path, finding.scope)
    seen[identity] += 1
    digest = hashlib.sha256("\0".join((*identity, str(seen[identity]))).encode("utf-8", "surrogateescape"))
    rule = RULES_BY_ID.get(finding.rule)
    record = {
        "file": finding.path,
        "line": finding.line,
        "rule": finding.rule,
        "severity": "error" if finding.blocking else "warning",
        "remediation": "mechanical" if finding.rule == REDUNDANT_WAIVER else "review",
        "scope": finding.scope,
        "message": finding.detail,
        "fix": rule.fix if rule else METRIC_FIX.get(finding.rule, _DUPLICATE_FIX),
        "fingerprint": digest.hexdigest()[:16],
    }
    if comment:  # the whole new text of `line`: the one fix a tool may apply unattended
        code, _, tail = fm.source_line(finding.line).rpartition(comment)
        record["replacement"] = f"{code}{without_waiver(comment)}{tail}"
    return record


def _standing(fm: FileMeasure) -> list[Finding]:
    """Every violation in one file, whatever its age."""
    if fm.error:
        return [Finding(fm.path, "MEASURE", MODULE_SCOPE, 1, f"could not be measured: {fm.error}")]
    found = [Finding(fm.path, metric, qual, line, f"{metric} {value} > target {TARGETS[metric]}")
             for qual, line, metrics in ((MODULE_SCOPE, 1, fm.metrics),
                                         *((u.qualname, u.line, u.metrics) for u in fm.units.values()))
             for metric, value in metrics.items() if value > TARGETS[metric]]
    for hit, lines in fm.hit_lines.items():
        rule = RULES_BY_ID[hit.rule]
        found += [Finding(fm.path, hit.rule, hit.scope, line, rule.title, blocking=rule.blocking) for line in lines]
    return found


def _copies(fm: FileMeasure) -> Copies:
    if _matches(fm.path, _DUPLICATE_EXCLUDE):
        return []
    return [(unit.body_hash, Finding(fm.path, DUPLICATE, unit.qualname, unit.line, "", blocking=False))
            for unit in fm.units.values() if unit.metrics.get("FUNC_LINES", 0) >= _DUPLICATE_LINES]


def _records(findings: Iterable[Finding], measures: dict[str, FileMeasure]) -> list[dict]:
    seen: Counter[tuple[str, ...]] = Counter()
    ordered = sorted(findings, key=lambda f: (f.path, f.line, f.rule, f.scope))
    return [_record(f, measures[f.path], seen) for f in ordered if f.allowed_reason is None]


def _scan_chunk(repo: Path, ruff: list[str], known_env: set[str], first_party: frozenset[str],
                paths: list[str]) -> tuple[int, list[dict], list[tuple[str, dict]]]:
    measures = Measurer(repo, ruff, known_env, first_party).measure(None, paths)
    findings = [f for fm in measures.values() for f in _standing(fm)]
    apply_allows(findings, measures)
    copies = [(body, _record(f, fm, Counter())) for fm in measures.values() for body, f in _copies(fm)]
    return len(measures), _records(findings, measures), copies


def _duplicates(copies: Iterable[tuple[str, dict]]) -> list[dict]:
    by_body: dict[str, list[dict]] = defaultdict(list)
    for body, record in copies:
        by_body[body].append(record)
    out = []
    for records in by_body.values():
        for record in records if len(records) > 1 else ():
            others = sorted(f"{r['file']}::{r['scope']}" for r in records if r is not record)
            out.append({**record, "message": "same body as " + ", ".join(others)})
    return out


def _judged(repo: Path) -> list[str]:
    """The tree's Python in scope that is there to read."""
    generated = gitio.generated_files(repo, None)
    return [p for p in gitio.tracked_files(repo, None) if in_scope(p) == "py" and p not in generated and (repo / p).is_file()]


def full_scan(repo: Path) -> dict:
    """Every violation in the working tree's tracked Python."""
    paths = _judged(repo)
    if not paths:
        raise RuntimeError(f"no tracked Python files under {repo}")
    shared = (repo, resolve_ruff(repo), gitio.known_env_names(repo, None), gitio.first_party_names(repo, None))
    files, findings, copies = 0, [], []
    # spawn: the same start method on every platform, and no inherited state.
    with ProcessPoolExecutor(min(_MAX_WORKERS, os.cpu_count() or 1),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        chunks = [pool.submit(_scan_chunk, *shared, paths[i:i + _CHUNK]) for i in range(0, len(paths), _CHUNK)]
        for chunk in chunks:
            count, found, bodies = chunk.result()
            files += count
            findings += found
            copies += bodies
    findings += _duplicates(copies)
    return {"files": files, "findings": sorted(findings, key=lambda f: (f["file"], f["line"], f["rule"]))}


def _python_side(change: gitio.Change) -> gitio.Change:
    """``change`` without a side that is not Python: a module renamed to TypeScript is just gone."""
    old, new = (path if path and in_scope(path) == "py" else None for path in (change.old, change.new))
    return gitio.Change(change.status if old and new else "A" if new else "D", old, new)


def diff_scan(repo: Path, base: str) -> dict:
    """What the working tree adds over ``base``. ``files`` is the Python in scope, not the changed part.

    Compared from the merge-base: against a tip that moved on, everything it fixed since would read as
    added here. No merge-base (a shallow clone) compares with ``base`` itself.
    """
    tip = gitio.resolve_rev(repo, base)
    fork = gitio.merge_base(repo, tip, "HEAD") or tip
    mode = enforcement(repo, tip)  # the maintainers' switch, never read from the tree under test
    if mode == "off":
        return {"files": len(_judged(repo)), "findings": []}
    changes = [_python_side(c) for c in gitio.changed_files(repo, fork, None)]
    findings, measures = diff_findings(repo, fork, None, changes)
    if mode != "blocking":
        for finding in findings:
            finding.blocking = False
    return {"files": len(_judged(repo)), "findings": _records(findings, measures)}
