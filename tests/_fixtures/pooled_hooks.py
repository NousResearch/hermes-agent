"""Env-gated pytest hooks for pooled worker runs (per-file timing + shuffle).

Driven through environment variables rather than ``-p <plugin>`` CLI flags so
``hermes_cli.main`` never misreads a pytest ``-p`` token as a profile name.
"""
from __future__ import annotations

import functools
import json
import os
import random
from pathlib import Path
from typing import Any

_REPORT_PATH_ENV = "HERMES_TEST_POOLED_REPORT"
_SHUFFLE_SEED_ENV = "HERMES_TEST_SHUFFLE_SEED"

_FILE_STATS: dict[str, dict[str, Any]] = {}


@functools.cache
def _report_path() -> Path | None:
    """Read once, at the first hook (collection), before any test runs.

    A test that empties ``os.environ`` (``patch.dict(os.environ, ..., clear=True)``) would
    otherwise switch its own file's accounting off: its results go unrecorded, the file reads
    as unfinished, and any other red in the batch drags it into a solo retry as a fake flake.
    """
    raw = os.environ.get(_REPORT_PATH_ENV, "").strip()
    return Path(raw) if raw else None


def _rel_file(nodeid: str) -> str:
    return nodeid.split("::", 1)[0].replace("\\", "/")


def _entry(rel: str) -> dict[str, Any]:
    return _FILE_STATS.setdefault(
        rel,
        {
            "duration_s": 0.0,
            "collected": 0,
            "finished": 0,
            "started": False,
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "xfailed": 0,
            "xpassed": 0,
            "collect_error": 0,
            "failed_nodeids": [],
        },
    )


def record_collected_items(items: list[Any]) -> None:
    """Record how many test items were collected per file so interrupted files are detected."""
    if _report_path() is None:
        return
    counts: dict[str, int] = {}
    for item in items:
        rel = _rel_file(item.nodeid)
        counts[rel] = counts.get(rel, 0) + 1
    for rel, count in counts.items():
        _entry(rel)["collected"] = count


def maybe_shuffle_items(items: list[Any]) -> None:
    """Shuffle collected items grouped by file when ``HERMES_TEST_SHUFFLE_SEED`` is set.

    Shuffling after collection (never by interleaving CLI paths) keeps
    subdirectory ``conftest.py`` discovery intact under pytest 9.1.1 and keeps
    each file's module-scoped fixtures contiguous.
    """
    raw = os.environ.get(_SHUFFLE_SEED_ENV, "").strip()
    if not raw:
        return
    seed = int(raw) if raw.lstrip("-").isdigit() else hash(raw)
    groups: dict[str, list[Any]] = {}
    for item in items:
        groups.setdefault(_rel_file(item.nodeid), []).append(item)
    keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    reordered: list[Any] = []
    for key in keys:
        reordered.extend(groups[key])
    items[:] = reordered


def record_logreport(report: Any) -> None:
    if _report_path() is None:
        return
    rel = _rel_file(report.nodeid)
    ent = _entry(rel)
    ent["duration_s"] += float(getattr(report, "duration", 0.0) or 0.0)
    when = getattr(report, "when", "")
    outcome = getattr(report, "outcome", "")
    wasxfail = hasattr(report, "wasxfail")
    if when == "call":
        if outcome == "passed":
            ent["xpassed" if wasxfail else "passed"] += 1
        elif outcome == "failed":
            ent["failed"] += 1
            ent["failed_nodeids"].append(report.nodeid)
        elif outcome == "skipped":
            ent["xfailed" if wasxfail else "skipped"] += 1
    elif when in ("setup", "teardown"):
        if outcome == "failed":
            ent["errors"] += 1
            ent["failed_nodeids"].append(report.nodeid)
        elif outcome == "skipped" and when == "setup":
            ent["xfailed" if wasxfail else "skipped"] += 1
    if when == "teardown":
        ent["finished"] += 1
        if ent["finished"] == ent["collected"]:
            flush_pooled_report()


def record_logstart(nodeid: str) -> None:
    if _report_path() is None:
        return
    ent = _entry(_rel_file(nodeid))
    if not ent["started"]:
        ent["started"] = True
        flush_pooled_report()


def record_collectreport(report: Any) -> None:
    if _report_path() is None:
        return
    nodeid = getattr(report, "nodeid", "")
    if not nodeid:
        return
    outcome = getattr(report, "outcome", "")
    if outcome == "failed":
        ent = _entry(_rel_file(nodeid))
        ent["collect_error"] = 1
        ent["failed_nodeids"].append(nodeid)
    elif outcome == "skipped":
        ent = _entry(_rel_file(nodeid))
        ent["skipped"] += 1


def flush_pooled_report() -> None:
    path = _report_path()
    if path is None:
        return
    payload = {
        rel: {**ent, "duration_s": round(float(ent["duration_s"]), 4)}
        for rel, ent in _FILE_STATS.items()
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix(".tmp")
        staged.write_text(json.dumps(payload), encoding="utf-8")
        staged.replace(path)
    except OSError:
        pass
