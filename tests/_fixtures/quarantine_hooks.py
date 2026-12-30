"""Env-gated pytest collection hook for test-level quarantine (exclude / only).

Driven through environment variables set by ``scripts/run_tests_parallel.py``
(never ``-p <plugin>`` CLI flags, matching ``tests/_fixtures/pooled_hooks.py``).
When ``HERMES_TEST_QUARANTINE_MODE`` is unset or ``off``, this is a no-op.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

_MODE_ENV = "HERMES_TEST_QUARANTINE_MODE"
_IDS_ENV = "HERMES_TEST_QUARANTINE_IDS"


def _load_quarantine_spec() -> tuple[str, list[str]]:
    mode = os.environ.get(_MODE_ENV, "").strip().lower()
    if mode not in ("exclude", "only"):
        return "off", []
    raw_ids = os.environ.get(_IDS_ENV, "").strip()
    if not raw_ids:
        return mode, []
    try:
        parsed = json.loads(raw_ids)
    except ValueError:
        return "off", []
    if not isinstance(parsed, list):
        return "off", []
    return mode, [str(item) for item in parsed if isinstance(item, str) and item.strip()]


def apply_quarantine_filter(config: Any, items: list[Any]) -> None:
    """Deselect quarantined tests in ``exclude`` mode or non-quarantined tests in ``only`` mode."""
    mode, test_ids = _load_quarantine_spec()
    if mode == "off":
        return
    if mode == "exclude" and not test_ids:
        return
    # health: allow PLC0415 -- a release retry runs newer tests/ on a tree without this module
    from scripts.ci.test_quarantine import match_any_python_nodeid

    kept: list[Any] = []
    deselected: list[Any] = []
    for item in items:
        matched = bool(test_ids) and match_any_python_nodeid(item.nodeid, test_ids)
        keep = matched if mode == "only" else not matched
        (kept if keep else deselected).append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
        # Pytest exits 5 both here and for unmatched -k/-m. Leave evidence in
        # this attempt's private root only if quarantine removed the last item.
        root = os.environ.get("PYTEST_DEBUG_TEMPROOT")
        if mode == "exclude" and not kept and root:
            files = {item.nodeid.split("::", 1)[0]: {"quarantine_empty": 1} for item in deselected}
            (Path(root) / "quarantine-empty.json").write_text(json.dumps(files), encoding="utf-8")
