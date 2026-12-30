"""Quarantine-manifest and JUnit flake-report helpers for the parallel test runner."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scripts.ci.junit_collector import JUnitCollector


def add_quarantine_and_junit_arguments(parser: argparse.ArgumentParser) -> None:
    """Register quarantine-manifest and JUnit XML options (env defaults read and popped once)."""
    env_mode = os.environ.pop("HERMES_TEST_QUARANTINE_MODE", "").strip().lower() or "off"
    env_manifest = os.environ.pop("HERMES_TEST_QUARANTINE_MANIFEST", "").strip() or None
    env_junit = os.environ.pop("HERMES_TEST_JUNIT_XML", "").strip() or None
    os.environ.pop("HERMES_TEST_QUARANTINE_IDS", None)
    parser.add_argument(
        "--quarantine-mode",
        choices=("off", "exclude", "only"),
        default=env_mode if env_mode in ("off", "exclude", "only") else "off",
        help="Quarantine handling: off (default), exclude (blocking pass), or only (non-blocking quarantine pass).",
    )
    parser.add_argument(
        "--quarantine-manifest",
        default=env_manifest,
        help="Path to quarantined_tests.json (default: scripts/ci/quarantined_tests.json).",
    )
    parser.add_argument(
        "--junit-xml",
        default=env_junit,
        help="Write a merged JUnit XML report (including retry flakes) to this path.",
    )


def apply_quarantine_selection(
    files: list[Path], args: argparse.Namespace, repo_root: Path,
) -> tuple[list[Path], list[str], bool]:
    """Apply manifest-driven quarantine selection; returns ``(files, child_ids, skip_run)``."""
    mode = getattr(args, "quarantine_mode", "off")
    if mode == "off":
        return files, [], False
    # Kept lazy: standalone runner tests copy scripts/run_tests/ without scripts/ci/test_quarantine.py.
    from scripts.ci.test_quarantine import DEFAULT_MANIFEST, load_entries, select_python_files

    raw_manifest = getattr(args, "quarantine_manifest", None)
    manifest_path = Path(raw_manifest) if raw_manifest else (repo_root / DEFAULT_MANIFEST)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    if not manifest_path.is_file():
        if mode == "only":
            print(f"No quarantine manifest at {manifest_path}; skipping quarantine pass.", flush=True)
            return [], [], True
        return files, [], False
    entries = load_entries(manifest_path, suite="python", repo_root=repo_root, strict=False)
    selected, active_ids = select_python_files(files, repo_root, entries, mode)
    if mode == "only" and not selected:
        print("No quarantined python tests in manifest; skipping quarantine pass.", flush=True)
        return [], [], True
    if mode == "exclude" and active_ids:
        print(f"note: quarantine excludes {len(active_ids)} test(s) from this blocking run.", flush=True)
    elif mode == "only":
        if getattr(args, "junit_xml", None) and getattr(args, "generate_slices", None) is None:
            # Unreadable until the pass ends: the watchdog counts a pass cut off by its timeout as missing.
            report = Path(args.junit_xml)
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_bytes(b"")
        print(
            f"note: quarantine pass running {len(selected)} file(s) for "
            f"{len(active_ids)} quarantined python selector(s).",
            flush=True,
        )
    return selected, active_ids, False


def unfinished_files(failures: list[tuple[Path, str, dict[str, int]]]) -> int:
    """How many failed files ended before pytest could report all their tests: killed, timed out, not importable,
    or gone without writing their JUnit report."""
    unfinished = ("crashed", "timed_out", "collect_error", "no_report")
    return sum(any(s.get(k) for k in unfinished) for _file, _output, s in failures)


def create_junit_collector(args: argparse.Namespace) -> JUnitCollector | None:
    """Create the shared JUnit XML collector when ``--junit-xml`` is enabled."""
    if not getattr(args, "junit_xml", None):
        return None
    # Kept lazy: standalone runner tests copy scripts/run_tests/ without scripts/ci/junit_collector.py.
    from scripts.ci.junit_collector import JUnitCollector

    return JUnitCollector(suite_name="hermes-python")
