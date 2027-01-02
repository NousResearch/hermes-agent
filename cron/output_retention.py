"""Retention for per-run cron output (`cron/output/<job>/<timestamp>.md`).

Lives outside :mod:`cron.jobs` so the already-oversized store module does not grow with every
retention tweak; ``cron.jobs`` re-exports these callables.
"""

import logging
import time
from pathlib import Path

import contextlib

logger = logging.getLogger(__name__)

# A run SIGKILLed (OOM, hard kill) between mkstemp and the publish rename leaves
# atomic_write_text's staging file behind. It is crash garbage, not a run output, so the sweep
# rides along with the retention prune. An hour is far beyond any live write, so a concurrent
# writer's temp file is never touched (#179581).
OUTPUT_TMP_MAX_AGE_SECONDS = 3600


def prune_job_output(job_output_dir: Path, keep: int) -> int:
    """Remove the oldest ``*.md`` run-output files beyond *keep*; returns count deleted. Filenames
    are timestamps, so a reverse lexical sort is newest-first. Non-positive *keep* disables pruning;
    failures are swallowed so they can never break output saving. Stale ``.output_*.tmp`` crash
    residue is swept first, even when retention is disabled."""
    prune_stale_output_temps(job_output_dir)
    if keep <= 0:
        return 0
    try:
        files = sorted(
            (f for f in job_output_dir.glob("*.md") if f.is_file()),
            key=lambda f: f.name, reverse=True)
    except OSError:
        return 0
    deleted = 0
    for stale in files[keep:]:
        try:
            stale.unlink()
            deleted += 1
        except OSError as exc:
            logger.debug("Failed to prune cron output %s: %s", stale.name, exc)
    return deleted


def prune_stale_output_temps(job_output_dir: Path) -> None:
    """Unlink interrupted-write staging files (temp prefix ``.output_``, suffix ``.tmp``) older
    than ``OUTPUT_TMP_MAX_AGE_SECONDS``. Symlinks and non-files are skipped; unlink races and
    platform locks are swallowed like every other retention failure."""
    cutoff = time.time() - OUTPUT_TMP_MAX_AGE_SECONDS
    try:
        entries = list(job_output_dir.glob(".output_*.tmp"))
    except OSError:
        return
    for stale in entries:
        with contextlib.suppress(OSError):
            if stale.is_symlink() or not stale.is_file():
                continue
            if stale.stat().st_mtime < cutoff:
                stale.unlink()
                logger.debug("Pruned stale cron output temp %s", stale.name)
