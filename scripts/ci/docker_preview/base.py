"""The release a preview build counts as, and the version its install stamp carries.

The base is the highest final release (``STABLE_TAG_RE``) reachable from the merge-base
of main and the PR head, so a release tag pushed onto a PR-only commit never moves it.
The stamped version is what ``scripts/releases/distance.py`` writes for the head:
``<release>+<distance>.g<sha7>``, or exactly ``X.Y.Z`` when the head is the release
commit itself (distance 0).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from scripts.releases.distance import dev_version, highest_release

# A local merge-base answers in well under a second; a hung git must not hold the workflow job.
_GIT_TIMEOUT_SECONDS = 60


def base_release(repo: Path, head: str, main_ref: str = "origin/main") -> str:
    """``X.Y.Z`` of the highest final release reachable from ``git merge-base <main_ref> <head>``.

    Raises ``NoReleaseTag`` when no final release is reachable from there.
    """
    merge_base = subprocess.check_output(
        ["git", "merge-base", main_ref, head],
        cwd=repo,
        text=True,
        encoding="utf-8",
        timeout=_GIT_TIMEOUT_SECONDS,
    ).strip()
    return highest_release(repo, merge_base)


def dev_version_at(repo: Path, head: str) -> str:
    """The version ``scripts/releases/distance.py`` stamps at ``head``; ``NoReleaseTag`` if none."""
    return dev_version(repo, head)
