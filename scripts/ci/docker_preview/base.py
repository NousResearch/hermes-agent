"""The release a preview build counts as, and the version its install stamp carries.

The base is the highest final release (``version_from_tag``) reachable from the merge-base
of main and the PR head, so a release tag pushed onto a PR-only commit never moves it.
The stamped version is what ``scripts/releases/distance.py`` computes for a checkout of the
head: ``<release>+<distance>.g<sha7>``, or exactly ``X.Y.Z`` when the head is the release
commit itself (distance 0). Every function works on a bare repository too.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from scripts.releases.versioning import version_from_tag

# A local merge-base answers in well under a second; a hung git must not hold the workflow job.
_GIT_TIMEOUT_SECONDS = 60


class NoReleaseTag(ValueError):
    """The revision reaches no final release tag, so there is no base to count from."""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=repo, text=True, encoding="utf-8", timeout=_GIT_TIMEOUT_SECONDS
    ).strip()


def highest_release(repo: Path, rev: str) -> str:
    """``X.Y.Z`` of the highest final release tag reachable from ``rev``."""
    tags = [line for line in _git(repo, "tag", "--merged", rev, "--list", "v[0-9]*").splitlines() if line]
    releases = [version for version in (version_from_tag(tag) for tag in tags) if version]
    if not releases:
        raise NoReleaseTag(f"no release tag reachable from {rev}")
    return max(releases, key=lambda value: [int(part) for part in value.split(".")])


def base_release(repo: Path, head: str, main_ref: str = "origin/main") -> str:
    """``X.Y.Z`` of the highest final release reachable from ``git merge-base <main_ref> <head>``.

    Raises ``NoReleaseTag`` when no final release is reachable from there.
    """
    return highest_release(repo, _git(repo, "merge-base", main_ref, head))


def distance_at(repo: Path, head: str) -> int:
    """Commits from the highest release reachable from ``head`` to ``head``."""
    return int(_git(repo, "rev-list", "--count", f"v{highest_release(repo, head)}..{head}"))


def dev_version_at(repo: Path, head: str) -> str:
    """The version ``scripts/releases/distance.py`` stamps at ``head``; ``NoReleaseTag`` if none."""
    version = highest_release(repo, head)
    distance = distance_at(repo, head)
    if distance == 0:
        return version
    return f"{version}+{distance}.g{_git(repo, 'rev-parse', '--short=7', head)}"


def commit_date(repo: Path, head: str) -> int:
    """The committer date of ``head`` in Unix seconds, as the install stamp records it."""
    return int(_git(repo, "log", "-1", "--format=%ct", head))
