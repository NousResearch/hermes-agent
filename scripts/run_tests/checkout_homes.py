"""The run-wide backstop for a Hermes home seeded inside the repo checkout.

``tests/conftest.py``'s ``_checkout_home_guard`` sees only the in-process ``initialize_home``; a
subprocess peer, ``finish_profile_layout`` or any other seeding path still leaves an untracked
``SOUL.md`` in the checkout. Test processes run concurrently in one checkout, so only the runner
parent can tell which ``SOUL.md`` appeared during the run: it snapshots before the first file and
checks once after the last. A runner started by a test (the runner's own probe tests) leaves the
check to the outer one, which owns the checkout for the whole run.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from scripts.run_tests.precompile import read_paths

_OWNER_ENV = "HERMES_TEST_CHECKOUT_HOMES_OWNER"


def _untracked_souls(repo_root: Path) -> set[str] | None:
    """``SOUL.md`` files git does not track, ignored ones included (``tmp/``, ``.hermes/`` and
    ``profiles/`` are ignored). ``-z`` keeps a non-ASCII or newline-bearing path unquoted, read as
    bytes like the filesystem names it. None when git could not list them: an unread snapshot is never taken for
    an empty one."""
    try:
        out = subprocess.run(["git", "-C", str(repo_root), "ls-files", "-z", "--others", "--",
                              "SOUL.md", "*/SOUL.md"], capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return set(read_paths(out.stdout)) if out.returncode == 0 else None


def checkout_souls(repo_root: Path) -> set[str] | None:
    """Take ownership of the check for this run and snapshot the checkout: sets ``_OWNER_ENV`` in
    ``os.environ`` for good, so every test process (and any runner a test starts) inherits it. None
    when an outer runner already owns the check, or git could not list the files."""
    if os.environ.get(_OWNER_ENV):
        return None
    os.environ[_OWNER_ENV] = "1"
    before = _untracked_souls(repo_root)
    if before is None:
        print("warning: git could not list the checkout's untracked SOUL.md files; the seeded-home check "
              "is off for this run", file=sys.stderr, flush=True)
    return before


def remove_seeded_homes(repo_root: Path, before: set[str] | None) -> list[str]:
    """The ``SOUL.md`` files that appeared during the run: each is removed (so a rerun seeds it again
    and fails the same way) and reported. Empty when the run seeded none, does not own the check, or
    git could not list the files before or after the run (warned)."""
    if before is None:
        return []
    after = _untracked_souls(repo_root)
    if after is None:
        print("warning: git could not list the checkout's untracked SOUL.md files after the run; the "
              "seeded-home check did not run", file=sys.stderr, flush=True)
        return []
    seeded = sorted(after - before)
    for rel in seeded:
        (repo_root / rel).unlink(missing_ok=True)
    if seeded:
        print(f"\n=== ✗ tests seeded Hermes homes inside the repo checkout: {seeded} (these SOUL.md files "
              "removed). A relative home or cwd: use usefixtures('authority_cwd_in_tmp') or run the child "
              "with cwd=tmp_path ===",
              file=sys.stderr, flush=True)
    return seeded
