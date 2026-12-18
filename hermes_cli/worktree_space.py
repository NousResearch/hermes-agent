"""The free-space gate in front of every fresh Hermes worktree, and the ways past it.

A new checkout is refused while the disk holding ``<repo>/.worktrees`` has less free than
``worktree_min_free_gb`` (the margin sessions and tools need to keep writing) plus twice the
checkout's estimated size: agents that make worktrees in a loop are how disks fill up.

- ``worktree_space_shortfall`` measures; None means go ahead (also when the check is off or the
  free space cannot be read: the gate fails open).
- ``shortfall_summary`` / ``shortfall_message`` are the one copy of the refusal: what happened in
  plain words, then the exact commands that get past it.
- ``resolve_shortfall`` is the launch-time resolver: on a terminal it offers to free space now,
  create the worktree anyway or cancel; without one it prints the refusal and says no.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import textwrap
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_GB = 1024 ** 3
_DEFAULT_MIN_FREE_GB = 2
_UNKNOWN_BLOB_BYTES = 64 * 1024  # a blob a partial clone lacks, when no present blob gives a mean


@dataclass(frozen=True)
class WorktreeSpaceShortfall:
    path: str
    free_bytes: int
    checkout_bytes: int
    floor_bytes: int

    @property
    def need_bytes(self) -> int:
        return self.floor_bytes + 2 * self.checkout_bytes

    def as_detail(self) -> dict:
        return {"path": self.path, "free_bytes": self.free_bytes, "need_bytes": self.need_bytes,
                "checkout_bytes": self.checkout_bytes, "floor_bytes": self.floor_bytes}


def _floor_bytes() -> int:
    from hermes_cli.config import load_config_readonly
    raw = load_config_readonly().get("worktree_min_free_gb", _DEFAULT_MIN_FREE_GB)
    try:
        return int(float(raw) * _GB)
    except (TypeError, ValueError):
        logger.debug("worktree_min_free_gb=%r is not a number; using %s", raw, _DEFAULT_MIN_FREE_GB)
        return _DEFAULT_MIN_FREE_GB * _GB


def _existing_dir(path: Path) -> Path:
    while not path.is_dir() and path != path.parent:
        path = path.parent
    return path


def _free_bytes(lanes_dir: Path) -> Optional[int]:
    where = _existing_dir(lanes_dir)
    try:
        return shutil.disk_usage(where).free
    except OSError as exc:
        logger.debug("worktree space: cannot read free space at %s: %s", where, exc)
        return None


def _checkout_bytes(repo_root: str, ref: str) -> int:
    """Sum of the blob sizes at *ref* (what checking it out writes); 0 when git cannot say (also
    for a ref not here yet: the floor alone gates).

    Never fetches: a partial clone lazily fetches a blob it lacks just to print its size, onto
    the disk being measured. With lazy fetch off git prints no size for it, so it counts at the
    mean size of the blobs that are here (``_UNKNOWN_BLOB_BYTES`` when none are). A git too old
    for ``--no-lazy-fetch`` (before 2.44) fails the call: 0, and the floor alone gates."""
    from hermes_cli._subprocess_compat import workspace_git
    guarded = workspace_git(repo_root)
    if guarded is None:
        return 0
    try:
        out = subprocess.run([guarded.git, "--no-lazy-fetch", "ls-tree", "-r", "-l", "-z", "--end-of-options", ref],
                             cwd=repo_root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
                             stdin=subprocess.DEVNULL, env=guarded.env, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("worktree space: git ls-tree failed in %s: %s", repo_root, exc)
        return 0
    if out.returncode != 0:
        return 0
    known, unknown = [], 0
    for entry in out.stdout.split("\0"):
        fields = entry.split("\t", 1)[0].split()
        if len(fields) == 4 and fields[1] == "blob":
            if fields[3].isdigit():
                known.append(int(fields[3]))
            else:  # "BAD": not in this partial clone
                unknown += 1
    return sum(known) + unknown * (sum(known) // len(known) if known else _UNKNOWN_BLOB_BYTES)


def worktree_space_shortfall(repo_root: str, ref: str = "HEAD",
                             lanes_dir: Optional[str] = None) -> Optional[WorktreeSpaceShortfall]:
    """How far the disk under *lanes_dir* (default ``<repo_root>/.worktrees``) is from room for
    one more checkout of *ref* (the branch or base the new tree starts from), or
    None when there is room, the check is off (``worktree_min_free_gb`` <= 0) or free space
    cannot be read. Below the floor alone it refuses without sizing the checkout."""
    floor = _floor_bytes()
    if floor <= 0:
        return None
    lanes = Path(lanes_dir) if lanes_dir else Path(repo_root) / ".worktrees"
    free = _free_bytes(lanes)
    if free is None:
        return None
    checkout = 0 if free < floor else _checkout_bytes(repo_root, ref)
    shortfall = WorktreeSpaceShortfall(str(_existing_dir(lanes)), free, checkout, floor)
    return shortfall if free < shortfall.need_bytes else None


def _size(n: int) -> str:
    if n >= _GB:
        return f"{n / _GB:.1f}".removesuffix(".0") + " GB"
    return f"{max(1, round(n / 1024 ** 2))} MB" if n else "0 MB"


def shortfall_summary(s: WorktreeSpaceShortfall) -> str:
    """What happened, without any command: for every surface."""
    checkout = (f"A new worktree of this repo needs about {_size(s.checkout_bytes)}, and Hermes keeps"
                if s.checkout_bytes else "Hermes keeps")
    return (f"Not creating a worktree: {s.path} is on a disk with {_size(s.free_bytes)} free. {checkout} "
            f"{_size(s.floor_bytes)} free so sessions and tools can still write.")


def shortfall_message(s: WorktreeSpaceShortfall, *, anyway: str = "run hermes without -w") -> str:
    """The refusal a terminal prints: ``shortfall_summary`` plus the ways past it. *anyway* is the
    surface's own way to go ahead without the margin."""
    from hermes_constants import profile_cli_selector
    sel = profile_cli_selector()
    return "\n".join([
        shortfall_summary(s),
        "To get past this:",
        f"  - free space: hermes {sel}worktree prune --emergency  (deletes dependency folders and idle worktrees"
        " Hermes made; no work is lost)",
        f"  - lower or turn off the margin: hermes {sel}config set worktree_min_free_gb 0",
        f"  - or {anyway}",
    ])


def _wrapped(text: str) -> str:
    """*text* folded to the terminal: the curses list cuts description lines at its edge."""
    width = max(40, shutil.get_terminal_size().columns - 4)
    return "\n".join(textwrap.fill(line, width, subsequent_indent="    " if line.startswith("  -") else "")
                     for line in text.splitlines())


def _free_space_now(repo_root: str) -> None:
    """The same reclaim as ``hermes worktree prune --emergency``, run in this process."""
    from hermes_cli.worktree_cmd import cmd_worktree
    cmd_worktree(argparse.Namespace(repo=repo_root, emergency=True, dry_run=False))


_CHOICES = ["Free space now (hermes worktree prune --emergency)",
            "Create the worktree anyway (this time only)",
            "Cancel"]
_FREE, _ANYWAY, _CANCEL = range(3)


def resolve_shortfall(repo_root: str, ref: str = "HEAD", *, anyway: str = "run hermes without -w") -> bool:
    """True when a fresh worktree of *repo_root* checking out *ref* may be created. On a terminal
    a shortfall is put to the user (free space and re-measure / create anyway / cancel, the
    default, also on Esc and Ctrl-C); otherwise it is printed to stderr, with *anyway* as the
    way past it without the margin, and refused. Call it on the main thread before any
    full-screen UI owns the terminal."""
    s = worktree_space_shortfall(repo_root, ref)
    if s is None:
        return True
    # A gateway worker rebuilding a removed tree must never open a curses prompt.
    if threading.current_thread() is not threading.main_thread() or not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(shortfall_message(s, anyway=anyway), file=sys.stderr)
        return False
    from hermes_cli.curses_ui import curses_radiolist
    while s is not None:
        print(f"\n{shortfall_message(s)}")
        choice = curses_radiolist("Not enough disk space for a new worktree", list(_CHOICES), _CANCEL,
                                  cancel_returns=_CANCEL, description=_wrapped(shortfall_message(s)))
        if choice == _ANYWAY:
            return True
        if choice != _FREE:
            print("Cancelled: no worktree was created.")
            return False
        before = s.free_bytes
        _free_space_now(repo_root)
        s = worktree_space_shortfall(repo_root, ref)
        after = s.free_bytes if s else _free_bytes(Path(repo_root) / ".worktrees") or 0
        print(f"\nFreed {_size(max(0, after - before))}; {_size(after)} free now.")
    return True


def anyway_flag(rest: str) -> tuple[bool, str]:
    """``/worktree new`` arguments -> (``--anyway`` given, the rest without it)."""
    tokens = rest.split()
    return "--anyway" in tokens, " ".join(t for t in tokens if t != "--anyway")


__all__ = ["WorktreeSpaceShortfall", "anyway_flag", "resolve_shortfall", "shortfall_message",
           "shortfall_summary", "worktree_space_shortfall"]
