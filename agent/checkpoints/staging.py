"""Staging arguments and vanished-path retry for ``git add -A`` in checkpoint snapshots.

A path that disappears between Git's directory walk and its stat/open (a provider deleting
its temporary folder mid-scan, issue #180139) aborts ``git add -A`` with rc=128. The add is
retried once when Git's diagnostic names such a vanished path; any other failure is returned
as is. Also builds the ``:(exclude)`` pathspecs that keep the checkpoint store itself out of
the snapshotted tree.
"""

import logging
import re
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Git's wording when `git add` met a path removed after its directory walk and before its
# stat/open. The wording differs between versions ("unable to stat" / "unable to index file").
_VANISHED_PATH_ERROR = re.compile(
    r"fatal: adding files failed|unable to index file|unable to stat", re.IGNORECASE
)
# The errno text of a path that vanished mid-scan: gone ("No such file") or replaced by a
# file/dir of the other kind ("Not a directory"). Persistent failures (Permission denied,
# File name too long, index.lock) carry neither.
_VANISHED_PATH_SIGNS = ("No such file", "Not a directory")


def _normalize_path(path_value: str) -> Path:
    """Return a canonical absolute path for checkpoint operations."""
    return Path(path_value).expanduser().resolve()


def _store_pathspecs(base: Path, working_dir) -> list[str]:
    """Pathspecs naming the checkpoint base and its ``store_lock`` file inside ``working_dir``.

    Empty when the base is outside the working directory (or is the working directory
    itself, where excluding ``.`` would stage nothing).
    """
    try:
        rel = _normalize_path(str(base)).relative_to(_normalize_path(str(working_dir)))
    except (OSError, ValueError):
        return []
    if not rel.parts:
        return []
    lock = rel.parent / f".{rel.name}.lock"
    return [rel.as_posix(), lock.as_posix()]


def _exclude_store_args(base: Path, working_dir) -> list[str]:
    """``-- :(exclude)<base> :(exclude)<lock>`` for git commands, or ``[]`` when not needed."""
    paths = _store_pathspecs(base, working_dir)
    return ["--", *(f":(exclude){p}" for p in paths)] if paths else []


def _stage_all_args(base: Path, working_dir) -> list[str]:
    """``git add -A`` that never stages the checkpoint base itself.

    With HERMES_HOME (or a profile home) as the working directory the store sits inside
    the snapshotted tree: every snapshot then staged the previous one's packfiles and
    index, the store grew by about its own size per checkpoint, and the eventual
    ``add -A`` timeout left ``indexes/<hash>.lock`` behind. Exclude the base and its
    ``store_lock`` file by pathspec, which works at any nesting depth without rewriting
    the store's ``info/exclude``.
    """
    return ["add", "-A", *_exclude_store_args(base, working_dir)]


def _is_vanished_path_error(stderr: str) -> bool:
    """Whether a failed ``git add`` lost a path mid-scan rather than hitting a real error."""
    return any(sign in stderr for sign in _VANISHED_PATH_SIGNS) and bool(
        _VANISHED_PATH_ERROR.search(stderr)
    )


def add_with_vanished_retry(
    run_git: Callable,
    add_args: list[str],
    store: Path,
    working_dir: str,
    index_file: Optional[Path],
    timeout: int,
) -> tuple[bool, str]:
    """Run a staging ``git add``, retrying once when a path vanished while it was scanned.

    A provider deleting its temporary folder mid-scan (issue #180139) should cost one retry,
    not the whole snapshot. Any other failure, or a second vanished path, is returned as is.
    ``LC_ALL=C`` pins the diagnostic wording the retry predicate reads. The first attempt's
    vanished-path failure is logged at DEBUG, so a snapshot that the retry saves does not log
    an ERROR; a failure that is not retried keeps ``run_git``'s usual ERROR.
    """
    extra_env = {"LC_ALL": "C"}
    ok, _, err = run_git(
        add_args,
        store,
        working_dir,
        timeout=timeout,
        index_file=index_file,
        extra_env=extra_env,
        quiet_if=_is_vanished_path_error,
    )
    if not ok and _is_vanished_path_error(err):
        logger.debug(
            "Checkpoint git-add retried after a path vanished during staging: %s", err
        )
        ok, _, err = run_git(
            add_args,
            store,
            working_dir,
            timeout=timeout,
            index_file=index_file,
            extra_env=extra_env,
        )
    return ok, err
