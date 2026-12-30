"""Outcome notices no terminal showed: kept in the home and delivered once, to the next turn someone
sees (:func:`claim_kept_notices`), or deferred to the startup-warning sink.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)


def defer_startup_notice(message: str, *, log: bool = True, home: Path | None = None) -> None:
    """Hand *message* to the active home's next turn someone sees (:func:`claim_kept_notices`), once.
    For boot-path work that runs before any agent exists. *log* False: the caller already logged it."""
    if log:
        logger.warning(message)
    keep_startup_notice(message, home=home)


def keep_startup_notice(message: str, *, home: Path | None = None) -> bool:
    """:func:`defer_startup_notice` without the log line, answering whether *message* was kept (False:
    unwritable home or lock timeout), for a caller that records what the user has been told."""
    if home is None:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home())
    return _queue_notice(Path(home), message)


def _notice_file(home: Path) -> Path:
    return home / "cache" / "left-core-notices.jsonl"


@contextmanager
def _notices_locked(home: Path):
    """The cross-process lock every append and claim of *home*'s kept notices holds: an append never lands
    in a file a claimant already read, and a claimant never reads a half-written line."""
    import threading
    from hermes_cli.auth import _file_lock
    path = _notice_file(home)
    # A fresh holder: the helper's per-thread reentrancy must never skip one home's lock inside another's.
    with _file_lock(path.with_name(f"{path.name}.lock"), threading.local(), 5.0,
                    f"Timed out waiting for the left-core notice lock ({path})"):
        yield path


def _queue_notice(home: Path, message: str) -> bool:
    """Keep *message* for *home*'s next watched turn in ANY process (:func:`_claim_notices`): the process that
    produced it (a CLI resolving the provider, a gateway start) often runs no agent for that home itself.
    A line already kept is not kept again: every start with ``allow_lazy_installs`` off reports the same row."""
    import json
    line = json.dumps(message)
    try:
        with _notices_locked(home) as path:
            if path.exists() and line in path.read_text(encoding="utf-8-sig").splitlines():
                return True
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return True
    except OSError as exc:  # unwritable home or lock timeout: the outcome is still logged
        logger.debug("left-core notice not kept for %s: %s", home, exc)
        return False


def drop_kept_notices(match, *, home: Path | None = None) -> int:
    """Remove every kept notice ``match(message)`` accepts, under the notice lock; returns how many.

    For a notice a later pass made obsolete — the gateway queueing "needs your review" for a plugin pin
    and then applying that pin on a later check: the line would otherwise sit in the queue and reach the
    next turn someone sees as a review there is nothing left to do about. Lines that are not Hermes'
    own JSON strings are kept as they are, and a home with nothing queued takes no lock.
    """
    import json

    if home is None:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home())
    home = Path(home)
    if not _notice_file(home).exists():  # the common case: no lock taken
        return 0
    try:
        with _notices_locked(home) as path:
            if not path.exists():  # another claimant took them first
                return 0
            kept: list[str] = []
            dropped = 0
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                try:
                    message = str(json.loads(line))
                except ValueError:  # a line from outside Hermes: kept as it is
                    kept.append(line)
                    continue
                if match(message):
                    dropped += 1
                else:
                    kept.append(line)
            if not dropped:
                return 0
            if kept:
                from utils import atomic_write_text
                atomic_write_text(path, "".join(f"{line}\n" for line in kept))
            else:
                path.unlink()
    except OSError:  # unwritable home or lock timeout: the notice stays kept, as a failed claim does
        return 0
    return dropped


def _claim_notices(home: Path) -> list[str]:
    """Take every notice kept for *home*, exactly once across processes: read and removed under the notice
    lock, so of several agents starting at once only one gets (and delivers) them. A crash before the
    removal leaves them for the next claimant rather than losing them."""
    import json
    if not _notice_file(home).exists():  # the common case: no lock taken
        return []
    try:
        with _notices_locked(home) as path:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            path.unlink()
    except OSError:  # another claimant took them first, or the lock timed out (they stay kept)
        return []
    messages = []
    for line in dict.fromkeys(lines):
        try:
            messages.append(str(json.loads(line)))
        except ValueError:  # a line from outside Hermes: skip it only
            continue
    return messages


def claim_kept_notices() -> list[str]:
    """Every notice kept for the active home in any process, for a turn someone sees (exactly once)."""
    from hermes_constants import get_hermes_home
    return _claim_notices(Path(get_hermes_home()))
