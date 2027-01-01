"""Outcome notices no terminal showed: kept in the home and delivered once, to the next turn someone
sees (:func:`claim_kept_notices`), or deferred to the startup-warning sink.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)


class RoutineNotice(str):
    """An outcome that asks nothing of anyone (a platform's plugin installed, settings unchanged): kept for a turn one
    person sees (terminal, Desktop, a direct message), never posted where a whole group or channel reads it."""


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
    line = json.dumps({"routine": message} if isinstance(message, RoutineNotice) else message)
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


def _claim_notices(home: Path, *, shared: bool = False) -> list[str]:
    """Take every notice kept for *home*, exactly once across processes: read and removed under the notice
    lock, so of several agents starting at once only one gets (and delivers) them. A crash before the
    removal leaves them for the next claimant rather than losing them. *shared*: a group or channel reads this
    turn, so :class:`RoutineNotice` lines stay kept."""
    import json
    if not _notice_file(home).exists():  # the common case: no lock taken
        return []
    try:
        with _notices_locked(home) as path:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            left = [line for line in lines if line.startswith('{"routine"')] if shared else []
            if left == lines:
                return []
            if left:
                path.write_text("".join(f"{line}\n" for line in left), encoding="utf-8")
            else:
                path.unlink()
    except OSError:  # another claimant took them first, or the lock timed out (they stay kept)
        return []
    messages = []
    for line in dict.fromkeys(line for line in lines if line not in left):
        try:
            message = json.loads(line)
            messages.append(str(message["routine"] if isinstance(message, dict) and "routine" in message else message))
        except ValueError:  # a line from outside Hermes: skip it only
            continue
    return messages


def withdraw_kept_notices(match: Callable[[str], bool], *, home: Path | None = None) -> int:
    """Drop every notice kept for *home* that *match* selects, returning how many were withdrawn.

    The rewrite happens under the notice lock (the same one appends and claims take), so a claimant
    never reads a half-written file and an append never lands in a file that is then replaced
    whole. Only a JSON string *match* selects is withdrawn; another line, or one from outside Hermes
    (not UTF-8, not JSON, or not a JSON string), stays byte for byte as it was. No notice file is a
    no-op; the file is removed when nothing is left.
    """
    import json

    from utils import atomic_write_bytes

    if home is None:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home())
    home = Path(home)
    if not _notice_file(home).exists():  # the common case: no lock taken
        return 0
    try:
        with _notices_locked(home) as path:
            # Unselected lines stay byte for byte: a CRLF or a missing final newline is its writer's, not ours.
            # Bytes end to end: text mode would translate CRLF on Windows, and one foreign line that is not
            # UTF-8 must not cost every other line its withdrawal.
            raw_lines = path.read_bytes().splitlines(keepends=True)
            kept: list[bytes] = []
            withdrawn = 0
            for index, raw_line in enumerate(raw_lines):
                try:
                    line = raw_line.decode("utf-8-sig" if index == 0 else "utf-8")
                    message = json.loads(line.strip())
                except (UnicodeDecodeError, ValueError):  # a line from outside Hermes: keep it untouched
                    kept.append(raw_line)
                    continue
                if not isinstance(message, str) or not match(message):
                    kept.append(raw_line)
                    continue
                withdrawn += 1
            if not withdrawn:
                return 0
            if kept:
                atomic_write_bytes(path, b"".join(kept))
            else:
                path.unlink()
    except OSError as exc:  # unwritable home or lock timeout: notices stay
        logger.debug("left-core notices not withdrawn for %s: %s", home, exc)
        return 0
    return withdrawn


def claim_kept_notices(*, shared: bool = False) -> list[str]:
    """The notices kept for the active home in any process, for a turn someone sees (exactly once); *shared* leaves
    the :class:`RoutineNotice` ones for a turn only one person sees."""
    from hermes_constants import get_hermes_home
    return _claim_notices(Path(get_hermes_home()), shared=shared)
