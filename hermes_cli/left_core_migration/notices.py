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


def _claim_notices(home: Path) -> list[str]:
    """Claim eligible notices once across processes. A stricter mode can hide already queued
    plugin updates. Retain those under the same lock for a later eligible turn."""
    import json
    from hermes_cli.plugins_cadence import auto_update_notifications, withhold_auto_update_notice
    from utils import atomic_write_text

    if not _notice_file(home).exists():
        return []
    messages, retained = [], []
    try:
        with _notices_locked(home) as path:
            mode = auto_update_notifications(home)
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            for line in dict.fromkeys(lines):
                try:
                    message = str(json.loads(line))
                except ValueError:  # a line from outside Hermes: skip it only
                    continue
                if withhold_auto_update_notice(message, mode):
                    retained.append(line)
                else:
                    messages.append(message)
            if not retained:
                path.unlink()
            elif messages:
                atomic_write_text(path, "\n".join(retained) + "\n", preserve_mode=True)
    except OSError:  # claim failed: nothing delivered, retry on the next turn
        return []
    return messages


def claim_kept_notices() -> list[str]:
    """Every notice kept for the active home in any process, for a turn someone sees (exactly once)."""
    from hermes_constants import get_hermes_home
    return _claim_notices(Path(get_hermes_home()))
