"""Hermes-relative state paths for AutoSchedule.

Dataclass defaults such as ``~/.hermes/autoschedule/jobs.db`` name the DEFAULT
install layout — not the user's home. Resolving them with ``expanduser()`` alone
ignores ``HERMES_HOME``: a profile, a test sandbox or a custom deployment would
read and write the operator's real ``~/.hermes``. Resolve the default against
:func:`hermes_constants.get_hermes_home` so state follows the active home; an
explicitly configured value is honored verbatim (``~``-expanded).
"""

from pathlib import Path
from typing import Optional


def active_home_key() -> Optional[Path]:
    """Resolved ACTIVE Hermes home — the key for per-home singletons, or None.

    Process-global state that tracks per-profile work (job queues, workload
    managers) must be keyed like the plugin managers: one plain global lets a
    multiplexed process mix profiles' state into a single instance and goes
    stale after a profile switch.
    """
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()).expanduser().resolve()
    except (ImportError, OSError, AttributeError):
        return None


def hermes_subpath(configured: Optional[str], relative: str) -> Path:
    """*configured* when set, else ``<active Hermes home>/relative``.

    Args:
        configured: operator-configured absolute path, or None for the default.
        relative: path relative to the Hermes home (e.g. ``"autoschedule/jobs.db"``).
    """
    if configured:
        return Path(configured).expanduser()
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / relative
