"""The canonical "no config snapshot" error of the config observer.

``ObserverConfigUnavailable`` is a plain ``Exception`` (never ``SystemExit``, never a
``PersistenceError``): the reason is configuration, decided before any backend exists, and every
boundary that admits observed config catches it by name. Its message is the allowlisted
``Reason`` value only, so it can never carry a path, a provider name, an env name or a document.
"""
from __future__ import annotations

from hermes_cli.config_observer.model import ConfigSnapshot, Ready, Reason, SnapshotOutcome


class ObserverConfigUnavailable(Exception):
    """No valid config snapshot for the caller, with an allowlisted ``reason``."""

    def __init__(self, reason: Reason) -> None:
        super().__init__(reason.value)
        self.reason = reason


def require(outcome: SnapshotOutcome) -> ConfigSnapshot:
    """The snapshot of a ``Ready`` outcome, else :class:`ObserverConfigUnavailable`."""
    if isinstance(outcome, Ready):
        return outcome.snapshot
    raise ObserverConfigUnavailable(outcome.reason)
