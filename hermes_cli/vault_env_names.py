"""Which env names each profile's external secret sources have supplied. Names only, never values.

``execute_code`` withholds these from scripts. Additive for the process lifetime, like ``env_loader``'s
other name records: what a script gets must not depend on whether the vault answered last time, and a
value a source stopped supplying can outlive the refresh in ``os.environ`` or in a running turn's scope.
It is a module of its own because a process that kept an older ``env_loader`` across an update may still
load the consumer from the new tree.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path

from hermes_constants import hermes_home_key
from home_retirement import per_home

_LOCK = threading.Lock()
_BY_HOME: dict[str, frozenset[str]] = per_home({}, _LOCK)


def add(home_key: str, names: Iterable[str]) -> None:
    with _LOCK:
        _BY_HOME[home_key] = _BY_HOME.get(home_key, frozenset()).union(names)


def supplied(hermes_home: str | Path) -> frozenset[str]:
    """Every env name *hermes_home*'s own sources supplied, also one the shell or ``.env`` had already set."""
    with _LOCK:
        return _BY_HOME.get(hermes_home_key(hermes_home), frozenset())


def clear() -> None:
    with _LOCK:
        _BY_HOME.clear()
