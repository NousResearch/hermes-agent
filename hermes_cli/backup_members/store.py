"""The session store's files in a backup: the order they are copied in, and their size as one item.

A sqlite-v2 store is three files (``state.db``, ``payloads.db``, ``projections.db``).
"""

from __future__ import annotations

from pathlib import Path


def store_copy_order(names: list[str]) -> list[str]:
    """One folder's files in the order they are copied. Those of a sqlite-v2 store end with its bodies, so none a
    record names is missed; any other folder keeps the order it was listed in."""
    if "payloads.db" not in names:
        return names
    return sorted(names, key=lambda name: {"state.db": 1, "payloads.db": 2}.get(name, 0))


def store_size(state_db: Path) -> int:
    """The size of the store at ``state_db``. The store is one item: its copy brings a sqlite-v2 store's two other files
    along, so they count too."""
    return state_db.stat().st_size + sum(extra.stat().st_size for name in ("payloads.db", "projections.db")
                                         if (extra := state_db.with_name(name)).is_file())
