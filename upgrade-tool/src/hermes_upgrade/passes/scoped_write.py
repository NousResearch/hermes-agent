"""A write whose failure is scoped to this action, never to the path (coordinator ruling SK03).

`HomeView.discard` drops the path's whole stage (engine/staging.py `Overlay.discard`), including what
an earlier pass of the same transaction staged there: its replacement, its new file, its removal or
its pending mode. A failed best-effort write therefore goes back to an engine savepoint taken before
it (`HomeView.savepoint`): the operation the earlier pass staged, with its bytes and mode, or nothing
staged at all. When that cannot be put back the failure is not scoped: the savepoint raises
`UpgradeError`, which no pass boundary catches, and the pair rolls back instead of committing another
image while reporting a local skip. A failure taking the savepoint happens before any write, so it is
scoped like a write failure: the action is reported and skipped, and the pair goes on.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import HomeView

__all__ = ["scoped", "stage"]


# Original: edits of rel in the block that fail leave rel as it was staged before; the failure goes on
# to the caller, which reports it. Only rel may be edited in the block.
@contextmanager
def scoped(home: HomeView, rel: str) -> Iterator[None]:
    undo = home.savepoint(rel)
    try:
        yield
    except Exception:
        undo()
        raise


# Original: stage data (and mode) at rel. An OSError undoes it and is returned for the caller's report.
def stage(home: HomeView, rel: str, data: bytes, mode: int | None) -> OSError | None:
    try:
        with scoped(home, rel):
            home.write_bytes(rel, data)
            if mode is not None:
                home.chmod(rel, mode)
    except OSError as exc:
        return exc
    return None
