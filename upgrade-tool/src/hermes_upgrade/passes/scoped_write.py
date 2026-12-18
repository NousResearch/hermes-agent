"""A write whose failure is scoped to this action, never to the path (coordinator ruling SK03).

`HomeView.discard` drops the path's whole stage (engine/staging.py `Overlay.discard`), including what
an earlier pass of the same transaction staged there. A failed write therefore captures the image the
overlay showed before it, discards, and puts that image back when the discard fell back further (to
the disk preimage). When the earlier image cannot be put back the failure is not scoped: it raises
`UpgradeError`, which no pass boundary catches, and the pair rolls back instead of committing an older
image while reporting a local skip.
"""

from hermes_upgrade.engine.api import HomeView, UpgradeError

__all__ = ["Image", "stage", "visible"]

type Image = tuple[bytes, int | None] | None  # bytes and mode the overlay shows; None: no file


# Original: what the overlay shows at rel now (an earlier pass's stage included).
def visible(home: HomeView, rel: str) -> Image:
    info = home.info(rel)
    if info is None or info.kind != "file":
        return None
    return home.read_bytes(rel), info.mode


# Original: stage data (and mode) at rel. On OSError, restore `before` and return the error; the
# caller reports it for its home. `before` defaults to the image visible on entry.
def stage(
    home: HomeView, rel: str, data: bytes, mode: int | None, before: Image | bool = True
) -> OSError | None:
    if before is True:
        before = visible(home, rel)
    try:
        home.write_bytes(rel, data)
        if mode is not None:
            home.chmod(rel, mode)
    except OSError as exc:
        _restore(home, rel, before)
        return exc
    return None


def _restore(home: HomeView, rel: str, before: Image) -> None:
    try:
        home.discard(rel)
        now = visible(home, rel)
        if now == before:
            return
        if before is None:
            raise UpgradeError(f"{rel}: a failed write cannot be undone without the earlier staged state")
        if now is None or now[0] != before[0]:
            home.write_bytes(rel, before[0])
        if before[1] is not None and visible(home, rel)[1] != before[1]:
            home.chmod(rel, before[1])
    except OSError as exc:
        raise UpgradeError(f"{rel}: the staged state before a failed write cannot be restored") from exc
