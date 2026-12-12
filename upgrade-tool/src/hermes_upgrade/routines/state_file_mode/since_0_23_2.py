"""0.23.2 link policy for the state.db family."""

from sqlite3 import Connection

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.state_open_memory import State

from .since_0_21_3 import pending

__all__ = ("pending", "refuse_links", "run_before", "run_sidecars")


# Operator-link owner test: v0.23.2 hermes_state_dbfile.py:87-99.
# Copied from hermes-agent v0.23.2 hermes_state.py:268-315; changes: overlay admission, not chmod.
def refuse_links(home: HomeView) -> str | None:
    for suffix in ("", "-wal", "-shm"):
        path = "state.db" + suffix
        info = home.info(path, follow_symlinks=False)
        if info is None or info.kind != "symlink" or info.owned_by_effective_user is None:
            continue
        if not suffix and info.owned_by_effective_user:
            target = home.info(path)
            if target and target.owned_by_effective_user:
                continue
        return f"Cannot open {path}: refused symbolic link."
    return None


# Copied from hermes-agent v0.23.2 hermes_state.py:291-315; changes: chmod the staged regular inode.
def run_before(db: Connection, state: State) -> None:
    if state.extra.needs_mode:
        info = state.home.info(state.key, follow_symlinks=False)
        if info is not None and info.kind == "file":
            state.home.chmod(state.key, 0o600)
        state.extra.needs_mode = False


# Original: the binding normalizes existing sidecars before the engine stages SQLite.
def run_sidecars(db: Connection, state: State) -> None:
    run_before(db, state)
