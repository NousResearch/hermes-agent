"""Release this process's persistence handles into a profile being deleted.

Profile deletion rmtree's the profile directory while long-lived processes (the
Desktop serve, this CLI) may still hold open SQLite connections into it — the
historical rmtree ENOTEMPTY/WinError-32 class. The release is deliberately
best-effort (suppressed): deleting a profile must never fail on the release
path. 8915 v3 adds the deltas gate DB: its file AND this process's cached
writer handle must die with the profile, or a name recreated later would be
ghost-written by a handle pinned to the old unlinked inode.
"""
from __future__ import annotations

import contextlib
from pathlib import Path


def release_profile_store_handles(profile_dir: Path) -> int:
    """Close session-store connections under the directory; unlink the profile's
    deltas gate DB and evict the cached writer handle. Returns the number of
    session database connections closed (the caller prints it)."""
    closed = 0
    with contextlib.suppress(Exception):
        from persistence_assembly import close_stores_under
        closed = close_stores_under(profile_dir)
    with contextlib.suppress(Exception):
        from persistence_assembly import remove_session_deltas
        remove_session_deltas(profile_dir / "state.db")
    return closed
