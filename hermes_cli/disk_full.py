"""What every command does about a full disk: give back the emergency reserve (``storage_space``)
before it starts, so there is room to run, and end a write that still found no room in one sentence
instead of a traceback. No command can recover from that, and the fix is the same for all of them."""

from __future__ import annotations

import functools
import os
import sys


def survives_full_disk(entry):
    """Wrap the CLI entry point."""
    @functools.wraps(entry)
    def run():
        # Not at load: what ``hermes_cli.main`` imports at load must stay within the cold ``pm install``
        # source set (hermes_cli/, pm/, utils/, hermes_constants), which has no storage_space.py.
        from storage_space import NO_SPACE_ERRNOS, release_reserve_if_full

        if release_reserve_if_full():
            # Imported on a full disk only: the copy module would cost every command ~60 ms.
            from storage_user_copy import RESERVE_RELEASED, disk_full_notice
            print(f"Warning: {disk_full_notice(RESERVE_RELEASED)}", file=sys.stderr)
        try:
            return entry()
        except OSError as exc:
            if exc.errno not in NO_SPACE_ERRNOS:
                raise
            from storage_user_copy import disk_full_notice
            where = os.path.dirname(str(exc.filename or ""))  # the folder, not a temp file's name
            sys.exit(f"Error: {disk_full_notice('This command could not finish.', path=where)}")
    return run
